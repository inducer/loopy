from __future__ import annotations


__copyright__ = "Copyright (C) 2012 Andreas Kloeckner"

__license__ = """
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, TypeVar, cast
from warnings import warn

import numpy as np
from constantdict import constantdict
from typing_extensions import final, override

import namedisl as nisl
import pymbolic.primitives as p
from namedisl import DimType
from pytools import MovedFunctionDeprecationWrapper

from loopy.diagnostic import LoopyError
from loopy.kernel import LoopKernel
from loopy.kernel.data import (
    AddressSpace,
    ArrayArg,
    ImageArg,
    SubstitutionRule,
    TemporaryVariable,
)
from loopy.kernel.function_interface import CallableKernel, ScalarCallable
from loopy.match import ToStackMatchConvertible, parse_stack_match
from loopy.symbolic import (
    ExpansionState,
    Reduction,
    RuleAwareIdentityMapper,
    SubstitutionRuleMappingContext,
    pwaff_from_expr,
)
from loopy.translation_unit import CallablesTable, TranslationUnit, for_each_kernel
from loopy.types import LoopyType
from loopy.typing import assert_tuple, auto


if TYPE_CHECKING:
    from pymbolic import ArithmeticExpression, Expression

    from loopy.kernel.array import (
        ArrayBase,
        ArrayDimImplementationTag,
        ToDimTagsParseable,
    )
    from loopy.kernel.layout import ArrayLayout
    from loopy.match import ToMatchConvertible


ArrayT = TypeVar("ArrayT", bound="ArrayArg | TemporaryVariable")


# {{{ convenience: add_prefetch

# {{{ process footprint_subscripts

def _add_kernel_axis(
            kernel: LoopKernel,
            axis_name: str,
            start: ArithmeticExpression,
            stop: ArithmeticExpression,
            base_inames
        ):
    from loopy.kernel.tools import DomainChanger
    domch = DomainChanger(kernel, base_inames)

    domain = domch.domain.add_dims(DimType.out, [axis_name])

    from loopy.symbolic import get_dependencies
    deps = get_dependencies(start) | get_dependencies(stop)
    assert deps <= kernel.all_params()

    param_names = domain.space.param_names
    domain = domain.add_dims(DimType.param, deps - param_names)

    v = domain.var_pw_affs
    slab = (
        v[axis_name].where(">=", pwaff_from_expr(v, start))
        & v[axis_name].where("<", pwaff_from_expr(v, stop)))

    domain = domain & slab

    return kernel.copy(domains=domch.get_domains_with(domain))


def _process_footprint_subscripts(
            kernel: LoopKernel,
            rule_name: str,
            sweep_inames: Sequence[str],
            footprint_subscripts:
                Sequence[tuple[ArithmeticExpression, ...]]
                | tuple[ArithmeticExpression, ...]
                | None,
            arg):
    """Track applied iname rewrites, deal with slice specifiers ':'."""

    name_gen = kernel.get_var_name_generator()

    from pymbolic.primitives import Variable

    if footprint_subscripts is None:
        return kernel, rule_name, sweep_inames, []

    if not isinstance(footprint_subscripts, Sequence):
        footprint_subscripts = [footprint_subscripts]

    inames_to_be_removed = []

    new_footprint_subscripts = []
    for fsub in footprint_subscripts:
        if isinstance(fsub, str):
            from loopy.symbolic import parse
            fsub = parse(fsub)

        if not isinstance(fsub, tuple):
            fsub = (fsub,)

        if len(fsub) != arg.num_user_axes():
            raise ValueError("sweep index '%s' has the wrong number of dimensions"
                    % str(fsub))

        for subst_map in kernel.applied_iname_rewrites:
            from pymbolic.mapper.substitutor import make_subst_func

            from loopy.symbolic import SubstitutionMapper
            fsub = cast("tuple[ArithmeticExpression, ...]",
                SubstitutionMapper(make_subst_func(subst_map))(fsub))

        from loopy.symbolic import get_dependencies
        fsub_dependencies = get_dependencies(fsub)

        new_fsub = []
        for axis_nr, fsub_axis in enumerate(fsub):
            from pymbolic.primitives import Slice
            if isinstance(fsub_axis, Slice):
                if fsub_axis.children != (None,):
                    raise NotImplementedError("add_prefetch only "
                            "supports full slices")

                axis_name = name_gen(
                        based_on="%s_fetch_axis_%d" % (arg.name, axis_nr))

                kernel = _add_kernel_axis(kernel, axis_name, 0, arg.shape[axis_nr],
                        frozenset(sweep_inames) | fsub_dependencies)
                sweep_inames = [*sweep_inames, axis_name]

                inames_to_be_removed.append(axis_name)
                new_fsub.append(Variable(axis_name))

            else:
                new_fsub.append(fsub_axis)

        new_footprint_subscripts.append(tuple(new_fsub))
        del new_fsub

    footprint_subscripts = new_footprint_subscripts
    del new_footprint_subscripts

    subst_use = [Variable(rule_name)(*si) for si in footprint_subscripts]
    return kernel, subst_use, sweep_inames, inames_to_be_removed

# }}}


def add_prefetch_for_single_kernel(
        kernel: LoopKernel,
        callables_table: CallablesTable,
        var_name: str,
        sweep_inames=None,
        dim_arg_names=None,

        default_tag=None,

        rule_name=None,
        temporary_name=None,
        temporary_address_space=None, temporary_scope=None,
        footprint_subscripts=None,
        fetch_bounding_box=False,
        fetch_outer_inames=None,
        prefetch_insn_id=None,
        within: ToMatchConvertible = None):
    """See :func:`add_prefetch` for detailed, user-facing documentation."""

    assert isinstance(kernel, LoopKernel)
    if sweep_inames is None:
        sweep_inames = []

    # {{{ fish indexing out of var_name and into footprint_subscripts

    from loopy.symbolic import parse
    parsed_var_name = parse(var_name)

    from pymbolic.primitives import Subscript, Variable
    if isinstance(parsed_var_name, Variable):
        # nothing to see
        pass
    elif isinstance(parsed_var_name, Subscript):
        if footprint_subscripts is not None:
            raise TypeError("if footprint_subscripts is specified, then var_name "
                    "may not contain a subscript")

        assert isinstance(parsed_var_name.aggregate, Variable)
        footprint_subscripts = [parsed_var_name.index_tuple]
        parsed_var_name = parsed_var_name.aggregate
    else:
        raise ValueError("var_name must either be a variable name or a subscript")

    # }}}

    # {{{ fish out tags

    from loopy.symbolic import TaggedVariable
    if isinstance(parsed_var_name, TaggedVariable):
        var_name = parsed_var_name.name
        tags = parsed_var_name.tags
    else:
        var_name = parsed_var_name.name
        tags = ()

    # }}}

    c_name = var_name
    from loopy.kernel.instruction import LegacyStringInstructionTag
    tag_suffix = "_".join(tag.value for tag in tags
            if isinstance(tag, LegacyStringInstructionTag))
    if tag_suffix:
        c_name = c_name + "_" + tag_suffix

    var_name_gen = kernel.get_var_name_generator()

    if rule_name is None:
        rule_name = var_name_gen("%s_fetch_rule" % c_name)
    if temporary_name is None:
        temporary_name = var_name_gen("%s_fetch" % c_name)

    var_descr = kernel.get_var_descriptor(var_name)

    # {{{ make parameter names and unification template

    parameters = []
    for i in range(var_descr.num_user_axes()):
        based_on = "%s_dim_%d" % (c_name, i)
        if var_descr.dim_names is not None:
            based_on = f"{c_name}_dim_{var_descr.dim_names[i]}"
        if dim_arg_names is not None and i < len(dim_arg_names):
            based_on = dim_arg_names[i]

        par_name = var_name_gen(based_on=based_on)
        parameters.append(par_name)

    from pymbolic import var
    uni_template = parsed_var_name
    if len(parameters) > 1:
        uni_template = uni_template[
                tuple(var(par_name) for par_name in parameters)]
    elif len(parameters) == 1:
        uni_template = uni_template[var(parameters[0])]

    # }}}

    from loopy.transform.subst import extract_subst
    kernel = extract_subst(kernel, rule_name, uni_template, parameters,
            within=within)

    if isinstance(sweep_inames, str):
        sweep_inames = [s.strip() for s in sweep_inames.split(",")]
    else:
        # copy, standardize to list
        sweep_inames = list(sweep_inames)

    kernel, subst_use, sweep_inames, inames_to_be_removed = \
            _process_footprint_subscripts(
                    kernel, rule_name, sweep_inames,
                    footprint_subscripts, var_descr)

    # Our _not_provided is actually a different object from the one in the
    # precompute module, but precompute actually uses that to adjust its
    # warning message.

    from loopy.transform.precompute import precompute_for_single_kernel
    new_kernel = precompute_for_single_kernel(kernel, callables_table,
            subst_use, sweep_inames, precompute_inames=dim_arg_names,
            default_tag=default_tag, dtype=var_descr.dtype,
            fetch_bounding_box=fetch_bounding_box,
            temporary_name=temporary_name,
            temporary_address_space=temporary_address_space,
            precompute_outer_inames=fetch_outer_inames,
            compute_insn_id=prefetch_insn_id,
            within=within)

    # {{{ remove inames that were temporarily added by slice sweeps

    new_domains = new_kernel.domains[:]

    for iname in inames_to_be_removed:
        home_domain_index = kernel.get_home_domain_index(iname)
        domain = new_domains[home_domain_index]

        new_domains[home_domain_index] = domain.project_out([iname])

    new_kernel = new_kernel.copy(domains=new_domains)

    # }}}

    # If the rule survived past precompute() (i.e. some accesses fell outside
    # the footprint), get rid of it before moving on.
    if rule_name in new_kernel.substitutions:
        from loopy.transform.subst import expand_subst
        return expand_subst(new_kernel, "... > id:"+rule_name)
    else:
        return new_kernel


def add_prefetch(t_unit: TranslationUnit,
                 var_name, sweep_inames=None, dim_arg_names=None,
                 default_tag=None,
                 rule_name=None, temporary_name=None,
                 temporary_address_space=None, temporary_scope=None,
                 footprint_subscripts=None, fetch_bounding_box=False,
                 fetch_outer_inames=None, prefetch_insn_id=None,
                 within: ToMatchConvertible = None
             ) -> TranslationUnit:
    """Prefetch all accesses to the variable *var_name*, with all accesses
    being swept through *sweep_inames*.

    :arg var_name: A string, the name of the variable being prefetched.
        This may be a 'tagged variable name' (such as ``field$mytag``
        to restrict the effect of the operation to only variable accesses
        with a matching tag.

        This may also be a subscripted version of the variable, in which
        case this access dictates the footprint that is prefetched,
        e.g. ``A[:,:]`` or ``field[i,j,:,:]``. In this case, accesses
        in the kernel are disregarded.

    :arg sweep_inames: A list of inames, or a comma-separated string of them.
        This routine 'sweeps' all accesses to *var_name* through all allowed
        values of the *sweep_inames* to generate a footprint. All values
        in this footprint are then stored in a temporary variable, and
        the original variable accesses replaced with accesses to this
        temporary.

    :arg dim_arg_names: List of names representing each fetch axis.
        These names show up as inames in the generated fetch code

    :arg default_tag: The :ref:`implementation tag <iname-tags>` to
        assign to the inames driving the prefetch code. Use *None* to
        leave them undefined (to assign them later by hand). The current
        default will make them local axes and automatically split them to
        fit the work group size, but this default will disappear in favor
        of simply leaving them untagged in 2019.x. For 2018.x, a warning
        will be issued if no *default_tag* is specified.

    :arg rule_name: base name of the generated temporary variable.
    :arg temporary_name: The name of the temporary to be used.
    :arg temporary_address_space: The :class:`AddressSpace` to use for the
        temporary.
    :arg footprint_subscripts: A list of tuples indicating the index (i.e.
        subscript) tuples used to generate the footprint.

        If only one such set of indices is desired, this may also be specified
        directly by putting an index expression into *var_name*. Substitutions
        such as those occurring in dimension splits are recorded and also
        applied to these indices.

    :arg fetch_bounding_box: To fit within :mod:`loopy`'s execution model,
        the 'footprint' of the fetch currently has to be a convex set.
        Sometimes this is not the case, e.g. for a high-order stencil::

              o
              o
            ooooo
              o
              o

        The footprint of the stencil when 'swept' over a base domain
        would look like this, and because of the 'missing corners',
        this set is not convex::

              oooooooooo
              oooooooooo
            oooooooooooooo
            oooooooooooooo
            oooooooooooooo
            oooooooooooooo
              oooooooooo
              oooooooooo

        Passing ``fetch_bounding_box=True`` gives :mod:`loopy` permission
        to instead fetch the 'bounding box' of the footprint, i.e.
        this set in the stencil example::

            OOooooooooooOO
            OOooooooooooOO
            oooooooooooooo
            oooooooooooooo
            oooooooooooooo
            oooooooooooooo
            OOooooooooooOO
            OOooooooooooOO

        Note the added corners marked with "``O``". The resulting footprint is
        guaranteed to be convex.


    :arg fetch_outer_inames: The inames within which the fetch
        instruction is nested. If *None*, make an educated guess.

    :arg prefetch_insn_id: The ID of the instruction generated to perform the
        prefetch.

    :arg within: a stack match as understood by
        :func:`loopy.match.parse_stack_match` to select the instructions where
        *var_name* is to be prefetched.

    This function internally uses :func:`extract_subst` and :func:`precompute`.
    """
    assert isinstance(t_unit, TranslationUnit)

    new_callables = {}
    for func_id, in_knl_callable in t_unit.callables_table.items():
        if isinstance(in_knl_callable, CallableKernel):
            new_subkernel = add_prefetch_for_single_kernel(
                    in_knl_callable.subkernel, t_unit.callables_table,
                    var_name=var_name,
                    sweep_inames=sweep_inames,
                    dim_arg_names=dim_arg_names,
                    default_tag=default_tag,
                    rule_name=rule_name,
                    temporary_name=temporary_name,
                    temporary_address_space=temporary_address_space,
                    temporary_scope=temporary_scope,
                    footprint_subscripts=footprint_subscripts,
                    fetch_bounding_box=fetch_bounding_box,
                    fetch_outer_inames=fetch_outer_inames,
                    prefetch_insn_id=prefetch_insn_id,
                    within=within)
            in_knl_callable = in_knl_callable.copy(
                    subkernel=new_subkernel)

        elif isinstance(in_knl_callable, ScalarCallable):
            pass
        else:
            raise NotImplementedError("Unknown type of callable %s." % (
                type(in_knl_callable).__name__))

        new_callables[func_id] = in_knl_callable

    return t_unit.copy(callables_table=constantdict(new_callables))

# }}}


# {{{ change variable kinds

@for_each_kernel
def change_arg_to_image(kernel, name):
    new_args = []
    for arg in kernel.args:
        if arg.name == name:
            assert arg.offset == 0
            assert arg.shape is not None
            new_args.append(ImageArg(arg.name, dtype=arg.dtype, shape=arg.shape))
        else:
            new_args.append(arg)

    return kernel.copy(args=new_args)

# }}}


# {{{ tag array axes

@for_each_kernel
def tag_array_axes(
            kernel: LoopKernel,
            ary_names: str | Sequence[str],
            dim_tags: ToDimTagsParseable,
        ):
    """Set the layout of the arrays *ary_names* from legacy axis
    implementation tags.

    This is a compatibility front end: the tags are parsed by
    :func:`loopy.kernel.array.parse_array_dim_tags` and converted into an
    :ref:`array layout <array-layouts>` using the layout factories:

    - C/F/nesting-level tags become a rectangular layout
      (:func:`~loopy.kernel.layout.make_c_layout`,
      :func:`~loopy.kernel.layout.make_f_layout`, or
      :func:`~loopy.kernel.layout.make_strided_layout`),
    - ``stride:`` tags become :func:`~loopy.kernel.layout.make_strided_layout`,
    - a ``vec`` tag becomes a :class:`~loopy.kernel.layout.VectorLayout` whose
      lane is the projection onto that axis,
    - ``sep`` tags become a :class:`~loopy.kernel.layout.SeparateLayout` whose
      selectors are projections onto those axes.

    The array's logical shape must be a box. If the shape is not yet known
    (:class:`loopy.auto`), the tags are retained as a pending legacy request
    and converted once the shape is known. New code should prefer
    :func:`set_array_layout`.

    :arg dim_tags: a tuple of
        :class:`loopy.kernel.array.ArrayDimImplementationTag` or a string that
        parses to one. See :func:`loopy.kernel.array.parse_array_dim_tags` for a
        description of the allowed string format.

        For example, *dim_tags* could be ``"N2,N0,N1"`` to determine
        that the second axis is the fastest-varying, the last is
        the next-fastest, and the first is the slowest.

    .. versionchanged:: 2016.2

        This function was called ``tag_data_axes`` before version 2016.2.
    """

    from loopy.kernel.tools import ArrayChanger

    if isinstance(ary_names, str):
        ary_names = [ary_name.strip() for ary_name in ary_names.split(",")]

    for ary_name in ary_names:
        achng = ArrayChanger(kernel, ary_name)
        ary = achng.get()

        from loopy.kernel.array import parse_array_dim_tags
        new_dim_tags = tuple(parse_array_dim_tags(dim_tags,
                n_axes=ary.num_user_axes(),
                use_increasing_target_axes=ary.max_target_axes > 1,
                dim_names=ary.dim_names))

        assert isinstance(ary, (ArrayArg, TemporaryVariable))
        new_layout = _layout_from_parsed_dim_tags(ary, new_dim_tags)
        if new_layout is None:
            # Shape not yet known, or a case only the legacy path handles
            # (images, unchecked shapes): defer to the pending-request
            # machinery.
            ary = ary.copy(dim_tags=new_dim_tags)
        else:
            ary = _with_layout(ary, new_layout)

        kernel = achng.with_changed_array(ary)

    return kernel


def _with_layout(ary: ArrayT, layout: ArrayLayout) -> ArrayT:
    """Return *ary* with its layout replaced by *layout*, aligned to and
    validated against the array's logical shape."""
    from loopy.kernel.layout import validate_layout

    shape = ary.array.shape
    if shape is not auto:
        assert isinstance(shape, nisl.Set)
        layout = layout.align_to_shape(shape)
        validate_layout(layout, shape, ary.name)

    return cast("ArrayT", ary.copy(
            array=replace(ary.array, layout=layout),
            layout_request=None))


def _layout_from_parsed_dim_tags(
            ary: ArrayBase,
            dim_tags: Sequence[ArrayDimImplementationTag],
        ) -> ArrayLayout | None:
    """Build a layout for *ary* from parsed legacy *dim_tags* using the
    layout factories. Return *None* if this is not (yet) possible and the
    legacy request path in :meth:`loopy.kernel.array.ArrayBase.copy` should
    be used instead.
    """
    from loopy.kernel.array import (
        ComputedStrideArrayDimTag,
        FixedStrideArrayDimTag,
        SeparateArrayArrayDimTag,
        VectorArrayDimTag,
    )
    from loopy.kernel.layout import (
        make_c_layout,
        make_f_layout,
        make_separate_layout,
        make_strided_layout,
        make_vector_layout,
    )
    from loopy.symbolic import flatten
    from loopy.typing import is_integer

    array = ary.array
    if array.shape is auto or array.axis_order is auto:
        return None
    if ary.is_image or array.is_unchecked:
        return None

    axis_names = array.axis_names
    if len(dim_tags) != len(axis_names):
        raise LoopyError(
                f"array '{ary.name}': got {len(dim_tags)} axis tags for "
                f"{len(axis_names)} axes")

    req = ary.layout_request
    if req is not None and req.extents is not None:
        origins: tuple[ArithmeticExpression, ...] = (0,)*len(req.extents)
        extents: tuple[ArithmeticExpression, ...] = req.extents
    else:
        box = array.box()
        if box is None:
            raise LoopyError(
                    f"array '{ary.name}': tag_array_axes requires a box-shaped "
                    f"logical shape, got '{array.shape}'. Use "
                    "loopy.set_array_layout to specify the layout of a "
                    "non-box shape.")
        origins = tuple(o for o, _ in box)
        extents = tuple(e for _, e in box)

    # {{{ physical extents and offset carried over from the current state

    if req is not None:
        storage_extents = (req.storage_shape if req.storage_shape is not None
                           else extents)
        offset = req.offset
    else:
        storage_extents = ary._layout_storage_shape() or extents
        offset = ary.offset
    if offset is None:
        offset = 0
    if isinstance(offset, str):
        from pymbolic import var
        offset = var(offset)

    # }}}

    sep_axes = [i for i, t in enumerate(dim_tags)
                if isinstance(t, SeparateArrayArrayDimTag)]
    vec_axes = [i for i, t in enumerate(dim_tags)
                if isinstance(t, VectorArrayDimTag)]
    stride_axes = [i for i, t in enumerate(dim_tags)
                   if isinstance(t, (FixedStrideArrayDimTag,
                                     ComputedStrideArrayDimTag))]

    for i in sep_axes:
        if not is_integer(extents[i]):
            # Let the legacy path report this (it does so lazily).
            return None

    if len(vec_axes) > 1:
        raise LoopyError(f"array '{ary.name}' may only have one vector-tagged "
                         "axis")

    for i in stride_axes:
        if cast("FixedStrideArrayDimTag", dim_tags[i]).target_axis != 0:
            raise LoopyError(f"array '{ary.name}': only images support "
                             "multiple target axes")

    # {{{ vector size: strides and offset of the child are in vector units

    vec_len = 1
    vec_size = 1
    if vec_axes:
        (vi,) = vec_axes
        if not is_integer(extents[vi]):
            raise LoopyError(
                    f"array '{ary.name}': vector axis {vi} must have a "
                    f"constant integer length, got '{extents[vi]}'")
        vec_len = int(cast("int", extents[vi]))
        # FIXME: OpenCL-specific vector ABI, as in legacy dim tags
        vec_size = 4 if vec_len == 3 else vec_len

    def to_vector_units(s: ArithmeticExpression | type[auto]
                        ) -> ArithmeticExpression | type[auto]:
        if s is auto or vec_size == 1:
            return s
        if is_integer(s):
            if s % vec_size:
                raise LoopyError(f"array '{ary.name}': stride/offset {s} is "
                                 f"not divisible by the vector size {vec_size}")
            return s // vec_size
        return p.FloorDiv(cast("ArithmeticExpression", s), vec_size)

    # }}}

    # {{{ terminal rectangular layout

    st_names = [axis_names[i] for i in stride_axes]
    st_extents = [storage_extents[i] for i in stride_axes]
    st_origins = [origins[i] for i in stride_axes]
    base_offset = to_vector_units(
            cast("ArithmeticExpression | type[auto]", offset))

    computed = [cast("ComputedStrideArrayDimTag", dim_tags[i])
                for i in stride_axes]
    all_computed_unpadded = all(
            isinstance(t, ComputedStrideArrayDimTag) and t.pad_to is None
            for t in computed)
    nesting = [t.layout_nesting_level for t in computed]

    if all_computed_unpadded and nesting == sorted(nesting, reverse=True):
        # last axis fastest
        terminal = make_c_layout(st_names, st_extents, st_origins, base_offset)
    elif all_computed_unpadded and nesting == sorted(nesting):
        terminal = make_f_layout(st_names, st_extents, st_origins, base_offset)
    else:
        strides: list[ArithmeticExpression | type[auto]] = [auto]*len(stride_axes)
        order = sorted(
                (k for k, t in enumerate(computed)
                 if t.layout_nesting_level is not None),
                key=lambda k: cast("int", computed[k].layout_nesting_level))
        stride_so_far: ArithmeticExpression | None = 1
        for k in order:
            tag = dim_tags[stride_axes[k]]
            if isinstance(tag, ComputedStrideArrayDimTag):
                if stride_so_far is None:
                    raise LoopyError(
                            f"array '{ary.name}': unable to determine a fixed "
                            f"stride for axis {stride_axes[k]} because it is "
                            "nested outside of an 'auto' stride axis")
                strides[k] = stride_so_far
                stride_so_far = flatten(stride_so_far * st_extents[k])
                if tag.pad_to is not None:
                    stride_so_far = flatten(
                            -(-cast("Any", stride_so_far) // tag.pad_to)
                            * tag.pad_to)
            else:
                assert isinstance(tag, FixedStrideArrayDimTag)
                strides[k] = to_vector_units(tag.stride)
                stride_so_far = (None if tag.stride is auto
                                 else cast("ArithmeticExpression", strides[k]))
        for k, t in enumerate(computed):
            if t.layout_nesting_level is None:
                assert isinstance(t, FixedStrideArrayDimTag)
                strides[k] = to_vector_units(t.stride)

        terminal = make_strided_layout(
                st_names, st_extents, strides, st_origins, base_offset)

    # }}}

    result: ArrayLayout = terminal
    if vec_axes:
        (vi,) = vec_axes
        result = make_vector_layout(
                axis_names[vi], vec_len, terminal, axis_names=axis_names)

    if sep_axes:
        result = make_separate_layout(
                [axis_names[i] for i in sep_axes],
                [int(cast("int", extents[i])) for i in sep_axes],
                result, axis_names=axis_names)

    return result

# }}}


# {{{ set_array_layout

@for_each_kernel
def set_array_layout(
            kernel: LoopKernel,
            ary_names: str | Sequence[str],
            layout: ArrayLayout,
        ) -> LoopKernel:
    """Replace the layout of the arrays (arguments or temporaries)
    *ary_names* by *layout*.

    *layout* must be one of the :ref:`array layouts <array-layouts>`, such as
    those produced by :func:`~loopy.kernel.layout.make_c_layout`,
    :func:`~loopy.kernel.layout.make_linear_layout` or
    :func:`~loopy.kernel.layout.make_vector_layout`. It is aligned by name
    to each array's logical shape and validated against it (see
    :func:`loopy.kernel.layout.validate_layout`). Its expressions refer
    to the array's logical axis names (see
    :attr:`loopy.kernel.array_value.Array.axis_order`) and to kernel
    parameters. Injectivity of the layout is not checked; it is the caller's
    responsibility.

    If the array's shape is not yet known (:class:`loopy.auto`), the layout is
    stored without validation.

    :arg ary_names: a comma-separated string or a sequence of array names.

    .. versionadded:: 2026.1
    """
    from loopy.kernel.layout import (
        ImageLayout,
        InstancedLayout,
        LinearLayout,
        RectangularLayout,
        SeparateLayout,
        VectorLayout,
    )
    from loopy.kernel.tools import ArrayChanger

    if not isinstance(layout, (LinearLayout, RectangularLayout, ImageLayout,
                               VectorLayout, SeparateLayout, InstancedLayout)):
        raise TypeError(f"layout must be an array layout, got '{type(layout)}'")

    if isinstance(ary_names, str):
        ary_names = [ary_name.strip() for ary_name in ary_names.split(",")]

    for ary_name in ary_names:
        achng = ArrayChanger(kernel, ary_name)
        ary = achng.get()
        if not isinstance(ary, (ArrayArg, TemporaryVariable)):
            raise LoopyError(f"'{ary_name}' is not an array")
        if ary.array.axis_order is auto:
            raise LoopyError(f"array '{ary_name}': cannot set a layout on an "
                             "array of unknown rank")
        kernel = achng.with_changed_array(_with_layout(ary, layout))

    return kernel


tag_data_axes = (
        MovedFunctionDeprecationWrapper(tag_array_axes))

# }}}


# {{{ set_array_axis_names

@for_each_kernel
def set_array_axis_names(kernel, ary_names, dim_names):
    """
    .. versionchanged:: 2016.2

        This function was called ``set_array_dim_names`` before version 2016.2.
    """
    from loopy.kernel.tools import ArrayChanger
    if isinstance(ary_names, str):
        ary_names = ary_names.split(",")

    if isinstance(dim_names, str):
        dim_names = tuple(dim_names.split(","))

    for ary_name in ary_names:
        achng = ArrayChanger(kernel, ary_name)
        ary = achng.get()

        ary = ary.copy(dim_names=dim_names)

        kernel = achng.with_changed_array(ary)

    return kernel


set_array_dim_names = (MovedFunctionDeprecationWrapper(
    set_array_axis_names))

# }}}


# {{{ remove_unused_arguments

@for_each_kernel
def remove_unused_arguments(kernel: LoopKernel):
    import loopy as lp
    exp_kernel = lp.expand_subst(kernel)

    refd_vars = set(kernel.all_params())
    for insn in exp_kernel.instructions:
        refd_vars.update(insn.dependency_names())

    from itertools import chain

    from loopy.kernel.array import ArrayBase, FixedStrideArrayDimTag
    from loopy.symbolic import get_dependencies

    def tolerant_get_deps(expr: Expression | type[lp.auto] | None):
        if expr is None or expr is lp.auto:
            return set()
        assert not isinstance(expr, type)
        return get_dependencies(expr)

    for ary in chain(kernel.args, kernel.temporary_variables.values()):
        if isinstance(ary, ArrayBase):
            refd_vars.update(
                    tolerant_get_deps(ary.shape)
                    | tolerant_get_deps(ary.offset))

            for dim_tag in ary.dim_tags:
                if isinstance(dim_tag, FixedStrideArrayDimTag):
                    refd_vars.update(
                            tolerant_get_deps(dim_tag.stride))

    new_args = [arg for arg in kernel.args if arg.name in refd_vars]

    return kernel.copy(args=new_args)

# }}}


# {{{ set argument order

@for_each_kernel
def set_argument_order(kernel, arg_names):
    """
    :arg arg_names: A list (or comma-separated string) or argument
        names. All arguments must be in this list.
    """
    # FIXME: @inducer -- should this only affect the root kernel, or should it
    # take a within?

    if isinstance(arg_names, str):
        arg_names = arg_names.split(",")

    new_args = []
    old_arg_dict = kernel.arg_dict.copy()

    for arg_name in arg_names:
        try:
            arg = old_arg_dict.pop(arg_name)
        except KeyError as err:
            raise LoopyError("unknown argument '%s'" % arg_name) from err

        new_args.append(arg)

    if old_arg_dict:
        raise LoopyError("incomplete argument list passed "
                "to set_argument_order. Left over: '%s'"
                % ", ".join(arg_name for arg_name in old_arg_dict))

    return kernel.copy(args=new_args)

# }}}


# {{{ rename argument

@for_each_kernel
def rename_argument(
            kernel: LoopKernel,
            old_name: str,
            new_name: str,
            existing_ok: bool = False
        ):
    """
    .. versionadded:: 2016.2
    """

    var_name_gen = kernel.get_var_name_generator()

    if old_name not in kernel.arg_dict:
        raise LoopyError("old arg name '%s' does not exist" % old_name)

    does_exist = var_name_gen.is_name_conflicting(new_name)

    if does_exist and not existing_ok:
        raise LoopyError("argument name '%s' conflicts with an existing identifier"
                "--cannot rename" % new_name)

    # {{{ instructions

    from pymbolic import var
    subst_dict = {old_name: var(new_name)}

    from pymbolic.mapper.substitutor import make_subst_func

    from loopy.symbolic import (
        RuleAwareSubstitutionMapper,
        SubstitutionRuleMappingContext,
    )
    rule_mapping_context = SubstitutionRuleMappingContext(
            kernel.substitutions, var_name_gen)
    smap = RuleAwareSubstitutionMapper(rule_mapping_context,
                    make_subst_func(subst_dict),
                    within=lambda kernel, insn, stack: True)

    kernel = rule_mapping_context.finish_kernel(smap.map_kernel(kernel))

    # }}}

    # {{{ args

    new_args = [
        arg.copy(name=new_name) if arg.name == old_name else arg
        for arg in kernel.args
    ]

    # }}}

    # {{{ domain/assumptions

    def rename_arg_in_basic_set(dom: nisl.Set):
        if old_name in dom.space.names:
            dom = dom.rename_dims([(old_name, new_name)])

        return dom

    new_domains = []
    for dom in kernel.domains:
        dom = rename_arg_in_basic_set(dom)
        new_domains.append(dom)

    new_assumptions = rename_arg_in_basic_set(kernel.assumptions)

    # }}}

    return kernel.copy(domains=new_domains, args=new_args,
            assumptions=new_assumptions)

# }}}


# {{{ set temporary address space

@for_each_kernel
def set_temporary_address_space(kernel, temp_var_names, address_space):
    """
    :arg temp_var_names: a container with membership checking,
        or a comma-separated string of variables for which the
        address space is to be set.
    :arg address_space: One of the values from :class:`loopy.AddressSpace`, or one
        of the strings ``"private"``, ``"local"``, or ``"global"``.
    """

    if isinstance(temp_var_names, str):
        temp_var_names = [s.strip() for s in temp_var_names.split(",")]

    from loopy.kernel.data import AddressSpace
    if isinstance(address_space, str):
        try:
            address_space = getattr(AddressSpace, address_space.upper())
        except AttributeError as err:
            raise LoopyError("address_space '%s' unknown" % address_space) from err

    if not isinstance(address_space, int) or address_space not in [
            AddressSpace.PRIVATE,
            AddressSpace.LOCAL,
            AddressSpace.GLOBAL]:
        raise LoopyError("invalid address_space '%s'" % address_space)

    new_temp_vars = kernel.temporary_variables.copy()
    for tv_name in temp_var_names:
        try:
            tv = new_temp_vars[tv_name]
        except KeyError:
            raise LoopyError("temporary '%s' not found" % tv_name) from None

        new_temp_vars[tv_name] = tv.copy(address_space=address_space)

    return kernel.copy(temporary_variables=new_temp_vars)


def set_temporary_scope(kernel, temp_var_names, address_space):
    warn("set_temporary_scope is deprecated and will stop working in "
            "July 2022. Use set_temporary_address_space instead.",
            DeprecationWarning, stacklevel=2)

    return set_temporary_address_space(kernel, temp_var_names, address_space)

# }}}


# {{{ reduction_arg_to_subst_rule

@final
class _ReductionArgToSubstMapper(RuleAwareIdentityMapper[[]]):
    def __init__(self,
                rule_mapping_context: SubstitutionRuleMappingContext,
                inames: Sequence[str],
                subst_rule_name: str | None,
                substs: dict[str, SubstitutionRule]
            ):
        super().__init__(rule_mapping_context)
        self.subst_rule_name = subst_rule_name
        self.inames = inames
        self.inames_set = frozenset(inames)
        self.n_mapped_redns = 0

    @override
    def map_reduction(self, expr: Reduction, /,
                        expn_state: ExpansionState) -> Expression:
        if frozenset(expr.inames) != self.inames_set:
            return type(expr)(
                    operation=expr.operation,
                    inames=tuple(expr.inames),
                    expr=self.rec(expr.expr, expn_state),
                    allow_simultaneous=expr.allow_simultaneous)

        if self.subst_rule_name is None:
            subst_rule_prefix = "red_%s_arg" % "_".join(self.inames)
            proposed_name = \
                self.rule_mapping_context.make_unique_var_name(subst_rule_prefix)
        else:
            proposed_name = self.subst_rule_name
            if self.n_mapped_redns:
                raise LoopyError("substitution rule '%s' already exists"
                        % proposed_name)

        intermediate_name = self.rule_mapping_context.register_subst_rule(
                proposed_name, tuple(self.inames), expr.expr)

        from pymbolic import var
        iname_vars = [var(iname) for iname in self.inames]

        self.n_mapped_redns += 1

        return type(expr)(
                operation=expr.operation,
                inames=tuple(expr.inames),
                expr=var(intermediate_name)(*iname_vars),
                allow_simultaneous=expr.allow_simultaneous)


@for_each_kernel
def reduction_arg_to_subst_rule(
            kernel: LoopKernel,
            inames: Sequence[str] | str,
            subst_rule_name: str | None = None,
            within: ToStackMatchConvertible = None,
        ):
    if isinstance(inames, str):
        inames = [s.strip() for s in inames.split(",")]

    within = parse_stack_match(within)

    vng = kernel.get_var_name_generator()
    rule_mapping_context = SubstitutionRuleMappingContext(
        kernel.substitutions, vng)
    mapper = _ReductionArgToSubstMapper(
        rule_mapping_context, inames, subst_rule_name, dict(kernel.substitutions))
    kernel = mapper.map_kernel(kernel, within=within)

    return rule_mapping_context.finish_kernel(kernel)

# }}}


# {{{ add_padding_to_avoid_bank_conflicts

# experimental not exported/documented for now
@for_each_kernel
def add_padding_to_avoid_bank_conflicts(kernel, device):
    import pyopencl as cl
    import pyopencl.characterize as cl_char

    new_temp_vars = {}

    from loopy.kernel.data import AddressSpace

    lmem_size = cl_char.usable_local_mem_size(device)
    for temp_var in kernel.temporary_variables.values():
        if temp_var.address_space != AddressSpace.LOCAL:
            new_temp_vars[temp_var.name] = \
                    temp_var.copy(storage_shape=temp_var.shape)
            continue

        if not temp_var.shape:
            # scalar, no need to mess with storage shape
            new_temp_vars[temp_var.name] = temp_var
            continue

        other_loctemp_nbytes = [
                tv.nbytes
                for tv in kernel.temporary_variables.values()
                if tv.address_space == AddressSpace.LOCAL
                and tv.name != temp_var.name]

        storage_shape = temp_var.storage_shape

        if storage_shape is None:
            storage_shape = temp_var.shape

        storage_shape = list(storage_shape)

        # sizes of all dims except the last one, which we may change
        # below to avoid bank conflicts
        from pytools import product

        if device.local_mem_type == cl.device_local_mem_type.GLOBAL:
            # FIXME: could try to avoid cache associativity disasters
            new_storage_shape = storage_shape

        elif device.local_mem_type == cl.device_local_mem_type.LOCAL:
            min_mult = cl_char.local_memory_bank_count(device)
            good_incr = None
            new_storage_shape = storage_shape
            min_why_not = None

            for increment in range(storage_shape[-1]//2):

                test_storage_shape = storage_shape[:]
                test_storage_shape[-1] = test_storage_shape[-1] + increment
                new_mult, why_not = cl_char.why_not_local_access_conflict_free(
                        device, temp_var.dtype.itemsize,
                        temp_var.shape, test_storage_shape)

                # will choose smallest increment 'automatically'
                if new_mult < min_mult:
                    new_lmem_use = (sum(other_loctemp_nbytes)
                            + temp_var.dtype.itemsize*product(test_storage_shape))
                    if new_lmem_use < lmem_size:
                        new_storage_shape = test_storage_shape
                        min_mult = new_mult
                        min_why_not = why_not
                        good_incr = increment

            if min_mult != 1:
                from loopy.diagnostic import LoopyAdvisory
                warn("could not find a conflict-free mem layout "
                        "for local variable '%s' "
                        "(currently: %dx conflict, increment: %s, reason: %s)"
                        % (temp_var.name, min_mult, good_incr, min_why_not),
                        LoopyAdvisory, stacklevel=4)
        else:
            warn("unknown type of local memory", stacklevel=4)

            new_storage_shape = storage_shape

        new_temp_vars[temp_var.name] = temp_var.copy(
                storage_shape=tuple(new_storage_shape))

    return kernel.copy(temporary_variables=new_temp_vars)

# }}}


# {{{ allocate_temporaries_for_base_storage

@dataclass(frozen=True)
class _BaseStorageInfo:
    name: str
    next_offset: ArithmeticExpression
    approx_nbytes: int | None = None


def _sym_max(a: Expression, b: Expression) -> Expression:
    from numbers import Number
    if isinstance(a, Number) and isinstance(b, Number):
        return max(a, b)
    else:
        from pymbolic.primitives import Max
        return Max((a, b))


@for_each_kernel
def allocate_temporaries_for_base_storage(kernel: LoopKernel,
        only_address_space: int | None = None,
        aliased=True,
        max_nbytes: int | None = None,
        ) -> LoopKernel:
    from pytools import product

    new_tvs = dict(kernel.temporary_variables)
    made_changes = False

    vng = kernel.get_var_name_generator()

    name_aspace_dtype_to_bsi: dict[
            tuple[str, AddressSpace, LoopyType], _BaseStorageInfo] = {}

    for tv in sorted(
            kernel.temporary_variables.values(),
            key=lambda key_tv: key_tv.name):
        if tv.base_storage and tv.initializer:
            raise LoopyError(
                    f"Temporary '{tv.name}' has both base_storage "
                    "and an initializer. That's not allowed.")
        if tv.offset and not tv.base_storage:
            raise LoopyError(
                    f"Temporary '{tv.name}' has an offset and no base_storage. "
                    "That's not allowed.")
        if not isinstance(tv.dtype, LoopyType):
            raise LoopyError(
                f"Dtype of temporary '{tv.name}' "
                " is not inferred. Call lp.infer_unknown_types"
                " first.")

        if (tv.base_storage
                and tv.base_storage not in kernel.temporary_variables
                and (
                    only_address_space is None
                    or tv.address_space == only_address_space)):
            made_changes = True
            assert isinstance(tv.dtype, LoopyType)

            if tv.address_space is auto:
                raise LoopyError("When allocating base storage for temporary "
                        f"'{tv.name}', the address space of the temporary "
                        "was not yet determined (set to 'auto').")

            assert isinstance(tv.shape, tuple)
            ary_size = product(si for si in tv.shape)
            if isinstance(ary_size, (int, np.integer)):
                approx_array_nbytes = tv.dtype.numpy_dtype.itemsize * ary_size
            else:
                # FIXME: Could use approximate values of ValueArgs
                approx_array_nbytes = 0

            bs_key = (tv.base_storage,
                      cast("AddressSpace", tv.address_space), tv.dtype)
            bsi = name_aspace_dtype_to_bsi.get(bs_key)

            if bsi is None or (
                    # are we out of space?
                    not aliased
                    and max_nbytes is not None
                    and bsi.approx_nbytes is not None
                    and bsi.approx_nbytes + approx_array_nbytes > max_nbytes):
                bsi = name_aspace_dtype_to_bsi[bs_key] = _BaseStorageInfo(
                        name=vng(tv.base_storage),
                        next_offset=0,
                        approx_nbytes=None if aliased else 0)

                new_tvs[bsi.name] = TemporaryVariable(
                    name=bsi.name,
                    dtype=tv.dtype,
                    shape=(0,),
                    address_space=tv.address_space)

            new_tvs[tv.name] = tv.copy(
                base_storage=bsi.name,
                offset=bsi.next_offset,
                _base_storage_access_may_be_aliasing=(
                    aliased if tv._base_storage_access_may_be_aliasing is None
                    else tv._base_storage_access_may_be_aliasing))

            bs_tv = new_tvs[bsi.name]
            bs_size: ArithmeticExpression
            bs_size, = assert_tuple(bs_tv.shape)
            if aliased:
                new_bs_size = _sym_max(bs_size, ary_size)
            else:
                new_bs_size = bs_size + ary_size

                assert bsi.approx_nbytes is not None
                name_aspace_dtype_to_bsi[bs_key] = replace(bsi,
                    next_offset=bsi.next_offset + ary_size,
                    approx_nbytes=bsi.approx_nbytes + approx_array_nbytes)

            new_tvs[bsi.name] = new_tvs[bsi.name].copy(shape=(new_bs_size,))

    if made_changes:
        return kernel.copy(temporary_variables=new_tvs)
    else:
        return kernel

# }}}

# vim: foldmethod=marker
