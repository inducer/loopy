from __future__ import annotations


__copyright__ = "Copyright (C) 2018 Andreas Kloeckner, Kaushik Kulkarni"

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
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Protocol, TypeVar, cast
from warnings import warn

from constantdict import constantdict
from typing_extensions import Self, override

import namedisl as nisl
import pymbolic.primitives as p
from namedisl import DimType

from loopy.diagnostic import LoopyError
from loopy.kernel.array import ArrayBase, ArrayDimImplementationTag
from loopy.kernel.array_value import Array
from loopy.kernel.data import AddressSpace, ArrayArg, KernelArgument, ValueArg
from loopy.symbolic import SubArrayRef, WalkMapper
from loopy.typing import auto, is_integer


if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
        Mapping,
        Sequence,
        Set as AbstractSet,
    )

    from pymbolic.typing import ArithmeticExpression, Expression

    from loopy.codegen import CodeGenerationState
    from loopy.kernel import LoopKernel
    from loopy.kernel.instruction import CallInstruction
    from loopy.kernel.layout import ArrayLayout
    from loopy.target import TargetBase
    from loopy.translation_unit import (
        CallableId,
        CallablesInferenceContext,
        CallablesTable,
    )
    from loopy.types import LoopyType
    from loopy.typing import ShapeType

__doc__ = """
.. autoclass:: GeneratedExpression
.. autoclass:: AbstractExpressionToCodeMapper
.. autoclass:: SubstitutionCallable
.. autoclass:: ArgDescriptor
.. autoclass:: ValueArgDescriptor
.. autoclass:: ArrayArgDescriptor
.. autofunction:: make_array_arg_descriptor
.. autofunction:: get_sub_array_ref_array
.. autofunction:: rename_array_axes

.. currentmodule:: loopy

.. autoclass:: InKernelCallable
.. autoclass:: CallableKernel
.. autoclass:: ScalarCallable
"""


# {{{ argument descriptors

ArgDescriptorT = TypeVar("ArgDescriptorT", bound="ArgDescriptor")


# FIXME(pyright): ArrayArgDescriptor also maps its
#       shape: tuple[ArithmeticExpression, ...]`
class SubstitutionCallable(Protocol):
    def __call__(self, arg: ArgDescriptorT) -> ArgDescriptorT: ...


class ArgDescriptor(ABC):
    @abstractmethod
    def map_expr(self, subst_mapper: SubstitutionCallable) -> Self:
        ...

    @abstractmethod
    def depends_on(self) -> frozenset[str]:
        ...

    @abstractmethod
    def copy(self, **kwargs: Any) -> Self:
        ...


@dataclass(frozen=True)
class ValueArgDescriptor(ArgDescriptor):
    @override
    def map_expr(self, subst_mapper: SubstitutionCallable) -> Self:
        return self

    @override
    def depends_on(self) -> frozenset[str]:
        return frozenset()

    @override
    def copy(self, **kwargs: Any) -> Self:
        return replace(self, **kwargs)


@dataclass(frozen=True)
class ArrayArgDescriptor(ArgDescriptor):
    """
    Records information about an array argument to an in-kernel callable.

    To be passed to and returned from :meth:`~loopy.InKernelCallable.with_descrs`,
    and used for matching shape and layout of caller and callee kernels.

    .. autoattribute:: array
    .. autoattribute:: address_space
    .. autoattribute:: shape
    .. autoattribute:: dim_tags

    .. automethod:: map_expr
    .. automethod:: depends_on

    .. versionchanged:: 2026.1

        The descriptor now holds an :class:`~loopy.kernel.array_value.Array`
        (logical shape plus layout) in :attr:`array`. :attr:`shape` and
        :attr:`dim_tags` are read-only compatibility views. Construct
        descriptors from legacy ``shape``/``dim_tags`` values with
        :func:`make_array_arg_descriptor`. A descriptor whose shape is not
        yet known is not represented at all (i.e. it is left out of
        ``arg_id_to_descr``); ``shape=None`` is not a valid descriptor.
    """

    array: Array
    """The logical shape and layout of the argument, as seen by the callee.
    Logical axis names are positional placeholders
    (:func:`~loopy.symbolic.get_default_shape_axis_name`) for descriptors
    computed from :class:`~loopy.SubArrayRef`\\ s; they are renamed to the
    callee argument's axis names in :meth:`CallableKernel.with_descrs`.
    Free names (parameters) in the shape and layout are in the namespace of
    the kernel the descriptor currently belongs to (caller or callee), see
    :meth:`map_expr`."""

    address_space: AddressSpace
    """Transitional: the address space of the storage the argument refers to.
    This will become derivable from :attr:`array` (via its layout's storage
    kind) once storage-instance layouts are produced for local and private
    arrays."""

    if __debug__:
        def __post_init__(self) -> None:
            if not isinstance(self.array, Array):
                raise TypeError("ArrayArgDescriptor.array must be an Array, "
                        f"got '{type(self.array).__name__}'. To construct a "
                        "descriptor from legacy shape/dim_tags, use "
                        "make_array_arg_descriptor().")
            if self.array.shape is auto:
                raise LoopyError("ArrayArgDescriptor requires a known shape")

    # {{{ compatibility views

    @property
    def shape(self) -> ShapeType | None:
        """Deprecated compatibility view: the extents of the zero-based box
        shape as a tuple, or *None* for an unchecked (universe) shape.
        Use ``descr.array.rectangular_shape()`` instead.

        :raises LoopyError: if the shape is not a zero-based box.
        """
        if self.array.is_unchecked:
            return None
        return self.array.rectangular_shape()

    @property
    def dim_tags(self) -> tuple[ArrayDimImplementationTag, ...] | None:
        """Deprecated compatibility view of the layout as legacy dim tags
        (see :ref:`data-dim-tags`), or *None* if the layout has no legacy
        representation. Use ``descr.array.layout`` or
        ``descr.array.linear_strides()`` instead."""
        from loopy.kernel.array_value import dim_tags_from_layout
        return dim_tags_from_layout(self.array.layout, self.array.axis_order)

    # }}}

    @override
    def copy(self, **kwargs: Any) -> Self:
        legacy = {k: kwargs.pop(k) for k in ("shape", "dim_tags")
                  if k in kwargs}
        if legacy:
            if "array" in kwargs:
                raise TypeError("may not pass legacy 'shape'/'dim_tags' "
                                "together with 'array'")
            shape = legacy.get("shape", self.shape)
            dim_tags = legacy.get("dim_tags", self.dim_tags)
            kwargs["array"] = make_array_arg_descriptor(
                    shape=shape,
                    address_space=kwargs.get("address_space",
                                             self.address_space),
                    dim_tags=dim_tags).array
        return replace(self, **kwargs)

    @override
    def map_expr(self, subst_mapper: SubstitutionCallable) -> Self:
        """
        :returns: an instance of :class:`ArrayArgDescriptor` with free names
            (parameters) in its shape and layout mapped by *subst_mapper*.
        """
        new_array = self.array.map_expressions(
                cast("Callable[[Expression], Expression]", subst_mapper))
        if new_array is self.array:
            return self
        return replace(self, array=new_array)

    @override
    def depends_on(self) -> frozenset[str]:
        """
        Returns :class:`frozenset` of all the variable names the
        :class:`ArrayArgDescriptor` depends on.
        """
        return self.array.depends_on()


def make_array_arg_descriptor(
            shape: ShapeType | nisl.Set,
            address_space: AddressSpace,
            dim_tags: Sequence[ArrayDimImplementationTag] | str | None = None,
            axis_names: Sequence[str] | None = None,
        ) -> ArrayArgDescriptor:
    """Construct an :class:`ArrayArgDescriptor` from the legacy
    ``shape``/``address_space``/``dim_tags`` spelling.

    :arg shape: a tuple of extents (or anything else accepted by
        :func:`loopy.kernel.shape.make_shape`). *None* (an unknown shape) is
        not accepted: leave such arguments out of ``arg_id_to_descr``.
    :arg dim_tags: legacy dim tags with fixed strides, or *None* for a
        C-contiguous layout.
    """
    from loopy.kernel.array import build_array_from_legacy

    if shape is None or shape is auto:
        raise LoopyError("an array argument descriptor requires a known "
                         "shape; leave arguments of unknown shape out of "
                         "arg_id_to_descr instead of passing shape=None")

    from loopy.kernel.array_value import make_array
    if isinstance(shape, (tuple, list)) or is_integer(shape) or isinstance(
            shape, (str, p.ExpressionNode)):
        if not isinstance(shape, (tuple, list)):
            shape = (shape,)
        array, request = build_array_from_legacy(
                "<argument descriptor>",
                shape=tuple(shape),
                dim_tags=dim_tags if dim_tags is not None else None,
                order="C" if dim_tags is None else None,
                dim_names=axis_names)
        if request is not None or array.layout is auto:
            raise LoopyError("could not determine a layout for argument "
                             f"descriptor with shape {shape} and dim tags "
                             f"{dim_tags} (strides must be fixed)")
    else:
        if dim_tags is not None:
            raise LoopyError("dim_tags may only be given with a tuple shape")
        array = make_array(shape, axis_names=axis_names, order="C")

    return ArrayArgDescriptor(array=array, address_space=address_space)


@dataclass
class ExpressionIsScalarChecker(WalkMapper[[]]):
    kernel: LoopKernel

    def __post_init__(self) -> None:
        super().__init__()

    @override
    def map_sub_array_ref(self, expr: SubArrayRef) -> None:
        raise LoopyError("Sub-array refs can only be used as call's parameters"
                f" or assignees. '{expr}' violates this.")

    @override
    def map_call(self, expr: p.Call) -> None:
        self.rec(expr.parameters)

    @override
    def map_subscript(self, expr: p.Subscript) -> None:
        for child in expr.index_tuple:
            self.rec(child)

    @override
    def map_variable(self, expr: p.Variable) -> None:
        from loopy.kernel.data import ArrayArg, TemporaryVariable
        from loopy.typing import auto

        if expr.name in self.kernel.all_inames():
            # inames are scalar
            return

        var = self.kernel.arg_dict.get(expr.name, None) or (
                self.kernel.temporary_variables.get(expr.name, None))

        if var is not None:
            if isinstance(var, (ArrayArg, TemporaryVariable)) and (
                    var.shape != () and var.shape is not auto):
                raise LoopyError("Array regions can only passed as sub-array refs.")

    @override
    def map_slice(self, expr: p.Slice) -> None:
        raise LoopyError("Array regions can only passed as sub-array refs.")

    @override
    def map_call_with_kwargs(self, expr: p.CallWithKwargs) -> None:
        # See https://github.com/inducer/loopy/pull/323
        raise NotImplementedError


def _drop_unused_params(s: nisl.Set) -> nisl.Set:
    unused = [pname for pname in sorted(s.space.param_names)
              if not s.involves_dims([pname])]
    if unused:
        s = s.project_out(unused)
    return s


def get_sub_array_ref_array(kernel: LoopKernel, expr: SubArrayRef) -> Array:
    """Return the :class:`~loopy.kernel.array_value.Array` that a callee sees
    when it is passed *expr*, an argument of a call in *kernel*.

    The logical axes of the result are named
    :func:`~loopy.symbolic.get_default_shape_axis_name` ``(k)`` and
    correspond, in order, to the swept inames of *expr*, shifted so that
    each swept iname's lower bound becomes zero. The layout is expressed
    relative to the element addressed at that base point, since that is
    where the call passes its pointer (see
    :func:`~loopy.symbolic.get_start_subscript_from_sar`). Free names in the
    result are parameters of *kernel*.

    :raises LoopyError: if the subscript is not quasi-affine in the swept
        inames, if the swept domain is not contained in the source array's
        shape, if the view is not injective (repeats elements), or if the
        view depends on non-swept inames.
    """
    from loopy.kernel.data import ArrayArg, TemporaryVariable
    from loopy.kernel.layout import (
        LinearLayout,
        RectangularLayout,
        layout_terminal,
        layout_with_terminal,
        pullback_layout,
    )
    from loopy.kernel.shape import canonicalize_shape, shape_depends_on
    from loopy.symbolic import (
        get_default_shape_axis_name,
        get_dependencies,
        guarded_pwaff_from_expr,
        pw_aff_to_expr,
    )

    aggregate = expr.subscript.aggregate
    assert isinstance(aggregate, p.Variable)
    name = aggregate.name
    ary = kernel.get_var_descriptor(name)

    if not isinstance(ary, (TemporaryVariable, ArrayArg)):
        raise LoopyError(
            f"unsupported argument type '{type(ary).__name__}' of '{ary.name}' "
            "in call statement")

    src = ary.array
    if src.shape is auto or src.layout is auto or not src.is_resolved:
        raise LoopyError(
                f"sub-array reference '{expr}': shape and layout of '{name}' "
                "must be known (and have fixed strides/offset) to pass it to a "
                "callable")
    src_shape = cast("nisl.Set", src.shape)

    swept = tuple(iname.name for iname in expr.swept_inames)
    if len(set(swept)) != len(swept):
        raise LoopyError(f"sub-array reference '{expr}': repeated swept inames")

    index_tuple = expr.subscript.index_tuple
    if len(index_tuple) != src.num_axes:
        raise LoopyError(
                f"sub-array reference '{expr}': '{name}' has {src.num_axes} "
                f"axes, but is subscripted with {len(index_tuple)} indices")

    all_inames = kernel.all_inames()
    unknown = set(swept) - all_inames
    if unknown:
        raise LoopyError(f"sub-array reference '{expr}': swept names "
                         f"{sorted(unknown)} are not inames")

    # Placeholder names for the callee axes, renamed at the end. These must
    # not collide with source axis names or any kernel name.
    vng = kernel.get_var_name_generator()
    callee_axes = tuple(vng("_lpy_callee_ax") for _ in swept)
    result_axes = tuple(get_default_shape_axis_name(k)
                        for k in range(len(swept)))

    # {{{ 1. exact swept-iname domain (with the non-swept inames it involves)

    index_deps: set[str] = set()
    for idx in index_tuple:
        index_deps |= get_dependencies(idx)
    outer_inames = frozenset(index_deps & all_inames) - set(swept)
    dom = kernel.get_inames_domain(frozenset(swept) | outer_inames)
    dom = dom.project_out_except(
            sorted(set(swept) | outer_inames), dim_type=DimType.out)
    outer_inames = frozenset(dom.space.set_names) - set(swept)

    assumptions = kernel.assumptions.project_out_except(
            sorted(dom.space.param_names), dim_type=DimType.param)
    dom = dom & assumptions.add_dims(
            DimType.param, sorted(dom.space.param_names
                                  - assumptions.space.param_names))

    # Non-swept inames are fixed for the duration of the call: treat them as
    # parameters.
    dom = dom.move_dims(sorted(outer_inames), DimType.param)

    # Shift swept inames so that their lower bounds (as used for the base
    # pointer, see get_start_subscript_from_sar) become zero.
    shift: dict[str, ArithmeticExpression] = {}
    for iname in swept:
        lb = kernel.get_iname_bounds(iname).lower_bound_pw_aff
        shift[iname] = cast("ArithmeticExpression", pw_aff_to_expr(lb))

    graph = dom.add_dims(DimType.out, list(callee_axes))
    gv = graph.var_pw_affs
    for iname, cax in zip(swept, callee_axes, strict=True):
        lb_deps = get_dependencies(shift[iname])
        missing = sorted(set(lb_deps) - graph.space.names)
        if missing:
            graph = graph.add_dims(DimType.param, missing)
            gv = graph.var_pw_affs
        graph = graph & gv[cax].eq_set(
                gv[iname] - guarded_pwaff_from_expr(gv, shift[iname]))
    callee_dom = graph.project_out(list(swept))

    # }}}

    # {{{ 2. index map from callee axes to source axes

    from pymbolic.mapper.substitutor import make_subst_func

    from loopy.symbolic import SubstitutionMapper
    shift_mapper = SubstitutionMapper(make_subst_func({
        iname: p.Variable(cax) + shift[iname]
        for iname, cax in zip(swept, callee_axes, strict=True)}))
    src_axes = src.axis_names
    src_index_exprs = [shift_mapper(idx) for idx in index_tuple]

    # Source axis names in the graph space must not collide with anything:
    # use placeholders.
    src_placeholders = tuple(vng("_lpy_src_ax") for _ in src_axes)

    from loopy.diagnostic import ExpressionToAffineConversionError

    def build_index_map(base: nisl.Set) -> nisl.Map:
        extra_params: set[str] = set()
        for idx in src_index_exprs:
            extra_params |= get_dependencies(idx)
        extra_params -= set(base.space.names)
        if extra_params:
            base = base.add_dims(DimType.param, sorted(extra_params))
        g = base.add_dims(DimType.out, list(src_placeholders))
        v = g.var_pw_affs
        for ph, idx in zip(src_placeholders, src_index_exprs, strict=True):
            try:
                idx_pw = guarded_pwaff_from_expr(v, idx)
            except ExpressionToAffineConversionError as e:
                raise LoopyError(
                        f"sub-array reference '{expr}': index expression "
                        f"'{idx}' is not quasi-affine in the swept inames and "
                        f"parameters ({e}). Sub-array references require "
                        "quasi-affine subscripts; consider precomputing the "
                        "argument into a temporary.") from e
            g = g & v[ph].eq_set(idx_pw)
        return g.as_map(list(callee_axes))

    index_map = build_index_map(callee_dom)

    # }}}

    # {{{ 3. callee shape, containment in the source shape

    callee_shape = callee_dom.project_out(sorted(outer_inames
                                                 & callee_dom.space.param_names))
    if outer_inames:
        # The callee shape must not depend on non-swept inames: the callee
        # cannot see them.
        outer_ctx = callee_dom.params()
        lhs = callee_shape.add_dims(
                DimType.param,
                sorted(callee_dom.space.param_names
                       - callee_shape.space.param_names)) & outer_ctx
        if not lhs.equals(callee_dom & outer_ctx):
            raise LoopyError(
                    f"sub-array reference '{expr}': the swept domain depends "
                    f"on the non-swept inames {sorted(outer_inames)}; the "
                    "callee shape cannot be expressed in its namespace")

    if not src.is_unchecked:
        src_ph_shape = src_shape.rename_dims(
                list(zip(src_axes, src_placeholders, strict=True)))
        accessed = index_map.range()
        missing = sorted(accessed.space.param_names
                         - src_ph_shape.space.param_names)
        if missing:
            src_ph_shape = src_ph_shape.add_dims(DimType.param, missing)
        missing = sorted(src_ph_shape.space.param_names
                         - accessed.space.param_names)
        if missing:
            accessed = accessed.add_dims(DimType.param, missing)
        out_of_bounds = accessed - src_ph_shape
        if not out_of_bounds.is_empty():
            raise LoopyError(
                    f"sub-array reference '{expr}' is not contained in the "
                    f"shape '{src.stringify_shape()}' of '{name}': it "
                    "accesses, e.g., the out-of-bounds index "
                    f"{out_of_bounds.sample_point()} (in axes "
                    f"{tuple(src_placeholders)} = {tuple(src_axes)})")

    # }}}

    # {{{ 7. injectivity

    if not index_map.as_isl().is_injective():
        raise LoopyError(
                f"sub-array reference '{expr}' refers to some elements of "
                f"'{name}' more than once (the mapping from swept inames to "
                "array indices is not injective). This is not supported, as "
                "it would invalidate race and dependency analysis in the "
                "callee.")

    # }}}

    # {{{ 4./5. pull back the layout

    from loopy.kernel.layout import rename_layout_axes
    src_layout = rename_layout_axes(
            cast("ArrayLayout", src.layout),
            dict(zip(src_axes, src_placeholders, strict=True)))

    from loopy.kernel.layout import SeparateLayout
    if isinstance(src_layout, SeparateLayout):
        # A view whose selector does not depend on the swept (callee) axes
        # refers to a single storage object per call (the selector fiber,
        # on which the child layout is injective): the callee sees that one
        # object. Which object is chosen when lowering the call's start
        # subscript (e.g. under unrolling of non-swept inames).
        from constantdict import constantdict

        from loopy.kernel.layout import (
            LayoutError,
            LayoutLoweringContext,
            LogicalAccess,
            _pw_aff_as_expr,
        )
        from loopy.symbolic import simplify_via_aff
        index_env = {
                ph: cast("ArithmeticExpression", idx)
                for ph, idx in zip(src_placeholders, src_index_exprs,
                                   strict=True)}
        from loopy.kernel.layout import _subst
        for sel in src_layout.selector_exprs:
            sel_expr = simplify_via_aff(_subst(_pw_aff_as_expr(sel), index_env))
            if get_dependencies(sel_expr) & set(callee_axes):
                # FIXME: The design permits sweeping the selector, retaining
                # the SeparateLayout in the callee descriptor and passing
                # all objects. Not implemented yet.
                raise LoopyError(
                        f"sub-array reference '{expr}': the view of the "
                        f"separate array '{name}' sweeps the storage-object "
                        "selector. Passing several separate storage objects "
                        "to a callable is not supported.")
        try:
            key = src_layout.object_key(
                    LogicalAccess(callee_dom, constantdict(index_env)),
                    LayoutLoweringContext(array_name=name))
        except LayoutError:
            # The selector depends on non-swept inames: the object is chosen
            # at the call site. The child layout must then be the same for
            # every object (which is checked below: per-object runtime
            # strides would make it depend on non-swept inames).
            src_layout = src_layout.child
        else:
            src_layout = src_layout.object_child(key)

    # For the pullback, use the index map over all of the callee axes: its
    # expressions are total, and restricting it to the callee shape would
    # let ISL simplify away the dependence on singleton axes. Physical
    # extents are set from the callee shape below.
    pb_map = build_index_map(callee_dom.universe_like_me())
    layout = pullback_layout(src_layout, pb_map)

    # Rebase the terminal coordinate on the base point (all callee axes
    # zero), where the call passes its pointer.
    term = layout_terminal(layout)
    zero_env = dict.fromkeys(callee_axes, 0)
    from loopy.kernel.layout import _simplify, _subst
    if isinstance(term, RectangularLayout):
        # Origin zero by construction: the base point is at base_offset.
        # Physical extents: those of the bounding box of the callee shape
        # (whose lower bounds are zero), if known.
        from loopy.diagnostic import StaticValueFindingError
        from loopy.kernel.shape import shape_bounding_box
        try:
            bbox = dict(zip(callee_axes,
                            shape_bounding_box(callee_shape, callee_axes),
                            strict=True))
        except (StaticValueFindingError, LoopyError, nisl.Error):
            bbox = {}
        # Axes the address does not depend on were left out by the pullback.
        # Since the view is injective (checked above), they are singletons,
        # and any stride is valid for them: put them back with stride zero
        # so that the layout covers every logical axis.
        rect_axes = {ax.logical_axis: ax for ax in term.axes}
        from loopy.kernel.layout import RectangularPhysicalAxis
        new_term = replace(term, base_offset=0, axes=tuple(
            replace(rect_axes.get(cax,
                                  RectangularPhysicalAxis(cax, 0, None, 0)),
                    extent=(_simplify(bbox[cax][0] + bbox[cax][1])
                            if cax in bbox else None))
            for cax in callee_axes))
    elif isinstance(term, LinearLayout):
        base = _subst(term.expr, zero_env)
        new_term = replace(term, expr=_simplify(term.expr - base))
    else:
        raise LoopyError(
                f"sub-array reference '{expr}': passing arrays with layout "
                f"'{type(term).__name__}' to callables is not supported")
    layout = layout_with_terminal(layout, new_term)

    # }}}

    # {{{ 8. normalize names

    # Constraints on parameters alone (e.g. those stating that the ranges of
    # non-swept inames are nonempty) only state when the call executes at
    # all; they are not part of the callee shape.
    callee_shape = callee_shape.gist(callee_shape.params())
    callee_shape = _drop_unused_params(callee_shape)
    callee_shape = callee_shape.rename_dims(
            list(zip(callee_axes, result_axes, strict=True)))
    callee_shape = canonicalize_shape(callee_shape, result_axes)
    layout = rename_layout_axes(
            layout, dict(zip(callee_axes, result_axes, strict=True)))
    layout = layout.align_to_shape(callee_shape)

    result = Array(shape=callee_shape, axis_order=result_axes, layout=layout)

    deps = (shape_depends_on(callee_shape)
            | layout.depends_on(result_axes))
    bad = deps & (all_inames | set(src_placeholders) | set(callee_axes))
    if bad:
        raise LoopyError(
                f"sub-array reference '{expr}': the layout of the view "
                f"depends on the inames {sorted(bad)} that are not swept; "
                "the callee cannot see them")

    result.validate(f"<view of '{name}'>")
    return result

    # }}}


def get_arg_descriptor_for_expression(
            kernel: LoopKernel, expr: Expression) -> ArgDescriptor:
    """
    :returns: a :class:`ArrayArgDescriptor` or a :class:`ValueArgDescriptor`
        describing the argument expression *expr* which occurs
        in a call in the code of *kernel*. For a :class:`~loopy.SubArrayRef`,
        see :func:`get_sub_array_ref_array`.
    """
    if isinstance(expr, SubArrayRef):
        name = cast("p.Variable", expr.subscript.aggregate).name
        array = get_sub_array_ref_array(kernel, expr)
        ary = kernel.get_var_descriptor(name)
        assert isinstance(ary, ArrayBase)
        return ArrayArgDescriptor(
                array=array,
                address_space=cast("AddressSpace", ary.address_space))
    else:
        ExpressionIsScalarChecker(kernel)(expr)
        return ValueArgDescriptor()

# }}}


class GeneratedExpression(Protocol):
    """
    .. autoattribute:: expr
    .. automethod:: __str__
    """
    expr: Expression

    @override
    def __str__(self) -> str:
        ...


class AbstractExpressionToCodeMapper(Protocol):
    """
    .. automethod:: infer_type
    .. automethod:: __call__
    """
    kernel: LoopKernel
    codegen_state: CodeGenerationState

    def infer_type(self, expr: Expression) -> LoopyType: ...

    def __call__(self,
                 expr: Expression,
                 prec: int | None = None,
                 type_context: str | None = None,
                 needed_dtype: LoopyType | None = None) -> GeneratedExpression: ...

    def rec(self,
            expr: Expression,
            type_context: str | None = None,
            needed_dtype: LoopyType | None = None) -> GeneratedExpression: ...


# {{{ helper function for in-kernel callables

def get_kw_pos_association(kernel: LoopKernel) -> tuple[dict[str, int], dict[int, str]]:
    """
    Returns a tuple of ``(kw_to_pos, pos_to_kw)`` for the arguments in
    *kernel*.
    """
    kw_to_pos: dict[str, int] = {}
    pos_to_kw: dict[int, str] = {}

    read_count = 0
    write_count = -1

    for arg in kernel.args:
        if arg.is_output:
            kw_to_pos[arg.name] = write_count
            pos_to_kw[write_count] = arg.name
            write_count -= 1
        if arg.is_input:
            # if an argument is both input and output then kw_to_pos is
            # overwritten with its expected position in the parameters
            kw_to_pos[arg.name] = read_count
            pos_to_kw[read_count] = arg.name
            read_count += 1

    return kw_to_pos, pos_to_kw

# }}}


# {{{ callee argument specialization

def rename_array_axes(array: Array, new_names: Sequence[str]) -> Array:
    """Return *array* with its logical axes renamed (positionally) to
    *new_names*."""
    from loopy.kernel.layout import rename_layout_axes
    from loopy.kernel.shape import canonicalize_shape

    new_names = tuple(new_names)
    old_names = array.axis_names
    if old_names == new_names:
        return array
    if len(old_names) != len(new_names):
        raise LoopyError(f"cannot rename {len(old_names)} axes to "
                         f"{len(new_names)} names")
    shape = array.shape
    if shape is not auto:
        assert isinstance(shape, nisl.Set)
        tmp = [f"_lpy_tmp_ax_rename_{i}" for i in range(len(old_names))]
        shape = shape.rename_dims(list(zip(old_names, tmp, strict=True)))
        shape = shape.rename_dims(list(zip(tmp, new_names, strict=True)))
        shape = canonicalize_shape(shape, new_names)
    layout = array.layout
    if layout is not auto:
        layout = rename_layout_axes(
                cast("ArrayLayout", layout),
                dict(zip(old_names, new_names, strict=True)))
    return Array(shape=shape, axis_order=new_names, layout=layout)


def _callee_rank_is_known(callee_arg: ArrayBase) -> bool:
    """Legacy ``shape=None`` (an unchecked shape with default axis names)
    and ``shape=auto`` leave the rank of a callee argument open; it is then
    determined by the caller."""
    ary = callee_arg.array
    if ary.axis_order is auto:
        return False
    if ary.is_unchecked:
        from loopy.kernel.array import _is_default_axis_names
        return not _is_default_axis_names(ary.axis_names)
    return True


def _specialize_callee_array_arg(callee_arg: ArrayBase,
                                 descr: ArrayArgDescriptor) -> ArrayBase:
    """Return *callee_arg* with its array replaced by that of *descr*
    (whose free names must already be in the callee's namespace), keeping the
    callee argument's own logical axis names."""
    if _callee_rank_is_known(callee_arg):
        new_array = rename_array_axes(descr.array, callee_arg.array.axis_names)
    else:
        new_array = descr.array

    aspace_changed = (
            getattr(callee_arg, "address_space", None) != descr.address_space)
    # A pending legacy layout request is superseded by a descriptor with a
    # known layout.
    drop_request = (callee_arg.layout_request is not None
                    and new_array.layout is not auto)
    if new_array == callee_arg.array and not aspace_changed and not drop_request:
        return callee_arg

    kwargs: dict[str, Any] = {}
    if new_array != callee_arg.array or drop_request:
        kwargs["array"] = new_array
        kwargs["layout_request"] = None
    if aspace_changed:
        kwargs["address_space"] = descr.address_space
    return callee_arg.copy(**kwargs)

# }}}


# {{{ template class

@dataclass(frozen=True, init=False)
class InKernelCallable(ABC):
    """
    An abstract interface to define a callable encountered in a kernel.

    .. autoattribute:: name
    .. autoattribute:: arg_id_to_dtype
    .. autoattribute:: arg_id_to_descr

    .. automethod:: __init__
    .. automethod:: with_types
    .. automethod:: with_descrs
    .. automethod:: generate_preambles
    .. automethod:: emit_call
    .. automethod:: emit_call_insn
    .. automethod:: is_ready_for_codegen
    .. automethod:: get_hw_axes_sizes
    .. automethod:: get_used_hw_axes
    .. automethod:: get_called_callables
    .. automethod:: with_name
    .. automethod:: is_type_specialized

    .. note::

        * "``arg_id`` can either be an instance of :class:`int` integer
          corresponding to the position of the argument or an instance of
          :class:`str` corresponding to the name of keyword argument accepted
          by the function.

        * Negative "arg_id" values ``-i`` in the mapping attributes indicate
          return value with (0-based) index *i*.

    """

    arg_id_to_dtype: Mapping[int | str, LoopyType] | None
    arg_id_to_descr: Mapping[int | str, ArgDescriptor] | None

    def __init__(self,
                 arg_id_to_dtype: Mapping[int | str, LoopyType] | None = None,
                 arg_id_to_descr: Mapping[int | str, ArgDescriptor] | None = None,
             ) -> None:
        try:
            hash(arg_id_to_dtype)
        except TypeError:
            assert arg_id_to_dtype is not None
            arg_id_to_dtype = constantdict(arg_id_to_dtype)
            warn("arg_id_to_dtype passed to InKernelCallable was not hashable. "
                 "This usage is deprecated and will stop working in 2026.",
                 DeprecationWarning, stacklevel=3)

        try:
            hash(arg_id_to_descr)
        except TypeError:
            assert arg_id_to_descr is not None
            arg_id_to_descr = constantdict(arg_id_to_descr)
            warn("arg_id_to_descr passed to InKernelCallable was not hashable. "
                 "This usage is deprecated and will stop working in 2026.",
                 DeprecationWarning, stacklevel=3)

        object.__setattr__(self, "arg_id_to_dtype", arg_id_to_dtype)
        object.__setattr__(self, "arg_id_to_descr", arg_id_to_descr)

    if TYPE_CHECKING:
        @property
        def name(self) -> str:
            raise NotImplementedError()

    def copy(self, **kwargs: Any) -> Self:
        return replace(self, **kwargs)

    @abstractmethod
    def with_types(self,
                   # keyword args are *mostly* unimplemented, *however*
                   # the string keys are used in infer_unknown_types
                   # for entrypoints, which are keyword-only.
                   arg_id_to_dtype: Mapping[int | str, LoopyType],
                   clbl_inf_ctx: CallablesInferenceContext,
               ) -> tuple[InKernelCallable, CallablesInferenceContext]:
        """
        :arg arg_id_to_dtype: a mapping from argument identifiers (integers for
            positional arguments) to :class:`loopy.types.LoopyType` instances.
            Unspecified/unknown types are not represented in *arg_id_to_dtype*.

            Return values are denoted by negative integers, with the first
            returned value identified as *-1*.

        :arg clbl_inf_ctx: An instance of
            :class:`loopy.translation_unit.CallablesInferenceContext`. *clbl_inf_ctx*
            provides the namespace of other callables contained within *self*.

        :returns: a tuple ``(new_self, new_clbl_inf_ctx)``, where *new_self* is a
            new :class:`InKernelCallable` specialized for the given types.
            *new_clbl_inf_ctx* is *clbl_inf_ctx*'s updated state if the
            type-specialization of *self* updated other calls contained within
            it.

        .. note::

            If the :class:`InKernelCallable` does not contain any
            other callables within it, then *clbl_inf_ctx* is returned as is.
        """

        ...

    @abstractmethod
    def with_descrs(self,
                   arg_id_to_descr: Mapping[int, ArgDescriptor],
                   clbl_inf_ctx: CallablesInferenceContext,
               ) -> tuple[InKernelCallable, CallablesInferenceContext]:
        """
        :arg arg_id_to_descr: a mapping from argument identifiers (integers for
            positional arguments) to instances of
            :class:`~loopy.kernel.function_interface.ArrayArgDescriptor`
            or :class:`~loopy.kernel.function_interface.ValueArgDescriptor`.
            Unspecified/unknown descriptors are not represented in *arg_id_to_descr*.

            Return values are denoted by negative integers, with the first
            returned value identified as *-1*.

        :arg clbl_inf_ctx: An instance of
            :class:`loopy.translation_unit.CallablesInferenceContext`. *clbl_inf_ctx*
            provides the namespace of other callables contained within *self*.

        :returns: a tuple ``(new_self, new_clbl_inf_ctx)``, where *new_self* is a
            new :class:`InKernelCallable` specialized for the given argument
            descriptors. *new_clbl_inf_ctx* is the *clbl_inf_ctx*'s updated state
            if descriptor-specialization of *self* updated other calls contained
            within it.

        .. note::

            If the :class:`InKernelCallable` does not contain any
            other callables within it, then *clbl_inf_ctx* is returned as is.
        """

    def is_ready_for_codegen(self) -> bool:
        return (self.arg_id_to_dtype is not None and
                self.arg_id_to_descr is not None)

    @abstractmethod
    def get_hw_axes_sizes(self,
                arg_id_to_arg: Mapping[int, Expression],
                space: nisl.Space,
                callables_table: CallablesTable
            ) -> tuple[Mapping[int, nisl.PwAff], Mapping[int, nisl.PwAff]]:
        """
        Returns ``gsizes, lsizes``, where *gsizes* and *lsizes* are mappings
        from axis indices to corresponding group or local hw axis sizes. The hw
        axes sizes are represented as instances of :class:`islpy.PwAff` on the
        given *space*.

        :arg arg_id_to_arg: A mapping from the passed argument *id* to the
            arguments at a call-site.
        :arg space: An instance of :class:`islpy.Space`.
        """
        ...

    @abstractmethod
    def get_used_hw_axes(self,
                 callables_table: CallablesTable
            ) -> tuple[AbstractSet[int], AbstractSet[int]]:
        """
        Returns a tuple ``group_axes_used, local_axes_used``, where
        ``(group|local)_axes_used`` are :class:`frozenset` of hardware axes
        indices used by the callable.
        """

    @abstractmethod
    def generate_preambles(self, target: TargetBase) -> Iterator[tuple[str, str]]:
        """
        Yields the target specific preamble.
        """
        raise NotImplementedError()

    @abstractmethod
    def emit_call(self,
                  expression_to_code_mapper: AbstractExpressionToCodeMapper,
                  expression: p.Call,
                  target: TargetBase) -> ArithmeticExpression:
        """Generate a target-specific call expression by mapping its arguments
        to the appropriate data types.

        :arg expression_to_code_mapper: an instance of
            ``loopy.symbolic.IdentityMapper``
            responsible mapping the arguments (see
            :meth:`~loopy.target.c.codegen.expression.ExpressionToCExpressionMapper`).
        """

    @abstractmethod
    def emit_call_insn(self,
                       insn: CallInstruction,
                       target: TargetBase,
                       expression_to_code_mapper: AbstractExpressionToCodeMapper,
                   )  -> tuple[ArithmeticExpression, bool]:
        """
        Returns a tuple of ``(call, assignee_is_returned)`` which is the target
        facing function call that would be seen in the generated code. ``call``
        is (usually) an instance of :class:`pymbolic.primitives.Call` and
        ``assignee_is_returned`` is a boolean flag used to indicate if the
        assignee is returned by value of C-type targets.

        .. note::

            *Example*: If ``assignee_is_returned=True``, then ``a, b = f(c,
            d)`` is interpreted in the target as ``a = f(c, d, &b)``. If
            ``assignee_is_returned=False``, then ``a, b = f(c, d)`` is
            interpreted in the target as the statement ``f(c, d, &a, &b)``.

        :arg expression_to_code_mapper: an instance of
            ``loopy.symbolic.IdentityMapper`` responsible for code mapping
            from :mod:`loopy` syntax to the *target syntax* (see
            :meth:`~loopy.target.c.codegen.expression.ExpressionToCExpressionMapper`).

        :returns: a tuple of the call to be generated and an instance of
            :class:`bool` whether the first assignee is a part of the LHS in
            the assignment instruction
        """

    @abstractmethod
    def with_added_arg(self, arg_dtype: LoopyType,
                       arg_descr: ArgDescriptor) -> tuple[InKernelCallable, str]:
        """
        Registers a new argument to the callable and returns the name of the
        argument in the callable's namespace.
        """

    @abstractmethod
    def get_called_callables(self,
                             callables_table: CallablesTable,
                             recursive: bool = True) -> frozenset[CallableId]:
        """
        Returns a :class:`frozenset` of callable ids called by *self* that are
        resolved via *callables_table*.

        :arg callables_table: Similar to
            :attr:`loopy.TranslationUnit.callables_table`.
        :arg recursive: If *True* recursively searches for all the called
            callables, else only returns the callables directly called by
            *self*.
        """

    @abstractmethod
    def with_name(self, name: CallableId) -> Self:
        """
        Returns a copy of *self* so that it could be referred by *name*
        in a :attr:`loopy.TranslationUnit.callables_table`'s namespace.
        """

    @abstractmethod
    def is_type_specialized(self) -> bool:
        """
        Returns *True* iff *self*'s type signature is known, else returns
        *False*.
        """

# }}}


# {{{ scalar callable

@dataclass(frozen=True, init=False)
class ScalarCallable(InKernelCallable):
    """
    An abstract interface to a scalar callable encountered in a kernel.

    .. autoattribute:: name
    .. autoattribute:: name_in_target
    .. automethod:: with_types
    .. automethod:: with_descrs

    .. note::

        The :meth:`ScalarCallable.with_types` is intended to assist with type
        specialization of the function and sub-classes must define it.
    """

    name: str  # pyright: ignore[reportIncompatibleMethodOverride]
    name_in_target: str | None
    """A :class:`str` to denote the name of the function in a
    :class:`loopy.target.TargetBase` for which the callable is specialized.
    *None* if the callable is not specialized enough to know its name in target.
    """

    def __init__(self,
                 name: str,
                 arg_id_to_dtype: Mapping[int | str, LoopyType] | None = None,
                 arg_id_to_descr: Mapping[int | str, ArgDescriptor] | None = None,
                 name_in_target: str | None = None) -> None:
        super().__init__(
            arg_id_to_dtype=arg_id_to_dtype,
            arg_id_to_descr=arg_id_to_descr,
        )
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "name_in_target", name_in_target)

    @override
    def with_types(self,
                   arg_id_to_dtype: Mapping[int | str, LoopyType],
                   clbl_inf_ctx: CallablesInferenceContext,
               ) -> tuple[ScalarCallable, CallablesInferenceContext]:
        raise LoopyError(
            f"No type inference information present for the function {self.name!r}.")

    @override
    def with_descrs(self,
                   arg_id_to_descr: Mapping[int, ArgDescriptor],
                   clbl_inf_ctx: CallablesInferenceContext,
               ) -> tuple[ScalarCallable, CallablesInferenceContext]:
        new_arg_id_to_descr = constantdict(arg_id_to_descr).mutate()
        new_arg_id_to_descr[-1] = ValueArgDescriptor()

        return (self.copy(arg_id_to_descr=new_arg_id_to_descr.finish()),
                clbl_inf_ctx)

    @override
    def get_hw_axes_sizes(self,
                    arg_id_to_arg: Mapping[int, Expression],
                    space: nisl.Space,
                    callables_table: CallablesTable,
                ) -> tuple[Mapping[int, nisl.PwAff], Mapping[int, nisl.PwAff]]:
        return {}, {}

    @override
    def get_used_hw_axes(self,
                 callables_table: CallablesTable
            ) -> tuple[AbstractSet[int], AbstractSet[int]]:
        return frozenset(), frozenset()

    @override
    def is_ready_for_codegen(self) -> bool:
        return (self.arg_id_to_dtype is not None and
                self.arg_id_to_descr is not None)

    # {{{ code generation

    @override
    def emit_call(self,
                  expression_to_code_mapper: AbstractExpressionToCodeMapper,
                  expression: p.Call,
                  target: TargetBase) -> ArithmeticExpression:
        assert self.is_ready_for_codegen()
        assert self.arg_id_to_dtype is not None

        # must have single assignee
        assert len(expression.parameters) == len(self.arg_id_to_dtype) - 1
        arg_dtypes = tuple(self.arg_id_to_dtype[id]
                          for id in range(len(self.arg_id_to_dtype) - 1))

        from loopy.expression import dtype_to_type_context
        # processing the parameters with the required dtypes
        processed_parameters = tuple(
                expression_to_code_mapper.rec(
                    par,
                    dtype_to_type_context(target, tgt_dtype),
                    tgt_dtype)
                for par, tgt_dtype in zip(
                    expression.parameters,
                    arg_dtypes, strict=True))

        assert self.name_in_target is not None
        return p.Variable(self.name_in_target)(*processed_parameters)

    @override
    def emit_call_insn(self,
                       insn: CallInstruction,
                       target: TargetBase,
                       expression_to_code_mapper: AbstractExpressionToCodeMapper,
                   )  -> tuple[ArithmeticExpression, bool]:
        from loopy.target.c import CFamilyTarget
        if not isinstance(target, CFamilyTarget):
            raise NotImplementedError(
                f"{type(self).__name__}.emit_call_insn for targets of "
                f"type {type(target)}")

        from pymbolic.mapper.stringifier import PREC_NONE

        from loopy.expression import dtype_to_type_context
        from loopy.kernel.instruction import CallInstruction

        assert isinstance(insn, CallInstruction)
        assert self.is_ready_for_codegen()
        assert self.arg_id_to_dtype is not None

        parameters = insn.expression.parameters
        assignees = insn.assignees[1:]

        arg_dtypes = tuple(self.arg_id_to_dtype[i]
                           for i, _ in enumerate(parameters))
        assignee_dtypes = tuple(self.arg_id_to_dtype[-i-2]
                                for i, _ in enumerate(assignees))

        tgt_parameters: list[Expression] = [
            expression_to_code_mapper(
                par, PREC_NONE,
                dtype_to_type_context(target, tgt_dtype),
                tgt_dtype).expr
            for par, tgt_dtype in zip(parameters, arg_dtypes, strict=True)]

        for a, tgt_dtype in zip(assignees, assignee_dtypes, strict=True):
            inferred_dtype = expression_to_code_mapper.infer_type(a)
            if tgt_dtype != inferred_dtype:
                raise LoopyError(
                        f"type mismatch in function {self.name!r}: expected "
                        f"{tgt_dtype} got {inferred_dtype}")

            tgt_parameters.append(p.Variable("&")(
                expression_to_code_mapper(
                    a, PREC_NONE,
                    dtype_to_type_context(target, tgt_dtype),
                    tgt_dtype).expr))

        # assignee is returned whenever the size of assignees is non zero.
        first_assignee_is_returned = len(insn.assignees) > 0

        assert self.name_in_target
        return (p.Variable(self.name_in_target)(*tgt_parameters),
                first_assignee_is_returned)

    @override
    def generate_preambles(self, target: TargetBase) -> Iterator[tuple[str, str]]:
        return
        yield

    # }}}

    @override
    def with_added_arg(self,
                       arg_dtype: LoopyType,
                       arg_descr: ArgDescriptor) -> tuple[InKernelCallable, str]:
        raise LoopyError("Cannot add args to scalar callables.")

    @override
    def get_called_callables(self,
                             callables_table: CallablesTable,
                             recursive: bool = True) -> frozenset[CallableId]:
        """
        Returns a :class:`frozenset` of callable ids called by *self*.
        """
        return frozenset()

    @override
    def with_name(self, name: CallableId) -> Self:
        return self

    @override
    def is_type_specialized(self) -> bool:
        return (self.arg_id_to_dtype is not None
                and all(dtype is not None for dtype in self.arg_id_to_dtype.values()))

# }}}


# {{{ callable kernel

@dataclass(frozen=True, init=False)
class CallableKernel(InKernelCallable):
    """
    Records information about a callee kernel. Also provides interface through
    member methods to make the callee kernel compatible to be called from a
    caller kernel.

    :meth:`CallableKernel.with_types` should be called in order to match
    the ``dtypes`` of the arguments that are shared between the caller and the
    callee kernel.

    :meth:`CallableKernel.with_descrs` should be called in order to match
    the arguments' shapes/strides across the caller and the callee kernel.

    .. autoattribute:: subkernel
    .. automethod:: with_descrs
    .. automethod:: with_types
    """

    subkernel: LoopKernel

    def __init__(self,
                 subkernel: LoopKernel,
                 arg_id_to_dtype: Mapping[int | str, LoopyType] | None = None,
                 arg_id_to_descr: Mapping[int | str, ArgDescriptor] | None = None,
             ) -> None:

        super().__init__(
                         arg_id_to_dtype=arg_id_to_dtype,
                         arg_id_to_descr=arg_id_to_descr)
        object.__setattr__(self, "subkernel", subkernel)

    @property
    @override
    def name(self) -> str:
        return self.subkernel.name

    @override
    def with_types(self,
                   arg_id_to_dtype: Mapping[int | str, LoopyType],
                   clbl_inf_ctx: CallablesInferenceContext,
               ) -> tuple[CallableKernel, CallablesInferenceContext]:
        kw_to_pos, pos_to_kw = get_kw_pos_association(self.subkernel)

        new_args: list[KernelArgument] = []
        for arg in self.subkernel.args:
            kw = arg.name
            if kw in arg_id_to_dtype:
                # id exists as kw
                # FIXME: kwargs are only half-implemented here
                new_args.append(arg.copy(dtype=arg_id_to_dtype[kw]))
            elif kw_to_pos[kw] in arg_id_to_dtype:
                # id exists as positional argument
                new_args.append(arg.copy(dtype=arg_id_to_dtype[kw_to_pos[kw]]))
            else:
                new_args.append(arg)

        from loopy.type_inference import infer_unknown_types_for_a_single_kernel
        pre_specialized_subkernel = self.subkernel.copy(
                args=new_args)

        # infer the types of the written variables based on the knowledge
        # of the types of the arguments supplied
        specialized_kernel, clbl_inf_ctx = (
                infer_unknown_types_for_a_single_kernel(
                    pre_specialized_subkernel,
                    clbl_inf_ctx))

        new_arg_id_to_dtype: Mapping[int | str, LoopyType] = {}
        for pos, kw in pos_to_kw.items():
            arg = specialized_kernel.arg_dict[kw]
            if arg.dtype:
                new_arg_id_to_dtype[kw] = arg.dtype
                new_arg_id_to_dtype[pos] = arg.dtype

        # Return the kernel call with specialized subkernel and the corresponding
        # new arg_id_to_dtype
        return self.copy(subkernel=specialized_kernel,
                arg_id_to_dtype=constantdict(new_arg_id_to_dtype)), clbl_inf_ctx

    @override
    def with_descrs(self,
                   arg_id_to_descr: Mapping[int, ArgDescriptor],
                   clbl_inf_ctx: CallablesInferenceContext,
               ) -> tuple[CallableKernel, CallablesInferenceContext]:

        # arg_id_to_descr expressions provided are from the caller's namespace,
        # need to register

        new_arg_id_to_descr = constantdict(arg_id_to_descr).mutate()
        kw_to_pos, pos_to_kw = get_kw_pos_association(self.subkernel)

        kw_to_callee_idx = {arg.name: i
                            for i, arg in enumerate(self.subkernel.args)}

        new_args = list(self.subkernel.args)
        for arg_id, descr in new_arg_id_to_descr.items():
            if isinstance(arg_id, int):
                arg_id = pos_to_kw[arg_id]

            callee_arg = new_args[kw_to_callee_idx[arg_id]]

            # {{{ checks

            if isinstance(callee_arg, ValueArg) and (
                    isinstance(descr, ArrayArgDescriptor)):
                raise LoopyError(f"In call to {self.subkernel.name}, '{arg_id}' "
                        "expected to be a scalar, got an array region.")

            if isinstance(callee_arg, ArrayArg) and (
                    isinstance(descr, ValueArgDescriptor)):
                raise LoopyError(f"In call to {self.subkernel.name}, '{arg_id}' "
                        "expected to be an array, got a scalar.")

            if (isinstance(descr, ArrayArgDescriptor)
                    and isinstance(callee_arg, ArrayBase)
                    and _callee_rank_is_known(callee_arg)
                    and callee_arg.array.num_axes != descr.array.num_axes):
                raise LoopyError(f"In call to {self.subkernel.name}, '{arg_id}'"
                        " has a dimensionality mismatch, expected "
                        f"{callee_arg.array.num_axes}, "
                        f"got {descr.array.num_axes}")

            # }}}

            if isinstance(descr, ArrayArgDescriptor):
                assert isinstance(callee_arg, ArrayBase)
                callee_arg = _specialize_callee_array_arg(callee_arg, descr)
            else:
                # do nothing for a scalar arg.
                assert isinstance(descr, ValueArgDescriptor)

            new_args[kw_to_callee_idx[arg_id]] = callee_arg

        subkernel = self.subkernel.copy(args=new_args)

        from loopy.preprocess import traverse_to_infer_arg_descr
        subkernel, clbl_inf_ctx = traverse_to_infer_arg_descr(subkernel,
                                                              clbl_inf_ctx)

        # {{{ update the arg descriptors

        for arg in subkernel.args:
            kw = arg.name
            if isinstance(arg, ArrayBase):
                if arg.array.shape is auto:
                    # not yet known: not represented
                    new_arg_id_to_descr.pop(kw_to_pos[kw], None)
                    continue
                new_arg_descriptor: ArgDescriptor = ArrayArgDescriptor(
                        array=arg.array,
                        address_space=cast("AddressSpace", arg.address_space))
            else:
                assert isinstance(arg, ValueArg)
                new_arg_descriptor = ValueArgDescriptor()

            # FIXME: Should decide what the canonical arg identifiers are
            new_arg_id_to_descr[kw_to_pos[kw]] = new_arg_descriptor

        # }}}

        return (self.copy(subkernel=subkernel,
                          arg_id_to_descr=new_arg_id_to_descr.finish()),
                clbl_inf_ctx)

    @override
    def with_added_arg(self,
                       arg_dtype: LoopyType,
                       arg_descr: ArgDescriptor) -> tuple[InKernelCallable, str]:
        var_name = self.subkernel.get_var_name_generator()(based_on="_lpy_arg")

        if isinstance(arg_descr, ValueArgDescriptor):
            subknl = self.subkernel.copy(
                    args=[
                        *self.subkernel.args,
                        ValueArg(var_name, arg_dtype, self.subkernel.target)])

            kw_to_pos, _pos_to_kw = get_kw_pos_association(subknl)

            if self.arg_id_to_dtype is None:
                arg_id_to_dtype = {}
            else:
                arg_id_to_dtype = dict(self.arg_id_to_dtype)

            if self.arg_id_to_descr is None:
                arg_id_to_descr = {}
            else:
                arg_id_to_descr = dict(self.arg_id_to_descr)

            arg_id_to_dtype[var_name] = arg_dtype
            arg_id_to_descr[var_name] = arg_descr
            arg_id_to_dtype[kw_to_pos[var_name]] = arg_dtype
            arg_id_to_descr[kw_to_pos[var_name]] = arg_descr

            return (self.copy(subkernel=subknl,
                              arg_id_to_dtype=constantdict(arg_id_to_dtype),
                              arg_id_to_descr=constantdict(arg_id_to_descr)),
                    var_name)

        else:
            # don't think this should ever be needed
            raise NotImplementedError(
                f"{type(self).__name__}.with_added_arg is not implemented for "
                f"arguments of type {type(arg_descr)}")

    def with_packing_for_args(self) -> InKernelCallable:
        from loopy.kernel.data import AddressSpace
        _kw_to_pos, pos_to_kw = get_kw_pos_association(self.subkernel)

        arg_id_to_descr: Mapping[str | int, ArgDescriptor] = {}
        for pos, kw in pos_to_kw.items():
            arg = self.subkernel.arg_dict[kw]
            assert isinstance(arg, ArrayBase)
            arg_id_to_descr[pos] = ArrayArgDescriptor(
                    array=arg.array,
                    address_space=AddressSpace.GLOBAL)

        return self.copy(subkernel=self.subkernel,
                arg_id_to_descr=constantdict(arg_id_to_descr))

    @override
    def get_used_hw_axes(self,
                 callables_table: CallablesTable
            ) -> tuple[AbstractSet[int], AbstractSet[int]]:
        gsize, lsize = self.subkernel.get_grid_size_upper_bounds(callables_table,
                                                                 return_dict=True)

        return frozenset(gsize.keys()), frozenset(lsize.keys())

    @override
    def get_hw_axes_sizes(self,
                    arg_id_to_arg: Mapping[int, Expression],
                    space: nisl.Space,
                    callables_table: CallablesTable,
                ) -> tuple[Mapping[int, nisl.PwAff], Mapping[int, nisl.PwAff]]:
        from loopy.isl_helpers import subst_into_pwaff
        _, pos_to_kw = get_kw_pos_association(self.subkernel)
        gsize, lsize = self.subkernel.get_grid_size_upper_bounds(callables_table,
                                                                 return_dict=True)

        subst_dict = {pos_to_kw[i]: val
                      for i, val in arg_id_to_arg.items()
                      if isinstance(self.subkernel.arg_dict[pos_to_kw[i]],
                                    ValueArg)}

        gsize = {iaxis: subst_into_pwaff(space, size, subst_dict)
                 for iaxis, size in gsize.items()}
        lsize = {iaxis: subst_into_pwaff(space, size, subst_dict)
                 for iaxis, size in lsize.items()}

        return gsize, lsize

    @override
    def is_ready_for_codegen(self) -> bool:
        return (self.arg_id_to_dtype is not None
                and self.arg_id_to_descr is not None)

    @override
    def generate_preambles(self, target: TargetBase) -> Iterator[tuple[str, str]]:
        return
        yield

    @override
    def emit_call(self,
                  expression_to_code_mapper: AbstractExpressionToCodeMapper,
                  expression: p.Call,
                  target: TargetBase) -> p.Call | p.CallWithKwargs:
        raise LoopyError(f"Kernel '{self.name}' cannot be called "
                         "from within an expression, use a call statement")

    @override
    def emit_call_insn(
                self,
                insn: CallInstruction,
                target: TargetBase,
                expression_to_code_mapper: AbstractExpressionToCodeMapper
            ) -> tuple[p.Call | p.CallWithKwargs, bool]:
        from loopy.target.c import CFamilyTarget
        if not isinstance(target, CFamilyTarget):
            raise NotImplementedError(
                f"{type(self).__name__}.emit_call_insn for targets of "
                f"type {type(target)}")

        from loopy.kernel.instruction import CallInstruction

        assert self.is_ready_for_codegen()
        assert self.arg_id_to_dtype is not None
        assert isinstance(insn, CallInstruction)

        ecm = expression_to_code_mapper
        parameters = insn.expression.parameters
        assignees = insn.assignees

        parameters = list(parameters)
        par_dtypes = [self.arg_id_to_dtype[i] for i, _ in enumerate(parameters)]
        _kw_to_pos, _pos_to_kw = get_kw_pos_association(self.subkernel)

        # insert the assignees at the required positions
        assignee_write_count = -1
        for i, arg in enumerate(self.subkernel.args):
            if arg.is_output:
                if not arg.is_input:
                    assignee = assignees[-assignee_write_count-1]
                    parameters.insert(i, assignee)
                    par_dtypes.insert(i, self.arg_id_to_dtype[assignee_write_count])

                assignee_write_count -= 1

        # no type casting in array calls
        from pymbolic import var
        from pymbolic.mapper.stringifier import PREC_NONE

        from loopy.expression import dtype_to_type_context

        tgt_parameters = [
            ecm(par, PREC_NONE,
                dtype_to_type_context(target, par_dtype),
                par_dtype).expr
            for par, par_dtype in zip(parameters, par_dtypes, strict=True)]

        return var(self.subkernel.name)(*tgt_parameters), False

    @override
    def get_called_callables(
                self,
                callables_table: CallablesTable,
                recursive: bool = True
            ) -> frozenset[CallableId]:
        from loopy.kernel.tools import get_resolved_callable_ids_called_by_knl
        return get_resolved_callable_ids_called_by_knl(self.subkernel,
                                                       callables_table,
                                                       recursive=recursive)

    @override
    def with_name(self, name: CallableId) -> Self:
        assert isinstance(name, str)
        new_knl = self.subkernel.copy(name=name)
        return self.copy(subkernel=new_knl)

    @override
    def is_type_specialized(self) -> bool:
        from loopy.typing import auto
        return (self.arg_id_to_dtype is not None
                and all(arg.dtype not in [None, auto]
                        for arg in self.subkernel.args)
                and all(tv.dtype not in [None, auto]
                        for tv in self.subkernel.temporary_variables.values()))

# }}}


# vim: foldmethod=marker
