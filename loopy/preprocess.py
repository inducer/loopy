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

import logging
from typing import TYPE_CHECKING, cast

from typing_extensions import override


logger = logging.getLogger(__name__)

from dataclasses import replace
from functools import partial

import numpy as np
from constantdict import constantdict

from pytools import ProcessLogger

from loopy.diagnostic import (
    LoopyAdvisory,
    LoopyError,
    WriteRaceConditionWarning,
    warn_with_kernel,
)
from loopy.kernel.data import (
    ArrayArg,
    KernelArgument,
    ValueArg,
    auto,
    filter_iname_tags_by_type,
)
from loopy.kernel.function_interface import (
    ArgDescriptor,
    CallableKernel,
    ScalarCallable,
)

# from loopy.transform.iname import remove_any_newly_unused_inames
from loopy.kernel.instruction import (
    CallInstruction,
    CInstruction,
    InstructionBase,
    MultiAssignmentBase,
    _DataObliviousInstruction,
)
from loopy.symbolic import RuleAwareIdentityMapper
from loopy.tools import memoize_on_disk

# for the benefit of loopy.statistics, for now
from loopy.type_inference import infer_unknown_types


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from pymbolic.typing import ArithmeticExpression

    from loopy.kernel import LoopKernel
    from loopy.kernel.array import ArrayDimImplementationTag
    from loopy.translation_unit import TranslationUnit
    from loopy.types import LoopyType
    from loopy.typing import Expression


# {{{ check for writes to predicates

def check_for_writes_to_predicates(kernel):
    from loopy.symbolic import get_dependencies
    for insn in kernel.instructions:
        pred_vars = (
                frozenset.union(
                    *(get_dependencies(pred) for pred in insn.predicates))
                if insn.predicates else frozenset())
        written_pred_vars = frozenset(insn.assignee_var_names()) & pred_vars
        if written_pred_vars:
            raise LoopyError("In instruction '%s': may not write to "
                    "variable(s) '%s' involved in the instruction's predicates"
                    % (insn.id, ", ".join(written_pred_vars)))

# }}}


# {{{ check reduction iname uniqueness

def check_reduction_iname_uniqueness(kernel):
    iname_to_reduction_count = {}
    iname_to_nonsimultaneous_reduction_count = {}

    def map_reduction(expr, rec):
        rec(expr.expr)

        for iname in expr.inames:
            iname_to_reduction_count[iname] = (
                    iname_to_reduction_count.get(iname, 0) + 1)
            if not expr.allow_simultaneous:
                iname_to_nonsimultaneous_reduction_count[iname] = (
                        iname_to_nonsimultaneous_reduction_count.get(iname, 0) + 1)

        return expr

    from loopy.symbolic import ReductionCallbackMapper
    cb_mapper = ReductionCallbackMapper(map_reduction)

    for insn in kernel.instructions:
        insn.with_transformed_expressions(cb_mapper)

    for iname, count in iname_to_reduction_count.items():
        nonsimul_count = iname_to_nonsimultaneous_reduction_count.get(iname, 0)

        if nonsimul_count and count > 1:
            raise LoopyError("iname '%s' used in more than one reduction. "
                    "(%d of them, to be precise.) "
                    "Since this usage can easily cause loop scheduling "
                    "problems, this is prohibited by default. "
                    "Use loopy.make_reduction_inames_unique() to fix this. "
                    "If you are sure that this is OK, write the reduction "
                    "as 'simul_reduce(...)' instead of 'reduce(...)'"
                    % (iname, count))

# }}}


# {{{ resolve_separate_arrays

def resolve_separate_arrays(kernel: LoopKernel) -> LoopKernel:
    """Separate array arguments are lowered late (see
    :class:`loopy.kernel.layout.SeparateLayout`): the kernel keeps one
    logical array, and its physical storage objects only appear in
    signatures and runtime wrappers. This resolves pending legacy ``sep``
    layout requests and makes sure the object names do not clash with
    existing variables."""
    from loopy.kernel.array import (
        resolve_pending_separate_layout,
        separate_object_names,
    )
    from loopy.kernel.data import TemporaryVariable

    new_args = [resolve_pending_separate_layout(arg)
                if isinstance(arg, ArrayArg) else arg
                for arg in kernel.args]
    if any(a is not b for a, b in zip(new_args, kernel.args, strict=True)):
        kernel = kernel.copy(args=new_args)

    vng = kernel.get_var_name_generator()
    for arg in kernel.args:
        if not isinstance(arg, ArrayArg):
            continue
        objs = separate_object_names(arg)
        if objs is None:
            continue
        for key, oname in objs:
            if vng.is_name_conflicting(oname):
                raise LoopyError(
                        f"name '{oname}' for the separate subarray {key} of "
                        f"argument '{arg.name}' conflicts with an existing "
                        "variable")
            vng.add_name(oname)

    for tv in kernel.temporary_variables.values():
        assert isinstance(tv, TemporaryVariable)
        if separate_object_names(tv) is not None:
            raise LoopyError(f"temporary variable '{tv.name}' has a separate "
                             "layout, which is only supported for arguments")

    return kernel

# }}}


# {{{ make temporary variables for offsets and strides

def _make_args_for_separate_offsets_and_strides(
            arg: ArrayArg,
            vng: Callable[[str], str],
            index_dtype: LoopyType,
            additional_args: list[KernelArgument],
        ) -> ArrayArg:
    """Resolve :class:`loopy.auto` offsets and strides of the child of the
    separate layout of *arg*. Each physical storage object receives its
    own runtime arguments ``<object>_offset`` and ``<object>_stride<k>``
    (*k* counting the axes of the object, i.e. without selector axes), as
    the objects are distinct host arrays. Within the (single) child layout,
    these are combined by
    :func:`loopy.kernel.layout.make_per_object_expression`.
    """
    from loopy.kernel.array import get_separate_layout, make_separate_object_arg
    from loopy.kernel.layout import (
        RectangularLayout,
        VectorLayout,
        layout_terminal,
        layout_with_terminal,
        make_per_object_expression,
        separate_object_name,
    )
    from loopy.typing import auto as lp_auto

    sep = get_separate_layout(arg)
    assert sep is not None
    term = layout_terminal(sep.child)
    if not isinstance(term, RectangularLayout) or term.is_resolved:
        return arg

    sel_axes = sep.selector_axes()
    if any(ax is None for ax in sel_axes):
        raise LoopyError(f"argument '{arg.name}': runtime (auto) strides or "
                         "offsets are only supported for separate layouts "
                         "whose selectors are logical axes")

    vec = sep.child if isinstance(sep.child, VectorLayout) else None
    vec_size = 1
    if vec is not None:
        vec_size = 4 if vec.length == 3 else vec.length

    def scaled(v: ArithmeticExpression) -> ArithmeticExpression:
        # (strides and offsets of a vector child are in units of vectors)
        from pymbolic.primitives import FloorDiv
        return v if vec_size == 1 else FloorDiv(v, vec_size)

    from pymbolic.primitives import Variable

    keys = sep.object_keys()
    offsets: list[ArithmeticExpression] = []
    strides: list[list[ArithmeticExpression]] = [[] for _ in term.axes]
    for key in keys:
        oname = separate_object_name(arg.name, key)
        obj = make_separate_object_arg(arg, key)
        obj_axes = obj.array.axis_names

        if term.base_offset is lp_auto:
            offset_name = vng(oname+"_offset")
            additional_args.append(ValueArg(offset_name, index_dtype))
            offsets.append(scaled(Variable(offset_name)))

        for i, ax in enumerate(term.axes):
            if ax.stride is lp_auto:
                stride_name = vng(
                        f"{oname}_stride{obj_axes.index(ax.logical_axis)}")
                additional_args.append(ValueArg(stride_name, index_dtype))
                strides[i].append(scaled(Variable(stride_name)))

    sel_names = cast("Sequence[str]", sel_axes)
    new_term = RectangularLayout(
            axes=tuple(
                ax if ax.stride is not lp_auto
                else replace(ax, stride=make_per_object_expression(
                    sel_names, keys, strides[i]))
                for i, ax in enumerate(term.axes)),
            base_offset=(term.base_offset if term.base_offset is not lp_auto
                         else make_per_object_expression(
                             sel_names, keys, offsets)))

    from dataclasses import replace as dc_replace
    return arg.copy(array=dc_replace(arg.array,
            layout=layout_with_terminal(sep, new_term)))


def make_args_for_offsets_and_strides(kernel: LoopKernel) -> LoopKernel:
    additional_args: list[KernelArgument] = []

    vng = kernel.get_var_name_generator()

    from pymbolic.primitives import ExpressionNode, Variable

    from loopy.kernel.array import FixedStrideArrayDimTag

    # {{{ process arguments

    new_args = []
    for arg in kernel.args:
        from loopy.kernel.array import get_separate_layout
        if isinstance(arg, ArrayArg) and get_separate_layout(arg) is not None:
            arg = _make_args_for_separate_offsets_and_strides(
                    arg, vng, kernel.index_dtype, additional_args)

        elif isinstance(arg, ArrayArg):
            what = f"offset for argument '{arg.name}'"
            if arg.offset is auto:
                offset_name = vng(arg.name+"_offset")
                additional_args.append(ValueArg(
                        offset_name, kernel.index_dtype))
                arg = arg.copy(offset=offset_name)
            elif isinstance(arg.offset, (int, np.integer, ExpressionNode, str)):
                pass
            else:
                raise LoopyError(f"invalid value of {what}")

            if arg.dim_tags is None:
                new_dim_tags: tuple[ArrayDimImplementationTag, ...] | None \
                        = arg.dim_tags
            else:
                new_dim_tags = ()
                for iaxis, dim_tag in enumerate(arg.dim_tags):
                    if isinstance(dim_tag, FixedStrideArrayDimTag):
                        what = ("axis stride for axis "
                                f"{iaxis+1} (1-based) of '{arg.name}'")
                        if dim_tag.stride is auto:
                            stride_name = vng(f"{arg.name}_stride{iaxis}")
                            dim_tag = dim_tag.copy(stride=Variable(stride_name))
                            additional_args.append(ValueArg(
                                    stride_name, kernel.index_dtype))
                        elif isinstance(
                                dim_tag.stride, (int, np.integer, ExpressionNode)):
                            pass
                        else:
                            raise LoopyError(f"invalid value of {what}")

                    new_dim_tags = (*new_dim_tags, dim_tag)

            if new_dim_tags != arg.dim_tags:
                # (Only rebuild through legacy dim tags if something changed:
                # explicit layouts may not round-trip through them.)
                arg = arg.copy(dim_tags=new_dim_tags)

        new_args.append(arg)

    # }}}

    if not additional_args:
        return kernel
    else:
        return kernel.copy(args=new_args + additional_args)

# }}}


# {{{ zero_offsets

def zero_offsets_and_strides(kernel: LoopKernel) -> LoopKernel:
    made_changes = False
    from pymbolic.primitives import ExpressionNode

    # {{{ process arguments

    new_args = []
    for arg in kernel.args:
        if isinstance(arg, ArrayArg):
            if arg.offset is auto:
                made_changes = True
                arg = arg.copy(offset=0)
            elif isinstance(arg.offset, (int, np.integer, ExpressionNode, str)):
                from pymbolic.primitives import is_zero
                if not is_zero(arg.offset):
                    raise LoopyError(
                        f"Non-zero offset on argument '{arg.name}' "
                        f"of callable kernel '{kernel.name}. This is not allowed.")
            else:
                raise LoopyError(f"invalid value of offset for '{arg.name}'")

        new_args.append(arg)

    # }}}

    if not made_changes:
        return kernel
    else:
        return kernel.copy(args=new_args)

# }}}


# {{{ decide temporary address space

def _get_compute_inames_tagged(kernel, insn, tag_base):
    return {iname for iname in kernel.insn_inames(insn.id)
               if kernel.iname_tags_of_type(iname, tag_base)}


def _get_assignee_inames_tagged(kernel, insn, tag_base, tv_names):
    return {iname
            for aname, adeps in zip(
                insn.assignee_var_names(),
                insn.assignee_subscript_deps(), strict=True)
            for iname in adeps & kernel.all_inames()
            if aname in tv_names
            if kernel.iname_tags_of_type(iname, tag_base)}


def find_temporary_address_space(kernel):
    logger.debug("%s: find temporary address space" % kernel.name)

    new_temp_vars = {}
    import loopy as lp
    from loopy.kernel.data import AddressSpace, GroupInameTag, LocalInameTagBase

    writers = kernel.writer_map()

    base_storage_to_aliases = {}

    for temp_var in kernel.temporary_variables.values():
        if temp_var.base_storage is not None:
            base_storage_to_aliases.setdefault(
                    temp_var.base_storage, []).append(temp_var.name)

    for temp_var in kernel.temporary_variables.values():
        # Only fill out for variables that do not yet know if they're
        # local. (I.e. those generated by implicit temporary generation.)

        if temp_var.address_space is not lp.auto:
            new_temp_vars[temp_var.name] = temp_var
            continue

        tv_names = (frozenset([temp_var.name])
                | frozenset(base_storage_to_aliases.get(temp_var.base_storage, [])))
        my_writers = writers.get(temp_var.name, frozenset())
        if temp_var.base_storage is not None:
            for alias in base_storage_to_aliases.get(temp_var.base_storage, []):
                my_writers = my_writers | writers.get(alias, frozenset())

        desired_aspace_per_insn = []
        for insn_id in my_writers:
            insn = kernel.id_to_insn[insn_id]

            # A write race will emerge if:
            #
            # - the variable is local
            #   and
            # - the instruction is run across more inames (locally) parallel
            #   than are reflected in the assignee indices.

            locparallel_compute_inames = _get_compute_inames_tagged(
                    kernel, insn, LocalInameTagBase)

            locparallel_assignee_inames = _get_assignee_inames_tagged(
                    kernel, insn, LocalInameTagBase, tv_names)

            grpparallel_compute_inames = _get_compute_inames_tagged(
                    kernel, insn, GroupInameTag)

            grpparallel_assignee_inames = _get_assignee_inames_tagged(
                    kernel, insn, GroupInameTag, temp_var.name)

            assert locparallel_assignee_inames <= locparallel_compute_inames
            assert grpparallel_assignee_inames <= grpparallel_compute_inames

            desired_aspace = AddressSpace.PRIVATE
            for iname_descr, aspace_descr, apin, cpin, aspace in [
                    ("local", "local", locparallel_assignee_inames,
                        locparallel_compute_inames, AddressSpace.LOCAL),
                    ("group", "global", grpparallel_assignee_inames,
                        grpparallel_compute_inames, AddressSpace.GLOBAL),
                    ]:

                if (apin != cpin and bool(apin)):
                    warn_with_kernel(
                            kernel,
                            f"write_race_{aspace_descr}({insn_id})",
                            "instruction '%s' looks invalid: "
                            "it assigns to indices based on %s IDs, but "
                            "its temporary '%s' cannot be made %s because "
                            "a write race across the iname(s) '%s' would emerge. "
                            "(Do you need to add an extra iname to your prefetch?)"
                            % (insn_id, iname_descr, temp_var.name, aspace_descr,
                                ", ".join(cpin - apin)),
                            WriteRaceConditionWarning)

                if (apin == cpin
                        # doesn't want to be in this address space if there
                        # aren't any parallel inames of that kind
                        and bool(cpin)):
                    desired_aspace = max(desired_aspace, aspace)

            desired_aspace_per_insn.append(desired_aspace)

        if not desired_aspace_per_insn:
            warn_with_kernel(kernel, "temp_to_write(%s)" % temp_var.name,
                    "cannot automatically determine address space of '%s'"
                    % temp_var.name, LoopyAdvisory)

            new_temp_vars[temp_var.name] = temp_var
            continue

        overall_aspace = max(desired_aspace_per_insn)

        if not all(iaspace == overall_aspace for iaspace in desired_aspace_per_insn):
            raise LoopyError("not all instructions agree on the "
                    "the desired address space (private/local/global) of  the "
                    "temporary '%s'" % temp_var.name)

        new_temp_vars[temp_var.name] = temp_var.copy(address_space=overall_aspace)

    return kernel.copy(temporary_variables=new_temp_vars)

# }}}


# {{{ realize_ilp

def realize_ilp(kernel: LoopKernel) -> LoopKernel:
    logger.debug("%s: add axes to temporaries for ilp" % kernel.name)

    from loopy.kernel.data import IlpBaseTag, VectorizeTag, filter_iname_tags_by_type

    privatizing_inames = frozenset(
        name for name, iname in kernel.inames.items()
        if filter_iname_tags_by_type(iname.tags, (IlpBaseTag, VectorizeTag))
    )

    if not privatizing_inames:
        return kernel

    from loopy.transform.privatize import privatize_temporaries_with_inames
    return privatize_temporaries_with_inames(kernel, privatizing_inames)

# }}}


# {{{ check for loads of atomic variables

def check_atomic_loads(kernel):
    """Find instances of AtomicInit or AtomicUpdate with use of other atomic
    variables to update the atomicity
    """

    logger.debug("%s: check atomic loads" % kernel.name)
    from loopy.kernel.array import ArrayBase
    from loopy.kernel.instruction import Assignment, AtomicLoad
    from loopy.types import AtomicType

    # find atomic variables
    atomicity_candidates = (
            {v.name for v in kernel.temporary_variables.values()
                if isinstance(v.dtype, AtomicType)}
            |
            {v.name for v in kernel.args
                if isinstance(v, ArrayBase)
                and isinstance(v.dtype, AtomicType)})

    new_insns = []
    for insn in kernel.instructions:
        if isinstance(insn, Assignment):
            # look for atomic variables
            atomic_accesses = {a.var_name for a in insn.atomicity}
            accessed_atomic_vars = (insn.dependency_names() & atomicity_candidates)\
                - {insn.assignee_var_names()[0]}
            if not accessed_atomic_vars <= atomic_accesses:
                # if we're missing some
                missed = accessed_atomic_vars - atomic_accesses
                for x in missed:
                    if {x} & atomicity_candidates:
                        insn = insn.copy(
                            atomicity=(*insn.atomicity, AtomicLoad(x)))

        new_insns.append(insn)

    return kernel.copy(instructions=new_insns)

# }}}


# {{{ arg_descr_inference

class ArgDescrInferenceMapper(RuleAwareIdentityMapper):
    """
    Infers :attr:`~loopy.kernel.function_interface.arg_id_to_descr` of
    callables visited in an expression.
    """

    def __init__(self, rule_mapping_context, caller_kernel, clbl_inf_ctx):
        super().__init__(rule_mapping_context)
        self.caller_kernel = caller_kernel
        self.clbl_inf_ctx = clbl_inf_ctx

    def map_call(self, expr, expn_state, assignees=None):
        from pymbolic.mapper.substitutor import make_subst_func
        from pymbolic.primitives import Call, Variable

        from loopy.kernel.array import ArrayBase
        from loopy.kernel.data import ValueArg
        from loopy.kernel.function_interface import (
            ValueArgDescriptor,
            get_arg_descriptor_for_expression,
        )
        from loopy.symbolic import ResolvedFunction, SubstitutionMapper

        if not isinstance(expr.function, ResolvedFunction):
            # ignore if the call is not to a ResolvedFunction
            return super().map_call(expr, expn_state)

        arg_id_to_arg = dict(enumerate(expr.parameters))

        if assignees is not None:
            # If supplied with assignees then this is a CallInstruction
            for i, arg in enumerate(assignees):
                arg_id_to_arg[-i-1] = arg

        arg_id_to_descr = {
            arg_id: get_arg_descriptor_for_expression(self.caller_kernel, arg)
            for arg_id, arg in arg_id_to_arg.items()}
        clbl = self.clbl_inf_ctx[expr.function.name]

        # {{{ translating descriptor expressions to the callable's namespace

        deps_as_params = []
        subst_map = {}

        deps = frozenset().union(*(descr.depends_on()
                                   for descr in arg_id_to_descr.values()))

        assert deps <= self.caller_kernel.all_variable_names()

        for dep in deps:
            caller_arg = self.caller_kernel.arg_dict.get(dep, (self.caller_kernel
                                                               .temporary_variables
                                                               .get(dep)))
            if not (isinstance(caller_arg, ValueArg)
                    or (isinstance(caller_arg, ArrayBase)
                        and caller_arg.shape == ())):
                raise NotImplementedError(f"Obtained '{dep}' as a dependency for"
                        f" call '{expr.function.name}' which is not a scalar.")

            clbl, callee_name = clbl.with_added_arg(caller_arg.dtype,
                                                    ValueArgDescriptor())

            subst_map[dep] = Variable(callee_name)
            deps_as_params.append(Variable(dep))

        mapper = SubstitutionMapper(make_subst_func(subst_map))
        arg_id_to_descr = {id_: descr.map_expr(mapper)
                           for id_, descr in arg_id_to_descr.items()}

        # }}}

        # specializing the function according to the parameter description
        new_clbl, self.clbl_inf_ctx = clbl.with_descrs(arg_id_to_descr,
                                                       self.clbl_inf_ctx)

        self.clbl_inf_ctx, new_func_id = (self.clbl_inf_ctx
                                          .with_callable(expr.function.function,
                                                         new_clbl))

        return Call(ResolvedFunction(new_func_id),
                    tuple(self.rec(child, expn_state)
                          for child in expr.parameters)
                    + tuple(deps_as_params))

    def map_call_with_kwargs(self, expr):
        # See https://github.com/inducer/loopy/pull/323
        raise NotImplementedError

    @override
    def __call__(self,
                expr: Expression,
                kernel: LoopKernel,
                insn: InstructionBase,
                assignees=None):
        from loopy.symbolic import ExpansionState, UncachedIdentityMapper

        return UncachedIdentityMapper.__call__(self, expr,
                ExpansionState(
                    kernel=kernel,
                    instruction=insn,
                    stack=(),
                    arg_context=constantdict()), assignees=assignees)

    @override
    def map_kernel(self, kernel: LoopKernel):

        new_insns = []

        for insn in kernel.instructions:
            if isinstance(insn, CallInstruction):
                # In call instructions the assignees play an important in
                # determining the arg_id_to_descr
                mapper = partial(self, kernel=kernel, insn=insn,
                        assignees=insn.assignees)
                new_insns.append(insn.with_transformed_expressions(mapper))
            elif isinstance(insn, MultiAssignmentBase):
                mapper = partial(self, kernel=kernel, insn=insn)
                new_insns.append(insn.with_transformed_expressions(mapper))
            elif isinstance(insn, (_DataObliviousInstruction, CInstruction)):
                new_insns.append(insn)
            else:
                raise NotImplementedError("arg_descr_inference for %s instruction" %
                        type(insn))

        return kernel.copy(instructions=new_insns)


def traverse_to_infer_arg_descr(kernel, callables_table):
    """
    Returns a copy of *kernel* with the argument shapes and strides matching for
    resolved functions in the *kernel*. Refer
    :meth:`loopy.kernel.function_interface.InKernelCallable.with_descrs`.

    .. note::

        Initiates a walk starting from *kernel* to all its callee kernels.
    """
    from loopy.symbolic import SubstitutionRuleMappingContext

    rule_mapping_context = SubstitutionRuleMappingContext(
            kernel.substitutions, kernel.get_var_name_generator())

    arg_descr_inf_mapper = ArgDescrInferenceMapper(rule_mapping_context,
            kernel, callables_table)

    descr_inferred_kernel = rule_mapping_context.finish_kernel(
            arg_descr_inf_mapper.map_kernel(kernel))

    return descr_inferred_kernel, arg_descr_inf_mapper.clbl_inf_ctx


def infer_arg_descr(t_unit: TranslationUnit) -> TranslationUnit:
    """
    Returns a copy of *program* with the
    :attr:`loopy.InKernelCallable.arg_id_to_descr` inferred for all the
    callables.
    """
    from loopy import ValueArg, auto
    from loopy.kernel.array import ArrayBase
    from loopy.kernel.function_interface import ArrayArgDescriptor, ValueArgDescriptor
    from loopy.translation_unit import make_clbl_inf_ctx, resolve_callables

    t_unit = resolve_callables(t_unit)

    clbl_inf_ctx = make_clbl_inf_ctx(t_unit.callables_table,
                                     t_unit.entrypoints)

    for e in t_unit.entrypoints:
        arg_id_to_descr: dict[str, ArgDescriptor] = {}
        for arg in t_unit[e].args:
            if isinstance(arg, ArrayBase):
                # Arguments of unknown (auto) or unchecked shape are not
                # described, as before.
                if arg.array.shape is not auto and not arg.array.is_unchecked:
                    arg_id_to_descr[arg.name] = ArrayArgDescriptor(
                            array=arg.array,
                            address_space=arg.address_space)
            elif isinstance(arg, ValueArg):
                arg_id_to_descr[arg.name] = ValueArgDescriptor()
            else:
                raise NotImplementedError()
        new_callable, clbl_inf_ctx = t_unit.callables_table[e].with_descrs(
                # FIXME: Keyword args are at best half-implemented
                arg_id_to_descr, clbl_inf_ctx)  # pyright: ignore[reportArgumentType]
        clbl_inf_ctx, _new_name = clbl_inf_ctx.with_callable(e, new_callable,
                                                            is_entrypoint=True)

    return clbl_inf_ctx.finish_program(t_unit)

# }}}


# {{{  inline_kernels_with_gbarriers

def inline_kernels_with_gbarriers(program: TranslationUnit):
    from pytools.graph import compute_topological_order

    from loopy.kernel.instruction import BarrierInstruction
    from loopy.kernel.tools import get_call_graph
    from loopy.transform.callable import inline_callable_kernel

    def has_gbarrier(knl):
        return any((isinstance(insn, BarrierInstruction)
                    and insn.synchronization_kind == "global")
                   for insn in knl.instructions)

    call_graph = get_call_graph(program, only_kernel_callables=True)

    # traverse the kernel calls in a reverse topological sort so that barriers
    # are rightly passed to the entrypoints.
    toposort = compute_topological_order(call_graph,
                                         # pass key to have deterministic codegen
                                         key=lambda x: x
                                         )

    for name in toposort[::-1]:
        if has_gbarrier(program[name]):
            program = inline_callable_kernel(program, name)

    return program

# }}}


def filter_reachable_callables(t_unit):
    from loopy.translation_unit import get_reachable_resolved_callable_ids
    reachable_function_ids = get_reachable_resolved_callable_ids(t_unit
                                                                 .callables_table,
                                                                 t_unit.entrypoints)
    new_callables = {name: clbl for name, clbl in t_unit.callables_table.items()
                     if name in (reachable_function_ids | t_unit.entrypoints)}
    return t_unit.copy(callables_table=constantdict(new_callables))


def _preprocess_single_kernel(kernel: LoopKernel, is_entrypoint: bool) -> LoopKernel:
    from loopy.kernel import KernelState

    prepro_logger = ProcessLogger(logger, "%s: preprocess" % kernel.name)

    kernel = resolve_separate_arrays(kernel)

    if is_entrypoint:
        kernel = make_args_for_offsets_and_strides(kernel)
    else:
        # No need for offsets internally, we can pass arbitrary pointers.
        kernel = zero_offsets_and_strides(kernel)

    from loopy.check import check_identifiers_in_subst_rules
    check_identifiers_in_subst_rules(kernel)

    # {{{ check that there are no l.auto-tagged inames

    from loopy.kernel.data import AutoLocalInameTagBase
    for name, iname in kernel.inames.items():
        if (filter_iname_tags_by_type(iname.tags, AutoLocalInameTagBase)
                 and name in kernel.all_inames()):
            raise LoopyError("kernel with automatically-assigned "
                    "local axes passed to preprocessing")

    # }}}

    # Ordering restriction:
    # Type inference and reduction iname uniqueness don't handle substitutions.
    # Get them out of the way.

    check_for_writes_to_predicates(kernel)
    check_reduction_iname_uniqueness(kernel)

    # Ordering restriction:
    # add_axes_to_temporaries_for_ilp because reduction accumulators
    # need to be duplicated by this.

    kernel = realize_ilp(kernel)

    kernel = find_temporary_address_space(kernel)

    # check for atomic loads, much easier to do here now that the dependencies
    # have been established
    kernel = check_atomic_loads(kernel)

    kernel = kernel.target.preprocess(kernel)

    kernel = kernel.copy(
            state=KernelState.PREPROCESSED)

    prepro_logger.done()

    return kernel


@memoize_on_disk
def preprocess_program(t_unit: TranslationUnit) -> TranslationUnit:

    from loopy.kernel import KernelState
    if t_unit.state >= KernelState.PREPROCESSED:
        return t_unit

    if len([clbl for clbl in t_unit.callables_table.values() if
            isinstance(clbl, CallableKernel)]) == 1:
        t_unit = t_unit.with_entrypoints(",".join(clbl.name for clbl in
            t_unit.callables_table.values() if isinstance(clbl,
                CallableKernel)))

    if not t_unit.entrypoints:
        raise LoopyError("Translation unit did not receive any entrypoints")

    from loopy.translation_unit import resolve_callables
    t_unit = resolve_callables(t_unit)

    t_unit = filter_reachable_callables(t_unit)

    t_unit = infer_unknown_types(t_unit, expect_completion=False)

    from loopy.transform.subst import expand_subst
    t_unit = expand_subst(t_unit)

    from loopy.kernel.creation import apply_single_writer_dependency_heuristic
    t_unit = apply_single_writer_dependency_heuristic(t_unit)

    # Ordering restrictions:
    #
    # - realize_reduction must happen after type inference because it needs
    #   to be able to determine the types of the reduced expressions.
    #
    # - realize_reduction must happen after default dependencies are added
    #   because it manipulates the depends_on field, which could prevent
    #   defaults from being applied.

    from loopy.transform.realize_reduction import realize_reduction
    t_unit = realize_reduction(t_unit, unknown_types_ok=False)

    # {{{ preprocess callable kernels

    # Callable editing restrictions:
    #
    # - should not edit callables_table in :meth:`preprocess_single_kernel`
    #   as we are iterating over it.[1]
    #
    # [1] https://docs.python.org/3/library/stdtypes.html#dictionary-view-objects

    new_callables = {}
    for func_id, in_knl_callable in t_unit.callables_table.items():
        if isinstance(in_knl_callable, CallableKernel):
            new_subkernel = _preprocess_single_kernel(
                    in_knl_callable.subkernel,
                    is_entrypoint=func_id in t_unit.entrypoints)
            in_knl_callable = in_knl_callable.copy(
                    subkernel=new_subkernel)
        elif isinstance(in_knl_callable, ScalarCallable):
            pass
        else:
            raise NotImplementedError("Unknown callable type %s." % (
                type(in_knl_callable).__name__))

        new_callables[func_id] = in_knl_callable

    t_unit = t_unit.copy(callables_table=constantdict(new_callables))

    # }}}

    # infer arg descrs of the callables
    t_unit = infer_arg_descr(t_unit)

    # Ordering restriction:
    # callees with gbarrier in them must be inlined after inferrring arg_descr.
    return inline_kernels_with_gbarriers(t_unit)

    # {{{ prepare for caching

    # PicklableDtype instances for example need to know the target they're working
    # towards in order to pickle and unpickle them. This is the first pass that
    # uses caching, so we need to be ready to pickle. This means propagating
    # this target information.

    # }}}


# FIXME: Do we add a deprecation warning?
preprocess_kernel = preprocess_program


# vim: foldmethod=marker
