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


from typing import TYPE_CHECKING, Any, cast

import namedisl as nisl
from namedisl import DimType
from pymbolic.mapper.stringifier import PREC_NONE
from pytools import fset_union

from loopy.codegen.control import build_loop_nest
from loopy.codegen.result import CodeGenerationResult, merge_codegen_results
from loopy.diagnostic import LoopyError, warn
from loopy.symbolic import flatten


if TYPE_CHECKING:
    from collections.abc import Sequence

    from loopy.codegen import CodeGenerationState
    from loopy.kernel import LoopKernel
    from loopy.schedule import EnterLoop
    from loopy.typing import InameStr


# {{{ conditional-reducing slab decomposition

def get_slab_decomposition(
            kernel: LoopKernel,
            iname: InameStr
        ) -> Sequence[tuple[str, nisl.Set]]:
    iname_domain = kernel.get_inames_domain(iname)

    if iname_domain.is_empty():
        return ()

    v = iname_domain.var_pw_affs

    lower_incr, upper_incr = kernel.iname_slab_increments.get(iname, (0, 0))
    lower_bulk_bound = None
    upper_bulk_bound = None

    if lower_incr or upper_incr:
        bounds = kernel.get_iname_bounds(iname)

        if lower_incr:
            assert lower_incr > 0
            lower_slab = ("initial",
                v[iname].where("<", bounds.lower_bound_pw_aff + lower_incr))

            lower_bulk_bound = \
                v[iname].where(">=", bounds.lower_bound_pw_aff + lower_incr)
        else:
            lower_slab = None

        if upper_incr:
            assert upper_incr > 0
            upper_bset = v[iname].where(">", bounds.upper_bound_pw_aff-upper_incr)
            if lower_slab is not None:
                # Ensure that this slab is actually distinct from the
                # lower one, if it exists.
                _, lower_bset = lower_slab
                upper_bset = upper_bset - lower_bset
            upper_slab = ("final", upper_bset)
            upper_bulk_bound = \
                v[iname].where("<=", bounds.upper_bound_pw_aff - upper_incr)
        else:
            upper_slab = None

        slabs: list[tuple[str, nisl.Set]] = []

        bulk_slab = iname_domain.universe_like_me()
        if lower_bulk_bound is not None:
            bulk_slab = bulk_slab & lower_bulk_bound
        if upper_bulk_bound is not None:
            bulk_slab = bulk_slab & upper_bulk_bound

        slabs.append(("bulk", bulk_slab))
        if lower_slab:
            slabs.append(lower_slab)
        if upper_slab:
            slabs.append(upper_slab)

        return slabs

    else:
        return [("bulk", iname_domain.universe_like_me())]

# }}}


# {{{ unrolled loops

def generate_unroll_by_length(
        codegen_state: CodeGenerationState,
        sched_index: int,
        iname: InameStr,
) -> CodeGenerationResult[Any] | None:
    from loopy.codegen.bounds import get_usable_inames_for_conditional
    from loopy.codegen.control import generate_code_for_sched_index
    from loopy.codegen.result import wrap_in_if
    from loopy.kernel.data import InameImplementationTag
    from loopy.schedule import EnterLoop, gather_schedule_block
    from loopy.symbolic import set_to_cond_expr

    kernel = codegen_state.kernel
    assert kernel.linearization is not None
    block, _ = gather_schedule_block(kernel.linearization, sched_index)
    if (not codegen_state.is_generating_device_code
            or EnterLoop(iname) not in block
            or kernel.iname_tags_of_type(iname, InameImplementationTag)):
        return None

    # The implemented domain supplies the bounds on enclosing loops, even
    # when they are parameters of a separate domain for the inner loop.
    usable = get_usable_inames_for_conditional(
            kernel, sched_index, codegen_state.codegen_cache_manager)
    context = codegen_state.implemented_domain
    domain = kernel.get_inames_domain(iname) & context
    outer = domain.space.set_names - {iname}
    # A temporary used as a parameter may be assigned inside the block.
    if (not outer <= usable or domain.is_empty()
            or domain.space.param_names & kernel.temporary_variables.keys()):
        return None

    domain = domain.move_dims(outer, DimType.param)
    if not domain.is_bounded():
        return None

    first = domain.dim_min(iname)
    last = domain.dim_max(iname)
    index = domain.var_pw_affs[iname]
    if not domain.equals(index.where(">=", first) & index.where("<=", last)):
        return None

    length = last - first + 1
    longest = length.as_isl().max_val()
    if not longest.is_int():
        return None

    first = first.move_dims(outer, DimType.in_)
    length = length.move_dims(outer, DimType.in_)
    result: list[CodeGenerationResult[Any]] = []
    # Include the complement so that initialization and stores around an
    # empty inner loop still run.
    for n in range(longest.to_python()+1):
        case = length.where("==", n) if n else context - length.aggregate_domain()
        if case.is_empty():
            continue

        bounds = codegen_state.unroll_bounds.set(iname, (first, n))
        branch = codegen_state.intersect(case).copy(unroll_bounds=bounds)
        inner = generate_code_for_sched_index(branch, sched_index)
        assert inner is not None
        conditions = [] if context <= case else [set_to_cond_expr(case.gist(context))]
        result.append(wrap_in_if(codegen_state, conditions, inner))

    return merge_codegen_results(codegen_state, result)


def generate_unroll_loop(
    codegen_state: CodeGenerationState,
    sched_index: int
):
    kernel = codegen_state.kernel

    assert kernel.linearization is not None
    sched_item = kernel.linearization[sched_index]
    from loopy.schedule import EnterLoop
    assert isinstance(sched_item, EnterLoop)
    iname = sched_item.iname

    bounds = kernel.get_iname_bounds(iname, constants_only=True)

    from loopy.isl_helpers import static_max_of_pw_aff, static_value_of_pw_aff
    from loopy.symbolic import pw_aff_to_expr

    length_aff = static_max_of_pw_aff(bounds.size, constants_only=True).as_pw_aff()

    if not length_aff.is_constant():
        raise LoopyError(
                "length of unrolled loop '%s' is not a constant, "
                "cannot unroll")

    length = int(pw_aff_to_expr(length_aff))

    try:
        lower_bound_aff = static_value_of_pw_aff(
                bounds.lower_bound_pw_aff.coalesce(),
                constants_only=False)
    except Exception as e:
        raise type(e)("while finding lower bound of '%s': " % iname) from None

    return unroll_loop_body(codegen_state, sched_index, iname,
                            lower_bound_aff.as_pw_aff(), length)


def unroll_loop_body(
        codegen_state: CodeGenerationState, sched_index: int,
        iname: InameStr, first: nisl.PwAff, length: int,
) -> CodeGenerationResult[Any]:
    result = []
    for i in range(length):
        new_codegen_state = codegen_state.fix(iname, first + i)
        result.append(
                build_loop_nest(new_codegen_state, sched_index+1))

    return merge_codegen_results(codegen_state, result)

# }}}


# {{{ vectorized loops

def generate_vectorize_loop(
    codegen_state: CodeGenerationState,
    sched_index: int,
):
    kernel = codegen_state.kernel

    assert kernel.linearization is not None
    sched_item = kernel.linearization[sched_index]
    from loopy.schedule import EnterLoop
    assert isinstance(sched_item, EnterLoop)
    iname = sched_item.iname

    bounds = kernel.get_iname_bounds(iname, constants_only=True)

    from loopy.isl_helpers import static_max_of_pw_aff, static_value_of_pw_aff
    from loopy.symbolic import pw_aff_to_expr

    length_aff = static_max_of_pw_aff(bounds.size, constants_only=True).as_pw_aff()

    if not length_aff.is_constant():
        warn(kernel, "vec_upper_not_const",
                "upper bound for vectorized loop '%s' is not a constant, "
                "cannot vectorize--unrolling instead")
        return generate_unroll_loop(codegen_state, sched_index)

    length = int(pw_aff_to_expr(length_aff))

    try:
        lower_bound_aff = static_value_of_pw_aff(
                bounds.lower_bound_pw_aff.coalesce(),
                constants_only=False)
    except Exception as e:
        raise type(e)("while finding lower bound of '%s': " % iname) from None

    if not lower_bound_aff.plain_is_zero():
        warn(kernel, "vec_lower_not_0",
                "lower bound for vectorized loop '%s' is not zero, "
                "cannot vectorize--unrolling instead")
        return generate_unroll_loop(codegen_state, sched_index)

    # {{{ 'implement' vectorization bounds

    domain = kernel.get_inames_domain(iname)

    iname_pw_aff = domain.var_pw_affs[iname]
    slab = (
        iname_pw_aff.where(">=", (lower_bound_aff).as_pw_aff())
        &
        iname_pw_aff.where("<", (lower_bound_aff+length).as_pw_aff())
    )

    codegen_state = codegen_state.intersect(slab)

    # }}}

    from loopy.codegen import VectorizationInfo
    new_codegen_state = codegen_state.copy(
            vectorization_info=VectorizationInfo(
                iname=iname,
                length=length,
                ))

    return build_loop_nest(new_codegen_state, sched_index+1)

# }}}


def intersect_kernel_with_slab(kernel: LoopKernel, slab: nisl.Set, iname: InameStr):
    from loopy.kernel.tools import DomainChanger

    domch = DomainChanger(kernel, (iname,))
    orig_domain = domch.domain

    # Anything that's a set iname in slab but a param in the original
    # domain should be made a param.
    slab = slab.move_dims(
        orig_domain.space.param_names & slab.space.set_names,
        DimType.param)

    return domch.get_kernel_with(orig_domain & slab)


# {{{ hw-parallel loop

def set_up_hw_parallel_loops(
        codegen_state: CodeGenerationState, schedule_index: int,
        next_func,
        hw_inames_left: Sequence[InameStr] | None = None) -> CodeGenerationResult[Any]:
    kernel = codegen_state.kernel

    assert kernel.linearization is not None

    from loopy.kernel.data import (
        GroupInameTag,
        HardwareConcurrentTag,
        InameImplementationTag,
        LocalInameTag,
        UniqueInameTag,
        VectorizeTag,
    )
    from loopy.schedule import get_insn_ids_for_block_at
    insn_ids_for_block = get_insn_ids_for_block_at(kernel.linearization,
                                                   schedule_index)

    if hw_inames_left is None:
        all_inames_by_insns: set[InameStr] = set()
        for insn_id in insn_ids_for_block:
            all_inames_by_insns |= kernel.insn_inames(insn_id)

        hw_inames_left = [iname for iname in all_inames_by_insns
                if kernel.iname_tags_of_type(iname, HardwareConcurrentTag)
                and not kernel.iname_tags_of_type(iname, VectorizeTag)]

    if not hw_inames_left:
        return next_func(codegen_state)

    global_size, local_size = kernel.get_grid_sizes_for_insn_ids(
            insn_ids_for_block, codegen_state.callables_table, return_dict=True)

    hw_inames_left = list(hw_inames_left)
    iname = hw_inames_left.pop()

    from loopy.symbolic import GroupHardwareAxisIndex, LocalHardwareAxisIndex

    tag, = kernel.iname_tags_of_type(iname, UniqueInameTag, max_num=1, min_num=1)

    if isinstance(tag, GroupInameTag):
        hw_axis_expr = GroupHardwareAxisIndex(tag.axis)
    elif isinstance(tag, LocalInameTag):
        hw_axis_expr = LocalHardwareAxisIndex(tag.axis)
    else:
        raise RuntimeError("unexpected hw tag type")

    inames_in_subkernel = fset_union(
        kernel.id_to_insn[insn_id].within_inames
         for insn_id in insn_ids_for_block)
    other_inames_with_same_tag = [
        other_iname for other_iname in inames_in_subkernel
        if (kernel.iname_tags_of_type(other_iname, UniqueInameTag)
            and other_iname != iname
            and any(tag_.key == tag.key
                    for tag_ in kernel.iname_tags_of_type(
                        other_iname, InameImplementationTag)))]

    # {{{ 'implement' hardware axis boundaries

    if isinstance(tag, LocalInameTag):
        hw_axis_size = local_size[tag.axis]
    elif isinstance(tag, GroupInameTag):
        hw_axis_size = global_size[tag.axis]
    else:
        raise RuntimeError("unknown hardware parallel tag")

    result = []

    domain = kernel.get_inames_domain(iname)

    # It's ok to find a bound that's too "loose". The conditional
    # generators will mop up after us.
    from loopy.kernel.tools import get_hw_axis_base_for_codegen
    lower_bound = get_hw_axis_base_for_codegen(kernel, iname).as_pw_aff()

    # These bounds are 'implemented' by the hardware. Make sure
    # that the downstream conditional generators realize that.
    v = domain.var_pw_affs
    codegen_state = codegen_state.intersect(
        v[iname].where(">=", lower_bound)
        & v[iname].where("<", lower_bound+hw_axis_size)
        )

    from loopy.symbolic import pw_aff_to_expr
    hw_axis_expr = flatten(hw_axis_expr + pw_aff_to_expr(lower_bound))

    # }}}

    slabs = get_slab_decomposition(kernel, iname)

    if other_inames_with_same_tag and len(slabs) > 1:
        raise RuntimeError("cannot do slab decomposition on inames that share "
                "a tag with other inames")

    result = []

    for slab_name, slab in slabs:
        if len(slabs) > 1:
            result.append(
                    codegen_state.ast_builder.emit_comment(
                        f"{slab_name} slab for '{iname}'"))

        # Have the conditional infrastructure generate the
        # slabbing conditionals.
        slabbed_kernel = intersect_kernel_with_slab(kernel, slab, iname)
        new_codegen_state = (codegen_state
                .copy_and_assign(iname, hw_axis_expr)
                .copy(kernel=slabbed_kernel))

        inner = set_up_hw_parallel_loops(
                new_codegen_state, schedule_index, next_func,
                hw_inames_left)

        result.append(inner)

    return merge_codegen_results(codegen_state, result)

# }}}


# {{{ sequential loop

def generate_sequential_loop_dim_code(
            codegen_state: CodeGenerationState,
            sched_index: int,
            hints: Sequence[str]):
    kernel = codegen_state.kernel

    ecm = codegen_state.expression_to_code_mapper

    assert kernel.linearization is not None

    loop_iname = cast("EnterLoop", kernel.linearization[sched_index]).iname

    slabs = get_slab_decomposition(kernel, loop_iname)

    from loopy.codegen.bounds import get_usable_inames_for_conditional

    # Note: this does not include loop_iname itself!
    usable_inames = get_usable_inames_for_conditional(kernel, sched_index,
            codegen_state.codegen_cache_manager)

    domain = kernel.get_inames_domain(loop_iname)

    result = []

    for slab_name, slab in slabs:
        cmt = f"{slab_name} slab for '{loop_iname}'"
        if len(slabs) == 1:
            cmt = None

        # {{{ find bounds

        dom_and_slab = domain & slab & kernel.assumptions

        # move inames that are usable into parameters
        moved_inames = sorted(dom_and_slab.space.set_names & usable_inames)
        dom_and_slab = dom_and_slab.move_dims(moved_inames, DimType.param)

        impl_moved = codegen_state.implemented_domain.move_dims(
            moved_inames, DimType.param)

        lbound = (
                dom_and_slab.dim_min(loop_iname, cache=kernel.isl_cache)
                .gist(kernel.assumptions)
                .gist(impl_moved)
                .coalesce()
                .move_dims(moved_inames, DimType.in_))
        ubound = (
            dom_and_slab.dim_max(loop_iname, cache=kernel.isl_cache)
            .gist(kernel.assumptions)
            .gist(impl_moved)
            .coalesce()
            .move_dims(moved_inames, DimType.in_)
        )

        # }}}

        # {{{ find implemented loop, build inner code

        from loopy.symbolic import pw_aff_to_pw_aff_implemented_by_expr
        impl_lbound = pw_aff_to_pw_aff_implemented_by_expr(lbound)
        impl_ubound = pw_aff_to_pw_aff_implemented_by_expr(ubound)

        # impl_loop may be overapproximated
        iname_pwaff = domain.var_pw_affs[loop_iname]
        impl_loop = (
            iname_pwaff.where(">=", impl_lbound)
            &
            iname_pwaff.where("<=", impl_ubound))

        new_codegen_state = (
                codegen_state
                .intersect(impl_loop)
                .copy(kernel=intersect_kernel_with_slab(
                    kernel, slab, loop_iname)))

        inner = build_loop_nest(new_codegen_state, sched_index+1)

        # }}}

        if cmt is not None:
            result.append(codegen_state.ast_builder.emit_comment(cmt))

        astb = codegen_state.ast_builder

        from loopy.symbolic import pw_aff_to_expr

        if impl_ubound.equals(impl_lbound):
            # single-trip, generate just a variable assignment, not a loop
            inner = merge_codegen_results(codegen_state, [
                astb.emit_initializer(
                    codegen_state,
                    kernel.index_dtype, loop_iname,
                    ecm(pw_aff_to_expr(lbound), PREC_NONE, "i"),
                    is_const=True),
                astb.emit_blank_line(),
                inner,
                ])
            result.append(
                    inner.with_new_ast(
                        codegen_state,
                        astb.ast_block_scope_class(
                            inner.current_ast(codegen_state))))

        else:
            inner_ast = inner.current_ast(codegen_state)

            from loopy.isl_helpers import simplify_pw_aff

            result.append(
                inner.with_new_ast(
                    codegen_state,
                    astb.emit_sequential_loop(
                        codegen_state, loop_iname, kernel.index_dtype,
                        pw_aff_to_expr(simplify_pw_aff(lbound, kernel.assumptions)),
                        pw_aff_to_expr(simplify_pw_aff(ubound, kernel.assumptions)),
                        inner_ast, hints)))

    return merge_codegen_results(codegen_state, result)

# }}}

# vim: foldmethod=marker
