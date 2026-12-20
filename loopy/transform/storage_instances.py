"""Explicit storage instances.

.. currentmodule:: loopy

.. autofunction:: make_storage_instances_explicit

.. currentmodule:: loopy.transform.storage_instances

.. autofunction:: instance_axis_name
.. autofunction:: current_hw_index_exprs
"""

from __future__ import annotations


__copyright__ = "Copyright (C) 2026 University of Illinois Board of Trustees"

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

from typing import TYPE_CHECKING, cast

from typing_extensions import override

import namedisl as nisl
import pymbolic.primitives as p
from namedisl import DimType

from loopy.diagnostic import LoopyError
from loopy.symbolic import IdentityMapper


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from pymbolic.typing import ArithmeticExpression, Expression

    from loopy.kernel import LoopKernel
    from loopy.kernel.data import TemporaryVariable
    from loopy.translation_unit import CallablesTable, TranslationUnit


def instance_axis_name(is_local: bool, axis: int) -> str:
    """The name of the logical axis that
    :func:`loopy.make_storage_instances_explicit` introduces for hardware
    axis *axis* (a group axis, or a local axis if *is_local*)."""
    return f"_lpy_inst_{'l' if is_local else 'g'}{axis}"


def current_hw_index_exprs(
            kernel: LoopKernel, insn_inames: frozenset[str],
            num_group_axes: int, num_local_axes: int,
        ) -> tuple[tuple[ArithmeticExpression, ...],
                   tuple[ArithmeticExpression, ...]]:
    """Return expressions for the current zero-based group and local
    hardware IDs, as seen by an instruction within *insn_inames*.

    Where the instruction lies within an iname tagged with the hardware
    axis, the ID is expressed in terms of that iname, normalized by the base
    that code generation uses for it (see
    :func:`loopy.kernel.tools.get_hw_axis_base_for_codegen`). Otherwise
    (the instruction is executed redundantly along that axis), a
    :class:`~loopy.symbolic.GroupHardwareAxisIndex` or
    :class:`~loopy.symbolic.LocalHardwareAxisIndex` is used.
    """
    from loopy.kernel.data import GroupInameTag, LocalInameTag
    from loopy.kernel.tools import get_hw_axis_base_for_codegen
    from loopy.symbolic import (
        GroupHardwareAxisIndex,
        LocalHardwareAxisIndex,
        pw_aff_to_expr,
    )

    group: list[ArithmeticExpression | None] = [None]*num_group_axes
    local: list[ArithmeticExpression | None] = [None]*num_local_axes

    for iname in sorted(insn_inames):
        tags = kernel.iname_tags_of_type(iname, (GroupInameTag, LocalInameTag))
        if not tags:
            continue
        tag, = tags
        target = group if isinstance(tag, GroupInameTag) else local
        if tag.axis >= len(target):
            continue
        base = pw_aff_to_expr(
                get_hw_axis_base_for_codegen(kernel, iname).as_pw_aff())
        expr: ArithmeticExpression = p.Variable(iname)
        if not (isinstance(base, int) and base == 0):
            expr = expr - base
        target[tag.axis] = expr

    return (
            tuple(GroupHardwareAxisIndex(k) if e is None else e
                  for k, e in enumerate(group)),
            tuple(LocalHardwareAxisIndex(k) if e is None else e
                  for k, e in enumerate(local)))


class _InstanceIndexInserter(IdentityMapper[[]]):
    def __init__(self, var_to_extra_index: Mapping[
                str, tuple[ArithmeticExpression, ...]]) -> None:
        super().__init__()
        self.var_to_extra_index = var_to_extra_index

    @override
    def map_subscript(self, expr: p.Subscript, /) -> Expression:
        agg = expr.aggregate
        if (isinstance(agg, p.Variable)
                and agg.name in self.var_to_extra_index):
            extra = self.var_to_extra_index[agg.name]
            return type(expr)(agg, extra + tuple(
                self.rec(idx) for idx in expr.index_tuple))
        return super().map_subscript(expr)

    @override
    def map_variable(self, expr: p.Variable, /) -> Expression:
        extra = self.var_to_extra_index.get(expr.name)
        if extra:
            # an unsubscripted reference to a zero-dimensional temporary
            return p.Subscript(expr, extra)
        return expr

    @override
    def map_tagged_variable(self, expr, /) -> Expression:
        extra = self.var_to_extra_index.get(expr.name)
        if extra:
            return p.Subscript(expr, extra)
        return expr


def _instance_shape(names: Sequence[str],
                    sizes: Sequence[ArithmeticExpression]) -> nisl.Set:
    from loopy.kernel.shape import ShapeConversionError, make_shape_from_extents
    try:
        return make_shape_from_extents(sizes, names)
    except ShapeConversionError:
        # Grid size not quasi-affine: only state nonnegativity.
        result = nisl.Set.universe(nisl.Space.from_names(param=(),
                                                         out=tuple(names)))
        v = result.var_pw_affs
        for name in names:
            result = result & v[name].ge_set(0)
        return result


def _instanced_temporary(
            tv: TemporaryVariable,
            group_names: Sequence[str], local_names: Sequence[str],
            inst_shape: nisl.Set, is_local_memory: bool,
        ) -> TemporaryVariable:
    from loopy.kernel.array_value import Array
    from loopy.kernel.layout import (
        HardwareAxisMapping,
        HardwareInstance,
        InstanceScope,
        _projection,
        make_instanced_layout,
    )
    from loopy.kernel.shape import canonicalize_shape

    array = tv.array
    assert array.layout is not None
    old_names = array.axis_names
    old_shape = cast("nisl.Set", array.shape)

    inst_names = (*group_names, *local_names)
    clash = set(inst_names) & set(old_names)
    if clash:
        raise LoopyError(f"temporary '{tv.name}': axis names {sorted(clash)} "
                         "are reserved for storage instance axes")

    new_names = (*inst_names, *old_names)

    # Cartesian product of the instance domain and the old shape.
    params = sorted(inst_shape.space.param_names | old_shape.space.param_names)
    inst_part = nisl.align_obj(inst_shape.add_dims(DimType.out, old_names),
                               nisl.Space.from_names(param=params, out=new_names))
    old_part = nisl.align_obj(old_shape.add_dims(DimType.out, inst_names),
                              nisl.Space.from_names(param=params, out=new_names))
    new_shape = canonicalize_shape(inst_part & old_part, new_names)

    def mappings(names: Sequence[str]) -> tuple[HardwareAxisMapping, ...]:
        return tuple(
                HardwareAxisMapping(k, _projection(name, new_names))
                for k, name in enumerate(names))

    if is_local_memory:
        inst = HardwareInstance(InstanceScope.WORKGROUP,
                                group_mappings=mappings(group_names))
    else:
        inst = HardwareInstance(InstanceScope.WORK_ITEM,
                                group_mappings=mappings(group_names),
                                local_mappings=mappings(local_names))

    from typing import Any
    layout = make_instanced_layout((inst,),
                                   cast("Any", array.layout)
                                   ).align_to_shape(new_shape)
    new_array = Array(shape=new_shape, axis_order=new_names, layout=layout)
    new_array.validate(tv.name)
    return tv.copy(array=new_array, layout_request=None)


def _make_storage_instances_explicit_for_kernel(
            kernel: LoopKernel, callables_table: CallablesTable
        ) -> LoopKernel:
    from loopy.kernel.data import AddressSpace
    from loopy.kernel.layout import InstancedLayout

    if kernel.storage_instances_explicit:
        return kernel

    to_convert: dict[str, bool] = {}
    for name, tv in kernel.temporary_variables.items():
        if tv.address_space not in (AddressSpace.LOCAL, AddressSpace.PRIVATE):
            continue
        if not tv.array.is_resolved:
            raise LoopyError(f"temporary '{name}': shape and layout must be "
                             "resolved before storage instances are made "
                             "explicit")
        if isinstance(tv.array.layout, InstancedLayout):
            # already explicit (e.g. constructed so by the user)
            continue
        if tv.is_image:
            raise LoopyError(f"temporary '{name}': images have no storage "
                             "instances")
        to_convert[name] = tv.address_space == AddressSpace.LOCAL

    if not to_convert:
        return kernel.copy(storage_instances_explicit=True)

    gsize, lsize = kernel.get_grid_size_upper_bounds_as_exprs(callables_table)
    group_names = tuple(instance_axis_name(False, k) for k in range(len(gsize)))
    local_names = tuple(instance_axis_name(True, k) for k in range(len(lsize)))

    group_shape = _instance_shape(group_names, gsize)
    item_shape = _instance_shape((*group_names, *local_names), (*gsize, *lsize))

    new_temps = dict(kernel.temporary_variables)
    for name, is_local_memory in to_convert.items():
        new_temps[name] = _instanced_temporary(
                kernel.temporary_variables[name],
                group_names, () if is_local_memory else local_names,
                group_shape if is_local_memory else item_shape,
                is_local_memory)

    new_insns = []
    for insn in kernel.instructions:
        gids, lids = current_hw_index_exprs(
                kernel, kernel.insn_inames(insn), len(gsize), len(lsize))
        var_to_extra = {
                name: gids if is_local_memory else gids + lids
                for name, is_local_memory in to_convert.items()}
        inserter = _InstanceIndexInserter(var_to_extra)
        new_insns.append(insn.with_transformed_expressions(inserter))

    return kernel.copy(
            temporary_variables=new_temps,
            instructions=new_insns,
            storage_instances_explicit=True)


def make_storage_instances_explicit(t_unit: TranslationUnit) -> TranslationUnit:
    """Make the storage instance owning each value of every local and private
    temporary an explicit, addressable logical coordinate.

    For each temporary in :attr:`~loopy.AddressSpace.LOCAL` (resp.
    :attr:`~loopy.AddressSpace.PRIVATE`) address space with logical shape
    *S* and layout *f*, the new logical shape is ``G x S`` (resp.
    ``G x L x S``), where *G* and *L* are the group and local grid domains
    of the kernel, with axes named by :func:`instance_axis_name`. The new
    layout is an :class:`~loopy.kernel.layout.InstancedLayout` wrapping *f*
    with a :class:`~loopy.kernel.layout.HardwareInstance` of
    :attr:`~loopy.kernel.layout.InstanceScope.WORKGROUP` (resp.
    :attr:`~loopy.kernel.layout.InstanceScope.WORK_ITEM`) scope. Every access
    ``A[i...]`` becomes ``A[g..., i...]`` (resp. ``A[g..., l..., i...]``),
    where the instance indices are the *current* hardware IDs (see
    :func:`current_hw_index_exprs`). Per-instance allocation is that of *f*.

    Global temporaries and arguments are unchanged. Temporaries whose layout
    already is an :class:`~loopy.kernel.layout.InstancedLayout` are left
    alone. Completion is recorded in
    :attr:`loopy.LoopKernel.storage_instances_explicit`; the transform is
    idempotent.

    Must be applied once address spaces of temporaries and iname tags are
    final. Code generation applies it after linearization.

    .. note::

        Sequential storage instances
        (:class:`~loopy.kernel.layout.SequentialInstance`) are not produced
        yet.
    """
    from constantdict import constantdict

    from loopy.kernel.function_interface import CallableKernel

    new_callables = {}
    changed = False
    for func_id, clbl in t_unit.callables_table.items():
        if isinstance(clbl, CallableKernel):
            knl = _make_storage_instances_explicit_for_kernel(
                    clbl.subkernel, t_unit.callables_table)
            if knl is not clbl.subkernel:
                changed = True
                clbl = clbl.copy(subkernel=knl)
        new_callables[func_id] = clbl

    if not changed:
        return t_unit
    return t_unit.copy(callables_table=constantdict(new_callables))

# vim: foldmethod=marker
