"""Schedule-aware liveness of temporaries, and storage persistence across
generated subkernels.

See :ref:`subkernel-liveness` in the documentation for the invariants this
module provides.

.. autofunction:: get_storage_kind
.. autofunction:: is_loopy_owned
.. autofunction:: storage_root

.. autoclass:: InstructionLivenessResult
.. autoclass:: LivenessResult
.. autoclass:: LivenessAnalysis

.. autofunction:: get_reaching_definitions
.. autofunction:: get_temporaries_live_across_subkernel_boundaries
.. autofunction:: is_live_across_subkernel_boundary

.. autoclass:: TemporaryLiveRange
.. autofunction:: get_global_temporary_live_ranges
"""
from __future__ import annotations


__copyright__ = """
Copyright (C) 2016 Matt Wala
Copyright (C) 2026 University of Illinois Board of Trustees
"""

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
from collections import UserDict
from dataclasses import dataclass
from typing import TYPE_CHECKING, final

from pytools import memoize_method, memoize_on_first_arg

from loopy.diagnostic import LoopyError
from loopy.kernel.layout import StorageKind
from loopy.schedule import (
    Barrier,
    CallKernel,
    EnterLoop,
    LeaveLoop,
    ReturnFromKernel,
    RunInstruction,
)
from loopy.schedule.tools import get_block_boundaries
from loopy.typing import not_none


if TYPE_CHECKING:
    from collections.abc import Mapping

    from loopy.kernel import LoopKernel
    from loopy.kernel.data import ArrayArg, TemporaryVariable


logger = logging.getLogger(__name__)


# {{{ storage classification

def get_storage_kind(var: TemporaryVariable | ArrayArg) -> StorageKind:
    """Return the :class:`~loopy.kernel.layout.StorageKind` of *var*.

    If the layout of *var* carries a
    :class:`~loopy.kernel.layout.InstancedLayout` with a hardware instance
    (i.e. storage instances have been made explicit), the kind is derived
    from the layout. Otherwise (the transitional state), it is derived from
    the :attr:`~loopy.TemporaryVariable.address_space` request:
    ``GLOBAL`` gives :attr:`~loopy.kernel.layout.StorageKind.GLOBAL_BUFFER`,
    or :attr:`~loopy.kernel.layout.StorageKind.CONSTANT_BUFFER` for a
    temporary with an initializer; ``LOCAL`` gives
    :attr:`~loopy.kernel.layout.StorageKind.LOCAL_MEMORY`; ``PRIVATE``
    gives :attr:`~loopy.kernel.layout.StorageKind.PRIVATE_MEMORY`.

    For arguments, the kind of the argument (including the constant-storage
    request) is returned.
    """
    from loopy.kernel.data import AddressSpace, TemporaryVariable
    from loopy.kernel.layout import InstancedLayout, layout_find
    from loopy.typing import auto

    if not isinstance(var, TemporaryVariable):
        return var.storage_kind

    layout = var.array.layout
    if layout is not auto:
        inst = layout_find(layout, InstancedLayout)
        if inst is not None and inst.hardware_instance is not None:
            return var.array.storage_kind
        if var.array.storage_kind == StorageKind.IMAGE:
            return StorageKind.IMAGE

    aspace = var.address_space
    if aspace == AddressSpace.GLOBAL:
        if var.initializer is not None:
            return StorageKind.CONSTANT_BUFFER
        return StorageKind.GLOBAL_BUFFER
    elif aspace == AddressSpace.LOCAL:
        return StorageKind.LOCAL_MEMORY
    elif aspace == AddressSpace.PRIVATE:
        return StorageKind.PRIVATE_MEMORY
    else:
        raise LoopyError(f"temporary '{var.name}': storage kind is not yet "
                         f"known (address space is '{aspace}'); it is "
                         "only available after address space inference")


def is_loopy_owned(kernel: LoopKernel, name: str) -> bool:
    """Return *True* if the storage named *name* is created and released by
    Loopy (i.e. it is a temporary), *False* if it is externally owned (an
    argument)."""
    return name in kernel.temporary_variables


def storage_root(kernel: LoopKernel, name: str) -> str:
    """Return the name of the physical storage object backing temporary
    *name*: its :attr:`~loopy.TemporaryVariable.base_storage` if it has one,
    else *name* itself."""
    tv = kernel.temporary_variables[name]
    return tv.base_storage if tv.base_storage is not None else name

# }}}


# {{{ liveness analysis

@dataclass
class InstructionLivenessResult:
    live_in: set[str]
    live_out: set[str]


class LivenessResult(UserDict[int, InstructionLivenessResult]):
    @classmethod
    def make_empty(cls, nscheditems: int):
        return cls((idx, InstructionLivenessResult(live_in=set(), live_out=set()))
                   for idx in range(nscheditems))


def _get_successor_relation(
        kernel: LoopKernel, assume_nonempty_loops: bool = False
        ) -> dict[int, set[int]]:
    linearization = not_none(kernel.linearization)
    successors: dict[int, set[int]] = {}
    block_bounds = get_block_boundaries(linearization)

    for idx, (item, next_item) in enumerate(zip(
            reversed(linearization),
            reversed([*linearization, None]), strict=False)):
        sched_idx = len(linearization) - idx - 1

        # Look at next_item
        if next_item is None:
            after: set[int] = set()
        elif isinstance(next_item, EnterLoop) and not assume_nonempty_loops:
            # Account for empty loop
            loop_end = block_bounds[sched_idx + 1]
            after = successors[loop_end] | {sched_idx + 1}
        elif isinstance(next_item, (EnterLoop, LeaveLoop, RunInstruction,
                CallKernel, ReturnFromKernel, Barrier)):
            after = {sched_idx + 1}
        else:
            raise LoopyError(
                f"unexpected type of schedule item: {type(next_item).__name__}")

        # Look at item
        if isinstance(item, LeaveLoop):
            # Account for loop
            loop_begin = block_bounds[sched_idx]
            after |= {loop_begin}
        elif not isinstance(item, (EnterLoop, RunInstruction,
                CallKernel, ReturnFromKernel, Barrier)):
            raise LoopyError(
                f"unexpected type of schedule item: {type(item).__name__}")

        successors[sched_idx] = after

    return successors


@final
class LivenessAnalysis:
    """Backward may-liveness of temporaries over the linearized schedule of
    *kernel*, at the granularity of schedule items.

    :arg assume_full_writes: If *False* (the default, as used by
        :func:`loopy.save_and_reload_temporaries`), a write to an array
        temporary counts as a use as well, because it may be partial,
        and only unpredicated writes kill liveness. If *True*, every
        unpredicated write is assumed to define the whole temporary (and
        does not count as a use), and loops are assumed to execute at least
        once, so that writes within loops define the temporary as well.
        This is optimistic for partial writes and empty loops and mirrors
        the per-subkernel "written before read" assumption of Loopy's
        definition checks.
    """

    def __init__(self, kernel: LoopKernel, assume_full_writes: bool = False):
        self.kernel = kernel
        self.linearization = not_none(kernel.linearization)
        self.assume_full_writes = assume_full_writes

    @memoize_method
    def get_successor_relation(self):
        return _get_successor_relation(
                self.kernel, assume_nonempty_loops=self.assume_full_writes)

    def get_gen_and_kill_sets(self):
        gen: dict[int, set[str]] = {
                idx: set() for idx in range(len(self.linearization))}
        kill: dict[int, set[str]] = {
                idx: set() for idx in range(len(self.linearization))}

        for sched_idx, sched_item in enumerate(self.linearization):
            if not isinstance(sched_item, RunInstruction):
                continue
            insn = self.kernel.id_to_insn[sched_item.insn_id]
            for var in insn.assignee_var_names():
                if var not in self.kernel.temporary_variables:
                    continue
                if not insn.predicates:
                    # Fully kills the liveness only when unconditional.
                    kill[sched_idx].add(var)
                if (not self.assume_full_writes
                        and len(self.kernel.temporary_variables[var].shape) > 0):
                    # For an array variable, all definitions generate a use as
                    # well, because the write could be a partial write,
                    # necessitating a reload of whatever is not written.
                    #
                    # We don't currently check if the write is a partial write
                    # or a full write. Instead, we analyze the access
                    # footprint later on to determine how much to reload/save.
                    gen[sched_idx].add(var)
            for var in insn.read_dependency_names():
                if var not in self.kernel.temporary_variables:
                    continue
                gen[sched_idx].add(var)

        return gen, kill

    @memoize_method
    def liveness(self) -> LivenessResult:
        logger.debug("running liveness analysis")
        successors = self.get_successor_relation()
        gen, kill = self.get_gen_and_kill_sets()

        lr = LivenessResult.make_empty(len(self.linearization))

        # Round-robin fixed point iteration, backward.
        changed = True
        while changed:
            changed = False
            for idx in range(len(self.linearization) - 1, -1, -1):
                live_out = lr[idx].live_out
                for succ in successors[idx]:
                    live_out.update(lr[succ].live_in)
                new_live_in = gen[idx] | (live_out - kill[idx])
                if new_live_in != lr[idx].live_in:
                    lr[idx].live_in = new_live_in
                    changed = True

        logger.debug("done running liveness analysis")

        return lr

    def print_liveness(self):
        print(75 * "-")
        print("LIVE IN:")
        for sched_idx in range(len(self.linearization)):
            print("{item}: {{{vars}}}".format(
                item=sched_idx,
                vars=", ".join(sorted(self[sched_idx].live_in))))
        print(75 * "-")
        print("LIVE OUT:")
        for sched_idx in range(len(self.linearization)):
            print("{item}: {{{vars}}}".format(
                item=sched_idx,
                vars=", ".join(sorted(self[sched_idx].live_out))))
        print(75 * "-")

    def __getitem__(self, sched_idx: int) -> InstructionLivenessResult:
        """
        :returns: A :class:`InstructionLivenessResult` associated with the
            schedule item at *sched_idx*.
        """
        return self.liveness()[sched_idx]

# }}}


# {{{ reaching definitions

@memoize_on_first_arg
def get_reaching_definitions(kernel: LoopKernel) -> Mapping[int, frozenset[str]]:
    """Return a mapping from each schedule index to the set of temporaries
    that may have been written (by any path, including loop back edges)
    before control reaches that schedule item."""
    lin = not_none(kernel.linearization)
    successors = _get_successor_relation(kernel)

    predecessors: dict[int, set[int]] = {idx: set() for idx in range(len(lin))}
    for idx, succs in successors.items():
        for succ in succs:
            predecessors[succ].add(idx)

    gen: dict[int, frozenset[str]] = {}
    for idx, item in enumerate(lin):
        if isinstance(item, RunInstruction):
            insn = kernel.id_to_insn[item.insn_id]
            gen[idx] = frozenset(
                    var for var in insn.assignee_var_names()
                    if var in kernel.temporary_variables)
        else:
            gen[idx] = frozenset()

    reach_in: dict[int, frozenset[str]] = {
            idx: frozenset() for idx in range(len(lin))}
    reach_out: dict[int, frozenset[str]] = dict(gen)

    changed = True
    while changed:
        changed = False
        for idx in range(len(lin)):
            new_in = frozenset().union(
                    *(reach_out[pred] for pred in predecessors[idx]))
            if new_in != reach_in[idx]:
                reach_in[idx] = new_in
                reach_out[idx] = gen[idx] | new_in
                changed = True

    return reach_in

# }}}


# {{{ live across subkernel boundaries

def _may_have_subkernel_boundaries(kernel: LoopKernel) -> bool:
    lin = not_none(kernel.linearization)
    ncalls = 0
    in_kernel = False
    for item in lin:
        if isinstance(item, CallKernel):
            ncalls += 1
            in_kernel = True
        elif isinstance(item, ReturnFromKernel):
            in_kernel = False
        elif isinstance(item, EnterLoop) and not in_kernel:
            # A host-side loop around a subkernel call: values may cross
            # the boundary between consecutive launches of one subkernel.
            return True
    return ncalls > 1


@memoize_on_first_arg
def get_temporaries_live_across_subkernel_boundaries(
        kernel: LoopKernel, assume_full_writes: bool = False
        ) -> frozenset[str]:
    """Return the names of temporaries whose values are live across the
    boundary between generated subkernels, i.e. the temporaries that, at the
    entry of some subkernel launch, may be read before being redefined
    *and* may have been written before that launch (in a previous subkernel,
    or in an earlier iteration of a host-side loop around the launch).

    Names are analyzed individually; storage shared through
    :attr:`~loopy.TemporaryVariable.base_storage` is not merged (see
    :func:`get_global_temporary_live_ranges` for storage-level ranges).

    :arg assume_full_writes: see :class:`LivenessAnalysis`.
    """
    if not _may_have_subkernel_boundaries(kernel):
        return frozenset()

    lin = not_none(kernel.linearization)
    liveness = LivenessAnalysis(kernel, assume_full_writes=assume_full_writes)
    reach_in = get_reaching_definitions(kernel)

    result: set[str] = set()
    for idx, item in enumerate(lin):
        if isinstance(item, CallKernel):
            result |= liveness[idx].live_in & reach_in[idx]

    return frozenset(result)


def is_live_across_subkernel_boundary(
        kernel: LoopKernel, name: str, assume_full_writes: bool = False
        ) -> bool:
    """Return *True* if the value of temporary *name* is live across the
    boundary between generated subkernels. See
    :func:`get_temporaries_live_across_subkernel_boundaries`."""
    return name in get_temporaries_live_across_subkernel_boundaries(
            kernel, assume_full_writes)

# }}}


# {{{ live ranges of host-allocated global temporaries

@dataclass(frozen=True)
class TemporaryLiveRange:
    """The schedule range during which a Loopy-owned global storage object
    must exist.

    .. attribute:: name

        The name of the storage object (a temporary without
        :attr:`~loopy.TemporaryVariable.base_storage`).

    .. attribute:: subkernels

        The names of the generated subkernels to which the storage is passed,
        in schedule order.

    .. attribute:: first_sched_index

        The schedule index of the :class:`~loopy.schedule.CallKernel` of the
        first subkernel in :attr:`subkernels`.

    .. attribute:: last_sched_index

        The schedule index of the :class:`~loopy.schedule.ReturnFromKernel`
        of the last subkernel in :attr:`subkernels`.

    .. attribute:: allocate_before_subkernel

        The name of the subkernel before whose launch the storage is
        allocated, or *None* if it is allocated at the start of the host
        program (because the first use is inside a host-side loop or a
        host-side conditional).

    .. attribute:: release_after_subkernel

        The name of the subkernel after whose launch the storage is
        released, or *None* if it is released at the end of the host
        program.

    .. attribute:: persistent

        *True* if the storage (or one of its aliases) holds a value that is
        live across a generated-subkernel boundary.
    """
    name: str
    subkernels: tuple[str, ...]
    first_sched_index: int
    last_sched_index: int
    allocate_before_subkernel: str | None
    release_after_subkernel: str | None
    persistent: bool


def _host_placeable_subkernels(kernel: LoopKernel) -> frozenset[str]:
    """Subkernels whose host-side launch code runs unconditionally exactly
    once per host program invocation: not inside a host-side loop and not
    under a host-side conditional."""
    from loopy.codegen.control import get_required_predicates

    lin = not_none(kernel.linearization)
    depth = 0
    in_kernel = False
    result: set[str] = set()
    for idx, item in enumerate(lin):
        if isinstance(item, CallKernel):
            in_kernel = True
            if depth == 0 and not get_required_predicates(kernel, idx):
                result.add(item.kernel_name)
        elif isinstance(item, ReturnFromKernel):
            in_kernel = False
        elif not in_kernel:
            if isinstance(item, EnterLoop):
                depth += 1
            elif isinstance(item, LeaveLoop):
                depth -= 1
    return frozenset(result)


@memoize_on_first_arg
def get_global_temporary_live_ranges(
        kernel: LoopKernel) -> Mapping[str, TemporaryLiveRange]:
    """Return a mapping from the name of each Loopy-owned storage object of
    storage kind :attr:`~loopy.kernel.layout.StorageKind.GLOBAL_BUFFER`
    that is used by at least one generated subkernel to its
    :class:`TemporaryLiveRange`. Unused global temporaries do not occur.
    """
    from loopy.schedule.tools import get_subkernel_arg_info

    lin = not_none(kernel.linearization)
    placeable = _host_placeable_subkernels(kernel)
    live_across = get_temporaries_live_across_subkernel_boundaries(kernel)

    persistent_roots = {
            storage_root(kernel, name) for name in live_across}

    uses: dict[str, list[tuple[str, int, int]]] = {}
    call_idx: dict[str, int] = {}
    for idx, item in enumerate(lin):
        if isinstance(item, CallKernel):
            call_idx[item.kernel_name] = idx
        elif isinstance(item, ReturnFromKernel):
            skai = get_subkernel_arg_info(kernel, item.kernel_name)
            for tv_name in skai.passed_temporaries:
                uses.setdefault(tv_name, []).append(
                        (item.kernel_name, call_idx[item.kernel_name], idx))

    result: dict[str, TemporaryLiveRange] = {}
    for name, tv_uses in uses.items():
        tv = kernel.temporary_variables[name]
        if tv.base_storage is not None:
            continue
        if get_storage_kind(tv) != StorageKind.GLOBAL_BUFFER:
            continue

        first_sk, first_idx, _ = tv_uses[0]
        last_sk, _, last_idx = tv_uses[-1]
        result[name] = TemporaryLiveRange(
                name=name,
                subkernels=tuple(sk for sk, _, _ in tv_uses),
                first_sched_index=first_idx,
                last_sched_index=last_idx,
                allocate_before_subkernel=(
                    first_sk if first_sk in placeable else None),
                release_after_subkernel=(
                    last_sk if last_sk in placeable else None),
                persistent=name in persistent_roots)

    return result

# }}}

# vim: foldmethod=marker
