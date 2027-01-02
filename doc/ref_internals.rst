Reference: Documentation for Internal API
=========================================

Targets
-------

See also :ref:`targets`.

.. automodule:: loopy.target.c

Symbolic
--------

See also :ref:`expression-syntax`.

.. automodule:: loopy.symbolic

Types
-----

DTypes of variables in a :class:`loopy.LoopKernel` must be picklable, so in
the codegen pipeline user-provided types are converted to
:class:`loopy.types.LoopyType`.

.. automodule:: loopy.types

Type inference
^^^^^^^^^^^^^^

.. automodule:: loopy.type_inference

Codegen
-------

.. automodule:: loopy.codegen

Reduction Operation
-------------------

.. automodule:: loopy.library.reduction

Iname Tags
----------

.. automodule:: loopy.kernel.data

Array
-----

See :ref:`array-layouts` for the user-facing array model.

.. automodule:: loopy.kernel.array

.. _array-invariants:

Array invariants before code generation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Code generation consumes the canonical :class:`loopy.kernel.array_value.Array` held by each
argument and temporary, not the legacy views (``shape``, ``dim_tags``,
``offset``). By the time a kernel reaches code generation, the following
hold (some are established by preprocessing, see
:func:`loopy.preprocess_kernel`, and some are migration targets of the
ongoing transition from axis tags to layouts):

- Every array holds a resolved :class:`loopy.kernel.array_value.Array`: neither shape nor
  layout is :class:`loopy.auto`, and no :class:`loopy.auto` strides or base
  offsets remain in a :class:`loopy.kernel.layout.RectangularLayout` (preprocessing
  replaces them with :class:`loopy.ValueArg`\ s). No pending legacy layout
  request (``LegacyLayoutRequest``) remains.
- Every layout satisfies the wrapper ordering rules (at most one each of
  :class:`loopy.kernel.layout.InstancedLayout`, outermost, then
  :class:`loopy.kernel.layout.SeparateLayout`, then :class:`loopy.kernel.layout.VectorLayout`, then
  exactly one terminal; no :class:`loopy.kernel.layout.ImageLayout` beneath an instanced
  or vector wrapper), as checked by
  :func:`loopy.kernel.layout.validate_layout`.
- Every layout :class:`namedisl.PwAff` (lane, selector, instance mapping) is
  aligned with the canonical logical shape, total on it, and within its
  declared range.
- Every logical access has the array's named logical-index space
  (:class:`loopy.kernel.layout.LogicalAccess`).
- Every scalar vector lane and separate selector is a compile-time constant
  on the access domain; every whole-vector access uses the identity lane
  permutation with a lane-invariant child coordinate. (Enforced by
  ``lower_access``.)
- A :class:`loopy.kernel.layout.SeparateLayout` is lowered late: the
  kernel holds one logical array throughout shape inference, checks, race
  analysis and callable specialization. Its physical storage objects (one
  per selector tuple, named by
  :func:`loopy.kernel.layout.separate_object_name`) appear only in device
  signatures, generated-subkernel argument lists
  (:class:`loopy.schedule.tools.KernelArgInfo`) and runtime wrappers, where
  :func:`loopy.kernel.array.get_abi_var_descriptor` describes each of
  them. Runtime (:class:`loopy.auto`) strides and offsets of a separate
  array are per object (``<object>_stride<k>``, ``<object>_offset``) and
  are combined in the single child layout by
  :func:`loopy.kernel.layout.make_per_object_expression`.
- Every terminal layout that Loopy allocates has a declared or structurally
  derived extent; extents are per storage instance.
- Storage instances are explicit
  (:attr:`loopy.LoopKernel.storage_instances_explicit`): code generation
  applies :func:`loopy.make_storage_instances_explicit` after linearization,
  so that every local and private temporary carries its owning work group /
  work item as named logical axes and an
  :class:`loopy.kernel.layout.InstancedLayout`. Everything before code
  generation (checks, scheduling, barrier insertion, save/reload) still sees
  the per-instance form and :attr:`loopy.TemporaryVariable.address_space`.
  Declarations, atomics and volatile casts derive the address space from the
  storage kind (:func:`loopy.kernel.array.storage_address_space`) and the
  per-instance allocation from the child layout
  (:func:`loopy.kernel.array.per_instance_array`).
- Every instanced access refers to the current instance and epoch. This is
  proven by :func:`loopy.kernel.array.check_current_instance` during access
  lowering: syntactically for accesses produced by the transform, with ISL
  otherwise.
- Storage kind and instance scope are derived from the layout
  (:func:`loopy.kernel.layout.layout_storage_kind`,
  :func:`loopy.kernel.layout.layout_instance_scope`), never stored.
- No correctness decision depends on hash-based identity of a shape or a
  layout: a hash disagreement between equal values may only cause duplicated
  work or a cache miss.

Checks
------

.. automodule:: loopy.check

Schedule
--------

.. automodule:: loopy.schedule
.. automodule:: loopy.schedule.tools
.. automodule:: loopy.schedule.tree

.. _subkernel-liveness:

Generated subkernels and liveness
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Global barriers split one logical kernel into several generated device
programs (subkernels). Whether a temporary is passed between them, and where
the host allocates and releases it, is derived from its storage kind
(:func:`loopy.schedule.liveness.get_storage_kind`), its ownership (arguments
are externally owned, temporaries Loopy-owned) and schedule-aware liveness,
rather than from :class:`loopy.AddressSpace` directly:

- Loopy-owned :attr:`~loopy.kernel.layout.StorageKind.GLOBAL_BUFFER` storage
  is passed to every subkernel that uses it (global storage cannot be
  declared inside a device program). The host allocates it before its first
  using launch and releases it after its last, if those launches occur
  unconditionally outside host-side loops; otherwise at the start and end of
  the host program.
  :func:`~loopy.schedule.liveness.get_global_temporary_live_ranges` exposes
  these ranges, including whether the value is *persistent*, i.e. live
  across a subkernel boundary.
- Initialized read-only temporaries
  (:attr:`~loopy.kernel.layout.StorageKind.CONSTANT_BUFFER`) are declared in
  the device program and neither passed nor host-allocated.
- :attr:`~loopy.kernel.layout.StorageKind.LOCAL_MEMORY` and
  :attr:`~loopy.kernel.layout.StorageKind.PRIVATE_MEMORY` instances cannot
  survive a launch boundary. A value of such a temporary that is live across
  a boundary is rejected with :class:`loopy.diagnostic.MissingDefinitionError`
  unless :func:`loopy.save_and_reload_temporaries` has saved it to global
  storage.

.. automodule:: loopy.schedule.liveness
