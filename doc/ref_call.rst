.. currentmodule:: loopy


.. _func-interface:

Function Interface
==================


Resolving and specialization
----------------------------

In :mod:`loopy`, a :class:`loopy.TranslationUnit` is a collection of callables
and entrypoints. Callables are of type
:class:`loopy.kernel.function_interface.InKernelCallable`. Functions start life
as simple :class:`pymbolic.primitives.Call` nodes. Call resolution turns the function
identifiers in those calls into :class:`~loopy.symbolic.ResolvedFunction` objects.
Each resolved function has an entry in :attr:`TranslationUnit.callables_table`.
The process of realizing a function as a
:class:`~loopy.kernel.function_interface.InKernelCallable` is referred to as
resolving.

During code generation for a :class:`~loopy.TranslationUnit`, a (resolved) callable
is *specialized* depending on the types and shapes of the arguments passed at a
call site. For example, a call to ``sin(x)`` in :mod:`loopy` is type-generic to
begin with, but it later specialized to either ``sinf``, ``sin`` or ``sinl``
depending on the type of its argument ``x``. A callable's behavior during type
or shape specialization is encoded via
:meth:`~loopy.InKernelCallable.with_types` and
:meth:`~loopy.InKernelCallable.with_descrs`.


Registering callables
---------------------

A user can *register* callables within a  :class:`~loopy.TranslationUnit` to
allow loopy to resolve calls not pre-defined in :mod:`loopy`. In :mod:`loopy`,
we typically aim to expose all the standard math functions defined for
a :class:`~loopy.target.TargetBase`. Other foreign functions could be invoked by
*registering* them.

An example demonstrating registering a ``CBlasGemv`` as a loopy callable:

.. literalinclude:: ../examples/call-external.py

Call Instruction for a kernel call
----------------------------------

At a call-site involving a call to a :class:`loopy.LoopKernel`, the arguments to
the call must be ordered by the order of input arguments of the callee kernel.
Similarly, the assignees must be ordered by the order of callee kernel's output
arguments. Since a :class:`~loopy.kernel.data.KernelArgument` can be both an
input and an output, such arguments would be a part of the call instruction's
assignees as well as the call expression node's parameters.

Array arguments passed through sub-array references
---------------------------------------------------

An array region is passed to a callable as a :class:`~loopy.SubArrayRef`, such
as ``[i, k]: x[i, j, k]``. The callee sees an array whose logical axes
correspond, in order, to the swept inames (``i`` and ``k`` here), each shifted
so that its lower bound becomes zero. Its logical shape is the exact swept
domain (not a bounding box of it), and its layout is the caller's layout of
``x`` pulled back through the map from the swept inames to the subscript of
``x``, relative to the element at the base point, which is where the call
passes its pointer. Steps other than one (including negative steps) therefore
become strides of the callee's layout.

A sub-array reference must satisfy:

- its subscript is quasi-affine in the swept inames and parameters;
- the swept domain is contained in the shape of ``x`` (an out-of-bounds
  sub-array reference is an error; it is never silently shrunk);
- it does not refer to any element of ``x`` more than once (the map from swept
  inames to indices is injective);
- its shape and layout do not depend on non-swept inames.

Array argument descriptors
--------------------------

:class:`~loopy.kernel.function_interface.ArrayArgDescriptor` holds an
:class:`~loopy.kernel.array_value.Array` (a logical shape plus a layout) in its
:attr:`~loopy.kernel.function_interface.ArrayArgDescriptor.array` attribute, the
same value that kernel arguments hold, along with a (transitional) address
space. A descriptor whose shape is not yet known is not represented at all;
``shape=None`` descriptors no longer exist.

.. note::

    *Source-level compatibility.* Implementations of
    :meth:`~loopy.InKernelCallable.with_descrs` that read ``descr.shape`` or
    ``descr.dim_tags`` keep working for arrays whose shape is a zero-based box
    and whose layout has a legacy (strided) representation: these are now
    read-only compatibility views. ``descr.shape`` raises for other shapes,
    and ``descr.dim_tags`` is *None* for other layouts. New code should use

    - ``descr.array.rectangular_shape()`` for the tuple of extents,
    - ``descr.array.linear_strides()`` for per-axis strides,
    - ``descr.array.shape`` and ``descr.array.layout`` for the full
      description.

    Descriptors can no longer be constructed as
    ``ArrayArgDescriptor(shape=..., address_space=..., dim_tags=...)``; use
    :func:`~loopy.kernel.function_interface.make_array_arg_descriptor` with
    the same arguments instead. ``descr.copy(shape=..., dim_tags=...)``
    continues to work.

Entry points
------------

Only callables in :attr:`loopy.TranslationUnit.entrypoints` can be called from
the outside. All other callables are only visible from within the translation
unit, similar to C's ``static`` functions.

Reference
---------

.. automodule:: loopy.kernel.function_interface
