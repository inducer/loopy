"""Compositional logical-to-physical array layouts.

See :ref:`array-layouts` for an overview.

.. autoclass:: InstanceScope
.. autoclass:: StorageKind
.. autoclass:: LogicalAccess
.. autoclass:: LayoutLoweringContext
.. autoclass:: Layout

Terminal layouts
----------------

.. autoclass:: LinearLayout
.. autoclass:: RectangularPhysicalAxis
.. autoclass:: RectangularLayout
.. autoclass:: ImageLayout

Wrapper layouts
---------------

.. autoclass:: VectorLayout
.. autoclass:: SeparateLayout
.. autoclass:: HardwareAxisMapping
.. autoclass:: HardwareInstance
.. autoclass:: SequentialInameMapping
.. autoclass:: SequentialInstance
.. autoclass:: InstancedLayout

.. autodata:: ArrayLayout
.. autodata:: InstanceSpec

Lowered accesses
----------------

.. autoclass:: StorageReference
.. autoclass:: LoweredCoordinate
.. autoclass:: LinearCoordinate
.. autoclass:: ImageCoordinate
.. autoclass:: VectorSelection
.. autoclass:: ScalarLane
.. autoclass:: WholeVector
.. autoclass:: VectorCoordinate
.. autoclass:: LoweredAccess

Allocation and runtime interface
--------------------------------

.. autoclass:: PhysicalStorageObject
.. autoclass:: PhysicalAllocation
.. autoclass:: ParameterEquation
.. autoclass:: RuntimeArrayInterface

Construction
------------

.. autofunction:: make_linear_layout
.. autofunction:: make_strided_layout
.. autofunction:: make_c_layout
.. autofunction:: make_f_layout
.. autofunction:: make_image_layout
.. autofunction:: make_vector_layout
.. autofunction:: make_separate_layout
.. autofunction:: make_instanced_layout
.. autofunction:: validate_layout
.. autofunction:: separate_object_name
.. autofunction:: make_per_object_expression
.. autofunction:: substitute_axis_values
.. autofunction:: separate_object_shape_and_layout
.. autoexception:: LayoutError

Queries and operations
----------------------

.. autofunction:: physical_allocation
.. autofunction:: runtime_interface
.. autofunction:: pullback_layout
.. autofunction:: rename_layout_axes
.. autofunction:: affine_coefficients
.. autofunction:: layout_terminal
.. autofunction:: layout_find
.. autofunction:: layout_storage_kind
.. autofunction:: layout_instance_scope
.. autofunction:: layout_vector_length
.. autofunction:: layout_without_instances
.. autofunction:: layouts_equal
.. autofunction:: stringify_layout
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

import itertools
from dataclasses import dataclass, replace
from enum import Enum, auto as enum_auto
from functools import cached_property
from typing import TYPE_CHECKING, Any, Protocol, TypeAlias, cast

from typing_extensions import Self

import namedisl as nisl
import pymbolic.primitives as p
from namedisl import DimType
from pymbolic import var

from loopy.diagnostic import LoopyError
from loopy.typing import auto, is_integer


if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping, Sequence

    from constantdict import constantdict

    from pymbolic.typing import ArithmeticExpression, Expression

    from loopy.target import TargetBase
    from loopy.types import LoopyType


ExpressionMapper: TypeAlias = "Callable[[Expression], Expression]"


class LayoutError(LoopyError):
    """Raised for structurally invalid layouts or unlowerable accesses."""


# {{{ enums

class InstanceScope(Enum):
    """Which execution coordinates distinguish storage instances.

    .. attribute:: GLOBAL

        One instance for the entire kernel launch.

    .. attribute:: WORKGROUP

        One instance per work group.

    .. attribute:: WORK_ITEM

        One instance per work item.
    """
    GLOBAL = enum_auto()
    WORKGROUP = enum_auto()
    WORK_ITEM = enum_auto()


class StorageKind(Enum):
    """The target storage mechanism, derived from a layout (and, for
    :attr:`CONSTANT_BUFFER`, from the array's holder).

    .. attribute:: GLOBAL_BUFFER

        Pointer/buffer storage visible to generated device programs.

    .. attribute:: CONSTANT_BUFFER

        Read-only storage in a target-distinguished constant address space.

    .. attribute:: LOCAL_MEMORY

        Workgroup-local (shared) storage.

    .. attribute:: PRIVATE_MEMORY

        Work-item-private automatic storage.

    .. attribute:: IMAGE

        An opaque image object accessed through image operations.
    """
    GLOBAL_BUFFER = enum_auto()
    CONSTANT_BUFFER = enum_auto()
    LOCAL_MEMORY = enum_auto()
    PRIVATE_MEMORY = enum_auto()
    IMAGE = enum_auto()

# }}}


# {{{ expression helpers

def _parse_expr(x: object) -> ArithmeticExpression:
    if isinstance(x, str):
        from loopy.symbolic import parse
        x = parse(x)
    return cast("ArithmeticExpression", x)


def _deps(expr: object) -> frozenset[str]:
    if expr is auto or expr is None:
        return frozenset()
    from loopy.symbolic import get_dependencies
    return frozenset(get_dependencies(cast("Expression", expr)))


def _map_protected(
            mapper: ExpressionMapper,
            expr: ArithmeticExpression | type[auto],
            bound_names: Collection[str]
        ) -> ArithmeticExpression | type[auto]:
    """Apply *mapper* to *expr*, without letting it see the (bound) logical
    axis names in *bound_names*."""
    if expr is auto:
        return auto
    if not bound_names or not (_deps(expr) & set(bound_names)):
        return cast("ArithmeticExpression", mapper(cast("Expression", expr)))

    from pymbolic.mapper.substitutor import make_subst_func

    from loopy.symbolic import SubstitutionMapper

    placeholders = {name: var(f"_lpy_bound_{i}")
                    for i, name in enumerate(sorted(bound_names))}
    back = {f"_lpy_bound_{i}": var(name)
            for i, name in enumerate(sorted(bound_names))}
    hidden = SubstitutionMapper(make_subst_func(placeholders))(
            cast("Expression", expr))
    mapped = mapper(hidden)
    return cast("ArithmeticExpression",
                SubstitutionMapper(make_subst_func(back))(mapped))


def _subst(expr: ArithmeticExpression,
           env: Mapping[str, ArithmeticExpression]) -> ArithmeticExpression:
    from pymbolic.mapper.substitutor import make_subst_func

    from loopy.symbolic import SubstitutionMapper
    return cast("ArithmeticExpression",
                SubstitutionMapper(make_subst_func(dict(env)))(expr))


def _simplify(expr: ArithmeticExpression) -> ArithmeticExpression:
    from pymbolic.mapper.constant_folder import (
        CommutativeConstantFoldingMapper,
    )

    from loopy.symbolic import flatten
    return flatten(CommutativeConstantFoldingMapper()(expr))


def _pw_aff_from_string(src: str) -> nisl.PwAff:
    return nisl.make_pw_aff(src)


def _projection(axis_name: str, axis_names: Sequence[str]) -> nisl.PwAff:
    space = nisl.Space.from_names(param=(), out=tuple(axis_names))
    return nisl.Set.universe(space).var_pw_affs[axis_name]


def _pw_aff_in_names(pw: nisl.PwAff) -> tuple[str, ...]:
    return tuple(pw.space.dimtype_to_names[DimType.in_])


def _align_pw_aff(pw: nisl.PwAff, axis_names: Sequence[str]) -> nisl.PwAff:
    """Align *pw* so that its input dimensions are exactly *axis_names* in
    order and its parameters are sorted by name."""
    in_names = set(_pw_aff_in_names(pw))
    if not in_names <= set(axis_names):
        raise LayoutError(
                f"layout component '{pw}' refers to input dimensions "
                f"{sorted(in_names - set(axis_names))} that are not "
                f"logical axes {tuple(axis_names)}")
    space = nisl.Space.from_names(
            param=sorted(pw.space.param_names),
            in_=tuple(axis_names))
    if pw.space.order_equals(space):
        return pw
    return nisl.align_obj(pw, space)


def _map_pw_aff(pw: nisl.PwAff, mapper: ExpressionMapper) -> nisl.PwAff:
    from loopy.kernel.shape import map_isl_parameters
    return cast("nisl.PwAff", map_isl_parameters(pw, mapper))


def _pw_aff_as_expr(pw: nisl.PwAff) -> ArithmeticExpression:
    from loopy.symbolic import pw_aff_to_expr
    return pw_aff_to_expr(pw)


def _pw_aff_over_domain(
            pw: nisl.PwAff,
            access: LogicalAccess,
            what: str,
        ) -> nisl.PwAff:
    """Compose *pw* (over logical axes) with the access's index expressions,
    yielding a :class:`namedisl.PwAff` over the access domain."""
    from loopy.diagnostic import ExpressionToAffineConversionError
    from loopy.symbolic import guarded_pwaff_from_expr

    expr = _subst(_pw_aff_as_expr(pw), access.index_exprs)

    dom = access.domain
    missing = (_deps(expr) - dom.space.names)
    if missing:
        dom = dom.add_dims(DimType.param, sorted(missing))
    try:
        return guarded_pwaff_from_expr(dom.var_pw_affs, expr)
    except ExpressionToAffineConversionError as e:
        raise LayoutError(
                f"{what}: could not express '{expr}' as a quasi-affine "
                f"function of the access domain: {e}") from e


def _static_value_on_domain(
            pw: nisl.PwAff, domain: nisl.Set, what: str) -> int:
    """Return the single integer value *pw* takes on *domain*, or raise."""
    from loopy.symbolic import aff_to_expr
    extra = pw.space.param_names - domain.space.param_names
    if extra:
        domain = domain.add_dims(DimType.param, sorted(extra))

    # Graph set: domain x {[_lpy_val]}
    val_name = "_lpy_layout_val"
    graph = domain.add_dims(DimType.out, [val_name])
    v = graph.var_pw_affs
    from loopy.symbolic import guarded_pwaff_from_expr
    pw_on_graph = guarded_pwaff_from_expr(v, _pw_aff_as_expr(pw))
    graph = graph & v[val_name].eq_set(pw_on_graph)

    if graph.is_empty():
        raise LayoutError(f"{what}: the access domain is empty, cannot "
                "determine a static value")

    graph = graph.project_out_except([val_name], dim_type=DimType.out)
    # eliminate parameters: the value must not depend on them
    lo = graph.dim_min(val_name)
    hi = graph.dim_max(val_name)
    lo_pieces = lo.coalesce().pieces()
    hi_pieces = hi.coalesce().pieces()
    if len(lo_pieces) == 1 and len(hi_pieces) == 1:
        lo_expr = aff_to_expr(lo_pieces[0][1])
        hi_expr = aff_to_expr(hi_pieces[0][1])
        if is_integer(lo_expr) and is_integer(hi_expr) and lo_expr == hi_expr:
            # Also require that the value does not depend on whether
            # parameters satisfy some condition.
            return int(lo_expr)

    raise LayoutError(
            f"{what}: value is not a compile-time constant on the access "
            f"domain (found range [{lo}, {hi}]). You may want to unroll the "
            "loop(s) involved.")

# }}}


# {{{ logical access

@dataclass(frozen=True)
class LogicalAccess:
    """A source-level array access in its named logical-index space.

    .. autoattribute:: domain
    .. autoattribute:: index_exprs
    .. autoattribute:: index_map
    """

    domain: nisl.Set
    """The exact active execution domain, including applicable instruction
    predicates and kernel assumptions."""

    index_exprs: constantdict[str, ArithmeticExpression]
    """Pymbolic index expressions keyed by logical-axis name."""

    @cached_property
    def _index_map(self) -> nisl.Map | None:
        from loopy.diagnostic import ExpressionToAffineConversionError
        from loopy.symbolic import guarded_pwaff_from_expr

        names = tuple(self.index_exprs)
        dom = self.domain
        deps: set[str] = set()
        for e in self.index_exprs.values():
            deps |= _deps(e)
        missing = deps - dom.space.names - set(names)
        if missing:
            dom = dom.add_dims(DimType.param, sorted(missing))

        clash = set(names) & dom.space.names
        if clash:
            return None

        result = dom.add_dims(DimType.out, names)
        v = result.var_pw_affs
        try:
            for name, e in self.index_exprs.items():
                if _deps(e) & set(names):
                    return None
                result = result & v[name].eq_set(guarded_pwaff_from_expr(v, e))
        except ExpressionToAffineConversionError:
            return None

        return result.as_map(dom.space.set_names)

    @property
    def index_map(self) -> nisl.Map:
        """The exact quasi-affine map from :attr:`domain` to logical indices.

        :raises LayoutError: if an index expression is not quasi-affine.
        """
        result = self._index_map
        if result is None:
            raise LayoutError(
                    "access index expressions "
                    f"{dict(self.index_exprs)} are not quasi-affine in the "
                    "access domain")
        return result


@dataclass(frozen=True)
class LayoutLoweringContext:
    """Information required to lower a logical access.

    .. autoattribute:: array_name
    .. autoattribute:: vectorization_iname
    .. autoattribute:: vectorization_length
    .. autoattribute:: target
    """
    array_name: str
    vectorization_iname: str | None = None
    vectorization_length: int | None = None
    target: TargetBase | None = None

# }}}


# {{{ lowered accesses

@dataclass(frozen=True)
class StorageReference:
    name: str
    kind: StorageKind
    object_key: tuple[int, ...] | None
    instance_scope: InstanceScope


class LoweredCoordinate:
    pass


@dataclass(frozen=True)
class LinearCoordinate(LoweredCoordinate):
    element_index: ArithmeticExpression


@dataclass(frozen=True)
class ImageCoordinate(LoweredCoordinate):
    coordinates: tuple[ArithmeticExpression, ...]


class VectorSelection:
    pass


@dataclass(frozen=True)
class ScalarLane(VectorSelection):
    lane: int


@dataclass(frozen=True)
class WholeVector(VectorSelection):
    """The identity permutation over all lanes."""


@dataclass(frozen=True)
class VectorCoordinate(LoweredCoordinate):
    child: LoweredCoordinate
    selection: VectorSelection


@dataclass(frozen=True)
class LoweredAccess:
    storage: StorageReference
    coordinate: LoweredCoordinate

# }}}


# {{{ allocation and runtime interface

@dataclass(frozen=True)
class PhysicalStorageObject:
    """The allocation requirements for one separately named object.

    .. autoattribute:: object_key
    .. autoattribute:: kind
    .. autoattribute:: element_extent
    .. autoattribute:: image_shape
    .. autoattribute:: alignment
    .. autoattribute:: vector_length
    """
    object_key: tuple[int, ...] | None
    kind: StorageKind
    element_extent: ArithmeticExpression | None
    """Number of terminal elements (scalars, or vectors for a vector layout)
    in one storage instance. *None* for images."""
    image_shape: tuple[ArithmeticExpression, ...] | None
    alignment: int | None
    vector_length: int = 1
    """Logical lane count of the terminal element. The physical element size
    is determined by the target's vector ABI."""


@dataclass(frozen=True)
class PhysicalAllocation:
    """All physical storage objects required for one logical array."""
    objects: tuple[PhysicalStorageObject, ...]
    instance_scope: InstanceScope


@dataclass(frozen=True)
class ParameterEquation:
    """``observed == expr``, where *observed* is the runtime value of a
    host-array property.

    .. autoattribute:: kind

        One of ``"shape"``, ``"stride"``, ``"offset"``.

    .. autoattribute:: axis
    .. autoattribute:: expr
    """
    kind: str
    axis: int | None
    expr: ArithmeticExpression


@dataclass(frozen=True)
class RuntimeArrayInterface:
    """How a host wrapper recognizes, validates and allocates one runtime
    array. Strides are in units of the scalar dtype."""
    physical_shape: tuple[ArithmeticExpression | None, ...] | None
    """Per host axis extents. An entry of *None* denotes an unknown extent
    (an unchecked axis) that is not validated."""
    strides: tuple[ArithmeticExpression | type[auto], ...] | None
    byte_size: ArithmeticExpression | None
    alignment: int | None
    equations: tuple[ParameterEquation, ...]
    offset: ArithmeticExpression | type[auto] | None = 0

# }}}


# {{{ layout protocol

class Layout(Protocol):
    """Shared behavior of immutable logical-to-physical layout values.

    All layouts are evaluated on the full, named logical-index space.
    *axis_names* arguments give the names of the logical axes, which are
    bound names inside the layout's expressions.
    """

    def map_expressions(self, mapper: ExpressionMapper,
                        axis_names: Collection[str] = ()) -> Self: ...

    def depends_on(self, axis_names: Collection[str] = ()) -> frozenset[str]: ...

    def align_to_shape(self, logical_shape: nisl.Set) -> Self: ...

    def pullback(self, index_map: nisl.Map) -> Self: ...

    def lower_access(self, access: LogicalAccess,
                     context: LayoutLoweringContext) -> LoweredAccess: ...

# }}}


# {{{ terminal layouts

@dataclass(frozen=True)
class LinearLayout:
    """A one-dimensional layout given by an arbitrary index expression.

    .. autoattribute:: expr
    .. autoattribute:: size
    """
    expr: ArithmeticExpression
    """Physical element index, evaluated in the full named logical-index
    environment."""
    size: ArithmeticExpression
    """Number of terminal elements in one storage instance, supplied
    independently of :attr:`expr`."""

    def map_expressions(self, mapper: ExpressionMapper,
                        axis_names: Collection[str] = ()) -> Self:
        return replace(self,
                expr=_map_protected(mapper, self.expr, axis_names),
                size=mapper(self.size))

    def depends_on(self, axis_names: Collection[str] = ()) -> frozenset[str]:
        return (_deps(self.expr) - set(axis_names)) | _deps(self.size)

    def align_to_shape(self, logical_shape: nisl.Set) -> Self:
        return self

    def pullback(self, index_map: nisl.Map) -> Self:
        env = _index_map_exprs(index_map)
        return replace(self, expr=_simplify(_subst(self.expr, env)))

    def element_index(self, index_exprs: Mapping[str, ArithmeticExpression]
                      ) -> ArithmeticExpression:
        return _simplify(_subst(self.expr, index_exprs))

    def lower_access(self, access: LogicalAccess,
                     context: LayoutLoweringContext) -> LoweredAccess:
        return LoweredAccess(
                StorageReference(context.array_name, StorageKind.GLOBAL_BUFFER,
                                 None, InstanceScope.GLOBAL),
                LinearCoordinate(self.element_index(access.index_exprs)))

    def element_extent(self) -> ArithmeticExpression:
        return self.size


@dataclass(frozen=True)
class RectangularPhysicalAxis:
    """
    .. autoattribute:: logical_axis
    .. autoattribute:: origin
    .. autoattribute:: extent
    .. autoattribute:: stride
    """
    logical_axis: str
    origin: ArithmeticExpression
    extent: ArithmeticExpression | None
    """The physical extent along this axis. *None* denotes an unknown extent,
    permissible only for externally owned storage (such as an argument with
    an unchecked shape): such a layout cannot be allocated and defines no
    runtime shape check for this axis."""
    stride: ArithmeticExpression | type[auto]
    """In units of the terminal element. :class:`loopy.auto` requests a
    runtime stride argument, which preprocessing introduces."""


@dataclass(frozen=True)
class RectangularLayout:
    """A strided layout over named logical axes. Its address expression is
    ``base_offset + sum((logical_axis - origin) * stride)``.

    .. autoattribute:: axes
    .. autoattribute:: base_offset
    """
    axes: tuple[RectangularPhysicalAxis, ...]
    base_offset: ArithmeticExpression | type[auto] = 0
    """:class:`loopy.auto` requests a runtime offset argument, which
    preprocessing introduces."""

    def map_expressions(self, mapper: ExpressionMapper,
                        axis_names: Collection[str] = ()) -> Self:
        return replace(self,
                axes=tuple(
                    replace(ax,
                        origin=mapper(ax.origin),
                        extent=None if ax.extent is None else mapper(ax.extent),
                        # Strides and offset may refer to logical axes (in
                        # particular, to separate selector axes for
                        # per-object runtime strides), which are bound.
                        stride=_map_protected(mapper, ax.stride, axis_names))
                    for ax in self.axes),
                base_offset=_map_protected(mapper, self.base_offset, axis_names))

    def depends_on(self, axis_names: Collection[str] = ()) -> frozenset[str]:
        result: set[str] = set(_deps(self.base_offset))
        for ax in self.axes:
            result |= _deps(ax.origin) | _deps(ax.extent) | _deps(ax.stride)
        return frozenset(result - set(axis_names))

    def align_to_shape(self, logical_shape: nisl.Set) -> Self:
        return self

    @property
    def is_resolved(self) -> bool:
        return self.base_offset is not auto and all(
                ax.stride is not auto for ax in self.axes)

    @property
    def strides(self) -> tuple[ArithmeticExpression | type[auto], ...]:
        return tuple(ax.stride for ax in self.axes)

    def address_expression(self) -> ArithmeticExpression:
        if not self.is_resolved:
            raise LayoutError(
                    "rectangular layout has unresolved (auto) strides or offset")
        result: ArithmeticExpression = cast("ArithmeticExpression",
                                            self.base_offset)
        for ax in self.axes:
            result = result + (var(ax.logical_axis) - ax.origin) * cast(
                    "ArithmeticExpression", ax.stride)
        return _simplify(result)

    def element_index(self, index_exprs: Mapping[str, ArithmeticExpression]
                      ) -> ArithmeticExpression:
        if not self.is_resolved:
            raise LayoutError(
                    "rectangular layout has unresolved (auto) strides or offset; "
                    "these should have been replaced by arguments during "
                    "preprocessing")
        from loopy.symbolic import flatten
        result: ArithmeticExpression = 0
        for ax in self.axes:
            idx = index_exprs[ax.logical_axis]
            if not (is_integer(ax.origin) and ax.origin == 0):
                idx = idx - ax.origin
            result = result + flatten(
                    cast("ArithmeticExpression", ax.stride) * idx)
        base = cast("ArithmeticExpression", self.base_offset)
        if not (is_integer(base) and base == 0):
            result = base + result
        return flatten(result)

    def pullback(self, index_map: nisl.Map) -> Self:
        # A rectangular layout is not closed under general reindexing.
        # Produce the equivalent linear layout.
        raise LayoutError("pullback of a RectangularLayout must go through "
                          "pullback_layout(), which may produce a LinearLayout")

    def lower_access(self, access: LogicalAccess,
                     context: LayoutLoweringContext) -> LoweredAccess:
        return LoweredAccess(
                StorageReference(context.array_name, StorageKind.GLOBAL_BUFFER,
                                 None, InstanceScope.GLOBAL),
                LinearCoordinate(self.element_index(access.index_exprs)))

    def is_contiguous(self, order: str) -> bool:
        """Whether strides are exactly the C (``order="C"``) or Fortran
        (``order="F"``) cumulative products of extents."""
        axes = self.axes if order == "F" else self.axes[::-1]
        expected: ArithmeticExpression = 1
        from loopy.symbolic import is_expression_equal
        for ax in axes:
            if ax.extent is None:
                return False
            if ax.stride is auto or not is_expression_equal(
                    _simplify(cast("ArithmeticExpression", ax.stride)),
                    _simplify(expected)):
                return False
            expected = expected * ax.extent
        return True

    def element_extent(self) -> ArithmeticExpression | None:
        from pytools import product
        if any(ax.extent is None for ax in self.axes):
            return None
        if any(is_integer(ax.extent) and ax.extent == 0 for ax in self.axes):
            return 0
        base: ArithmeticExpression = (
                0 if self.base_offset is auto
                else cast("ArithmeticExpression", self.base_offset))
        if self.is_contiguous("C") or self.is_contiguous("F"):
            return _simplify(base + product(
                cast("ArithmeticExpression", ax.extent) for ax in self.axes))
        if not self.is_resolved:
            raise LayoutError("cannot determine the extent of a rectangular "
                    "layout with unresolved (auto) strides")
        result: ArithmeticExpression = base + 1
        for ax in self.axes:
            result = result + (cast("ArithmeticExpression", ax.extent) - 1)*cast(
                    "ArithmeticExpression", ax.stride)
        return _simplify(result)


@dataclass(frozen=True)
class ImageLayout:
    """
    .. autoattribute:: axis_exprs
    .. autoattribute:: physical_shape
    """
    axis_exprs: tuple[ArithmeticExpression, ...]
    physical_shape: tuple[ArithmeticExpression, ...] | None

    @property
    def num_target_axes(self) -> int:
        return len(self.axis_exprs)

    def map_expressions(self, mapper: ExpressionMapper,
                        axis_names: Collection[str] = ()) -> Self:
        return replace(self,
                axis_exprs=tuple(
                    cast("ArithmeticExpression",
                         _map_protected(mapper, e, axis_names))
                    for e in self.axis_exprs),
                physical_shape=(None if self.physical_shape is None
                    else tuple(mapper(s) for s in self.physical_shape)))

    def depends_on(self, axis_names: Collection[str] = ()) -> frozenset[str]:
        result: set[str] = set()
        for e in self.axis_exprs:
            result |= _deps(e) - set(axis_names)
        for s in self.physical_shape or ():
            result |= _deps(s)
        return frozenset(result)

    def align_to_shape(self, logical_shape: nisl.Set) -> Self:
        return self

    def pullback(self, index_map: nisl.Map) -> Self:
        env = _index_map_exprs(index_map)
        return replace(self, axis_exprs=tuple(
            _simplify(_subst(e, env)) for e in self.axis_exprs))

    def lower_access(self, access: LogicalAccess,
                     context: LayoutLoweringContext) -> LoweredAccess:
        return LoweredAccess(
                StorageReference(context.array_name, StorageKind.IMAGE,
                                 None, InstanceScope.GLOBAL),
                ImageCoordinate(tuple(
                    _simplify(_subst(e, access.index_exprs))
                    for e in self.axis_exprs)))

# }}}


# {{{ wrapper layouts

@dataclass(frozen=True)
class VectorLayout:
    """
    .. autoattribute:: lane_expr
    .. autoattribute:: length
    .. autoattribute:: child
    """
    lane_expr: nisl.PwAff
    length: int
    child: LinearLayout | RectangularLayout

    def map_expressions(self, mapper: ExpressionMapper,
                        axis_names: Collection[str] = ()) -> Self:
        return replace(self,
                lane_expr=_map_pw_aff(self.lane_expr, mapper),
                child=self.child.map_expressions(mapper, axis_names))

    def depends_on(self, axis_names: Collection[str] = ()) -> frozenset[str]:
        return (frozenset(self.lane_expr.space.param_names)
                | self.child.depends_on(axis_names))

    def align_to_shape(self, logical_shape: nisl.Set) -> Self:
        names = _shape_axis_names(logical_shape)
        return replace(self,
                lane_expr=_align_pw_aff(self.lane_expr, names),
                child=self.child.align_to_shape(logical_shape))

    def pullback(self, index_map: nisl.Map) -> Self:
        return replace(self,
                lane_expr=_pullback_pw_aff(self.lane_expr, index_map),
                child=cast("LinearLayout | RectangularLayout",
                           pullback_layout(self.child, index_map)))

    def lane_axis(self) -> str | None:
        """If :attr:`lane_expr` is the projection onto a single logical axis,
        return that axis's name."""
        return _projected_axis(self.lane_expr)

    def lower_access(self, access: LogicalAccess,
                     context: LayoutLoweringContext) -> LoweredAccess:
        child_lowered = self.child.lower_access(access, context)
        what = f"vector lane of '{context.array_name}'"

        lane_on_domain = _pw_aff_over_domain(self.lane_expr, access, what)

        viname = context.vectorization_iname
        if viname is not None and viname in access.domain.space.names and (
                lane_on_domain.involves_dims([viname])):
            # whole-vector access
            assert isinstance(child_lowered.coordinate, LinearCoordinate)
            if viname in _deps(child_lowered.coordinate.element_index):
                raise LayoutError(
                        f"{what}: vectorized access must have a child "
                        "coordinate that is invariant across vector lanes, "
                        f"got '{child_lowered.coordinate.element_index}'")

            dom = access.domain
            extra = lane_on_domain.space.param_names - dom.space.param_names
            if extra:
                dom = dom.add_dims(DimType.param, sorted(extra))
            from loopy.isl_helpers import static_min_of_pw_aff
            vmin = static_min_of_pw_aff(dom.dim_min(viname), constants_only=True)
            vpw = dom.var_pw_affs[viname]
            bad = (lane_on_domain - (vpw - vmin.as_pw_aff())).ne_set(0) & dom
            if not bad.is_empty():
                raise LayoutError(
                        f"{what}: vectorized access does not use the identity "
                        "lane permutation")
            if context.vectorization_length is not None and (
                    context.vectorization_length != self.length):
                raise LayoutError(
                        f"{what}: vectorization length "
                        f"{context.vectorization_length} does not match "
                        f"vector length {self.length}")
            selection: VectorSelection = WholeVector()
        else:
            lane = _static_value_on_domain(lane_on_domain, access.domain, what)
            if not 0 <= lane < self.length:
                raise LayoutError(f"{what}: lane {lane} out of range")
            selection = ScalarLane(lane)

        return LoweredAccess(
                child_lowered.storage,
                VectorCoordinate(child_lowered.coordinate, selection))


@dataclass(frozen=True)
class SeparateLayout:
    """
    .. autoattribute:: selector_exprs
    .. autoattribute:: child
    """
    selector_exprs: tuple[nisl.PwAff, ...]
    child: ArrayLayout
    selector_extents: tuple[int, ...]
    """The (compile-time constant) number of values each selector takes,
    starting at zero."""

    def map_expressions(self, mapper: ExpressionMapper,
                        axis_names: Collection[str] = ()) -> Self:
        return replace(self,
                selector_exprs=tuple(_map_pw_aff(s, mapper)
                                     for s in self.selector_exprs),
                child=self.child.map_expressions(mapper, axis_names))

    def depends_on(self, axis_names: Collection[str] = ()) -> frozenset[str]:
        result: set[str] = set(self.child.depends_on(axis_names))
        for s in self.selector_exprs:
            result |= s.space.param_names
        return frozenset(result)

    def align_to_shape(self, logical_shape: nisl.Set) -> Self:
        names = _shape_axis_names(logical_shape)
        return replace(self,
                selector_exprs=tuple(_align_pw_aff(s, names)
                                     for s in self.selector_exprs),
                child=self.child.align_to_shape(logical_shape))

    def pullback(self, index_map: nisl.Map) -> Self:
        return replace(self,
                selector_exprs=tuple(_pullback_pw_aff(s, index_map)
                                     for s in self.selector_exprs),
                child=pullback_layout(self.child, index_map))

    def object_keys(self) -> tuple[tuple[int, ...], ...]:
        return tuple(itertools.product(*(range(n) for n in self.selector_extents)))

    def selector_axes(self) -> tuple[str | None, ...]:
        return tuple(_projected_axis(s) for s in self.selector_exprs)

    def object_key(self, access: LogicalAccess,
                   context: LayoutLoweringContext) -> tuple[int, ...]:
        """Return the compile-time selector tuple of *access*.

        :raises LayoutError: if a selector is not a compile-time constant on
            the access domain or is out of range.
        """
        what = f"separate-array selector of '{context.array_name}'"
        key = tuple(
                _static_value_on_domain(
                    _pw_aff_over_domain(s, access, what), access.domain, what)
                for s in self.selector_exprs)
        for k, n in zip(key, self.selector_extents, strict=True):
            if not 0 <= k < n:
                raise LayoutError(f"{what}: selector value {k} out of range "
                                  f"[0, {n})")
        return key

    def selector_axis_values(self, key: Sequence[int]
                             ) -> dict[str, int] | None:
        """If every selector is the projection onto a logical axis, return
        the mapping from those axes to the components of *key*, else
        *None*."""
        axes = self.selector_axes()
        if any(ax is None for ax in axes):
            return None
        return {cast("str", ax): int(k) for ax, k in zip(axes, key, strict=True)}

    def object_child(self, key: Sequence[int]) -> ArrayLayout:
        """Return :attr:`child` as seen by the storage object *key*: selector
        axes occurring in the child's expressions (e.g. in per-object
        runtime strides and offsets, see :func:`make_per_object_expression`)
        are replaced by their values for *key*. The child's structure and
        logical axes are unchanged."""
        values = self.selector_axis_values(key)
        if values is None:
            return self.child
        return substitute_axis_values(self.child, values)

    def lower_access(self, access: LogicalAccess,
                     context: LayoutLoweringContext) -> LoweredAccess:
        key = self.object_key(access, context)
        name = separate_object_name(context.array_name, key)
        child_lowered = self.object_child(key).lower_access(access, replace(
            context, array_name=name))
        return LoweredAccess(
                replace(child_lowered.storage, object_key=key, name=name),
                child_lowered.coordinate)


@dataclass(frozen=True)
class HardwareAxisMapping:
    hardware_axis: int
    logical_expr: nisl.PwAff


@dataclass(frozen=True)
class HardwareInstance:
    """Instances are disjoint because the hardware runs them concurrently."""
    scope: InstanceScope
    group_mappings: tuple[HardwareAxisMapping, ...]
    local_mappings: tuple[HardwareAxisMapping, ...] = ()

    def _mappings(self) -> tuple[HardwareAxisMapping, ...]:
        return self.group_mappings + self.local_mappings


@dataclass(frozen=True)
class SequentialInameMapping:
    iname: str
    logical_expr: nisl.PwAff


@dataclass(frozen=True)
class SequentialInstance:
    """Instances are disjoint because their live ranges do not overlap."""
    mappings: tuple[SequentialInameMapping, ...]


InstanceSpec: TypeAlias = HardwareInstance | SequentialInstance


def _map_instance(inst: InstanceSpec, f: Callable[[nisl.PwAff], nisl.PwAff]
                  ) -> InstanceSpec:
    if isinstance(inst, HardwareInstance):
        return replace(inst,
                group_mappings=tuple(replace(m, logical_expr=f(m.logical_expr))
                                     for m in inst.group_mappings),
                local_mappings=tuple(replace(m, logical_expr=f(m.logical_expr))
                                     for m in inst.local_mappings))
    else:
        return replace(inst,
                mappings=tuple(replace(m, logical_expr=f(m.logical_expr))
                               for m in inst.mappings))


def _instance_pw_affs(inst: InstanceSpec) -> tuple[nisl.PwAff, ...]:
    if isinstance(inst, HardwareInstance):
        return tuple(m.logical_expr for m in inst._mappings())
    return tuple(m.logical_expr for m in inst.mappings)


@dataclass(frozen=True)
class InstancedLayout:
    """
    .. autoattribute:: instances
    .. autoattribute:: child
    """
    instances: tuple[InstanceSpec, ...]
    child: ArrayLayout

    @property
    def hardware_instance(self) -> HardwareInstance | None:
        for inst in self.instances:
            if isinstance(inst, HardwareInstance):
                return inst
        return None

    @property
    def sequential_instance(self) -> SequentialInstance | None:
        for inst in self.instances:
            if isinstance(inst, SequentialInstance):
                return inst
        return None

    @cached_property
    def hardware_mappings(self) -> tuple[
            tuple[bool, int, str | None, nisl.PwAff], ...]:
        """For each mapping of :attr:`hardware_instance`, a tuple
        ``(is_local, hardware_axis, axis_name, logical_expr)``, where
        *axis_name* is the logical axis if *logical_expr* is a plain
        projection onto it, else *None*. Group mappings come first."""
        hw = self.hardware_instance
        if hw is None:
            return ()
        return tuple(
                (is_local, m.hardware_axis, _projected_axis(m.logical_expr),
                 m.logical_expr)
                for is_local, mappings in [(False, hw.group_mappings),
                                           (True, hw.local_mappings)]
                for m in mappings)

    def instance_axes(self) -> frozenset[str]:
        """Logical axes referenced by instance mappings."""
        result: set[str] = set()
        for inst in self.instances:
            for pw in _instance_pw_affs(inst):
                for name in _pw_aff_in_names(pw):
                    if pw.involves_dims([name]):
                        result.add(name)
        return frozenset(result)

    def map_expressions(self, mapper: ExpressionMapper,
                        axis_names: Collection[str] = ()) -> Self:
        return replace(self,
                instances=tuple(_map_instance(inst,
                                              lambda pw: _map_pw_aff(pw, mapper))
                                for inst in self.instances),
                child=self.child.map_expressions(mapper, axis_names))

    def depends_on(self, axis_names: Collection[str] = ()) -> frozenset[str]:
        result: set[str] = set(self.child.depends_on(axis_names))
        for inst in self.instances:
            for pw in _instance_pw_affs(inst):
                result |= pw.space.param_names
        return frozenset(result)

    def align_to_shape(self, logical_shape: nisl.Set) -> Self:
        names = _shape_axis_names(logical_shape)
        return replace(self,
                instances=tuple(_map_instance(inst,
                                              lambda pw: _align_pw_aff(pw, names))
                                for inst in self.instances),
                child=self.child.align_to_shape(logical_shape))

    def pullback(self, index_map: nisl.Map) -> Self:
        return replace(self,
                instances=tuple(
                    _map_instance(inst,
                                  lambda pw: _pullback_pw_aff(pw, index_map))
                    for inst in self.instances),
                child=pullback_layout(self.child, index_map))

    def lower_access(self, access: LogicalAccess,
                     context: LayoutLoweringContext) -> LoweredAccess:
        """Lower through :attr:`child`; the instance keys select the storage
        instance and do not contribute to the coordinate.

        The required proof that the instance keys equal the current
        hardware IDs needs the execution context and is performed by
        :func:`loopy.kernel.array.lower_array_access` (see
        :func:`loopy.kernel.array.check_current_instance`).
        """
        child_lowered = self.child.lower_access(access, context)
        return LoweredAccess(
                replace(child_lowered.storage,
                        kind=layout_storage_kind(self),
                        instance_scope=layout_instance_scope(self)),
                child_lowered.coordinate)


ArrayLayout: TypeAlias = (
    LinearLayout | RectangularLayout | ImageLayout
    | VectorLayout | SeparateLayout | InstancedLayout)
TerminalLayout: TypeAlias = LinearLayout | RectangularLayout | ImageLayout

# }}}


# {{{ structural queries

def _shape_axis_names(shape: nisl.Set) -> tuple[str, ...]:
    return tuple(shape.space.dimtype_to_names[DimType.out])


def _projected_axis(pw: nisl.PwAff) -> str | None:
    pieces = pw.coalesce().pieces()
    if len(pieces) != 1:
        return None
    dom, aff = pieces[0]
    if not dom.plain_is_universe() and not dom.equals(dom.universe_like_me()):
        return None
    from loopy.symbolic import aff_to_expr
    e = aff_to_expr(aff)
    if isinstance(e, p.Variable) and e.name in _pw_aff_in_names(pw):
        return e.name
    return None


def layout_terminal(layout: ArrayLayout) -> TerminalLayout:
    """Return the terminal (:class:`LinearLayout`,
    :class:`RectangularLayout`, or :class:`ImageLayout`) of *layout*."""
    while not isinstance(layout, (LinearLayout, RectangularLayout, ImageLayout)):
        layout = layout.child
    return layout


def layout_find(layout: ArrayLayout, cls: type) -> Any:
    """Return the first node of type *cls* in the wrapper chain, or *None*."""
    node: ArrayLayout | None = layout
    while node is not None:
        if isinstance(node, cls):
            return node
        node = getattr(node, "child", None)
    return None


def layout_with_terminal(layout: ArrayLayout,
                         new_terminal: TerminalLayout) -> ArrayLayout:
    if isinstance(layout, (LinearLayout, RectangularLayout, ImageLayout)):
        return new_terminal
    return replace(layout, child=layout_with_terminal(layout.child, new_terminal))


def layout_instance_scope(layout: ArrayLayout) -> InstanceScope:
    """The instance scope derived from *layout*: that of its
    :class:`HardwareInstance`, if any, else :attr:`InstanceScope.GLOBAL`."""
    inst = layout_find(layout, InstancedLayout)
    if inst is not None and inst.hardware_instance is not None:
        return inst.hardware_instance.scope
    return InstanceScope.GLOBAL


def layout_storage_kind(layout: ArrayLayout) -> StorageKind:
    """The storage kind implied by the layout alone. The holder may refine
    :attr:`StorageKind.GLOBAL_BUFFER` to :attr:`StorageKind.CONSTANT_BUFFER`.
    """
    if isinstance(layout_terminal(layout), ImageLayout):
        return StorageKind.IMAGE
    scope = layout_instance_scope(layout)
    if scope == InstanceScope.WORKGROUP:
        return StorageKind.LOCAL_MEMORY
    if scope == InstanceScope.WORK_ITEM:
        return StorageKind.PRIVATE_MEMORY
    return StorageKind.GLOBAL_BUFFER


def _drop_pw_aff_inputs(pw: nisl.PwAff, axis_names: Sequence[str]
                        ) -> nisl.PwAff:
    """Return *pw* as a function of only *axis_names*. The dropped inputs
    must not be involved in *pw*."""
    dropped = sorted(set(_pw_aff_in_names(pw)) - set(axis_names))
    if not dropped:
        return _align_pw_aff(pw, axis_names)
    if pw.involves_dims(dropped):
        raise LayoutError(f"layout component '{pw}' depends on axes "
                          f"{dropped}")
    from loopy.symbolic import guarded_pwaff_from_expr
    expr = _pw_aff_as_expr(pw)
    params = sorted(_deps(expr) - set(axis_names))
    dom = nisl.Set.universe(nisl.Space.from_names(param=params,
                                                  out=tuple(axis_names)))
    return _align_pw_aff(guarded_pwaff_from_expr(dom.var_pw_affs, expr),
                         axis_names)


def layout_without_instances(layout: ArrayLayout,
                             axis_names: Sequence[str]) -> ArrayLayout:
    """Return the per-instance layout of *layout*: for an
    :class:`InstancedLayout`, its :attr:`~InstancedLayout.child`, as a layout
    over the logical axes *axis_names* (which must exclude the instance
    axes). Other layouts are returned unchanged.

    :raises LayoutError: if the child depends on an instance axis (which
        violates the uniform-allocation restriction).
    """
    if not isinstance(layout, InstancedLayout):
        return layout

    def rec(node: ArrayLayout) -> ArrayLayout:
        if isinstance(node, VectorLayout):
            return replace(node,
                    lane_expr=_drop_pw_aff_inputs(node.lane_expr, axis_names),
                    child=cast("LinearLayout | RectangularLayout",
                               rec(node.child)))
        if isinstance(node, SeparateLayout):
            return replace(node,
                    selector_exprs=tuple(_drop_pw_aff_inputs(s, axis_names)
                                         for s in node.selector_exprs),
                    child=rec(node.child))
        if isinstance(node, LinearLayout):
            if _deps(node.expr) - set(axis_names) & layout.instance_axes():
                raise LayoutError("linear layout depends on an instance axis")
            return node
        if isinstance(node, RectangularLayout):
            if any(ax.logical_axis not in axis_names for ax in node.axes):
                raise LayoutError("rectangular layout refers to an instance "
                                  "axis")
            return node
        raise LayoutError(f"unexpected child layout '{type(node).__name__}' "
                          "of an InstancedLayout")

    return rec(layout.child)


def layout_vector_length(layout: ArrayLayout) -> int:
    """The logical lane count of the :class:`VectorLayout` in *layout*, or
    1 if there is none."""
    vec = layout_find(layout, VectorLayout)
    return 1 if vec is None else vec.length


def layout_is_resolved(layout: ArrayLayout | type[auto]) -> bool:
    if layout is auto:
        return False
    term = layout_terminal(cast("ArrayLayout", layout))
    if isinstance(term, RectangularLayout):
        return term.is_resolved
    return True

# }}}


# {{{ index maps and pullback

def _index_map_exprs(index_map: nisl.Map) -> dict[str, ArithmeticExpression]:
    """Return per-output-axis Pymbolic expressions of a single-valued
    quasi-affine map, in terms of its input dimensions and parameters."""
    if not index_map.domain().is_empty():
        try:
            pma = index_map.as_pw_multi_aff()
        except Exception as e:
            raise LayoutError(f"index map '{index_map}' is not single-valued: "
                              f"{e}") from e
    else:
        raise LayoutError("index map has an empty domain")

    result: dict[str, ArithmeticExpression] = {}
    for name in index_map.space.dimtype_to_names[DimType.out]:
        pw = pma[name]
        expr = _pw_aff_as_expr(pw)
        if _deps(expr) & {"_lpy_e"}:
            raise LayoutError(f"index map '{index_map}' has unresolved "
                              "existentially quantified variables")
        result[name] = expr
    return result


def _pullback_pw_aff(pw: nisl.PwAff, index_map: nisl.Map) -> nisl.PwAff:
    from loopy.symbolic import guarded_pwaff_from_expr
    env = _index_map_exprs(index_map)
    expr = _subst(_pw_aff_as_expr(pw), env)
    in_names = index_map.space.dimtype_to_names[DimType.in_]
    # Only keep parameters that are actually referenced, so that
    # depends_on() of the pulled-back layout does not report parameters
    # merely present in the space of *index_map*.
    params = sorted(_deps(expr) - set(in_names))
    dom = nisl.Set.universe(nisl.Space.from_names(param=params, out=in_names))
    return guarded_pwaff_from_expr(dom.var_pw_affs, expr)


def affine_coefficients(
            expr: ArithmeticExpression, names: Sequence[str]
        ) -> tuple[ArithmeticExpression,
                   dict[str, ArithmeticExpression]] | None:
    """If *expr* is affine in the variables *names* with coefficients that do
    not depend on *names*, return ``(constant, {name: coefficient})``.
    Quasi-affine identities such as ``2*(i//2) + i%2 == i`` are recognized
    when *expr* is quasi-affine in all its variables. Otherwise return
    *None*.
    """
    from pymbolic.mapper.coefficient import CoefficientCollector

    from loopy.symbolic import simplify_via_aff

    name_set = set(names)

    def collect(e: ArithmeticExpression):
        try:
            coeffs = CoefficientCollector(list(names))(e)
        except (NotImplementedError, RuntimeError, TypeError, ValueError):
            return None
        const: ArithmeticExpression = 0
        result: dict[str, ArithmeticExpression] = {}
        for k, c in coeffs.items():
            if _deps(c) & name_set:
                return None
            if k == 1:
                const = cast("ArithmeticExpression", c)
            elif isinstance(k, p.Variable) and k.name in name_set:
                result[k.name] = cast("ArithmeticExpression", c)
            else:
                return None
        if _deps(const) & name_set:
            return None
        return _simplify(const), {n: _simplify(result.get(n, 0)) for n in names}

    res = collect(_simplify(expr))
    if res is None:
        res = collect(cast("ArithmeticExpression", simplify_via_aff(expr)))
    return res


def _domain_extents(index_map: nisl.Map
                    ) -> dict[str, ArithmeticExpression | None]:
    """Per-input-axis extents (``max + 1``) of the bounding box of the domain
    of *index_map* (for physical extents of views, never for logical
    validity), or *None* where unbounded or not expressible."""
    from loopy.symbolic import pw_aff_to_expr
    dom = index_map.domain()
    result: dict[str, ArithmeticExpression | None] = {}
    in_names = index_map.space.dimtype_to_names[DimType.in_]
    if dom.is_empty() or not dom.is_bounded():
        return dict.fromkeys(in_names)
    for name in in_names:
        try:
            hi = dom.dim_max(name)
            result[name] = _simplify(
                    cast("ArithmeticExpression", pw_aff_to_expr(hi)) + 1)
        except Exception:
            result[name] = None
    return result


def _pullback_rectangular(layout: RectangularLayout, index_map: nisl.Map
                          ) -> RectangularLayout | None:
    """If the composed address of *layout* with *index_map* is affine in the
    new axes, with coefficients that do not depend on them, return the
    equivalent :class:`RectangularLayout` over the new axes (with origin
    zero), else *None*."""
    if not layout.is_resolved:
        return None
    env = _index_map_exprs(index_map)
    in_names = index_map.space.dimtype_to_names[DimType.in_]
    addr = layout.element_index(env)
    aff = affine_coefficients(addr, in_names)
    if aff is None:
        return None
    const, coeffs = aff
    extents = _domain_extents(index_map)
    result = RectangularLayout(
            axes=tuple(
                RectangularPhysicalAxis(
                    logical_axis=name, origin=0,
                    extent=extents[name], stride=coeffs[name])
                for name in in_names
                # Non-singleton axes the address does not depend on are left
                # out (as for the lane axis of a vector child); whether the
                # complete layout remains injective is the caller's
                # responsibility. Singleton axes are kept (with whatever
                # stride), so that the layout covers all axes.
                if not (is_integer(coeffs[name]) and coeffs[name] == 0
                        and not (is_integer(extents[name])
                                 and cast("int", extents[name]) <= 1))),
            base_offset=const)
    try:
        _check_rectangular_overlap(result, "<pullback>")
    except LayoutError:
        return None
    return result


def pullback_layout(layout: ArrayLayout, index_map: nisl.Map) -> ArrayLayout:
    """Reexpress *layout* for a view: if *layout* denotes ``L: X -> P`` and
    *index_map* denotes ``f: Y -> X``, return ``L ∘ f: Y -> P``.

    A :class:`RectangularLayout` terminal stays rectangular (over the axes of
    *Y*, with origin zero, possibly negative strides, and physical extents
    from the bounding box of the domain of *index_map*) if the composed
    address is affine in the axes of *Y* with coefficients independent of
    them. Otherwise it becomes a :class:`LinearLayout` with the same element
    extent. The caller must ensure that *index_map* is injective on the
    view's shape.
    """
    if isinstance(layout, RectangularLayout):
        rect = _pullback_rectangular(layout, index_map)
        if rect is not None:
            return rect
        env = _index_map_exprs(index_map)
        size = layout.element_extent()
        if size is None:
            raise LayoutError("cannot pull back a rectangular layout with an "
                              "unknown physical extent")
        return LinearLayout(
                expr=_simplify(_subst(layout.address_expression(), env)),
                size=size)
    return layout.pullback(index_map)


def _rename_pw_aff_inputs(pw: nisl.PwAff, renames: Mapping[str, str]
                          ) -> nisl.PwAff:
    pairs = [(old, new) for old, new in renames.items()
             if old in _pw_aff_in_names(pw) and old != new]
    if not pairs:
        return pw
    tmp = [(old, f"_lpy_tmp_ax_rename_{i}") for i, (old, _) in enumerate(pairs)]
    pw = pw.rename_dims(tmp)
    return pw.rename_dims([(f"_lpy_tmp_ax_rename_{i}", new)
                           for i, (_, new) in enumerate(pairs)])


def rename_layout_axes(layout: ArrayLayout, renames: Mapping[str, str]
                       ) -> ArrayLayout:
    """Return *layout* with its logical axes renamed according to *renames*
    (a simultaneous renaming). Unlike :func:`pullback_layout`, this preserves
    the structure of every layout node."""
    renames = {k: v for k, v in renames.items() if k != v}
    if not renames:
        return layout
    env = {old: var(new) for old, new in renames.items()}

    def rn_pw(pw: nisl.PwAff) -> nisl.PwAff:
        return _rename_pw_aff_inputs(pw, renames)

    if isinstance(layout, LinearLayout):
        return replace(layout, expr=_subst(layout.expr, env))
    elif isinstance(layout, RectangularLayout):
        return replace(layout, axes=tuple(
            replace(ax, logical_axis=renames.get(ax.logical_axis,
                                                 ax.logical_axis))
            for ax in layout.axes))
    elif isinstance(layout, ImageLayout):
        return replace(layout, axis_exprs=tuple(
            _subst(e, env) for e in layout.axis_exprs))
    elif isinstance(layout, VectorLayout):
        return replace(layout, lane_expr=rn_pw(layout.lane_expr),
                child=cast("LinearLayout | RectangularLayout",
                           rename_layout_axes(layout.child, renames)))
    elif isinstance(layout, SeparateLayout):
        return replace(layout,
                selector_exprs=tuple(rn_pw(s) for s in layout.selector_exprs),
                child=rename_layout_axes(layout.child, renames))
    elif isinstance(layout, InstancedLayout):
        return replace(layout,
                instances=tuple(_map_instance(inst, rn_pw)
                                for inst in layout.instances),
                child=rename_layout_axes(layout.child, renames))
    else:
        raise TypeError(f"unknown layout type: {type(layout).__name__}")

# }}}


# {{{ separate naming

def separate_object_name(array_name: str, key: Sequence[int]) -> str:
    """The deterministic name of the physical storage object for a
    :class:`SeparateLayout` selector tuple."""
    return f"{array_name}_s{'_'.join(str(i) for i in key)}"

# }}}


# {{{ per-object specialization of separate layouts

def _fold_conditionals(expr: object) -> object:
    """Constant-fold :class:`pymbolic.primitives.If` nodes whose conditions
    are comparisons (or conjunctions of comparisons) of integer constants."""
    if expr is auto or expr is None:
        return expr

    from pymbolic.mapper import IdentityMapper

    class _Folder(IdentityMapper[[]]):
        def map_comparison(self, expr: p.Comparison) -> Expression:
            left = self.rec(expr.left)
            right = self.rec(expr.right)
            if is_integer(left) and is_integer(right):
                import operator
                op = {"==": operator.eq, "!=": operator.ne,
                      "<": operator.lt, "<=": operator.le,
                      ">": operator.gt, ">=": operator.ge}[expr.operator]
                return bool(op(left, right))
            return p.Comparison(left, expr.operator, right)

        def map_logical_and(self, expr: p.LogicalAnd) -> Expression:
            children = [self.rec(ch) for ch in expr.children]
            if any(ch is False for ch in children):
                return False
            children = [ch for ch in children if ch is not True]
            if not children:
                return True
            if len(children) == 1:
                return children[0]
            return p.LogicalAnd(tuple(children))

        def map_if(self, expr: p.If) -> Expression:
            cond = self.rec(expr.condition)
            if cond is True:
                return self.rec(expr.then)
            if cond is False:
                return self.rec(expr.else_)
            return p.If(cond, self.rec(expr.then), self.rec(expr.else_))

    return _Folder()(cast("Expression", expr))


def make_per_object_expression(
            selector_axes: Sequence[str],
            keys: Sequence[Sequence[int]],
            values: Sequence[ArithmeticExpression],
        ) -> ArithmeticExpression:
    """Return an expression over the logical axes *selector_axes* that takes
    the value ``values[i]`` on the storage object ``keys[i]``. Used to give
    each object of a :class:`SeparateLayout` (with projection selectors) its
    own runtime strides and offset. :meth:`SeparateLayout.object_child`
    resolves the expression for one object."""
    assert len(keys) == len(values) and keys

    def cond(key: Sequence[int]) -> Expression:
        comps = [p.Comparison(var(ax), "==", int(k))
                 for ax, k in zip(selector_axes, key, strict=True)]
        return comps[0] if len(comps) == 1 else p.LogicalAnd(tuple(comps))

    result: ArithmeticExpression = values[-1]
    for key, val in zip(keys[-2::-1], values[-2::-1], strict=True):
        result = cast("ArithmeticExpression", p.If(cond(key), val, result))
    return result


def _fix_pw_aff_axes(pw: nisl.PwAff, values: Mapping[str, int],
                     remove: bool) -> nisl.PwAff:
    from loopy.symbolic import guarded_pwaff_from_expr
    in_names = _pw_aff_in_names(pw)
    if not set(values) & set(in_names):
        return pw
    expr = _simplify(_subst(_pw_aff_as_expr(pw), values))
    new_in = ([n for n in in_names if n not in values] if remove
              else list(in_names))
    params = sorted(_deps(expr) - set(new_in))
    dom = nisl.Set.universe(nisl.Space.from_names(param=params, out=new_in))
    return guarded_pwaff_from_expr(dom.var_pw_affs, expr)


def _subst_fold(expr: object, values: Mapping[str, int]) -> object:
    if expr is auto or expr is None:
        return expr
    return _fold_conditionals(
            _simplify(_subst(cast("ArithmeticExpression", expr), values)))


def substitute_axis_values(layout: ArrayLayout, values: Mapping[str, int],
                           remove_axes: bool = False) -> ArrayLayout:
    """Substitute the constant *values* for the logical axes named by its
    keys throughout *layout*. If *remove_axes* is *True*, those axes are
    also removed from the layout (giving a layout on the fiber of the
    logical shape with the axes fixed); otherwise the structure, including
    the set of logical axes, is unchanged."""
    def fix_pw(pw: nisl.PwAff) -> nisl.PwAff:
        return _fix_pw_aff_axes(pw, values, remove_axes)

    def sf(expr: Any) -> Any:
        return _subst_fold(expr, values)

    if isinstance(layout, LinearLayout):
        return replace(layout, expr=sf(layout.expr), size=sf(layout.size))
    elif isinstance(layout, RectangularLayout):
        base = sf(layout.base_offset)
        axes = []
        for ax in layout.axes:
            if remove_axes and ax.logical_axis in values:
                if base is auto or ax.stride is auto:
                    raise LayoutError("cannot fix an axis with an auto stride "
                                      "or offset")
                base = _simplify(base
                        + (values[ax.logical_axis] - sf(ax.origin))
                        * sf(ax.stride))
                continue
            axes.append(replace(ax, origin=sf(ax.origin),
                                extent=sf(ax.extent), stride=sf(ax.stride)))
        return replace(layout, axes=tuple(axes), base_offset=base)
    elif isinstance(layout, ImageLayout):
        return replace(layout, axis_exprs=tuple(sf(e) for e in layout.axis_exprs))
    elif isinstance(layout, VectorLayout):
        return replace(layout, lane_expr=fix_pw(layout.lane_expr),
                child=cast("LinearLayout | RectangularLayout",
                           substitute_axis_values(layout.child, values,
                                                  remove_axes)))
    elif isinstance(layout, SeparateLayout):
        return replace(layout,
                selector_exprs=tuple(fix_pw(s) for s in layout.selector_exprs),
                child=substitute_axis_values(layout.child, values, remove_axes))
    elif isinstance(layout, InstancedLayout):
        return replace(layout,
                instances=tuple(_map_instance(inst, fix_pw)
                                for inst in layout.instances),
                child=substitute_axis_values(layout.child, values, remove_axes))
    else:
        raise TypeError(f"unknown layout type: {type(layout).__name__}")


def separate_object_shape_and_layout(
            layout: SeparateLayout,
            shape: nisl.Set,
            axis_names: Sequence[str],
            key: Sequence[int],
        ) -> tuple[nisl.Set, tuple[str, ...], ArrayLayout]:
    """Return the logical shape, axis names and layout of the single
    storage object *key* of *layout*, i.e. of the selector fiber.

    If all selectors are projections onto logical axes, those axes are
    fixed and removed (the object is an array of lower rank). Otherwise the
    shape is restricted to the fiber and the axes are kept.
    """
    values = layout.selector_axis_values(key)
    if values is not None:
        fiber = shape
        for ax, k in values.items():
            fiber = fiber.fix_dim(ax, k)
        fiber = fiber.project_out(sorted(values))
        new_axes = tuple(ax for ax in axis_names if ax not in values)
        from loopy.kernel.shape import canonicalize_shape
        fiber = canonicalize_shape(fiber, new_axes)
        child = substitute_axis_values(layout.child, values, remove_axes=True)
        return fiber, new_axes, child.align_to_shape(fiber)

    from loopy.symbolic import guarded_pwaff_from_expr
    fiber = shape
    for sel, k in zip(layout.selector_exprs, key, strict=True):
        v = fiber.var_pw_affs
        fiber = fiber & guarded_pwaff_from_expr(
                v, _pw_aff_as_expr(sel)).eq_set(int(k))
    return fiber, tuple(axis_names), layout.child

# }}}


# {{{ validation

def validate_layout(layout: ArrayLayout, logical_shape: nisl.Set,
                    name: str = "<array>") -> None:
    """Check structural well-formedness of *layout* relative to
    *logical_shape*: wrapper ordering, named-space alignment, component
    totality and ranges. Injectivity is *not* checked; it is a provider
    contract.

    :raises LayoutError: on failure.
    """
    axis_names = _shape_axis_names(logical_shape)

    # {{{ wrapper ordering

    level = 0
    node: ArrayLayout = layout
    seen_instanced = False
    seen_vector = False
    while True:
        if isinstance(node, InstancedLayout):
            if level > 0:
                raise LayoutError(f"'{name}': InstancedLayout must be outermost")
            level = 1
            seen_instanced = True
            hw = [i for i in node.instances if isinstance(i, HardwareInstance)]
            seq = [i for i in node.instances if isinstance(i, SequentialInstance)]
            if len(hw) > 1 or len(seq) > 1:
                raise LayoutError(f"'{name}': at most one hardware and one "
                        "sequential instance spec allowed")
            if hw and not isinstance(node.instances[0], HardwareInstance):
                raise LayoutError(f"'{name}': hardware instance must come first")
            for h in hw:
                if h.scope == InstanceScope.GLOBAL:
                    raise LayoutError(f"'{name}': hardware instance scope "
                            "must be WORKGROUP or WORK_ITEM")
                if h.scope == InstanceScope.WORKGROUP and h.local_mappings:
                    raise LayoutError(f"'{name}': WORKGROUP instance may not "
                            "have local mappings")
            node = node.child
        elif isinstance(node, SeparateLayout):
            if level >= 2:
                raise LayoutError(f"'{name}': SeparateLayout misplaced or "
                        "repeated")
            level = 2
            node = node.child
        elif isinstance(node, VectorLayout):
            if level >= 3:
                raise LayoutError(f"'{name}': VectorLayout repeated")
            level = 3
            seen_vector = True
            if not isinstance(node.child, (LinearLayout, RectangularLayout)):
                raise LayoutError(f"'{name}': VectorLayout child must be a "
                        "LinearLayout or RectangularLayout")
            node = node.child
        elif isinstance(node, (LinearLayout, RectangularLayout, ImageLayout)):
            if isinstance(node, ImageLayout) and (seen_instanced or seen_vector):
                raise LayoutError(f"'{name}': ImageLayout may not appear "
                        "beneath InstancedLayout or VectorLayout")
            break
        else:
            raise LayoutError(f"'{name}': unknown layout node type "
                    f"'{type(node).__name__}'")

    # }}}

    def check_pw(pw: nisl.PwAff, what: str,
                 lo: int | None = None, hi: int | None = None) -> None:
        in_names = _pw_aff_in_names(pw)
        if tuple(in_names) != tuple(axis_names):
            raise LayoutError(f"'{name}': {what} '{pw}' is not aligned to "
                    f"logical axes {tuple(axis_names)}")
        dom = pw.aggregate_domain()
        if not (logical_shape <= dom):
            raise LayoutError(f"'{name}': {what} '{pw}' is not defined on the "
                    f"entire logical shape '{logical_shape}'")
        if lo is not None or hi is not None:
            graph = _pw_value_set(pw, logical_shape)
            v = graph.var_pw_affs
            bad = graph.empty_like_me()
            if lo is not None:
                bad = bad | (graph & v["_lpy_layout_val"].lt_set(lo))
            if hi is not None:
                bad = bad | (graph & v["_lpy_layout_val"].ge_set(hi))
            if not bad.is_empty():
                raise LayoutError(f"'{name}': {what} '{pw}' takes values "
                        f"outside [{lo}, {hi}) on the logical shape")

    node = layout
    while True:
        if isinstance(node, InstancedLayout):
            for inst in node.instances:
                for pw in _instance_pw_affs(inst):
                    check_pw(pw, "instance mapping", lo=0)
            node = node.child
        elif isinstance(node, SeparateLayout):
            if len(node.selector_extents) != len(node.selector_exprs):
                raise LayoutError(f"'{name}': selector extents mismatch")
            for s, n in zip(node.selector_exprs, node.selector_extents,
                            strict=True):
                if not is_integer(n) or n <= 0:
                    raise LayoutError(f"'{name}': selector extent must be a "
                            "positive compile-time integer")
                check_pw(s, "separate selector", lo=0, hi=n)
                if s.space.param_names and any(
                        s.involves_dims([pn]) for pn in s.space.param_names):
                    raise LayoutError(f"'{name}': separate selector '{s}' "
                            "may not depend on parameters")
            node = node.child
        elif isinstance(node, VectorLayout):
            if not is_integer(node.length) or node.length <= 0:
                raise LayoutError(f"'{name}': vector length must be a positive "
                        "compile-time integer")
            check_pw(node.lane_expr, "vector lane", lo=0, hi=node.length)
            node = node.child
        else:
            break

    term = node
    if isinstance(term, RectangularLayout):
        seen: set[str] = set()
        for ax in term.axes:
            if ax.logical_axis not in axis_names:
                raise LayoutError(f"'{name}': rectangular layout axis "
                        f"'{ax.logical_axis}' is not a logical axis")
            if ax.logical_axis in seen:
                raise LayoutError(f"'{name}': rectangular layout axis "
                        f"'{ax.logical_axis}' repeated")
            seen.add(ax.logical_axis)
            # FIXME: The design calls for negative strides to require an
            # explicit LinearLayout. They are tolerated here because legacy
            # callable argument descriptors (from SubArrayRefs with negative
            # steps) still produce them.
        _check_rectangular_overlap(term, name)
        _check_rectangular_covers_shape(term, logical_shape, name)
    elif isinstance(term, LinearLayout):
        if term.size is None:
            raise LayoutError(f"'{name}': LinearLayout requires a size")


def _pw_value_set(pw: nisl.PwAff, shape: nisl.Set) -> nisl.Set:
    from loopy.symbolic import guarded_pwaff_from_expr
    extra = pw.space.param_names - shape.space.param_names
    if extra:
        shape = shape.add_dims(DimType.param, sorted(extra))
    graph = shape.add_dims(DimType.out, ["_lpy_layout_val"])
    v = graph.var_pw_affs
    return graph & v["_lpy_layout_val"].eq_set(
            guarded_pwaff_from_expr(v, _pw_aff_as_expr(pw)))


def _check_rectangular_covers_shape(
            layout: RectangularLayout, logical_shape: nisl.Set, name: str
        ) -> None:
    """Check that the logical shape lies within the declared physical box
    ``origin <= axis < origin + extent`` of each rectangular axis. Axes whose
    origin or extent is unknown or not quasi-affine are skipped."""
    from loopy.diagnostic import ExpressionToAffineConversionError
    from loopy.symbolic import guarded_pwaff_from_expr

    for ax in layout.axes:
        if ax.extent is None:
            continue
        extra = sorted((_deps(ax.origin) | _deps(ax.extent))
                       - logical_shape.space.names)
        shape = logical_shape
        if extra:
            shape = shape.add_dims(DimType.param, extra)
        v = shape.var_pw_affs
        try:
            origin = guarded_pwaff_from_expr(v, ax.origin)
            extent = guarded_pwaff_from_expr(v, ax.extent)
        except ExpressionToAffineConversionError:
            continue
        box = v[ax.logical_axis].ge_set(origin) & v[ax.logical_axis].lt_set(
                origin + extent)
        if not (shape <= box):
            raise LayoutError(
                    f"'{name}': logical shape '{logical_shape}' is not contained "
                    f"in the physical extent [{ax.origin}, "
                    f"{ax.origin} + {ax.extent}) of rectangular layout axis "
                    f"'{ax.logical_axis}'")


def _check_rectangular_overlap(layout: RectangularLayout, name: str) -> None:
    axes = [ax for ax in layout.axes
            if not (is_integer(ax.extent) and ax.extent <= 1)]
    if not all(is_integer(ax.extent) and is_integer(ax.stride) for ax in axes):
        return
    if any(cast("int", ax.stride) <= 0 for ax in axes):
        return
    axes = sorted(axes, key=lambda ax: cast("int", ax.stride))
    for prev, nxt in itertools.pairwise(axes):
        if cast("int", nxt.stride) < cast("int", prev.stride) * cast(
                "int", prev.extent):
            raise LayoutError(f"'{name}': strides of axes '{prev.logical_axis}' "
                    f"and '{nxt.logical_axis}' overlap; overlapping layouts "
                    "are not supported (use an explicit LinearLayout if this "
                    "is intended and injective)")

# }}}


# {{{ allocation

def physical_allocation(
            layout: ArrayLayout,
            logical_shape: nisl.Set | None,
            dtype: LoopyType | None = None,
            target: TargetBase | None = None,
            alignment: int | None = None,
        ) -> PhysicalAllocation:
    """Describe the physical objects required for *layout*. Extents are
    declared or structurally derived, never obtained by ranging an address
    expression."""
    kind = layout_storage_kind(layout)
    sep = layout_find(layout, SeparateLayout)
    keys: tuple[tuple[int, ...] | None, ...] = (
            sep.object_keys() if sep is not None else (None,))

    def make_object(key: tuple[int, ...] | None) -> PhysicalStorageObject:
        # Per-object strides/offsets (see make_per_object_expression) are
        # resolved for each object.
        term = layout_terminal(
                layout if key is None
                else cast("SeparateLayout", sep).object_child(key))
        if isinstance(term, ImageLayout):
            extent = None
            image_shape = term.physical_shape
        else:
            extent = term.element_extent()
            image_shape = None

        return PhysicalStorageObject(
                object_key=key, kind=kind,
                element_extent=extent, image_shape=image_shape,
                alignment=alignment,
                vector_length=layout_vector_length(layout))

    return PhysicalAllocation(
            objects=tuple(make_object(key) for key in keys),
            instance_scope=layout_instance_scope(layout))


def runtime_interface(
            layout: ArrayLayout,
            axis_order: Sequence[str],
            dtype: LoopyType | None = None,
            target: TargetBase | None = None,
        ) -> RuntimeArrayInterface | None:
    """Describe host argument validation and allocation for one physical
    object of *layout*, or *None* if the layout defines no host-array ABI.

    The host array has one axis per logical axis that is neither a separate
    selector axis nor an instance axis; vector lanes form a unit-stride host
    axis. Strides are in units of the scalar dtype.
    """
    if isinstance(layout, InstancedLayout):
        return None

    sep_axes: set[str] = set()
    node: ArrayLayout = layout
    if isinstance(node, SeparateLayout):
        axes = node.selector_axes()
        if any(a is None for a in axes):
            return None
        sep_axes = {cast("str", a) for a in axes}
        node = node.child

    vec_axis: str | None = None
    vec_len = 1
    vec_size = 1
    if isinstance(node, VectorLayout):
        vec_axis = node.lane_axis()
        if vec_axis is None:
            return None
        vec_len = node.length
        vec_size = 4 if vec_len == 3 else vec_len
        if target is not None and dtype is not None:
            try:
                vec_dtype = target.vector_dtype(dtype, vec_len)
            except NotImplementedError:
                pass
            else:
                vec_size = int(vec_dtype.itemsize) // int(dtype.itemsize)
        node = node.child

    if not isinstance(node, RectangularLayout):
        return None

    rect_by_axis = {ax.logical_axis: ax for ax in node.axes}
    shape: list[ArithmeticExpression | None] = []
    strides: list[ArithmeticExpression | type[auto]] = []
    equations: list[ParameterEquation] = []

    host_axis = 0
    for name in axis_order:
        if name in sep_axes:
            continue
        if name == vec_axis:
            shape.append(vec_len)
            strides.append(1)
        elif name in rect_by_axis:
            ax = rect_by_axis[name]
            if not (is_integer(ax.origin) and ax.origin == 0):
                return None
            shape.append(ax.extent)
            if ax.stride is auto:
                strides.append(auto)
            else:
                strides.append(_simplify(
                    cast("ArithmeticExpression", ax.stride) * vec_size))
        else:
            return None
        if shape[-1] is not None:
            equations.append(ParameterEquation("shape", host_axis, shape[-1]))
        if strides[-1] is not auto:
            equations.append(ParameterEquation(
                "stride", host_axis, cast("ArithmeticExpression", strides[-1])))
        host_axis += 1

    if node.base_offset is not auto:
        offset: ArithmeticExpression | type[auto] = cast(
                "ArithmeticExpression", node.base_offset)
        equations.append(ParameterEquation(
            "offset", None, _simplify(cast("ArithmeticExpression", offset)
                                      * vec_size)))
    else:
        offset = auto

    byte_size = None
    extent = node.element_extent() if node.is_resolved else None
    if dtype is not None and extent is not None:
        byte_size = _simplify(extent * vec_size * int(dtype.itemsize))

    return RuntimeArrayInterface(
            physical_shape=tuple(shape),
            strides=tuple(strides),
            byte_size=byte_size,
            alignment=None,
            equations=tuple(equations),
            offset=offset)

# }}}


# {{{ factories

def make_linear_layout(expr: object, size: object) -> LinearLayout:
    """Construct a :class:`LinearLayout`. *expr* and *size* may be strings.
    """
    if size is None:
        raise LayoutError("make_linear_layout: size is required")
    return LinearLayout(expr=_parse_expr(expr), size=_parse_expr(size))


def make_strided_layout(
            axes: Sequence[str],
            extents: Sequence[object],
            strides: Sequence[object],
            origins: Sequence[object] | None = None,
            base_offset: object = 0,
        ) -> RectangularLayout:
    """Construct a :class:`RectangularLayout` with explicit strides (in units
    of the terminal element). Entries of *strides* and *base_offset* may be
    :class:`loopy.auto`."""
    if origins is None:
        origins = [0]*len(axes)
    if not (len(axes) == len(extents) == len(strides) == len(origins)):
        raise LayoutError("make_strided_layout: argument lengths differ")

    def parse_or_auto(x: object) -> ArithmeticExpression | type[auto]:
        return auto if x is auto else _parse_expr(x)

    return RectangularLayout(
            axes=tuple(
                RectangularPhysicalAxis(
                    logical_axis=name,
                    origin=_parse_expr(origin),
                    extent=_parse_expr(extent),
                    stride=parse_or_auto(stride))
                for name, extent, stride, origin
                in zip(axes, extents, strides, origins, strict=True)),
            base_offset=parse_or_auto(base_offset))


def _contiguous_strides(
            extents: Sequence[ArithmeticExpression],
            nesting_order: Sequence[int],
            pad_to: Sequence[ArithmeticExpression | None] | None = None,
        ) -> list[ArithmeticExpression]:
    """*nesting_order* lists axis indices from fastest- to slowest-varying."""
    strides: list[ArithmeticExpression] = [0]*len(extents)
    stride: ArithmeticExpression = 1
    for i in nesting_order:
        strides[i] = stride
        stride = _simplify(stride * extents[i])
        if pad_to is not None and pad_to[i] is not None:
            pad = cast("ArithmeticExpression", pad_to[i])
            stride = _simplify(-(-cast("Any", stride) // pad) * pad)
    return strides


def make_c_layout(
            axes: Sequence[str],
            extents: Sequence[object],
            origins: Sequence[object] | None = None,
            base_offset: object = 0,
        ) -> RectangularLayout:
    """A row-major (last axis fastest) :class:`RectangularLayout`."""
    parsed = [_parse_expr(e) for e in extents]
    strides = _contiguous_strides(parsed, list(range(len(parsed)))[::-1])
    return make_strided_layout(axes, parsed, strides, origins, base_offset)


def make_f_layout(
            axes: Sequence[str],
            extents: Sequence[object],
            origins: Sequence[object] | None = None,
            base_offset: object = 0,
        ) -> RectangularLayout:
    """A column-major (first axis fastest) :class:`RectangularLayout`."""
    parsed = [_parse_expr(e) for e in extents]
    strides = _contiguous_strides(parsed, list(range(len(parsed))))
    return make_strided_layout(axes, parsed, strides, origins, base_offset)


def make_image_layout(
            axis_exprs: Sequence[object],
            physical_shape: Sequence[object] | None = None,
        ) -> ImageLayout:
    if not 1 <= len(axis_exprs) <= 3:
        raise LayoutError("images support between 1 and 3 target axes")
    return ImageLayout(
            axis_exprs=tuple(_parse_expr(e) for e in axis_exprs),
            physical_shape=(None if physical_shape is None
                            else tuple(_parse_expr(s) for s in physical_shape)))


def _to_pw_aff(x: nisl.PwAff | str, axis_names: Sequence[str] | None
               ) -> nisl.PwAff:
    if isinstance(x, str):
        if "{" in x:
            pw = _pw_aff_from_string(x)
        else:
            if axis_names is None:
                raise LayoutError(f"cannot interpret '{x}' without axis names")
            if x in axis_names:
                pw = _projection(x, axis_names)
            else:
                from loopy.symbolic import guarded_pwaff_from_expr, parse
                expr = parse(x)
                params = sorted(_deps(expr) - set(axis_names))
                dom = nisl.Set.universe(nisl.Space.from_names(
                    param=params, out=tuple(axis_names)))
                pw = guarded_pwaff_from_expr(dom.var_pw_affs, expr)
    else:
        pw = x
    if axis_names is not None:
        pw = _align_pw_aff(pw, axis_names)
    return pw


def make_vector_layout(
            lane_expr: nisl.PwAff | str,
            length: int,
            child: LinearLayout | RectangularLayout,
            axis_names: Sequence[str] | None = None,
        ) -> VectorLayout:
    """*lane_expr* may be a :class:`namedisl.PwAff`, an ISL string such as
    ``"{ [i] -> [(i mod 4)] }"``, an axis name, or a quasi-affine expression
    string (the latter two require *axis_names*)."""
    if not isinstance(child, (LinearLayout, RectangularLayout)):
        raise LayoutError("VectorLayout child must be a LinearLayout or "
                          "RectangularLayout")
    if not is_integer(length) or length <= 0:
        raise LayoutError("vector length must be a positive integer")
    return VectorLayout(
            lane_expr=_to_pw_aff(lane_expr, axis_names),
            length=int(length), child=child)


def make_separate_layout(
            selector_exprs: Sequence[nisl.PwAff | str],
            selector_extents: Sequence[int],
            child: ArrayLayout,
            axis_names: Sequence[str] | None = None,
        ) -> SeparateLayout:
    """*selector_exprs* entries may be given as for *lane_expr* in
    :func:`make_vector_layout`. *selector_extents* gives the number of
    values (starting at zero) each selector takes; each must be a positive
    compile-time integer."""
    if isinstance(child, (SeparateLayout, InstancedLayout)):
        raise LayoutError("SeparateLayout child may not be a SeparateLayout or "
                          "InstancedLayout")
    if len(selector_exprs) != len(selector_extents):
        raise LayoutError("make_separate_layout: number of selector "
                          "expressions and extents differ")
    for n in selector_extents:
        if not is_integer(n) or n <= 0:
            raise LayoutError(
                    "make_separate_layout: selector extents must be positive "
                    f"compile-time integers, got '{n}'")
    return SeparateLayout(
            selector_exprs=tuple(_to_pw_aff(s, axis_names)
                                 for s in selector_exprs),
            child=child,
            selector_extents=tuple(int(n) for n in selector_extents))


def make_instanced_layout(
            instances: Sequence[InstanceSpec],
            child: ArrayLayout,
        ) -> InstancedLayout:
    if isinstance(child, InstancedLayout):
        raise LayoutError("InstancedLayout may not be nested")
    if isinstance(layout_terminal(child), ImageLayout):
        raise LayoutError("images have no instanced form")
    return InstancedLayout(instances=tuple(instances), child=child)

# }}}


# {{{ stringification

def stringify_layout(layout: ArrayLayout | type[auto]) -> str:
    """A compact, human-readable representation of *layout*. (Not a
    persistence format.)"""
    if layout is auto:
        return "auto"
    if isinstance(layout, LinearLayout):
        return f"linear({layout.expr}; size={layout.size})"
    if isinstance(layout, RectangularLayout):
        def atom(x: object) -> str:
            if x is auto:
                return "auto"
            if x is None or is_integer(x) or isinstance(x, p.Variable):
                return str(x)
            return f"({x})"

        axes = ", ".join(
            f"{ax.logical_axis}"
            + (f"-{atom(ax.origin)}"
               if not (is_integer(ax.origin) and ax.origin == 0) else "")
            + f":{atom(ax.extent)}*{atom(ax.stride)}"
            for ax in layout.axes)
        off_str = ("auto" if layout.base_offset is auto
                   else str(layout.base_offset))
        off = ("" if is_integer(layout.base_offset) and layout.base_offset == 0
               else f"; offset={off_str}")
        return f"rect({axes}{off})"
    if isinstance(layout, ImageLayout):
        return "image({})".format(", ".join(str(e) for e in layout.axis_exprs))
    if isinstance(layout, VectorLayout):
        return (f"vec(lane={_pw_aff_as_expr(layout.lane_expr)}, "
                f"len={layout.length}, {stringify_layout(layout.child)})")
    if isinstance(layout, SeparateLayout):
        sels = ", ".join(str(_pw_aff_as_expr(s)) for s in layout.selector_exprs)
        return f"sep([{sels}], {stringify_layout(layout.child)})"
    if isinstance(layout, InstancedLayout):
        parts = []
        for inst in layout.instances:
            if isinstance(inst, HardwareInstance):
                parts.append(f"{inst.scope.name.lower()}")
            else:
                parts.append("seq({})".format(
                    ", ".join(m.iname for m in inst.mappings)))
        return f"instanced([{', '.join(parts)}], {stringify_layout(layout.child)})"
    raise TypeError(f"unknown layout: {type(layout)}")

# }}}


# {{{ semantic equality

def _values_equal(a: object, b: object) -> bool:
    if a is b:
        return True
    if type(a) is not type(b):
        # e.g. int vs. pymbolic expression
        from pymbolic.primitives import is_arithmetic_expression
        if (is_arithmetic_expression(a) and is_arithmetic_expression(b)
                and a is not None and b is not None):
            from loopy.symbolic import is_expression_equal
            return is_expression_equal(a, b)
        return False
    if isinstance(a, tuple):
        assert isinstance(b, tuple)
        return len(a) == len(b) and all(
                _values_equal(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, p.ExpressionNode):
        if a == b:
            return True
        from loopy.symbolic import is_expression_equal
        return is_expression_equal(a, cast("Expression", b))
    if hasattr(a, "__dataclass_fields__") and not isinstance(a, type):
        from dataclasses import fields
        return all(_values_equal(getattr(a, f.name), getattr(b, f.name))
                   for f in fields(cast("Any", a)))
    return a == b


def layouts_equal(a: ArrayLayout | type[auto], b: ArrayLayout | type[auto]
                  ) -> bool:
    """Equality of layouts in which Pymbolic expressions are compared
    semantically (e.g. ``n + 2`` equals ``2 + n``)."""
    return _values_equal(a, b)


def layout_structure_hash(layout: ArrayLayout | type[auto]) -> int:
    """A hash consistent with :func:`layouts_equal`: it covers only the
    structure of the layout, not its expressions."""
    if layout is auto:
        return hash("auto")
    parts: list[object] = []
    node: Any = layout
    while node is not None:
        parts.append(type(node).__name__)
        if isinstance(node, RectangularLayout):
            parts.append(tuple(ax.logical_axis for ax in node.axes))
        node = getattr(node, "child", None)
    return hash(tuple(parts))

# }}}


# {{{ persistent hashing

def update_persistent_hash_for_layout(layout: object, key_hash: Any,
                                      key_builder: Any) -> None:
    key_builder.rec(key_hash, type(layout).__name__)
    if layout is auto:
        return
    from dataclasses import fields
    for f in fields(cast("Any", layout)):
        val = getattr(layout, f.name)
        if isinstance(val, nisl.PwAff):
            key_builder.rec(key_hash, str(val))
        elif isinstance(val, tuple):
            key_builder.rec(key_hash, len(val))
            for v in val:
                if isinstance(v, (str, int)) or v is None:
                    key_builder.rec(key_hash, v)
                elif isinstance(v, nisl.PwAff):
                    key_builder.rec(key_hash, str(v))
                elif hasattr(v, "__dataclass_fields__"):
                    update_persistent_hash_for_layout(v, key_hash, key_builder)
                else:
                    key_builder.rec(key_hash, v)
        elif isinstance(val, Enum):
            key_builder.rec(key_hash, val.name)
        elif hasattr(val, "__dataclass_fields__"):
            update_persistent_hash_for_layout(val, key_hash, key_builder)
        elif val is auto:
            key_builder.rec(key_hash, "auto")
        else:
            key_builder.rec(key_hash, val)

# }}}

# vim: foldmethod=marker
