"""The canonical :class:`Array` value: a logical shape plus a layout.

.. autoclass:: Array
.. autofunction:: make_array
.. autofunction:: layout_from_dim_tags
.. autofunction:: dim_tags_from_layout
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

from dataclasses import dataclass, replace
from functools import cached_property
from typing import TYPE_CHECKING, Any, cast

import namedisl as nisl
import pymbolic.primitives as p
from namedisl import DimType
from pymbolic import var

from loopy.diagnostic import LoopyError
from loopy.kernel import layout as lay
from loopy.kernel.layout import (
    ArrayLayout,
    ImageLayout,
    InstancedLayout,
    RectangularLayout,
    SeparateLayout,
    VectorLayout,
)
from loopy.typing import auto, is_integer


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from pymbolic.typing import ArithmeticExpression, Expression

    from loopy.kernel.array import ArrayDimImplementationTag
    from loopy.target import TargetBase
    from loopy.types import LoopyType


# {{{ Array

@dataclass(frozen=True, eq=False)
class Array:
    """The logical and physical description of one array, without its role.

    .. autoattribute:: shape
    .. autoattribute:: axis_order
    .. autoattribute:: layout
    .. autoattribute:: is_resolved
    .. autoattribute:: num_axes
    .. autoattribute:: axis_names
    .. automethod:: rectangular_shape
    .. automethod:: box
    .. automethod:: linear_strides
    .. automethod:: map_expressions
    .. automethod:: depends_on
    .. automethod:: validate
    """

    shape: nisl.Set | type[auto]
    """The logical shape: the set of valid logical subscript tuples, or
    :class:`loopy.auto` until shape inference has run."""

    axis_order: tuple[str, ...] | type[auto]
    """Names of the logical axes in subscript order. :class:`loopy.auto` only
    if :attr:`shape` is :class:`loopy.auto` and the rank is not known."""

    layout: ArrayLayout | type[auto]

    if __debug__:
        def __post_init__(self) -> None:
            if self.shape is None or self.layout is None:
                raise LoopyError("Array shape and layout may not be None")
            if self.shape is not auto:
                if self.axis_order is auto:
                    raise LoopyError("resolved shape requires an axis order")
                assert isinstance(self.shape, nisl.Set)
                if tuple(self.shape.space.dimtype_to_names[DimType.out]) != tuple(
                        cast("tuple[str, ...]", self.axis_order)):
                    raise LoopyError(
                        f"axis order {self.axis_order} does not match "
                        f"shape set dimensions of '{self.shape}'")

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, Array):
            return NotImplemented
        return (self.axis_order == other.axis_order
                and self.shape == other.shape
                and lay.layouts_equal(self.layout, other.layout))

    def __hash__(self) -> int:
        return hash((self.axis_order, self.shape,
                     lay.layout_structure_hash(self.layout)))

    # {{{ queries

    @property
    def is_resolved(self) -> bool:
        """Both shape and layout are known, and the layout has no remaining
        :class:`loopy.auto` strides or offsets."""
        return self.shape is not auto and lay.layout_is_resolved(self.layout)

    @property
    def num_axes(self) -> int:
        if self.axis_order is auto:
            raise LoopyError("number of axes of an array with auto shape and "
                             "unknown rank is undefined")
        return len(cast("tuple[str, ...]", self.axis_order))

    @property
    def axis_names(self) -> tuple[str, ...]:
        if self.axis_order is auto:
            raise LoopyError("axis names of an array with auto shape and "
                             "unknown rank are undefined")
        return cast("tuple[str, ...]", self.axis_order)

    def _require_shape(self) -> nisl.Set:
        if self.shape is auto:
            raise LoopyError("shape is not yet known (auto)")
        return cast("nisl.Set", self.shape)

    def _layout_box(self) -> tuple[tuple[ArithmeticExpression,
                                         ArithmeticExpression], ...] | None:
        """Per-axis ``(origin, extent)`` as implied by a legacy-style layout,
        if every logical axis is covered."""
        if self.layout is auto or self.axis_order is auto:
            return None
        layout = cast("ArrayLayout", self.layout)
        result: dict[str, tuple[ArithmeticExpression, ArithmeticExpression]] = {}
        node: ArrayLayout = layout
        if isinstance(node, InstancedLayout):
            return None
        if isinstance(node, SeparateLayout):
            for ax, n in zip(node.selector_axes(), node.selector_extents,
                             strict=True):
                if ax is None:
                    return None
                result[ax] = (0, n)
            node = node.child
        if isinstance(node, VectorLayout):
            ax = node.lane_axis()
            if ax is None:
                return None
            result[ax] = (0, node.length)
            node = node.child
        if not isinstance(node, RectangularLayout):
            return None
        for rax in node.axes:
            if rax.extent is None:
                return None
            result[rax.logical_axis] = (rax.origin, rax.extent)

        if set(result) != set(self.axis_names):
            return None
        return tuple(result[name] for name in self.axis_names)

    @cached_property
    def is_unchecked(self) -> bool:
        """*True* if the shape is a universe set (a rank-known but unchecked
        array, as produced from legacy ``shape=None``)."""
        if self.shape is auto or not self.axis_order:
            return False
        shape = cast("nisl.Set", self.shape)
        return shape.equals(shape.universe_like_me())

    @cached_property
    def _box(self) -> tuple[tuple[ArithmeticExpression,
                                  ArithmeticExpression], ...] | None:
        from loopy.kernel.shape import make_shape_from_extents, shape_box
        shape = self._require_shape()
        if self.is_unchecked:
            return None
        lbox = self._layout_box()
        if lbox is not None:
            try:
                box_set = make_shape_from_extents(
                        [e for _, e in lbox], self.axis_names,
                        origins=[o for o, _ in lbox])
            except LoopyError:
                box_set = None
            if box_set is not None and box_set.equals(shape):
                return lbox
        return shape_box(shape, self.axis_names)

    def box(self) -> tuple[tuple[ArithmeticExpression,
                                 ArithmeticExpression], ...] | None:
        """If the logical shape is exactly a box, return ``(origin, extent)``
        for each axis, otherwise *None*. Where the layout describes the same
        box, its spelling of the extents is preferred."""
        return self._box

    def rectangular_shape(self) -> tuple[ArithmeticExpression, ...]:
        """Return the extents of a zero-based box shape.

        :raises LoopyError: if the shape is not a zero-based box. No bounding
            box is ever substituted.
        """
        box = self._box
        if box is None or not all(is_integer(o) and o == 0 for o, _ in box):
            raise LoopyError(
                    f"shape '{self.shape}' is not a zero-based box and has no "
                    "rectangular (tuple) representation")
        return tuple(e for _, e in box)

    def linear_strides(self) -> tuple[ArithmeticExpression | type[auto], ...]:
        """Per-logical-axis strides in units of the scalar dtype for
        legacy-representable layouts.

        :raises LoopyError: if the layout has no such representation.
        """
        tags = dim_tags_from_layout(self.layout, self.axis_order) \
                if self.layout is not auto and self.axis_order is not auto \
                else None
        if tags is None:
            raise LoopyError("layout has no per-axis stride representation")
        from loopy.kernel.array import (
            FixedStrideArrayDimTag,
            SeparateArrayArrayDimTag,
            VectorArrayDimTag,
        )
        result: list[ArithmeticExpression | type[auto]] = []
        for tag in tags:
            if isinstance(tag, FixedStrideArrayDimTag):
                result.append(tag.stride)
            elif isinstance(tag, VectorArrayDimTag):
                result.append(1)
            elif isinstance(tag, SeparateArrayArrayDimTag):
                result.append(0)
            else:
                raise LoopyError("layout has no per-axis stride representation")
        return tuple(result)

    @property
    def storage_kind(self) -> lay.StorageKind:
        if self.layout is auto:
            return lay.StorageKind.GLOBAL_BUFFER
        return lay.layout_storage_kind(cast("ArrayLayout", self.layout))

    @property
    def instance_scope(self) -> lay.InstanceScope:
        if self.layout is auto:
            return lay.InstanceScope.GLOBAL
        return lay.layout_instance_scope(cast("ArrayLayout", self.layout))

    def physical_allocation(self, dtype: LoopyType | None = None,
                            target: TargetBase | None = None,
                            alignment: int | None = None
                            ) -> lay.PhysicalAllocation:
        if self.layout is auto:
            raise LoopyError("cannot allocate an array with an auto layout")
        return lay.physical_allocation(
                cast("ArrayLayout", self.layout),
                None if self.shape is auto else cast("nisl.Set", self.shape),
                dtype, target, alignment)

    def runtime_interface(self, dtype: LoopyType | None = None,
                          target: TargetBase | None = None
                          ) -> lay.RuntimeArrayInterface | None:
        if self.layout is auto or self.axis_order is auto:
            return None
        return lay.runtime_interface(
                cast("ArrayLayout", self.layout), self.axis_names,
                dtype, target)

    # }}}

    # {{{ transformation

    def map_expressions(self, mapper: Callable[[Expression], Expression]
                        ) -> Array:
        """Apply *mapper* to free names (parameters) in shape and layout.
        Logical axis names are bound and not seen by *mapper*."""
        from loopy.kernel.shape import canonicalize_shape, map_isl_parameters
        shape = self.shape
        if shape is not auto:
            assert isinstance(shape, nisl.Set)
            new_shape = map_isl_parameters(shape, mapper)
            assert isinstance(new_shape, nisl.Set)
            shape = canonicalize_shape(new_shape, self.axis_names)

        layout = self.layout
        if layout is not auto:
            axis_names = () if self.axis_order is auto else self.axis_names
            layout = cast("ArrayLayout", layout).map_expressions(
                    mapper, axis_names)

        if shape is self.shape and layout == self.layout:
            return self
        return replace(self, shape=shape, layout=layout)

    def depends_on(self) -> frozenset[str]:
        from loopy.kernel.shape import shape_depends_on
        result = set(shape_depends_on(self.shape))
        if self.layout is not auto:
            axis_names = () if self.axis_order is auto else self.axis_names
            result |= cast("ArrayLayout", self.layout).depends_on(axis_names)
        return frozenset(result)

    def validate(self, name: str = "<array>") -> None:
        if self.shape is auto or self.layout is auto:
            return
        lay.validate_layout(cast("ArrayLayout", self.layout),
                            cast("nisl.Set", self.shape), name)

    # }}}

    # {{{ stringification / hashing

    def stringify_shape(self) -> str:
        from loopy.kernel.shape import stringify_shape
        if self.shape is auto:
            return "auto"
        box = self._box
        if box is not None and all(is_integer(o) and o == 0 for o, _ in box):
            extents = [e for _, e in box]
            if len(extents) == 1:
                return f"({extents[0]},)"
            return "({})".format(", ".join(str(e) for e in extents))
        return stringify_shape(self.shape, self.axis_names)

    def __str__(self) -> str:
        return (f"Array(shape={self.stringify_shape()}, "
                f"layout={lay.stringify_layout(self.layout)})")

    def update_persistent_hash(self, key_hash: Any, key_builder: Any) -> None:
        key_builder.rec(key_hash, "Array")
        if self.shape is auto:
            key_builder.rec(key_hash, "auto")
        else:
            key_builder.rec(key_hash, str(self.shape))
        key_builder.rec(key_hash,
                        "auto" if self.axis_order is auto else self.axis_order)
        lay.update_persistent_hash_for_layout(self.layout, key_hash, key_builder)

    def __getstate__(self) -> dict[str, Any]:
        return {"shape": self.shape, "axis_order": self.axis_order,
                "layout": self.layout}

    def __setstate__(self, state: dict[str, Any]) -> None:
        for k, v in state.items():
            object.__setattr__(self, k, v)

    # }}}


def make_array(
            shape: object,
            layout: ArrayLayout | type[auto] = auto,
            axis_names: Sequence[str] | None = None,
            order: str | None = None,
        ) -> Array:
    """Construct an :class:`Array`.

    :arg shape: anything accepted by :func:`loopy.kernel.shape.make_shape`.
    :arg layout: an explicit layout, or :class:`loopy.auto`. If
        :class:`loopy.auto` and *order* is given and the shape is a zero-based
        box, a C/F layout is constructed.
    """
    from loopy.kernel.shape import make_shape, shape_rectangular_extents
    set_shape, axis_order = make_shape(shape, axis_names)
    if axis_order is None:
        axis_order = auto

    if layout is auto and order is not None and set_shape is not auto:
        assert isinstance(set_shape, nisl.Set)
        axes = cast("tuple[str, ...]", axis_order)
        extents = (shape if isinstance(shape, tuple)
                   else shape_rectangular_extents(set_shape, axes))
        if extents is None:
            raise LoopyError(f"cannot construct an '{order}'-order layout for "
                             f"non-box shape '{set_shape}'")
        if order in "cC":
            layout = lay.make_c_layout(axes, extents)
        elif order in "fF":
            layout = lay.make_f_layout(axes, extents)
        else:
            raise LoopyError(f"invalid order: '{order}'")

    if layout is not auto and set_shape is not auto:
        layout = cast("ArrayLayout", layout).align_to_shape(
                cast("nisl.Set", set_shape))

    result = Array(shape=set_shape, axis_order=axis_order, layout=layout)
    result.validate()
    return result

# }}}


# {{{ legacy dim tag conversion

def layout_from_dim_tags(
            dim_tags: Sequence[ArrayDimImplementationTag],
            axis_order: Sequence[str],
            extents: Sequence[ArithmeticExpression] | None,
            offset: ArithmeticExpression | type[auto] | None = 0,
            is_image: bool = False,
            storage_extents: Sequence[ArithmeticExpression] | None = None,
            origins: Sequence[ArithmeticExpression] | None = None,
        ) -> ArrayLayout | None:
    """Convert fixed-stride legacy dim tags to a layout.

    :arg extents: per-logical-axis extents, required for ``vec`` and ``sep``
        axes and for allocation.
    :arg storage_extents: per-axis physical extents for allocation (legacy
        ``storage_shape``), defaults to *extents*.
    :returns: *None* if the dim tags are not yet fixed (i.e. still contain
        computed strides).
    """
    from loopy.kernel.array import (
        ComputedStrideArrayDimTag,
        FixedStrideArrayDimTag,
        SeparateArrayArrayDimTag,
        VectorArrayDimTag,
    )

    if len(dim_tags) != len(axis_order):
        raise LoopyError(
                f"number of dim tags ({len(dim_tags)}) does not match number "
                f"of axes ({len(axis_order)})")

    if any(isinstance(t, ComputedStrideArrayDimTag) for t in dim_tags):
        return None

    if offset is None:
        offset = 0
    if isinstance(offset, str):
        offset = var(offset)

    if storage_extents is None:
        storage_extents = extents
    if origins is None:
        origins = [0]*len(axis_order)

    def extent(i: int) -> ArithmeticExpression:
        if storage_extents is None:
            raise LoopyError("extents required to convert dim tags")
        return storage_extents[i]

    sep_axes = [i for i, t in enumerate(dim_tags)
                if isinstance(t, SeparateArrayArrayDimTag)]
    vec_axes = [i for i, t in enumerate(dim_tags)
                if isinstance(t, VectorArrayDimTag)]
    stride_axes = [i for i, t in enumerate(dim_tags)
                   if isinstance(t, FixedStrideArrayDimTag)]

    if len(vec_axes) > 1:
        raise LoopyError("only one vector axis is supported")

    vec_len = 1
    vec_size = 1
    if vec_axes:
        (vi,) = vec_axes
        if extents is None or not is_integer(extents[vi]):
            raise LoopyError("vector axis must have constant integer length")
        vec_len = int(cast("int", extents[vi]))
        vec_size = 4 if vec_len == 3 else vec_len

    if is_image:
        n_target = 1 + max((cast("FixedStrideArrayDimTag", dim_tags[i]).target_axis
                            for i in stride_axes), default=0)
        axis_exprs: list[ArithmeticExpression] = [0]*n_target
        for i in stride_axes:
            tag = cast("FixedStrideArrayDimTag", dim_tags[i])
            axis_exprs[tag.target_axis] = axis_exprs[tag.target_axis] + (
                    tag.stride * var(axis_order[i]))
        from loopy.symbolic import flatten
        terminal: ArrayLayout = ImageLayout(
                axis_exprs=tuple(flatten(e) for e in axis_exprs),
                physical_shape=(None if extents is None
                                else tuple(extents[i] for i in stride_axes)))
        if vec_axes or sep_axes:
            raise LoopyError("images do not support vec/sep axes")
        return terminal

    def child_stride(s: ArithmeticExpression | type[auto]
                     ) -> ArithmeticExpression | type[auto]:
        if s is auto or vec_size == 1:
            return s
        if is_integer(s):
            if s % vec_size:
                raise LoopyError(f"stride {s} is not divisible by the "
                                 f"vector size {vec_size}")
            return s // vec_size
        return p.FloorDiv(cast("ArithmeticExpression", s), vec_size)

    for i in stride_axes:
        if cast("FixedStrideArrayDimTag", dim_tags[i]).target_axis != 0:
            raise LoopyError("only images support multiple target axes")

    rect = RectangularLayout(
            axes=tuple(
                lay.RectangularPhysicalAxis(
                    logical_axis=axis_order[i],
                    origin=origins[i],
                    extent=extent(i) if storage_extents is not None else None,
                    stride=child_stride(
                        cast("FixedStrideArrayDimTag", dim_tags[i]).stride))
                for i in stride_axes),
            base_offset=offset if vec_size == 1 or offset is auto
            else child_stride(cast("ArithmeticExpression", offset)))

    result: ArrayLayout = rect
    if vec_axes:
        (vi,) = vec_axes
        result = lay.make_vector_layout(
                axis_order[vi], vec_len, rect, axis_names=axis_order)

    if sep_axes:
        sep_extents = []
        for i in sep_axes:
            if extents is None or not is_integer(extents[i]):
                raise LoopyError(
                        f"Axis {i+1} (1-based) is tagged 'sep', but "
                        "does not have constant length.")
            sep_extents.append(int(cast("int", extents[i])))
        result = lay.make_separate_layout(
                [axis_order[i] for i in sep_axes], sep_extents, result,
                axis_names=axis_order)

    return result


def dim_tags_from_layout(
            layout: ArrayLayout | type[auto],
            axis_order: Sequence[str] | type[auto],
        ) -> tuple[ArrayDimImplementationTag, ...] | None:
    """Return a legacy dim-tag view of *layout*, or *None* if the layout is
    not exactly representable by legacy tags."""
    from loopy.kernel.array import (
        FixedStrideArrayDimTag,
        SeparateArrayArrayDimTag,
        VectorArrayDimTag,
    )

    if layout is auto or axis_order is auto:
        return None
    layout = cast("ArrayLayout", layout)
    axis_order = cast("Sequence[str]", axis_order)

    tags: dict[str, ArrayDimImplementationTag] = {}
    node: ArrayLayout = layout
    if isinstance(node, InstancedLayout):
        return None
    if isinstance(node, SeparateLayout):
        for ax in node.selector_axes():
            if ax is None:
                return None
            tags[ax] = SeparateArrayArrayDimTag()
        node = node.child
    vec_size = 1
    if isinstance(node, VectorLayout):
        ax = node.lane_axis()
        if ax is None:
            return None
        tags[ax] = VectorArrayDimTag()
        vec_size = 4 if node.length == 3 else node.length
        node = node.child

    if isinstance(node, RectangularLayout):
        for rax in node.axes:
            stride = rax.stride
            if stride is not auto and vec_size != 1:
                if isinstance(stride, p.FloorDiv) and stride.denominator == vec_size:
                    stride = stride.numerator
                else:
                    from loopy.symbolic import flatten
                    stride = flatten(cast("ArithmeticExpression", stride)
                                     * vec_size)
            tags[rax.logical_axis] = FixedStrideArrayDimTag(stride)
    elif isinstance(node, ImageLayout):
        from pymbolic.mapper.coefficient import CoefficientCollector
        for t, expr in enumerate(node.axis_exprs):
            coeffs = CoefficientCollector()(expr)
            for k, c in coeffs.items():
                if k == 1:
                    if c != 0:
                        return None
                    continue
                if not isinstance(k, p.Variable) or k.name not in axis_order:
                    return None
                tags[k.name] = FixedStrideArrayDimTag(c, target_axis=t)
    else:
        return None

    if set(tags) != set(axis_order):
        return None
    return tuple(tags[name] for name in axis_order)

# }}}

# vim: foldmethod=marker
