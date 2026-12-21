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

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    TypeAlias,
    TypeVar,
    cast,
)

from typing_extensions import Self

from pymbolic import Expression
from pymbolic.primitives import Variable, is_arithmetic_expression
from pytools import ImmutableRecord, memoize_on_first_arg
from pytools.tag import Tag, Taggable

from loopy.diagnostic import LoopyError
from loopy.symbolic import flatten
from loopy.types import LoopyType
from loopy.typing import ShapeType, auto, is_integer


if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping

    import namedisl as nisl
    from pymbolic import ArithmeticExpression

    from loopy.codegen import VectorizationInfo
    from loopy.kernel import LoopKernel
    from loopy.kernel.array_value import Array
    from loopy.kernel.data import ArrayArg, TemporaryVariable
    from loopy.kernel.layout import (
        ArrayLayout,
        InstancedLayout,
        LoweredAccess,
        SeparateLayout,
    )
    from loopy.target import TargetBase

T = TypeVar("T")


__doc__ = """
.. autoclass:: ArrayDimImplementationTag

.. autoclass:: _StrideArrayDimTagBase

.. autoclass:: FixedStrideArrayDimTag

.. autoclass:: ComputedStrideArrayDimTag

.. autoclass:: SeparateArrayArrayDimTag

.. autoclass:: VectorArrayDimTag

.. autodata:: ToDimTagsParseable
    :noindex:

.. class:: ToDimTagsParseable

    See above.

.. autofunction:: parse_array_dim_tags

Access lowering
^^^^^^^^^^^^^^^

Code generators lower each array access through the array's layout
(:attr:`loopy.kernel.array_value.Array.layout`) and dispatch on the resulting
:class:`~loopy.kernel.layout.StorageReference` and coordinate variant.
Offsets and origins are part of the terminal layout's element index and are
not reapplied by code generators (nor by declarations of temporaries in
base storage).

.. autofunction:: lower_array_access
.. autofunction:: get_separate_layout
.. autofunction:: resolve_pending_separate_layout
.. autofunction:: separate_object_names
.. autofunction:: make_separate_object_arg
.. autofunction:: expand_abi_names
.. autofunction:: get_abi_var_descriptor
.. autofunction:: get_access_domain
.. autofunction:: check_current_instance
.. autofunction:: get_instanced_layout
.. autofunction:: per_instance_array
.. autofunction:: strip_instance_indices
.. autofunction:: storage_address_space
"""


# {{{ array dimension tags

class ArrayDimImplementationTag(ImmutableRecord):
    def update_persistent_hash(self, key_hash, key_builder):
        """Custom hash computation function for use with
        :class:`pytools.persistent_dict.PersistentDict`.
        """

        key_builder.rec(key_hash, self.stringify(True).encode("utf8"))


class _StrideArrayDimTagBase(ArrayDimImplementationTag):
    """
    .. attribute :: target_axis

        For objects (such as images) with more than one axis, *target_axis*
        sets which of these indices is being targeted by this dimension.
        Note that there may be multiple dim_tags with the same *target_axis*,
        their contributions are combined additively.

        Note that "normal" arrays only have one *target_axis*.

    .. attribute:: layout_nesting_level

        For determining the stride of :class:`ComputedStrideArrayDimTag`,
        this determines the layout nesting level of this axis.
        This must be a contiguous sequence of unique
        integers starting at 0 in a single :attr:`ArrayBase.dim_tags`.
        The lowest nesting level varies fastest when viewed
        in linear memory.

        May be None on :class:`FixedStrideArrayDimTag`, in which case no
        :class:`ComputedStrideArrayDimTag` instances may occur.
    """

    def depends_on(self):
        raise NotImplementedError()


class FixedStrideArrayDimTag(_StrideArrayDimTagBase):
    """An arg dimension implementation tag for a fixed (potentially
    symbolic) stride.

    .. attribute :: stride

        May be one of the following:

        - A :data:`~pymbolic.typing.Expression`, including an
          integer, indicating the stride in units of the underlying
          array's :attr:`ArrayBase.dtype`.

        - :class:`loopy.auto`, indicating that a new kernel argument
          for this stride should automatically be created.

    The stride is given in units of :attr:`ArrayBase.dtype`.
    """

    def __init__(self, stride, target_axis=0, layout_nesting_level=None):
        if not (
                layout_nesting_level is None
                or
                isinstance(layout_nesting_level, int)):
            raise TypeError("layout_nesting_level must be an int or None")

        _StrideArrayDimTagBase.__init__(self,
                stride=stride, target_axis=target_axis,
                layout_nesting_level=layout_nesting_level)

    def stringify(self, include_target_axis):
        result = ""
        if self.layout_nesting_level is not None:
            result += "N%d:" % self.layout_nesting_level

        import loopy as lp
        if self.stride is lp.auto:
            result += "stride:auto"
        else:
            result += "stride:"+str(self.stride)

        if include_target_axis:
            result += "->%d" % self.target_axis
        return result

    def __str__(self):
        return self.stringify(True)

    def map_expr(self, mapper):
        from loopy.kernel.data import auto

        if self.stride is auto:
            # lp.auto not an expr => do not map
            return self

        return self.copy(stride=mapper(self.stride))

    def depends_on(self):
        from loopy.kernel.data import auto
        from loopy.symbolic import DependencyMapper
        if self.stride is auto:
            return frozenset()

        return DependencyMapper(composite_leaves=auto)(self.stride)


class ComputedStrideArrayDimTag(_StrideArrayDimTagBase):
    """
    .. attribute:: pad_to

        :attr:`ArrayBase.dtype` granularity to which to pad this dimension

    This type of stride arg dim gets converted to
    :class:`FixedStrideArrayDimTag` on input to :class:`ArrayBase` subclasses.
    """

    def __init__(self, layout_nesting_level, pad_to=None, target_axis=0, ):
        if not isinstance(layout_nesting_level, int):
            raise TypeError("layout_nesting_level must be an int")

        _StrideArrayDimTagBase.__init__(self, pad_to=pad_to,
                target_axis=target_axis, layout_nesting_level=layout_nesting_level)

    def stringify(self, include_target_axis):
        result = "N"+str(self.layout_nesting_level)
        if self.pad_to is not None:
            result += "(pad=%s)" % self.pad_to

        if include_target_axis:
            result += "->%d" % self.target_axis

        return result

    def __str__(self):
        return self.stringify(True)

    def map_expr(self, mapper):
        return self

    def depends_on(self):
        return frozenset()


class SeparateArrayArrayDimTag(ArrayDimImplementationTag):
    def stringify(self, include_target_axis):
        return "sep"

    def __str__(self):
        return self.stringify(True)

    def map_expr(self, mapper):
        return self

    def depends_on(self):
        return frozenset()


class VectorArrayDimTag(ArrayDimImplementationTag):
    def stringify(self, include_target_axis):
        return "vec"

    def __str__(self):
        return self.stringify(True)

    def map_expr(self, mapper):
        return self

    def depends_on(self):
        return frozenset()


NESTING_LEVEL_RE = re.compile(r"^N([-0-9]+)(?::(.*)|)$")
PADDED_STRIDE_TAG_RE = re.compile(r"^([a-zA-Z]*)\(pad=(.*)\)$")
TARGET_AXIS_RE = re.compile(r"->([0-9])$")


def _parse_array_dim_tag(tag, default_target_axis, nesting_levels):
    if isinstance(tag, ArrayDimImplementationTag):
        return False, False, tag

    if not isinstance(tag, str):
        raise TypeError("arg dimension implementation tag must be "
                "string or tag object")

    tag = tag.strip()
    is_optional = False
    if tag.endswith("?"):
        tag = tag[:-1]
        is_optional = True

    orig_tag = tag

    if tag == "sep":
        return False, is_optional, SeparateArrayArrayDimTag()
    elif tag == "vec":
        return False, is_optional, VectorArrayDimTag()

    nesting_level_match = NESTING_LEVEL_RE.match(tag)

    if nesting_level_match is not None:
        nesting_level = int(nesting_level_match.group(1))
        tag = nesting_level_match.group(2)
        if tag is None:
            tag = ""
    else:
        nesting_level = None

    has_explicit_nesting_level = nesting_level is not None

    target_axis_match = TARGET_AXIS_RE.search(tag)

    if target_axis_match is not None:
        target_axis = int(target_axis_match.group(1))
        tag = tag[:target_axis_match.start()]
    else:
        target_axis = default_target_axis

    ta_nesting_levels = nesting_levels.get(target_axis, [])

    if tag.startswith("stride:"):
        fixed_stride_descr = tag[7:]
        if fixed_stride_descr.strip() == "auto":
            import loopy as lp
            return (
                    has_explicit_nesting_level, is_optional,
                    FixedStrideArrayDimTag(
                        lp.auto, target_axis,
                        layout_nesting_level=nesting_level))
        else:
            from loopy.symbolic import parse
            return (
                has_explicit_nesting_level, is_optional,
                FixedStrideArrayDimTag(
                    parse(fixed_stride_descr), target_axis,
                    layout_nesting_level=nesting_level))

    else:
        padded_stride_match = PADDED_STRIDE_TAG_RE.match(tag)
        if padded_stride_match is not None:
            tag = padded_stride_match.group(1)

            from loopy.symbolic import parse
            pad_to = parse(padded_stride_match.group(2))
        else:
            pad_to = None

        if tag in ["c", "C"]:
            if nesting_level is not None:
                raise LoopyError("may not specify 'C' array order with explicit "
                        "layout nesting level")

            nesting_level = min(ta_nesting_levels) - 1 if ta_nesting_levels else 0

        elif tag in ["f", "F"]:
            if nesting_level is not None:
                raise LoopyError("may not specify 'C' array order with explicit "
                        "layout nesting level")

            nesting_level = max(ta_nesting_levels) + 1 if ta_nesting_levels else 0

        elif tag == "":
            if nesting_level is None:
                raise LoopyError("invalid dim tag: '%s'" % orig_tag)

        else:
            raise LoopyError("invalid dim tag: '%s'" % orig_tag)

        return (
                has_explicit_nesting_level, is_optional,
                ComputedStrideArrayDimTag(
                    nesting_level, pad_to=pad_to, target_axis=target_axis))


ToDimTagsParseable: TypeAlias = (
    str
    | Sequence[str
    | ArrayDimImplementationTag]
    | dict[str, str])


def parse_array_dim_tags(
            dim_tags: ToDimTagsParseable,
            n_axes: int | None = None,
            use_increasing_target_axes: bool = False,
            dim_names: Sequence[str] | None = None,
        ) -> Sequence[ArrayDimImplementationTag]:
    dim_tags_list: list[str | ArrayDimImplementationTag | None]

    if isinstance(dim_tags, str):
        dim_tags_list = list(dim_tags.split(","))
    elif isinstance(dim_tags, dict):
        dim_tags_dict = dim_tags

        if dim_names is None:
            raise LoopyError("dim_tags may only be given as a dictionary if "
                    "dim_names is available")
        if n_axes is None:
            raise LoopyError("n_axes must be supplied "
                    "if dim_tags is be given as a dictionary")

        assert n_axes == len(dim_names)

        dim_tags_list = [None]*n_axes
        for dim_name, val in dim_tags_dict.items():
            try:
                dim_idx = dim_names.index(dim_name)
            except ValueError:
                raise LoopyError(
                        "'%s' does not name an array axis" % dim_name) from None

            dim_tags_list[dim_idx] = val

        for idim, dim_tag in enumerate(dim_tags):
            if dim_tag is None:
                raise LoopyError("array axis tag for axis %d (1-based) was not "
                        "set by passed dictionary" % (idim + 1))
    else:
        dim_tags_list = list(dim_tags)

    del dim_tags

    default_target_axis = 0

    result: list[ArrayDimImplementationTag] = []

    # a mapping from target axes to used nesting levels
    nesting_levels: dict[int, list[int]] = {}

    target_axis_to_has_explicit_nesting_level: dict[int, bool] = {}

    for iaxis, dim_tag in enumerate(dim_tags_list):
        has_explicit_nesting_level, is_optional, parsed_dim_tag = (
                _parse_array_dim_tag(
                    dim_tag, default_target_axis, nesting_levels))

        if (is_optional
                and n_axes is not None
                and len(result) + (len(dim_tags_list) - iaxis) > n_axes):
            continue

        if isinstance(parsed_dim_tag, _StrideArrayDimTagBase):
            # {{{ check for C/F mixed with explicit layout nesting level specs

            if (parsed_dim_tag.target_axis
                    in target_axis_to_has_explicit_nesting_level):
                if (has_explicit_nesting_level
                        != target_axis_to_has_explicit_nesting_level[
                            parsed_dim_tag.target_axis]):
                    raise LoopyError("may not mix C/F dim_tag specifications with "
                            "explicit specification of layout nesting levels")
            else:
                target_axis_to_has_explicit_nesting_level[
                        parsed_dim_tag.target_axis] = has_explicit_nesting_level

            # }}}

            lnl = parsed_dim_tag.layout_nesting_level
            target_axis = parsed_dim_tag.target_axis
            if lnl is not None:
                if lnl in nesting_levels.get(target_axis, []):
                    raise LoopyError("layout nesting level %d is not unique"
                            " in target axis %d"
                            % (lnl, target_axis))

                nesting_levels.setdefault(target_axis, []) \
                        .append(parsed_dim_tag.layout_nesting_level)

        result.append(parsed_dim_tag)

        if use_increasing_target_axes:
            default_target_axis += 1

    # {{{ check contiguity of nesting levels

    for target_axis, ta_nesting_levels in nesting_levels.items():
        if sorted(ta_nesting_levels) != list(
                range(
                    min(ta_nesting_levels),
                    min(ta_nesting_levels) + len(ta_nesting_levels))):
            raise LoopyError("layout nesting levels '%s' "
                    "for target axis %d not contiguous"
                    % (
                        ",".join(
                            str(nl)
                            for nl in ta_nesting_levels),
                        target_axis))

        ta_nesting_level_increment = -min(ta_nesting_levels)
        for i in range(len(result)):
            if (isinstance(result[i], _StrideArrayDimTagBase)
                    and result[i].target_axis == target_axis
                    and result[i].layout_nesting_level is not None):
                result[i] = result[i].copy(
                        layout_nesting_level=result[i].layout_nesting_level
                        + ta_nesting_level_increment)

    # }}}

    return result


def convert_computed_to_fixed_dim_tags(
            name: str,
            num_user_axes: int | None,
            num_target_axes: int,
            shape: ShapeType | type[auto] | None,
            dim_tags: Sequence[ArrayDimImplementationTag],
        ) -> Sequence[ArrayDimImplementationTag] | None:

    # Just to clarify:
    #
    # - user axes are user-facing--what the user actually uses for indexing.
    #
    # - target axes are implementation facing. Normal in-memory arrays have one.
    #   3D images have three.

    import loopy as lp

    # {{{ pick apart arg dim tags into computed, fixed and vec

    vector_dim = None

    # a mapping from target axes to {layout_nesting_level: dim_tag_index}
    target_axis_to_nesting_level_map: dict[int, dict[int, int]] = {}

    for i, dim_tag in enumerate(dim_tags):
        if isinstance(dim_tag, VectorArrayDimTag):
            if vector_dim is not None:
                raise LoopyError("arg '%s' may only have one vector-tagged "
                        "argument dimension" % name)

            vector_dim = i

        elif isinstance(dim_tag, _StrideArrayDimTagBase):
            if dim_tag.layout_nesting_level is None:
                continue

            nl_map = target_axis_to_nesting_level_map \
                    .setdefault(dim_tag.target_axis, {})
            assert dim_tag.layout_nesting_level not in nl_map
            nl_map[dim_tag.layout_nesting_level] = i

        elif isinstance(dim_tag, SeparateArrayArrayDimTag):
            pass

        else:
            raise LoopyError("invalid array dim tag")

    # }}}

    # {{{ convert computed to fixed stride dim tags

    new_dim_tags = list(dim_tags)

    stride_so_far: ArithmeticExpression | None

    for target_axis in range(num_target_axes):
        if vector_dim is None:
            stride_so_far = 1
        else:
            if shape is None or shape is lp.auto:
                # unable to normalize without known shape
                return None

            assert isinstance(shape, tuple)

            if not is_integer(shape[vector_dim]):
                raise TypeError("shape along vector axis %d of array '%s' "
                        "must be an integer, not an expression ('%s')"
                        % (vector_dim, name, shape[vector_dim]))

            stride_so_far = shape[vector_dim]
            # FIXME: OpenCL-specific
            if stride_so_far == 3:
                stride_so_far = 4

        nesting_level_map = target_axis_to_nesting_level_map.get(target_axis, {})
        nl_keys = sorted(nesting_level_map.keys())

        if not nl_keys:
            continue

        for key in nl_keys:
            dim_tag_index = nesting_level_map[key]
            dim_tag = dim_tags[dim_tag_index]

            if isinstance(dim_tag, ComputedStrideArrayDimTag):
                if stride_so_far is None:
                    raise LoopyError("unable to determine fixed stride "
                            "for axis %d because it is nested outside of "
                            "an 'auto' stride axis"
                            % dim_tag_index)

                new_dim_tags[dim_tag_index] = FixedStrideArrayDimTag(stride_so_far,
                        target_axis=dim_tag.target_axis,
                        layout_nesting_level=dim_tag.layout_nesting_level)

                if shape is None or shape is lp.auto:
                    # unable to normalize without known shape
                    return None
                assert isinstance(shape, tuple)

                shape_axis = shape[dim_tag_index]
                if shape_axis is None:
                    stride_so_far = None
                else:
                    stride_so_far *= shape_axis

                if dim_tag.pad_to is not None:
                    assert stride_so_far is not None
                    stride_so_far = (
                            -(-stride_so_far // dim_tag.pad_to)
                            * dim_tag.pad_to)

            elif isinstance(dim_tag, FixedStrideArrayDimTag):
                stride_so_far = dim_tag.stride

                if stride_so_far is lp.auto:
                    stride_so_far = None

            else:
                raise TypeError("internal error in dim_tag conversion")

    # }}}

    return new_dim_tags

# }}}


# {{{ array base class (for arguments and temporary arrays)

ToShapeLikeConvertible: TypeAlias = (tuple[Expression | str, ...]
                | Expression | type[auto] | str | tuple[str, ...])


def _parse_shape_or_strides(
            x: ToShapeLikeConvertible,
        ) -> ShapeType | type[auto]:
    from pymbolic import parse

    if x == "auto":
        raise ValueError("use of 'auto' as a shape or stride won't work "
                "any more--use loopy.auto instead")

    if x is auto:
        return auto

    x_parsed = x if not isinstance(x, str) else parse(x)

    if isinstance(x_parsed, list):
        raise ValueError("shape can't be a list")

    if isinstance(x_parsed, tuple):
        x_tup: tuple[Expression | str, ...] = x_parsed
    else:
        assert x_parsed is not auto
        x_tup = (cast("Expression", x_parsed),)

    def parse_arith(x: Expression | str) -> ArithmeticExpression:
        res = parse(x) if isinstance(x, str) else x

        # The Fortran parser may do this, but this is (deliberately) outside
        # the behavior allowed by types, because the hope is to phase it out.
        if x is None:
            return x

        assert is_arithmetic_expression(res)
        return res

    return tuple(parse_arith(xi) for xi in x_tup)


@dataclass(frozen=True)
class LegacyLayoutRequest:
    """Legacy layout-related constructor input that could not yet be
    converted into a layout, typically because the shape is not yet known.
    Not canonical state: it is consumed as soon as the layout can be
    constructed.
    """
    dim_tags: tuple[ArrayDimImplementationTag, ...] | None = None
    order: str | None = None
    strides: Any = None
    offset: Any = 0
    storage_shape: tuple[ArithmeticExpression, ...] | None = None
    base_indices: Any = None
    is_image: bool = False
    extents: tuple[ArithmeticExpression, ...] | None = None
    """Legacy shape tuple, retained while the layout is pending, because
    the logical shape set does not preserve extents of empty boxes."""

    def map_exprs(self, mapper: Callable[[Expression], Expression]
                  ) -> LegacyLayoutRequest:
        def m(x: Any) -> Any:
            if x is None or x is auto or isinstance(x, str):
                return x
            return mapper(x)

        def mt(t: Any) -> Any:
            if t is None or t is auto:
                return t
            return tuple(m(x) for x in t)

        return LegacyLayoutRequest(
                dim_tags=(None if self.dim_tags is None
                          else tuple(t.map_expr(mapper) for t in self.dim_tags)),
                order=self.order,
                strides=mt(self.strides),
                offset=m(self.offset),
                storage_shape=mt(self.storage_shape),
                base_indices=mt(self.base_indices),
                is_image=self.is_image,
                extents=mt(self.extents))

    def depends_on(self) -> frozenset[str]:
        from loopy.symbolic import get_dependencies
        result: set[str] = set()
        strides = self.strides if isinstance(self.strides, tuple) else ()
        base_indices = (self.base_indices
                        if isinstance(self.base_indices, tuple) else ())
        for x in [self.offset, *strides, *(self.storage_shape or ()),
                  *base_indices]:
            if x is not None and x is not auto and not isinstance(x, str):
                result |= get_dependencies(x)
            elif isinstance(x, str):
                result.add(x)
        for t in self.dim_tags or ():
            result |= {d if isinstance(d, str) else cast("Any", d).name
                       for d in t.depends_on()}
        return frozenset(result)


def _requests_equal(a: LegacyLayoutRequest | None,
                    b: LegacyLayoutRequest | None) -> bool:
    from loopy.kernel.layout import _values_equal
    return _values_equal(a, b)


_LEGACY_ARRAY_KWARGS = frozenset({
    "shape", "dim_tags", "offset", "dim_names", "strides", "order",
    "storage_shape", "base_indices"})


def _is_default_axis_names(names: Sequence[str]) -> bool:
    from loopy.symbolic import get_default_shape_axis_name
    return all(n == get_default_shape_axis_name(i) for i, n in enumerate(names))


def build_array_from_legacy(
            name: str,
            shape: Any = None,
            dim_tags: Any = None,
            offset: Any = 0,
            dim_names: Sequence[str] | None = None,
            strides: Any = None,
            order: str | None = None,
            storage_shape: Any = None,
            base_indices: Any = None,
            is_image: bool = False,
        ) -> tuple[Array, LegacyLayoutRequest | None]:
    """Convert legacy array constructor arguments into an
    :class:`~loopy.kernel.array_value.Array` and, if the layout cannot be
    determined yet, a :class:`LegacyLayoutRequest`.
    """
    import namedisl as nisl

    from loopy.kernel.array_value import Array, layout_from_dim_tags
    from loopy.kernel.shape import (
        canonicalize_shape,
        make_shape,
        make_shape_from_extents,
        shape_box,
    )
    from loopy.symbolic import get_default_shape_axis_name

    max_target_axes = 3 if is_image else 1
    min_target_axes = 1 if is_image else 0

    unchecked = False
    if shape is None:
        # Legacy 'no shape': an unchecked shape (universe set) of known rank.
        unchecked = True

    if isinstance(offset, str):
        offset = Variable(offset)

    strides_known = strides is not None and strides is not auto
    if strides_known:
        strides = _parse_shape_or_strides(strides)

    # {{{ shape

    set_shape: Any = None
    extents: tuple[ArithmeticExpression, ...] | None = None
    origins: tuple[ArithmeticExpression, ...] | None = None

    if isinstance(shape, (nisl.Set, nisl.BasicSet)) or (
            isinstance(shape, str) and "{" in shape):
        set_shape, axis_order = make_shape(shape, dim_names)
        assert set_shape is not auto
        box = shape_box(set_shape, axis_order)
        if box is not None:
            origins = tuple(o for o, _ in box)
            extents = tuple(e for _, e in box)
        dim_names = axis_order
    elif shape is not auto and shape is not None:
        extents = cast("tuple[ArithmeticExpression, ...]",
                       _parse_shape_or_strides(shape))
        if any(e is None for e in extents):
            from loopy.kernel.shape import ShapeConversionError
            raise ShapeConversionError(
                    f"array '{name}': a shape tuple entry of None is not "
                    "supported; express unconstrained axes explicitly using a "
                    "named set")

    # }}}

    # {{{ check dim_names

    if dim_names is not None:
        dim_names = tuple(dim_names)
        if len(dim_names) != len(set(dim_names)):
            raise LoopyError("dim_names are not unique")

        for n in dim_names:
            if not isinstance(n, str):
                raise LoopyError("found non-string '%s' in dim_names"
                        % type(n).__name__)

    # }}}

    if dim_tags is not None and strides_known:
        raise TypeError("may not specify both strides and dim_tags")

    if dim_tags is None and strides_known:
        dim_tags = [FixedStrideArrayDimTag(s) for s in strides]
        strides = None

    if unchecked:
        if dim_tags is not None:
            n_unchecked = (len(dim_tags.split(",")) if isinstance(dim_tags, str)
                           else len(dim_tags))
        elif strides_known:
            n_unchecked = len(strides)
        elif dim_names is not None:
            n_unchecked = len(dim_names)
        else:
            n_unchecked = 1
        axis_order_u = (tuple(dim_names) if dim_names is not None
                        else tuple(get_default_shape_axis_name(i)
                                   for i in range(n_unchecked)))
        set_shape = nisl.Set.universe(
                nisl.Space.from_names(param=(), out=axis_order_u))
        dim_names = axis_order_u
        if n_unchecked == 1:
            if dim_tags is None and not strides_known:
                dim_tags = [FixedStrideArrayDimTag(1)]
                order = None
            elif dim_tags is not None and not strides_known:
                parsed_u = parse_array_dim_tags(dim_tags, n_axes=1)
                if isinstance(parsed_u[0], ComputedStrideArrayDimTag):
                    dim_tags = [FixedStrideArrayDimTag(1)]

    if dim_tags is not None:
        n_axes = None
        if extents is not None:
            n_axes = len(extents)
        elif set_shape is not None:
            n_axes = len(cast("Sequence[str]", dim_names))
        dim_tags = parse_array_dim_tags(dim_tags,
                n_axes=n_axes,
                use_increasing_target_axes=max_target_axes > 1,
                dim_names=dim_names)

    # {{{ determine number of user axes

    num_user_axes = None
    if extents is not None:
        num_user_axes = len(extents)
    elif set_shape is not None:
        num_user_axes = len(cast("Sequence[str]", dim_names))
    for dim_iterable in [dim_tags, dim_names]:
        if dim_iterable is not None:
            new_num_user_axes = len(dim_iterable)

            if num_user_axes is None:
                num_user_axes = new_num_user_axes
            else:
                if new_num_user_axes != num_user_axes:
                    raise LoopyError(
                        "contradictory values for number of dimensions of "
                        f"array '{name}' from shape, strides, dim_tags, or "
                        f"dim_names: got {new_num_user_axes} but expected "
                        f"{num_user_axes}")

    # }}}

    if order is None and max_target_axes > 1:
        order = "C"

    if dim_tags is None and num_user_axes is not None and order is not None:
        dim_tags = parse_array_dim_tags(num_user_axes*[order],
                n_axes=num_user_axes,
                use_increasing_target_axes=max_target_axes > 1,
                dim_names=dim_names)

    if dim_tags is not None:
        order = None

        target_axes = set()
        for dim_tag in dim_tags:
            if isinstance(dim_tag, _StrideArrayDimTagBase):
                target_axes.add(dim_tag.target_axis)

        if target_axes != set(range(len(target_axes))):
            raise LoopyError("target axes for variable '%s' are non-"
                    "contiguous" % name)

        num_target_axes = len(target_axes)
        if not (min_target_axes <= num_target_axes <= max_target_axes):
            raise LoopyError("%s only supports between %d and %d target axes "
                    "('%s' has %d)" % (
                        "ImageArg" if is_image else "array",
                        min_target_axes, max_target_axes, name,
                        num_target_axes))

        new_dim_tags = convert_computed_to_fixed_dim_tags(
                name, num_user_axes, num_target_axes,
                extents if extents is not None else auto, dim_tags)
        if new_dim_tags is not None:
            dim_tags = new_dim_tags
        dim_tags = tuple(dim_tags)

    # {{{ assemble

    if num_user_axes is not None:
        axis_order: tuple[str, ...] | type[auto] = (
                tuple(dim_names) if dim_names is not None
                else tuple(get_default_shape_axis_name(i)
                           for i in range(num_user_axes)))
    else:
        axis_order = auto

    if isinstance(base_indices, tuple) and extents is not None and origins is None:
        origins = base_indices

    if set_shape is None and extents is not None:
        assert axis_order is not auto
        set_shape = canonicalize_shape(
                make_shape_from_extents(extents, axis_order, origins=origins),
                axis_order)
    if set_shape is None:
        set_shape = auto

    sep_nonconstant = (
            dim_tags is not None and extents is not None
            and any(isinstance(t, SeparateArrayArrayDimTag)
                    and not is_integer(extents[i])
                    for i, t in enumerate(dim_tags)))

    layout: Any = None
    if unchecked and dim_tags is not None and axis_order is not auto and not any(
            isinstance(t, ComputedStrideArrayDimTag) for t in dim_tags):
        layout = layout_from_dim_tags(
                dim_tags, cast("tuple[str, ...]", axis_order), None,
                offset=offset, is_image=is_image)
    elif unchecked and dim_tags is None and order is not None and (
            axis_order is not auto and len(cast("tuple[str, ...]", axis_order)) == 1):
        layout = layout_from_dim_tags(
                (FixedStrideArrayDimTag(1),), cast("tuple[str, ...]", axis_order),
                None, offset=offset, is_image=is_image)
    elif (dim_tags is not None and extents is not None
            and axis_order is not auto and not sep_nonconstant):
        if storage_shape is not None:
            storage_shape = cast("tuple[ArithmeticExpression, ...]",
                                 _parse_shape_or_strides(storage_shape))
        layout = layout_from_dim_tags(
                dim_tags, cast("tuple[str, ...]", axis_order), extents,
                offset=offset, is_image=is_image,
                storage_extents=storage_shape,
                origins=origins)
    elif (dim_tags is not None and set_shape is not auto and extents is None
            and not unchecked):
        raise LoopyError(
                f"array '{name}': a non-box shape requires an explicit layout "
                "(legacy dim tags/strides/order cannot describe its storage)")

    if layout is not None:
        result = Array(shape=set_shape, axis_order=axis_order, layout=layout)
        result.validate(name)
        return result, None

    request = LegacyLayoutRequest(
            dim_tags=dim_tags, order=order,
            strides=strides if strides is auto else None,
            offset=offset,
            storage_shape=storage_shape,
            base_indices=(base_indices if (base_indices is auto
                                           or set_shape is auto) else None),
            is_image=is_image,
            extents=extents)
    return Array(shape=set_shape, axis_order=axis_order, layout=auto), request

    # }}}


class ArrayBase(ImmutableRecord, Taggable):
    """Common base of array-valued kernel arguments and temporaries.

    An array *holds* an :class:`~loopy.kernel.array_value.Array` (its logical
    shape and layout) in :attr:`array`. The remaining attributes describe its
    role. The legacy attributes :attr:`shape`, :attr:`dim_tags`,
    :attr:`offset` and :attr:`dim_names` are computed compatibility views.

    .. autoattribute:: name
    .. autoattribute:: dtype
    .. autoattribute:: array
    .. autoattribute:: shape
    .. autoattribute:: dim_tags
    .. autoattribute:: offset
    .. autoattribute:: dim_names
    .. autoattribute:: alignment
    .. autoattribute:: tags

    .. automethod:: __init__
    .. automethod:: __eq__
    .. automethod:: num_user_axes
    .. automethod:: num_target_axes
    .. automethod:: vector_size

    (supports persistent hashing)
    """
    name: str

    dtype: LoopyType | None
    """The :class:`loopy.types.LoopyType` of the array. If this is *None*,
    :mod:`loopy` will try to continue without knowing the type of this
    array, where the idea is that precise knowledge of the type will become
    available at invocation time.  Calling the kernel
    (via :meth:`loopy.LoopKernel.__call__`)
    automatically adds this type information based on invocation arguments.

    Note that some transformations, such as :func:`loopy.add_padding`
    cannot be performed without knowledge of the exact *dtype*.
    """

    array: Array
    """The canonical logical shape and layout."""

    layout_request: LegacyLayoutRequest | None
    """Pending legacy layout input (not canonical state)."""

    alignment: int | None
    """Memory alignment of the array in bytes. For temporary arrays,
    this ensures they are allocated with this alignment. For arguments,
    this entails a promise that the incoming array obeys this alignment
    restriction.

    Defaults to *None*.

    If an integer N is given, the array would be declared
    with ``__attribute__((aligned(N)))`` in code generation for
    :class:`loopy.CFamilyTarget`.

    .. versionadded:: 2018.1
    """

    tags: frozenset[Tag]
    """A (possibly empty) frozenset of instances of
    :class:`pytools.tag.Tag` intended for
    consumption by an application.

    .. versionadded:: 2020.2.2
    """

    allowed_extra_kwargs: ClassVar[tuple[str, ...]] = ()

    def __init__(self, name, dtype=None, shape=None, dim_tags=None, offset=0,
            dim_names=None, strides=None, order=None, for_atomic=False,
            alignment=None, tags=None, array=None, layout_request=None,
            **kwargs):
        """
        All of the following (except *name*) are optional.

        :arg name: When passed to :class:`loopy.make_kernel`, this may contain
            multiple names separated by commas, in which case multiple arguments,
            each with identical properties, are created for each name.

        :arg array: An :class:`~loopy.kernel.array_value.Array`. If given, none
            of the legacy shape/layout arguments may be given.

        :arg shape: A :class:`namedisl.Set` (or ISL set string), a
            :mod:`numpy`-style tuple of extents (or a string parseable to one),
            or :class:`loopy.auto`. *None* is translated to
            :class:`loopy.auto`.

        :arg dim_tags: A comma-separated list of tags as understood by
            :func:`loopy.kernel.array.parse_array_dim_tags`.

        :arg strides: May be one of the following:

            * None

            * :class:`loopy.auto`. The strides will be determined by *order*
              and the access footprint.

            * a tuple like like :attr:`numpy.ndarray.shape`.

              Each entry of the tuple is also allowed to be a :mod:`pymbolic`
              expression involving kernel parameters, or a (potentially-comma
              separated) or a string that can be parsed to such an expression.

            * A string which can be parsed into the previous form.

        :arg order: "F" or "C" for C (row major) or Fortran
            (column major). Defaults to the *default_order* argument
            passed to :func:`loopy.make_kernel`.
        :arg for_atomic:
            Whether the array is declared for atomic access, and, if necessary,
            using atomic-capable data types.
        :arg offset: Offset from the beginning of the buffer to the point from
            which the strides are counted, in units of the :attr:`dtype`.
            Translated into the layout's base offset.
        :arg alignment: memory alignment in bytes
        :arg tags: An instance of or an Iterable of instances of
            :class:`pytools.tag.Tag`.
        """

        for kwarg_name in kwargs:
            if kwarg_name not in self.allowed_extra_kwargs:
                raise TypeError("invalid kwarg: %s" % kwarg_name)

        import loopy as lp
        from loopy.types import to_loopy_type
        dtype = to_loopy_type(dtype, allow_auto=True, allow_none=True,
                for_atomic=for_atomic)

        if dtype is lp.auto:
            raise ValueError("dtype may not be lp.auto")

        storage_shape = kwargs.pop("storage_shape", None)
        base_indices = kwargs.pop("base_indices", None)
        is_image = kwargs.pop("_is_image", False)

        if array is None:
            array, layout_request = build_array_from_legacy(
                    name, shape=shape, dim_tags=dim_tags, offset=offset,
                    dim_names=dim_names, strides=strides, order=order,
                    storage_shape=storage_shape, base_indices=base_indices,
                    is_image=is_image)
        else:
            if (dim_tags is not None or strides is not None
                    or dim_names is not None or order is not None
                    or storage_shape is not None
                    or base_indices not in (None, auto)
                    or (offset != 0 and offset is not None)):
                raise TypeError("may not pass legacy shape/layout arguments "
                                "together with 'array'")
            from loopy.kernel.array_value import Array
            if not isinstance(array, Array):
                raise TypeError(f"'array' must be an Array, got '{type(array)}'")

        if tags is None:
            tags = frozenset()

        ImmutableRecord.__init__(self,
                name=name,
                dtype=dtype,
                array=array,
                layout_request=layout_request,
                alignment=alignment,
                for_atomic=for_atomic,
                tags=tags,
                **kwargs)

    # {{{ copy with legacy keyword routing

    def _legacy_kwargs(self) -> dict[str, Any]:
        ary = self.array
        req = self.layout_request
        result: dict[str, Any] = {}

        if ary.shape is auto:
            result["shape"] = auto
        elif ary.is_unchecked:
            result["shape"] = None
        elif req is not None and req.extents is not None:
            result["shape"] = req.extents
        else:
            box = ary.box()
            if box is not None:
                result["shape"] = tuple(e for _, e in box)
                origins = tuple(o for o, _ in box)
                if not all(is_integer(o) and o == 0 for o in origins):
                    result["base_indices"] = origins
            else:
                result["shape"] = ary.shape

        if ary.axis_order is not auto and not _is_default_axis_names(
                ary.axis_names):
            result["dim_names"] = ary.axis_names

        if req is not None:
            result["dim_tags"] = req.dim_tags
            result["order"] = req.order
            result["strides"] = req.strides
            result["offset"] = req.offset
            result["storage_shape"] = req.storage_shape
            if req.base_indices is not None:
                result["base_indices"] = req.base_indices
        else:
            result["dim_tags"] = self.dim_tags
            result["offset"] = self.offset
            ss = self._layout_storage_shape()
            if ss is not None:
                result["storage_shape"] = ss
        return result

    def _layout_storage_shape(self) -> tuple[ArithmeticExpression, ...] | None:
        from loopy.kernel.layout import RectangularLayout, layout_terminal
        if self.array.layout is auto:
            return None
        term = layout_terminal(cast("Any", self.array.layout))
        if not isinstance(term, RectangularLayout):
            return None
        box = self.array.box()
        if box is None:
            return None
        rect_ext = {ax.logical_axis: ax.extent for ax in term.axes}
        from loopy.symbolic import is_expression_equal
        result = []
        differs = False
        for name, (_, ext) in zip(self.array.axis_names, box, strict=True):
            if name in rect_ext:
                if not is_expression_equal(rect_ext[name], ext):
                    differs = True
                result.append(rect_ext[name])
            else:
                result.append(ext)
        return tuple(result) if differs else None

    def copy(self, **kwargs: Any) -> Self:
        legacy = {k: kwargs.pop(k) for k in list(kwargs)
                  if k in _LEGACY_ARRAY_KWARGS}
        if legacy:
            if "array" in kwargs:
                raise TypeError("may not pass legacy shape/layout arguments "
                                "together with 'array'")
            if (self.array.layout is not auto and self.layout_request is None
                    and self.dim_tags is None):
                # Layout not representable by legacy tags.
                if not set(legacy) <= {"shape"}:
                    raise LoopyError(
                            f"array '{self.name}': cannot apply legacy layout "
                            f"arguments {sorted(legacy)} to a layout that has "
                            "no legacy representation")
                from loopy.kernel.array_value import make_array
                kwargs["array"] = make_array(
                        legacy["shape"], layout=self.array.layout,
                        axis_names=self.array.axis_names)
                kwargs["layout_request"] = None
            else:
                base = self._legacy_kwargs()
                if legacy.get("dim_tags") is not None:
                    base["strides"] = None
                    base["order"] = None
                if legacy.get("strides") is not None:
                    base["dim_tags"] = None
                if "order" in legacy and "dim_tags" not in legacy:
                    if base.get("dim_tags") is not None:
                        # dim_tags take precedence over order
                        legacy = {k: v for k, v in legacy.items()
                                  if k != "order"}
                if "shape" in legacy and "base_indices" not in legacy:
                    base.pop("base_indices", None)
                base.update(legacy)
                array, request = build_array_from_legacy(
                        kwargs.get("name", self.name),
                        is_image=self.is_image,
                        **base)
                kwargs["array"] = array
                kwargs["layout_request"] = request

        return super().copy(**kwargs)

    # }}}

    # {{{ legacy views

    @property
    def shape(self) -> ShapeType | type[auto]:
        """Deprecated compatibility view: the extents of the (zero-based)
        box shape as a tuple, or :class:`loopy.auto`.

        :raises LoopyError: for a shape that is not a zero-based box.
        """
        if self.array.shape is auto:
            return auto
        if self.array.is_unchecked:
            return None
        if (self.layout_request is not None
                and self.layout_request.extents is not None):
            return self.layout_request.extents
        return self.array.rectangular_shape()

    @property
    def dim_tags(self) -> tuple[ArrayDimImplementationTag, ...] | None:
        """Deprecated compatibility view of the layout as legacy dim tags, or
        *None* if the layout is unknown or has no legacy representation."""
        if self.layout_request is not None:
            return self.layout_request.dim_tags
        from loopy.kernel.array_value import dim_tags_from_layout
        return dim_tags_from_layout(self.array.layout, self.array.axis_order)

    @property
    def offset(self) -> Expression | type[auto] | None:
        """Deprecated compatibility view of the layout's base offset."""
        if self.layout_request is not None:
            return self.layout_request.offset
        from loopy.kernel.layout import (
            RectangularLayout,
            layout_terminal,
            layout_vector_length,
        )
        if self.array.layout is auto:
            return 0
        term = layout_terminal(cast("Any", self.array.layout))
        if not isinstance(term, RectangularLayout):
            return 0
        off = term.base_offset
        vlen = layout_vector_length(cast("Any", self.array.layout))
        if off is auto or vlen == 1:
            return off
        vsize = 4 if vlen == 3 else vlen
        from pymbolic.primitives import FloorDiv
        if isinstance(off, FloorDiv) and off.denominator == vsize:
            return off.numerator
        return flatten(off * vsize)

    @property
    def dim_names(self) -> tuple[str, ...] | None:
        """The logical axis names, or *None* if they are the default names."""
        if self.array.axis_order is auto:
            return None
        names = self.array.axis_names
        if _is_default_axis_names(names):
            return None
        return names

    @property
    def order(self) -> str | None:
        if self.layout_request is not None:
            return self.layout_request.order
        return None

    @property
    def is_image(self) -> bool:
        from loopy.kernel.layout import ImageLayout, layout_terminal
        if self.layout_request is not None:
            return self.layout_request.is_image
        if self.array.layout is auto:
            return False
        return isinstance(layout_terminal(cast("Any", self.array.layout)),
                          ImageLayout)

    @property
    def max_target_axes(self) -> int:
        return 3 if self.is_image else 1

    @property
    def min_target_axes(self) -> int:
        return 1 if self.is_image else 0

    # }}}

    # Without this __hash__ is set to None because this class overrides __eq__.
    # Source: https://docs.python.org/3/reference/datamodel.html#object.__hash__
    def __hash__(self):
        return hash((type(self), self.name, self.dtype, self.array,
                     self.alignment, self.tags))

    def __eq__(self, other):
        return (
                type(self) is type(other)
                and self.name == other.name
                and self.dtype == other.dtype
                and self.array == other.array
                and _requests_equal(self.layout_request, other.layout_request)
                and self.alignment == other.alignment
                and self.for_atomic == other.for_atomic
                and self.tags == other.tags
                )

    def __ne__(self, other):
        return not self.__eq__(other)

    def _with_new_tags(self, tags):
        return self.copy(tags=tags)

    def stringify(self, include_typename):
        import loopy as lp

        info_entries = []
        if include_typename:
            info_entries.append(type(self).__name__)

        assert self.dtype is not lp.auto

        type_str = "<auto/runtime>" if self.dtype is None else str(self.dtype)

        info_entries.append("type: %s" % type_str)

        if self.array.shape is lp.auto:
            info_entries.append("shape: auto")
        else:
            shape_str = self.array.stringify_shape()
            dim_names = self.dim_names
            box = self.array.box()
            if (dim_names is not None and box is not None
                    and all(is_integer(o) and o == 0 for o, _ in box)):
                shape_str = "(%s)" % ", ".join(
                        f"{n}:{e}" for n, (_, e) in zip(dim_names, box,
                                                        strict=True))
            info_entries.append(f"shape: {shape_str}")

        dim_tags = self.dim_tags
        if dim_tags is not None and dim_tags != ():
            info_entries.append("dim_tags: (%s)"
                    % ", ".join(i.stringify(self.max_target_axes > 1)
                        for i in dim_tags))
        elif self.array.layout is not auto and dim_tags is None:
            from loopy.kernel.layout import stringify_layout
            info_entries.append(
                    f"layout: {stringify_layout(self.array.layout)}")

        offset = self.offset
        if offset and offset is not auto:
            info_entries.append(f"offset: {offset}")
        elif offset is auto:
            info_entries.append("offset: auto")

        if self.tags:
            info_entries.append(
                    "tags: {%s}" % (", ".join(str(tag) for tag in self.tags)))

        return "{}: {}".format(self.name, ", ".join(info_entries))

    def __str__(self):
        return self.stringify(include_typename=True)

    def __repr__(self):
        return "<%s>" % self.__str__()

    def update_persistent_hash(self, key_hash, key_builder):
        """Custom hash computation function for use with
        :class:`pytools.persistent_dict.PersistentDict`.
        """

        key_builder.rec(key_hash, type(self).__name__)
        key_builder.rec(key_hash, self.name)
        key_builder.rec(key_hash, self.dtype)
        key_builder.rec(key_hash, self.array)
        key_builder.rec(key_hash, repr(self.layout_request))
        key_builder.rec(key_hash, self.alignment)
        key_builder.rec(key_hash, self.tags)

    def num_target_axes(self):
        from loopy.kernel.layout import ImageLayout, layout_terminal
        if self.array.layout is not auto:
            term = layout_terminal(cast("Any", self.array.layout))
            if isinstance(term, ImageLayout):
                return term.num_target_axes
        target_axes = set()
        for dim_tag in self.dim_tags or ():
            if isinstance(dim_tag, _StrideArrayDimTagBase):
                target_axes.add(dim_tag.target_axis)

        return len(target_axes)

    def num_user_axes(self, require_answer=True):
        if self.array.axis_order is not auto:
            return self.array.num_axes
        if self.dim_tags is not None:
            return len(self.dim_tags)
        if require_answer:
            raise LoopyError("number of user axes of array '%s' cannot be found"
                    % self.name)
        else:
            return None

    def map_exprs(self, mapper: Callable[[Expression], Expression]) -> Self:
        """Return a copy of self with all expressions replaced with what *mapper*
        transformed them into.
        """
        new_array = self.array.map_expressions(mapper)
        new_request = (None if self.layout_request is None
                       else self.layout_request.map_exprs(mapper))
        if new_array is self.array and new_request == self.layout_request:
            result = self
        else:
            result = super().copy(array=new_array, layout_request=new_request)

        if result.layout_request is not None and result.array.shape is not auto:
            # The mapping may have made a pending legacy layout request
            # resolvable (e.g. fix_parameters making a 'sep' extent
            # constant): re-resolve it.
            result = result.copy(shape=result._legacy_kwargs()["shape"])
        return result

    def _vector_axis_index(self) -> int | None:
        from loopy.kernel.layout import VectorLayout, layout_find
        if self.array.layout is auto or self.array.axis_order is auto:
            return None
        vec = layout_find(cast("Any", self.array.layout), VectorLayout)
        if vec is None:
            return None
        ax = vec.lane_axis()
        if ax is None:
            raise LoopyError(f"vector lane of '{self.name}' is not a single axis")
        return self.array.axis_names.index(ax)

    def vector_length(self) -> int:
        from loopy.kernel.layout import layout_vector_length
        if self.array.layout is auto:
            return 1
        return layout_vector_length(cast("Any", self.array.layout))

    def vector_size(self, target: TargetBase) -> int:
        """Return the size of the vector type used for the array
        divided by the basic data type.

        Note: For 3-vectors, this will be 4.
        """
        vlen = self.vector_length()
        if vlen == 1:
            return 1

        assert isinstance(self.dtype, LoopyType)
        vec_dtype = target.vector_dtype(self.dtype, vlen)

        return int(vec_dtype.itemsize) // int(self.dtype.itemsize)

# }}}


def drop_vec_dims(
        dim_tags: tuple[ArrayDimImplementationTag, ...],
        t: tuple[T, ...]) -> tuple[T, ...]:
    assert len(dim_tags) == len(t)
    return tuple(t_i for dim_tag, t_i in zip(dim_tags, t, strict=True)
            if not isinstance(dim_tag, VectorArrayDimTag))


def get_strides(array: ArrayBase) -> tuple[Expression, ...]:
    from pymbolic import var
    result: list[Expression] = []

    if array.dim_tags is None:
        return ()

    for dim_tag in array.dim_tags:
        if isinstance(dim_tag, VectorArrayDimTag):
            result.append(1)

        elif isinstance(dim_tag, FixedStrideArrayDimTag):
            if isinstance(dim_tag.stride, str):
                result.append(var(dim_tag.stride))
            else:
                result.append(dim_tag.stride)

        else:
            raise ValueError("unexpected dim tag type during stride finding: "
                    f"'{type(dim_tag)}'")

    return tuple(result)


# {{{ access lowering

def _layout_needs_access_domain(layout: Any) -> bool:
    """Whether lowering an access through *layout* requires an access domain
    (i.e. whether it contains components that must be proven compile-time
    constant using ISL). Plain terminal layouts are lowered symbolically."""
    from loopy.kernel.layout import SeparateLayout, VectorLayout, layout_find
    return (layout_find(layout, VectorLayout) is not None
            or layout_find(layout, SeparateLayout) is not None)


def get_access_domain(
            kernel: LoopKernel,
            index: Sequence[ArithmeticExpression],
            implemented_domain: nisl.Set | None,
            extra_inames: Collection[str] = (),
        ) -> nisl.Set:
    """Return the execution domain for an access with subscript *index*,
    for use as :attr:`loopy.kernel.layout.LogicalAccess.domain`.

    This is the domain of the inames occurring in *index* (and
    *extra_inames*), intersected with the kernel assumptions and with the
    constraints already implemented by code generation (*implemented_domain*,
    which, e.g., fixes unrolled inames to their current values).
    """
    from loopy.symbolic import get_dependencies

    deps: set[str] = set(extra_inames)
    for idx in index:
        deps |= get_dependencies(idx)
    all_inames = kernel.all_inames()
    inames = frozenset(deps & all_inames)

    dom = kernel.get_inames_domain(inames) & kernel.assumptions

    if implemented_domain is not None:
        import namedisl as nisl
        impl_out = set(implemented_domain.space.dimtype_to_names[
            nisl.DimType.out])
        dom_out = set(dom.space.dimtype_to_names[nisl.DimType.out])
        impl = implemented_domain
        if impl_out - dom_out:
            impl = impl.project_out_except(
                    sorted(impl_out & dom_out), dim_type=nisl.DimType.out)
        dom = dom & impl

    return dom


# {{{ storage instances

ArrayBaseT = TypeVar("ArrayBaseT", bound="ArrayBase")


def get_instanced_layout(ary: ArrayBase) -> InstancedLayout | None:
    """Return the :class:`~loopy.kernel.layout.InstancedLayout` of *ary*, or
    *None* if its storage instances are not explicit."""
    from loopy.kernel.layout import InstancedLayout
    layout = ary.array.layout
    if isinstance(layout, InstancedLayout):
        return layout
    return None


def _instance_axis_positions(ary: ArrayBase) -> tuple[int, ...]:
    inst = get_instanced_layout(ary)
    if inst is None:
        return ()
    inst_axes = inst.instance_axes()
    return tuple(i for i, name in enumerate(ary.array.axis_names)
                 if name in inst_axes)


def per_instance_array(ary: ArrayBaseT) -> ArrayBaseT:
    """Return *ary* as seen within one storage instance: with the instance
    axes removed from its logical shape and with the per-instance (child)
    layout. Returns *ary* unchanged if it has no explicit storage instances.

    The result serves declarations and other consumers of the legacy
    per-axis views (:attr:`ArrayBase.shape`, :attr:`ArrayBase.dim_tags`).
    """
    inst = get_instanced_layout(ary)
    if inst is None:
        return ary

    import namedisl as nisl

    from loopy.kernel.array_value import Array
    from loopy.kernel.layout import layout_without_instances
    from loopy.kernel.shape import canonicalize_shape

    inst_axes = inst.instance_axes()
    names = tuple(n for n in ary.array.axis_names if n not in inst_axes)
    shape = cast("nisl.Set", ary.array.shape)
    shape = canonicalize_shape(
            shape.project_out_except(list(names), dim_type=nisl.DimType.out),
            names)
    return ary.copy(
            array=Array(shape=shape, axis_order=names,
                        layout=layout_without_instances(inst, names)),
            layout_request=None)


def strip_instance_indices(ary: ArrayBase, index: Sequence[T]) -> tuple[T, ...]:
    """Remove the entries for the storage-instance axes from the subscript
    *index* to *ary*, giving a subscript to :func:`per_instance_array`."""
    positions = set(_instance_axis_positions(ary))
    if not positions:
        return tuple(index)
    return tuple(idx for i, idx in enumerate(index) if i not in positions)


def storage_address_space(ary: ArrayBase) -> Any:
    """The :class:`~loopy.AddressSpace` in which *ary* is stored. For arrays
    with explicit storage instances, this is derived from the storage kind of
    the layout (:attr:`~loopy.kernel.array_value.Array.storage_kind`);
    otherwise it is the requested :attr:`address_space`."""
    from loopy.kernel.data import AddressSpace
    from loopy.kernel.layout import StorageKind
    if get_instanced_layout(ary) is not None:
        kind = ary.array.storage_kind
        if kind == StorageKind.LOCAL_MEMORY:
            return AddressSpace.LOCAL
        elif kind == StorageKind.PRIVATE_MEMORY:
            return AddressSpace.PRIVATE
        else:
            raise AssertionError(kind)
    return cast("Any", ary).address_space


def _hw_id_name(is_local: bool, axis: int) -> str:
    return f"_lpy_hw_{'l' if is_local else 'g'}{axis}"


def _replace_hw_indices(expr: Expression) -> Expression:
    from loopy.symbolic import (
        GroupHardwareAxisIndex,
        IdentityMapper,
        LocalHardwareAxisIndex,
    )

    class HwIndexToVar(IdentityMapper[[]]):
        def map_group_hw_index(self, expr: GroupHardwareAxisIndex, /):
            return Variable(_hw_id_name(False, expr.axis))

        def map_local_hw_index(self, expr: LocalHardwareAxisIndex, /):
            return Variable(_hw_id_name(True, expr.axis))

    return HwIndexToVar()(expr)


def check_current_instance(
            kernel: LoopKernel,
            ary: ArrayBase,
            index_exprs: Mapping[str, ArithmeticExpression],
            implemented_domain: nisl.Set | None = None,
            var_subst_map: Mapping[str, Expression] | None = None,
        ) -> None:
    """Prove that the access ``ary[index_exprs]`` (keyed by logical-axis
    name) addresses the *current* storage instance, i.e. that the instance
    keys of its :class:`~loopy.kernel.layout.InstancedLayout` equal the
    current group (and local) hardware IDs.

    In *index_exprs*, :class:`~loopy.symbolic.GroupHardwareAxisIndex` and
    :class:`~loopy.symbolic.LocalHardwareAxisIndex` denote the current IDs,
    and an iname tagged with a hardware axis equals its code generation base
    plus that axis' ID. *var_subst_map* (as in
    :attr:`loopy.codegen.CodeGenerationState.var_subst_map`) supplies the
    expressions code generation uses for inames, if available.

    :raises loopy.kernel.layout.LayoutError: if the access is (or cannot be
        proven not to be) to a noncurrent instance.
    """
    from loopy.kernel.layout import LayoutError, _pw_aff_as_expr, _subst

    inst = get_instanced_layout(ary)
    if inst is None:
        return
    if inst.sequential_instance is not None:
        raise LayoutError(f"'{ary.name}': sequential storage instances are not "
                          "supported yet")

    from loopy.kernel.data import GroupInameTag, LocalInameTag
    from loopy.symbolic import get_dependencies

    all_inames = kernel.all_inames()

    def iname_replacement(iname: str) -> ArithmeticExpression | None:
        tags = kernel.iname_tags_of_type(iname, (GroupInameTag, LocalInameTag))
        if not tags:
            return None
        tag, = tags
        if var_subst_map is not None and iname in var_subst_map:
            return cast("ArithmeticExpression",
                        _replace_hw_indices(var_subst_map[iname]))
        from loopy.kernel.tools import get_hw_axis_base_for_codegen
        from loopy.symbolic import pw_aff_to_expr
        base = pw_aff_to_expr(
                get_hw_axis_base_for_codegen(kernel, iname).as_pw_aff())
        return Variable(_hw_id_name(isinstance(tag, LocalInameTag),
                                    tag.axis)) + base

    pending: list[tuple[ArithmeticExpression, str]] = []
    for is_local, hw_axis, axis_name, logical_expr in inst.hardware_mappings:
        target = _hw_id_name(is_local, hw_axis)
        if axis_name is not None:
            e = index_exprs[axis_name]
        else:
            e = _subst(_pw_aff_as_expr(logical_expr),
                       {name: index_exprs[name]
                        for name in ary.array.axis_names})
        e = cast("ArithmeticExpression", _replace_hw_indices(e))
        if isinstance(e, Variable) and e.name == target:
            continue

        env = {}
        for dep in get_dependencies(e) & all_inames:
            repl = iname_replacement(dep)
            if repl is not None:
                env[dep] = repl
        if env:
            e = flatten(_subst(e, env))
            if isinstance(e, Variable) and e.name == target:
                continue

        pending.append((e, target))

    if not pending:
        return

    # {{{ prove remaining equalities using ISL

    from namedisl import DimType

    from loopy.diagnostic import ExpressionToAffineConversionError
    from loopy.symbolic import guarded_pwaff_from_expr

    diffs = [e - Variable(target) for e, target in pending]
    dom = get_access_domain(kernel, diffs, implemented_domain)
    deps: set[str] = set()
    for d in diffs:
        deps |= get_dependencies(d)
    missing = deps - dom.space.names
    if missing:
        dom = dom.add_dims(DimType.param, sorted(missing))

    for (e, target), d in zip(pending, diffs, strict=True):
        what = ("work item" if target.startswith("_lpy_hw_l")
                else "work group")
        try:
            pw = guarded_pwaff_from_expr(dom.var_pw_affs, d)
        except ExpressionToAffineConversionError as err:
            raise LayoutError(
                    f"access to '{ary.name}': cannot prove that instance "
                    f"index '{e}' refers to the current {what} "
                    "(not quasi-affine)") from err
        if not (dom & pw.ne_set(0)).is_empty():
            raise LayoutError(
                    f"access to '{ary.name}': instance index '{e}' does not "
                    f"(provably) refer to the current {what}; accesses to "
                    "other storage instances are not supported")

    # }}}

# }}}


def lower_array_access(
            kernel: LoopKernel,
            ary: ArrayArg | TemporaryVariable,
            index: ArithmeticExpression | tuple[ArithmeticExpression, ...],
            implemented_domain: nisl.Set | None = None,
            vectorization_info: VectorizationInfo | None = None,
            var_subst_map: Mapping[str, Expression] | None = None,
        ) -> LoweredAccess:
    """Lower the access ``ary[index]`` to a storage reference and a physical
    coordinate, using ``ary.array.layout``.

    Offsets and origins are part of the terminal layout's element index and
    must not be reapplied by the caller.

    :arg implemented_domain: the domain implemented by code generation so far,
        typically :attr:`loopy.codegen.CodeGenerationState.implemented_domain`.
        Only consulted (via :func:`get_access_domain`) if the layout has
        vector or separate components.
    :arg vectorization_info: an instance of
        :class:`loopy.codegen.VectorizationInfo`, or *None*. If given and the
        access cannot be lowered, :exc:`loopy.codegen.UnvectorizableError` is
        raised so that code generation falls back to unrolling.
    :arg var_subst_map: the code generation state's
        :attr:`~loopy.codegen.CodeGenerationState.var_subst_map`, used to
        relate hardware-parallel inames to hardware IDs in the
        current-instance proof (see :func:`check_current_instance`) for
        arrays with explicit storage instances.
    :returns: a :class:`loopy.kernel.layout.LoweredAccess`.
    """
    from constantdict import constantdict

    from loopy.kernel.layout import (
        LayoutError,
        LayoutLoweringContext,
        LogicalAccess,
    )

    if not isinstance(index, tuple):
        index = (index,)

    array = ary.array
    if array.layout is auto or array.axis_order is auto:
        raise LoopyError(f"array '{ary.name}' does not have a resolved layout "
                         "at code generation time")
    layout = cast("ArrayLayout", array.layout)

    axis_names = array.axis_names
    if len(axis_names) != len(index):
        raise LoopyError("subscript to '%s[%s]' has the wrong "
                "number of indices (got: %d, expected: %d)" % (
                    ary.name, index, len(index), len(axis_names)))

    from loopy.kernel.layout import InstancedLayout
    if isinstance(layout, InstancedLayout):
        # Hardware IDs become (parameter) variables, so that the index
        # expressions remain amenable to ISL.
        index = tuple(cast("ArithmeticExpression", _replace_hw_indices(idx))
                      for idx in index)

    index_exprs = constantdict(dict(zip(axis_names, index, strict=True)))

    context = LayoutLoweringContext(
            array_name=ary.name,
            vectorization_iname=(None if vectorization_info is None
                                 else vectorization_info.iname),
            vectorization_length=(None if vectorization_info is None
                                  else vectorization_info.length),
            target=kernel.target)

    try:
        if isinstance(layout, InstancedLayout):
            check_current_instance(kernel, ary, index_exprs,
                                   implemented_domain, var_subst_map)

        if _layout_needs_access_domain(layout):
            domain = get_access_domain(kernel, index, implemented_domain)
        else:
            # The domain is not consulted by purely symbolic layouts.
            domain = kernel.assumptions
        access = LogicalAccess(domain, index_exprs)

        # Separate layouts are lowered here, late: the selector picks the
        # storage object (StorageReference.name/object_key).
        return layout.lower_access(access, context)

    except LayoutError as e:
        if vectorization_info is not None:
            from loopy.codegen import UnvectorizableError
            raise UnvectorizableError(
                    f"access to '{ary.name}' cannot be vectorized: {e}") from e
        raise

# }}}


# {{{ separate storage objects (ABI expansion)

def get_separate_layout(ary: ArrayBase) -> SeparateLayout | None:
    """Return the :class:`~loopy.kernel.layout.SeparateLayout` of *ary* if its
    (resolved) layout is separate, else *None*."""
    from loopy.kernel.layout import InstancedLayout, SeparateLayout
    layout = ary.array.layout
    if layout is auto:
        return None
    if isinstance(layout, SeparateLayout):
        return layout
    if isinstance(layout, InstancedLayout) and isinstance(
            layout.child, SeparateLayout):
        raise LoopyError(f"'{ary.name}': separate layouts beneath instanced "
                         "layouts are not supported")
    return None


def resolve_pending_separate_layout(ary: ArrayBase) -> ArrayBase:
    """If *ary* still has a pending legacy layout request with ``sep`` axes
    (e.g. because the extent of a ``sep`` axis only became constant after
    :func:`loopy.fix_parameters`), build its layout now.

    :raises LoopyError: if a ``sep`` axis does not have constant length.
    """
    if ary.array.layout is not auto or ary.layout_request is None:
        return ary
    dim_tags = ary.layout_request.dim_tags
    if dim_tags is None or not any(
            isinstance(t, SeparateArrayArrayDimTag) for t in dim_tags):
        return ary
    if ary.array.shape is auto:
        return ary
    result = ary.copy(shape=ary.shape, dim_tags=dim_tags)
    if result.array.layout is auto:
        for i, t in enumerate(dim_tags):
            if isinstance(t, SeparateArrayArrayDimTag):
                raise LoopyError(
                        f"Axis {i+1} (1-based) of array '{ary.name}' is "
                        "tagged 'sep', but does not have constant length.")
    return result


def separate_object_names(ary: ArrayBase
                          ) -> tuple[tuple[tuple[int, ...], str], ...] | None:
    """If *ary* has a separate layout, return ``(object_key, name)`` for each
    of its physical storage objects in lexicographic key order (the order of
    :func:`~loopy.kernel.layout.physical_allocation`), else *None*. Names are
    given by :func:`~loopy.kernel.layout.separate_object_name`."""
    sep = get_separate_layout(ary)
    if sep is None:
        return None
    from loopy.kernel.layout import separate_object_name
    return tuple((key, separate_object_name(ary.name, key))
                 for key in sep.object_keys())


@memoize_on_first_arg
def make_separate_object_arg(ary: ArrayBase, key: tuple[int, ...]) -> ArrayBase:
    """Return a variable describing the single physical storage object
    *key* of the separate array *ary* (the selector fiber), named by
    :func:`~loopy.kernel.layout.separate_object_name`.

    This is lowering output for signature, declaration and runtime-wrapper
    generation. It is never part of a kernel.
    """
    sep = get_separate_layout(ary)
    assert sep is not None
    from loopy.kernel.array_value import Array
    from loopy.kernel.layout import (
        separate_object_name,
        separate_object_shape_and_layout,
    )
    shape = ary.array.shape
    if shape is auto:
        raise LoopyError(f"separate array '{ary.name}' has an unknown shape")
    fshape, faxes, flayout = separate_object_shape_and_layout(
            sep, cast("nisl.Set", shape), ary.array.axis_names, tuple(key))
    return ary.copy(
            name=separate_object_name(ary.name, key),
            array=Array(shape=fshape, axis_order=faxes, layout=flayout))


def expand_abi_names(kernel: LoopKernel, names: Iterable[str]) -> list[str]:
    """Replace the name of each separate array argument in *names* by the
    names of its physical storage objects."""
    result: list[str] = []
    for name in names:
        arg = kernel.arg_dict.get(name)
        objs = (separate_object_names(arg)
                if isinstance(arg, ArrayBase) else None)
        if objs is None:
            result.append(name)
        else:
            result.extend(oname for _, oname in objs)
    return result


def get_abi_var_descriptor(kernel: LoopKernel, name: str) -> Any:
    """Like :meth:`loopy.LoopKernel.get_var_descriptor`, but also accepts
    the names of physical storage objects of separate array arguments (as
    found in :class:`loopy.schedule.tools.KernelArgInfo`), for which the
    result of :func:`make_separate_object_arg` is returned."""
    try:
        return kernel.get_var_descriptor(name)
    except ValueError:
        pass
    for arg in kernel.args:
        if not isinstance(arg, ArrayBase):
            continue
        objs = separate_object_names(arg)
        if objs is None:
            continue
        for key, oname in objs:
            if oname == name:
                return make_separate_object_arg(arg, key)
    raise ValueError(f"name '{name}' not known in kernel '{kernel.name}'")

# }}}

# vim: fdm=marker
