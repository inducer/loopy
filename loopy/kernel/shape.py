"""Logical array shapes as named polyhedral sets.

.. autofunction:: make_shape
.. autofunction:: make_shape_from_extents
.. autofunction:: canonicalize_shape
.. autofunction:: shape_box
.. autofunction:: shape_rectangular_extents
.. autofunction:: shape_bounding_box
.. autofunction:: stringify_shape
.. autofunction:: shape_depends_on
.. autofunction:: map_isl_parameters
.. autoexception:: ShapeConversionError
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

from typing import TYPE_CHECKING, TypeAlias, cast

import islpy as isl
import namedisl as nisl
import pymbolic.primitives as p
from namedisl import DimType
from pymbolic import var

from loopy.diagnostic import LoopyError
from loopy.typing import auto, is_integer


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from pymbolic.typing import ArithmeticExpression, Expression


ArrayShape: TypeAlias = "nisl.Set | type[auto]"
ResolvedArrayShape: TypeAlias = nisl.Set


class ShapeConversionError(LoopyError):
    """Raised when a legacy shape specification cannot be converted
    exactly to a named polyhedral set."""


# {{{ helpers

def _dependencies(expr: Expression) -> frozenset[str]:
    from loopy.symbolic import get_dependencies
    return frozenset(get_dependencies(expr))


def _parse_extent(x: object) -> ArithmeticExpression:
    if isinstance(x, str):
        from loopy.symbolic import parse
        x = parse(x)

    if x is None:
        raise ShapeConversionError(
                "a shape tuple entry of None is not supported: unconstrained "
                "axes must be expressed explicitly using a named set")

    if x is auto:
        raise ShapeConversionError(
                "a shape tuple entry may not be 'auto' (use shape=auto for "
                "the entire shape)")

    from pymbolic.primitives import is_arithmetic_expression
    if not is_arithmetic_expression(x):
        raise ShapeConversionError(f"invalid shape tuple entry: '{x!r}'")

    return cast("ArithmeticExpression", x)

# }}}


def canonicalize_shape(shape: nisl.Set, axis_order: Sequence[str]) -> nisl.Set:
    """Return *shape* aligned to the canonical space: parameters sorted by name,
    set dimensions in *axis_order*.

    Canonicalization makes the (cheap, strict) ``==`` of :mod:`namedisl` agree
    for sets constructed with differing parameter orders.
    """
    if set(axis_order) != shape.space.set_names or (
            len(set(axis_order)) != len(axis_order)):
        raise LoopyError(
                f"axis names {tuple(axis_order)} do not match set dimensions "
                f"of shape '{shape}'")

    space = nisl.Space.from_names(
            param=sorted(shape.space.param_names),
            out=tuple(axis_order))
    if shape.space.order_equals(space):
        return shape
    return nisl.align_obj(shape, space)


def make_shape_from_extents(
            extents: Sequence[object],
            axis_names: Sequence[str] | None = None,
            origins: Sequence[object] | None = None,
        ) -> nisl.Set:
    """Return the named set ``{ [a0, a1, ...] : o_k <= a_k < o_k + extent_k }``.

    :arg extents: Pymbolic expressions (or strings parseable as such) involving
        only integer parameters. Each extent must be quasi-affine.
    :arg axis_names: names of the logical axes. Defaults to
        ``loopy.symbolic.get_default_shape_axis_name``.
    :raises ShapeConversionError: if an extent is not quasi-affine.
    """
    from loopy.symbolic import get_default_shape_axis_name

    parsed = [_parse_extent(e) for e in extents]
    parsed_origins = (
            [0]*len(parsed) if origins is None
            else [_parse_extent(o) for o in origins])
    if len(parsed_origins) != len(parsed):
        raise LoopyError("origins and extents differ in length")

    if axis_names is None:
        axis_names = [get_default_shape_axis_name(i) for i in range(len(parsed))]
    axis_names = tuple(axis_names)

    if len(axis_names) != len(parsed):
        raise LoopyError(
                f"number of axis names ({len(axis_names)}) does not match "
                f"number of shape entries ({len(parsed)})")
    if len(set(axis_names)) != len(axis_names):
        raise LoopyError(f"axis names are not unique: {axis_names}")

    params: set[str] = set()
    for e in [*parsed, *parsed_origins]:
        params |= _dependencies(e)

    if params & set(axis_names):
        raise ShapeConversionError(
                f"shape extents {tuple(parsed)} refer to axis name(s) "
                f"{sorted(params & set(axis_names))}")

    space = nisl.Space.from_names(param=sorted(params), out=axis_names)
    result = nisl.Set.universe(space)
    v = result.var_pw_affs

    from loopy.diagnostic import ExpressionToAffineConversionError
    from loopy.symbolic import guarded_pwaff_from_expr

    for name, extent, origin in zip(axis_names, parsed, parsed_origins,
                                    strict=True):
        try:
            extent_pw = guarded_pwaff_from_expr(v, extent)
            origin_pw = guarded_pwaff_from_expr(v, origin)
        except ExpressionToAffineConversionError as e:
            raise ShapeConversionError(
                    f"shape extent '{extent}' (axis '{name}') is not "
                    f"quasi-affine and cannot be represented as a named set: {e}"
                    ) from e

        result = result & v[name].ge_set(origin_pw) & v[name].lt_set(
                origin_pw + extent_pw)

    return result.coalesce()


def _parse_legacy_shape_string(s: str) -> tuple[ArithmeticExpression, ...]:
    from loopy.symbolic import parse
    parsed = parse(s)
    if isinstance(parsed, tuple):
        return tuple(_parse_extent(x) for x in parsed)
    else:
        return (_parse_extent(parsed),)


def make_shape(
            spec: object,
            axis_names: Sequence[str] | None = None,
        ) -> (tuple[nisl.Set, tuple[str, ...]]
              | tuple[type[auto], tuple[str, ...] | None]):
    """Convert a (possibly legacy) shape specification into a canonical
    named set and its axis order.

    Accepted specifications:

    - :class:`namedisl.Set` (or :class:`islpy.Set`): used as is.
    - a string containing ``{``: parsed as an ISL set.
    - a tuple (or other string, parsed as a tuple) of extents, interpreted as
      a zero-based box (see :func:`make_shape_from_extents`).
    - a single extent expression.
    - :class:`loopy.auto`.

    *None* is rejected.

    :returns: a tuple ``(shape, axis_order)``. For an ``auto`` shape,
        *axis_order* is the given *axis_names* (converted to a tuple) or *None*.
    """
    if spec is None:
        raise ShapeConversionError(
                "shape=None is not supported: use loopy.auto for inference, or "
                "an explicit named set (e.g. '{ [i] }') for an unchecked axis")

    if spec is auto:
        return auto, (tuple(axis_names) if axis_names is not None else None)

    if isinstance(spec, str) and spec.strip() == "auto":
        raise ValueError("use of 'auto' as a shape won't work "
                "any more--use loopy.auto instead")

    if isinstance(spec, isl.Set):
        spec = nisl.make_set(spec)
    elif isinstance(spec, isl.BasicSet):
        spec = nisl.make_set(spec.to_set())
    elif isinstance(spec, nisl.BasicSet):
        spec = spec.as_set()
    elif isinstance(spec, str) and "{" in spec:
        spec = nisl.make_set(spec)

    if isinstance(spec, nisl.Set):
        if axis_names is None:
            axis_names = spec.space.dimtype_to_names[DimType.out]
        axis_names = tuple(axis_names)
        if spec.space.dim(DimType.out) != len(axis_names):
            raise LoopyError(
                    f"number of axis names ({len(axis_names)}) does not match "
                    f"the dimensionality of the shape '{spec}'")
        if set(axis_names) != spec.space.set_names:
            # Positional renaming
            spec = spec.rename_dims(list(zip(
                spec.space.dimtype_to_names[DimType.out], axis_names,
                strict=True)))
        return canonicalize_shape(spec, axis_names), axis_names

    if isinstance(spec, str):
        extents: tuple[object, ...] = _parse_legacy_shape_string(spec)
    elif isinstance(spec, tuple):
        extents = spec
    elif isinstance(spec, list):
        raise ValueError("shape can't be a list")
    else:
        extents = (spec,)

    from loopy.symbolic import get_default_shape_axis_name
    if axis_names is None:
        axis_names = tuple(
                get_default_shape_axis_name(i) for i in range(len(extents)))
    axis_names = tuple(axis_names)

    return (
        canonicalize_shape(
            make_shape_from_extents(extents, axis_names), axis_names),
        axis_names)


# {{{ shape queries

def _single_aff_expr(pw: nisl.PwAff) -> ArithmeticExpression | None:
    from loopy.symbolic import aff_to_expr
    pieces = pw.coalesce().pieces()
    if len(pieces) != 1:
        return None
    _, aff = pieces[0]
    return aff_to_expr(aff)


def shape_box(
            shape: nisl.Set, axis_order: Sequence[str]
        ) -> tuple[tuple[ArithmeticExpression, ArithmeticExpression], ...] | None:
    """If *shape* is exactly a (possibly parametric) box, return a tuple of
    ``(origin, extent)`` for each axis in *axis_order*. Otherwise return
    *None*.

    The returned box is guaranteed to describe exactly the same set as
    *shape* (checked by set equality).
    """
    if not axis_order:
        return () if shape.equals(shape.universe_like_me()) else None

    if shape.is_empty() or not shape.is_bounded():
        return None

    result = []
    for name in axis_order:
        lo_pw = shape.dim_min(name)
        hi_pw = shape.dim_max(name)
        lo = _single_aff_expr(lo_pw)
        ext = _single_aff_expr(hi_pw - lo_pw + 1)
        if lo is None or ext is None:
            return None
        result.append((lo, ext))

    try:
        box = make_shape_from_extents(
                [ext for _, ext in result], axis_order,
                origins=[o for o, _ in result])
    except ShapeConversionError:
        return None

    if not box.equals(shape):
        return None

    return tuple(result)


def shape_rectangular_extents(
            shape: nisl.Set, axis_order: Sequence[str]
        ) -> tuple[ArithmeticExpression, ...] | None:
    """If *shape* is a zero-based box, return its extents, else *None*."""
    box = shape_box(shape, axis_order)
    if box is None:
        return None
    if not all(is_integer(o) and o == 0 for o, _ in box):
        return None
    return tuple(ext for _, ext in box)


def shape_is_zero_based_box(
            shape: nisl.Set, axis_order: Sequence[str],
            extents: Sequence[ArithmeticExpression]) -> bool:
    """Return *True* if *shape* is exactly the zero-based box with the given
    *extents*."""
    if len(extents) != len(axis_order):
        return False
    try:
        box = make_shape_from_extents(extents, axis_order)
    except ShapeConversionError:
        return False
    return box.equals(shape)


def shape_bounding_box(
            shape: nisl.Set, axis_order: Sequence[str],
            context: nisl.Set | None = None,
        ) -> tuple[tuple[ArithmeticExpression, ArithmeticExpression], ...]:
    """Return a tuple of ``(origin, extent)`` describing a box containing
    *shape*. This is for allocation (layout inference) only; it must never be
    used as a logical shape.

    Raises ``loopy.diagnostic.StaticValueFindingError`` if no static bounds
    can be found.
    """
    from loopy.isl_helpers import base_index_and_length
    result = []
    cache = nisl.Cache()
    for name in axis_order:
        result.append(base_index_and_length(cache, shape, name, context=context))
    return tuple(result)


def stringify_shape(shape: nisl.Set | type[auto] | None,
                    axis_order: Sequence[str] | None) -> str:
    """Use NumPy-style tuple notation for zero-based boxes, else the named set.
    """
    if shape is None:
        return "None"
    if shape is auto:
        return "auto"
    assert isinstance(shape, nisl.Set)
    assert axis_order is not None
    extents = shape_rectangular_extents(shape, axis_order)
    if extents is not None:
        if len(extents) == 1:
            return f"({extents[0]},)"
        return "({})".format(", ".join(str(e) for e in extents))
    return str(shape)


def shape_depends_on(shape: nisl.Set | type[auto]) -> frozenset[str]:
    if shape is auto:
        return frozenset()
    assert isinstance(shape, nisl.Set)
    return frozenset(shape.space.param_names)

# }}}


# {{{ parameter substitution

def map_isl_parameters(
            obj: nisl.Set | nisl.PwAff,
            mapper: Callable[[Expression], Expression],
        ) -> nisl.Set | nisl.PwAff:
    """Return *obj* with each parameter ``p`` replaced by ``mapper(var(p))``.

    The replacement must be quasi-affine in (possibly new) parameters.
    """
    changes: dict[str, Expression] = {}
    for pname in sorted(obj.space.param_names):
        new = mapper(var(pname))
        if not (isinstance(new, p.Variable) and new.name == pname):
            changes[pname] = new

    if not changes:
        return obj

    # pure renames
    if all(isinstance(new, p.Variable) for new in changes.values()):
        renames = [(old, cast("p.Variable", new).name)
                   for old, new in changes.items()]
        targets = {new for _, new in renames}
        remaining = obj.space.param_names - set(changes)
        if len(targets) == len(renames) and not (targets & remaining) and not (
                targets & (obj.space.names - obj.space.param_names)):
            # two-phase rename to allow permutations
            tmp = [(old, f"_lpy_tmp_rename_{i}") for i, (old, _) in
                   enumerate(renames)]
            obj = obj.rename_dims(tmp)
            return obj.rename_dims(
                    [(f"_lpy_tmp_rename_{i}", new)
                     for i, (_, new) in enumerate(renames)])

    new_params: set[str] = set()
    for new in changes.values():
        new_params |= _dependencies(new)

    nonparam_names = obj.space.names - obj.space.param_names
    if new_params & nonparam_names:
        raise LoopyError(
                f"substitution of parameters {sorted(changes)} introduces names "
                f"colliding with set dimensions: {sorted(new_params & nonparam_names)}")

    if isinstance(obj, nisl.PwAff):
        from loopy.symbolic import pw_aff_to_expr, pwaff_from_expr
        expr = pw_aff_to_expr(obj)
        from pymbolic.mapper.substitutor import make_subst_func

        from loopy.symbolic import SubstitutionMapper
        expr = SubstitutionMapper(make_subst_func(changes))(expr)

        in_names = obj.space.dimtype_to_names[DimType.in_]
        params = sorted((obj.space.param_names - set(changes)) | new_params)
        space = nisl.Space.from_names(param=params, out=in_names)
        dom = nisl.Set.universe(space)
        return pwaff_from_expr(dom.var_pw_affs, expr)

    # sets
    from loopy.symbolic import guarded_pwaff_from_expr
    to_add = sorted(new_params - obj.space.param_names)
    result = obj.add_dims(DimType.param, to_add)
    v = result.var_pw_affs
    for pname, new in changes.items():
        result = result & v[pname].eq_set(guarded_pwaff_from_expr(v, new))
    result = result.project_out(sorted(changes))
    return result.coalesce()

# }}}

# vim: foldmethod=marker
