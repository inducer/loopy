"""IR-level tests of the polyhedral array model: shapes, layouts, the
:class:`loopy.Array` value, legacy compatibility views, and the
``tag_array_axes``/``set_array_layout`` transforms."""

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

import pickle

import numpy as np
import pytest
from constantdict import constantdict

import namedisl as nisl
from pymbolic import var
from pymbolic.mapper.substitutor import make_subst_func

import loopy as lp
from loopy.diagnostic import LoopyError
from loopy.kernel import layout as lay
from loopy.kernel.array import (
    FixedStrideArrayDimTag,
    SeparateArrayArrayDimTag,
    VectorArrayDimTag,
)
from loopy.kernel.data import is_constant_arg, is_image_arg
from loopy.kernel.layout import (
    HardwareAxisMapping,
    HardwareInstance,
    ImageCoordinate,
    InstanceScope,
    LayoutError,
    LayoutLoweringContext,
    LinearCoordinate,
    LogicalAccess,
    ScalarLane,
    SequentialInstance,
    StorageKind,
    VectorCoordinate,
    WholeVector,
)
from loopy.kernel.shape import (
    ShapeConversionError,
    make_shape,
    shape_box,
    shape_rectangular_extents,
    stringify_shape,
)
from loopy.symbolic import SubstitutionMapper, is_expression_equal
from loopy.tools import LoopyKeyBuilder


TRIANGLE = "[n] -> { [i, j] : 0 <= i <= j < n }"
PACKED_TRIANGLE_EXPR = "i + (j*(j+1))//2"
PACKED_TRIANGLE_SIZE = "(n*(n+1))//2"


def _contains(s: nisl.Set, point: dict[str, int]) -> bool:
    """Whether the (parameter-fixed) *point* is in *s*."""
    names = sorted(point)
    cond = " and ".join(f"{k} = {point[k]}" for k in names)
    params = sorted(s.space.param_names)
    out = s.space.dimtype_to_names[nisl.DimType.out]
    pt = nisl.make_set(
            f"[{', '.join(params)}] -> {{ [{', '.join(out)}] : {cond} }}")
    return not (s & pt).is_empty()


def _proj(axis, axis_names):
    return lay._projection(axis, axis_names)


# {{{ shapes

def test_shape_from_tuple():
    s, axes = make_shape((10, "n"))
    assert axes == ("_lpy_s0", "_lpy_s1")
    assert s.space.param_names == {"n"}
    assert _contains(s, {"n": 5, "_lpy_s0": 9, "_lpy_s1": 4})
    assert not _contains(s, {"n": 5, "_lpy_s0": 10, "_lpy_s1": 4})
    assert not _contains(s, {"n": 5, "_lpy_s0": 0, "_lpy_s1": 5})


def test_shape_from_string_tuple():
    s, axes = make_shape("10, n")
    s2, _ = make_shape((10, "n"))
    assert axes == ("_lpy_s0", "_lpy_s1")
    assert s == s2


def test_shape_from_isl_string_and_named_set():
    s, axes = make_shape(TRIANGLE)
    assert axes == ("i", "j")
    s2, axes2 = make_shape(nisl.make_set(TRIANGLE))
    assert axes2 == axes
    assert s == s2

    # valid point, and a point in the bounding box but outside the set
    assert _contains(s, {"n": 4, "i": 1, "j": 2})
    assert not _contains(s, {"n": 4, "i": 2, "j": 1})


def test_shape_axis_names():
    s, axes = make_shape((4, 5), ["a", "b"])
    assert axes == ("a", "b")
    assert s.space.dimtype_to_names[nisl.DimType.out] == ("a", "b")

    # positional renaming of a set's dimensions
    s, axes = make_shape("{ [i, j] : 0 <= i, j < 3 }", ["x", "y"])
    assert axes == ("x", "y")
    assert _contains(s, {"x": 2, "y": 0})

    with pytest.raises(LoopyError):
        make_shape((4, 5), ["a"])
    with pytest.raises(LoopyError):
        make_shape((4, 5), ["a", "a"])


def test_scalar_shape_vs_empty_shape():
    scalar, axes = make_shape(())
    assert axes == ()
    assert not scalar.is_empty()
    assert stringify_shape(scalar, ()) == "()"

    empty, axes = make_shape("{ [i] : 1 = 0 }")
    assert axes == ("i",)
    assert empty.is_empty()
    assert not scalar.is_empty()


def test_shape_rejects_none():
    with pytest.raises(ShapeConversionError):
        make_shape(None)
    with pytest.raises(ShapeConversionError):
        make_shape((None,))
    with pytest.raises(ShapeConversionError):
        make_shape((4, None))


def test_shape_rejects_non_quasi_affine():
    with pytest.raises(ShapeConversionError):
        make_shape(("n*n",))
    with pytest.raises(ShapeConversionError):
        make_shape(("n*m",))
    # quasi-affine is fine
    make_shape(("n//2 + 1",))


def test_shape_auto():
    s, axes = make_shape(lp.auto)
    assert s is lp.auto
    assert axes is None
    s, axes = make_shape(lp.auto, ["i", "j"])
    assert s is lp.auto
    assert axes == ("i", "j")


def test_shape_canonical_parameter_order():
    a, _ = make_shape("[n, m] -> { [i] : 0 <= i < n + m }")
    b, _ = make_shape("[m, n] -> { [i] : 0 <= i < m + n }")
    assert a == b
    assert hash(a) == hash(b)

    c, _ = make_shape(("n + 2",))
    d, _ = make_shape(("2 + n",))
    assert c == d
    assert hash(c) == hash(d)


def test_rectangular_shape_zero_based_box():
    ary = lp.make_array((10, "n"), order="C")
    assert ary.rectangular_shape() == (10, var("n"))
    assert ary.box() == ((0, 10), (0, var("n")))


def test_rectangular_shape_nonzero_origin_box():
    shape = "[n] -> { [i] : 2 <= i < n }"
    s, axes = make_shape(shape)
    box = shape_box(s, axes)
    assert box is not None
    ((origin, extent),) = box
    assert origin == 2
    assert is_expression_equal(extent, var("n") - 2)
    assert shape_rectangular_extents(s, axes) is None

    ary = lp.make_array(
            shape, lp.make_c_layout(["i"], ["n-2"], origins=[2]))
    assert ary.box() is not None
    with pytest.raises(LoopyError):
        ary.rectangular_shape()


def test_rectangular_shape_triangle_raises():
    s, axes = make_shape(TRIANGLE)
    assert shape_box(s, axes) is None

    ary = lp.make_array(
            TRIANGLE,
            lp.make_linear_layout(PACKED_TRIANGLE_EXPR, PACKED_TRIANGLE_SIZE))
    assert ary.box() is None
    # no bounding box substitution
    with pytest.raises(LoopyError):
        ary.rectangular_shape()


def test_shape_stringification():
    assert stringify_shape(*make_shape((10, "n"))) == "(10, n)"
    assert stringify_shape(*make_shape(("n",))) == "(n,)"
    assert stringify_shape(*make_shape(())) == "()"

    # nonzero origin box: displayed as a set, not as (n - 2,)
    s, axes = make_shape("[n] -> { [i] : 2 <= i < n }")
    assert "{" in stringify_shape(s, axes)

    s, axes = make_shape(TRIANGLE)
    assert "{" in stringify_shape(s, axes)

    assert stringify_shape(lp.auto, None) == "auto"

    ary = lp.make_array((10, "n"), order="C")
    assert ary.stringify_shape() == "(10, n)"

# }}}


# {{{ layout validation

def _vec_setup():
    s, axes = make_shape("[n] -> { [i, j] : 0 <= i < n and 0 <= j < 4 }")
    c = lp.make_c_layout(["i"], ["n"])
    v = lp.make_vector_layout("j", 4, c, axis_names=axes)
    return s, axes, c, v


def test_validate_valid_vector_layout():
    s, _axes, _c, v = _vec_setup()
    lay.validate_layout(v, s)


def test_validate_instanced_not_outermost():
    s, axes, c, _ = _vec_setup()
    hw = HardwareInstance(InstanceScope.WORKGROUP,
                          (HardwareAxisMapping(0, _proj("i", axes)),))
    inst = lay.InstancedLayout((hw,), c)
    bad = lay.SeparateLayout((_proj("j", axes),), inst, (4,))
    with pytest.raises(LayoutError, match="outermost"):
        lay.validate_layout(bad, s)

    with pytest.raises(LayoutError):
        lp.make_separate_layout(["j"], [4], inst, axis_names=axes)


def test_validate_instance_ordering():
    s, axes, c, _ = _vec_setup()
    hw = HardwareInstance(InstanceScope.WORKGROUP,
                          (HardwareAxisMapping(0, _proj("i", axes)),))
    with pytest.raises(LayoutError, match="first"):
        lay.validate_layout(
                lay.InstancedLayout((SequentialInstance(()), hw), c), s)
    with pytest.raises(LayoutError):
        lay.validate_layout(lay.InstancedLayout((hw, hw), c), s)

    with pytest.raises(LayoutError):
        lp.make_instanced_layout((hw,), lp.make_instanced_layout((hw,), c))


def test_validate_repeated_vector():
    s, _axes, _c, v = _vec_setup()
    with pytest.raises(LayoutError, match="VectorLayout"):
        lay.validate_layout(lay.VectorLayout(v.lane_expr, 4, v), s)
    with pytest.raises(LayoutError):
        lp.make_vector_layout(v.lane_expr, 4, v)


def test_validate_image_beneath_wrappers():
    s, axes, _c, v = _vec_setup()
    img = lp.make_image_layout(["i", "j"])
    with pytest.raises(LayoutError):
        lay.validate_layout(lay.VectorLayout(v.lane_expr, 4, img), s)

    hw = HardwareInstance(InstanceScope.WORKGROUP,
                          (HardwareAxisMapping(0, _proj("i", axes)),))
    with pytest.raises(LayoutError, match="ImageLayout"):
        lay.validate_layout(lay.InstancedLayout((hw,), img), s)
    with pytest.raises(LayoutError):
        lp.make_instanced_layout((hw,), img)

    # images alone are fine
    lay.validate_layout(img, s)


def test_validate_lane_out_of_range():
    s, axes, c, _ = _vec_setup()
    with pytest.raises(LayoutError, match="outside"):
        lay.validate_layout(
                lp.make_vector_layout("j", 2, c, axis_names=axes), s)
    with pytest.raises(LayoutError):
        lp.make_vector_layout("j", 0, c, axis_names=axes)


def test_validate_selector():
    s, axes, c, _ = _vec_setup()
    lay.validate_layout(lp.make_separate_layout(["j"], [4], c, axis_names=axes), s)

    s2, _ = make_shape("[n] -> { [i, j] : 0 <= i < n and 0 <= j < n }")
    with pytest.raises(LayoutError, match="outside"):
        lay.validate_layout(
                lp.make_separate_layout(["j"], [4], c, axis_names=axes), s2)

    # non-constant selector extents
    with pytest.raises(LayoutError, match="compile-time"):
        lp.make_separate_layout(["j"], ["n"], c, axis_names=axes)
    with pytest.raises(LayoutError):
        lay.validate_layout(
                lay.SeparateLayout((_proj("j", axes),), c, (var("n"),)), s)

    # parameter-dependent selector
    sel = nisl.make_pw_aff("[n] -> { [i, j] -> [(n - n + j)] }")
    sep = lp.make_separate_layout([sel], [4], c, axis_names=axes)
    lay.validate_layout(sep, s)


def test_validate_not_aligned_or_not_total():
    s, axes, c, _ = _vec_setup()
    swapped = nisl.make_pw_aff("{ [j, i] -> [(j)] }")
    with pytest.raises(LayoutError, match="aligned"):
        lay.validate_layout(lay.VectorLayout(swapped, 4, c), s)

    # the factory aligns by name
    v = lp.make_vector_layout(swapped, 4, c, axis_names=axes)
    lay.validate_layout(v, s)

    partial = nisl.make_pw_aff("{ [i, j] -> [(j)] : i < 5 }")
    with pytest.raises(LayoutError, match="entire"):
        lay.validate_layout(lay.VectorLayout(partial, 4, c), s)

    with pytest.raises(LayoutError):
        lp.make_vector_layout("{ [i, k] -> [(k)] }", 4, c, axis_names=axes)


def test_validate_overlapping_strides():
    s, _ = make_shape((10, 4), ["i", "j"])
    with pytest.raises(LayoutError, match="overlap"):
        lay.validate_layout(
                lp.make_strided_layout(["i", "j"], [10, 4], [2, 1]), s)
    lay.validate_layout(lp.make_strided_layout(["i", "j"], [10, 4], [4, 1]), s)
    # padding is fine
    lay.validate_layout(lp.make_strided_layout(["i", "j"], [10, 4], [5, 1]), s)


def test_validate_rectangular_axes():
    s, _ = make_shape((10, 4), ["i", "j"])
    with pytest.raises(LayoutError, match="not a logical axis"):
        lay.validate_layout(lp.make_c_layout(["i", "k"], [10, 4]), s)
    with pytest.raises(LayoutError, match="repeated"):
        lay.validate_layout(
                lp.make_strided_layout(["i", "i"], [10, 4], [4, 1]), s)
    # physical extent smaller than the logical shape
    with pytest.raises(LayoutError, match="physical extent"):
        lay.validate_layout(lp.make_c_layout(["i", "j"], [10, 3]), s)
    # larger is fine (padding)
    lay.validate_layout(lp.make_c_layout(["i", "j"], [10, 8]), s)


def test_validate_linear_requires_size():
    with pytest.raises(LayoutError):
        lp.make_linear_layout("i", None)

# }}}


# {{{ allocation

def test_physical_allocation_global():
    s, _axes, c, _ = _vec_setup()
    alloc = lay.physical_allocation(c, s)
    assert alloc.instance_scope == InstanceScope.GLOBAL
    (obj,) = alloc.objects
    assert obj.object_key is None
    assert obj.kind == StorageKind.GLOBAL_BUFFER
    assert obj.element_extent == var("n")
    assert obj.vector_length == 1

    # linear layout: the declared size, never a ranged address
    ary = lp.make_array(
            TRIANGLE,
            lp.make_linear_layout(PACKED_TRIANGLE_EXPR, PACKED_TRIANGLE_SIZE))
    (obj,) = ary.physical_allocation().objects
    assert is_expression_equal(
            obj.element_extent, (var("n") * (var("n") + 1)) // 2)


def test_physical_allocation_vector():
    s, _axes, _c, v = _vec_setup()
    alloc = lay.physical_allocation(v, s)
    (obj,) = alloc.objects
    assert obj.vector_length == 4
    # in units of vectors
    assert obj.element_extent == var("n")


def test_physical_allocation_separate():
    s, axes, c, _ = _vec_setup()
    sep = lp.make_separate_layout(["j"], [4], c, axis_names=axes)
    alloc = lay.physical_allocation(sep, s)
    assert [o.object_key for o in alloc.objects] == [(0,), (1,), (2,), (3,)]
    assert all(o.element_extent == var("n") for o in alloc.objects)
    assert all(o.kind == StorageKind.GLOBAL_BUFFER for o in alloc.objects)
    assert lay.separate_object_name("a", (2,)) != lay.separate_object_name(
            "a", (3,))


@pytest.mark.parametrize(("scope", "kind"), [
    (InstanceScope.WORKGROUP, StorageKind.LOCAL_MEMORY),
    (InstanceScope.WORK_ITEM, StorageKind.PRIVATE_MEMORY),
    ])
def test_physical_allocation_instanced(scope, kind):
    s, axes = make_shape("[n] -> { [g, j] : 0 <= g < n and 0 <= j < 16 }")
    mapping = (HardwareAxisMapping(0, _proj("g", axes)),)
    if scope == InstanceScope.WORKGROUP:
        hw = HardwareInstance(scope, mapping)
    else:
        hw = HardwareInstance(scope, (), mapping)
    inst = lp.make_instanced_layout((hw,), lp.make_c_layout(["j"], [16]))
    lay.validate_layout(inst, s)

    ary = lp.make_array(s, inst)
    assert ary.storage_kind == kind
    assert ary.instance_scope == scope

    alloc = ary.physical_allocation()
    assert alloc.instance_scope == scope
    (obj,) = alloc.objects
    assert obj.kind == kind
    # per-instance extent, not multiplied by the number of instances
    assert obj.element_extent == 16

    # no host-array ABI
    assert ary.runtime_interface() is None

# }}}


# {{{ runtime interface

def test_runtime_interface_c_f():
    _, axes = make_shape(("n", "m"))
    ri = lay.runtime_interface(lp.make_c_layout(axes, ["n", "m"]), axes)
    assert ri.physical_shape == (var("n"), var("m"))
    assert ri.strides == (var("m"), 1)
    eqs = {(e.kind, e.axis): e.expr for e in ri.equations}
    assert eqs["shape", 0] == var("n")
    assert eqs["stride", 0] == var("m")
    assert eqs["offset", None] == 0

    ri = lay.runtime_interface(lp.make_f_layout(axes, ["n", "m"]), axes)
    assert ri.strides == (1, var("n"))

    ri = lay.runtime_interface(lp.make_c_layout(axes, ["n", "m"]), axes,
                               dtype=lp.to_loopy_type(np.float64))
    assert is_expression_equal(ri.byte_size, var("n")*var("m")*8)


def test_runtime_interface_vector():
    _, axes, _, v = _vec_setup()
    ri = lay.runtime_interface(v, axes)
    assert ri.physical_shape == (var("n"), 4)
    assert ri.strides == (4, 1)


def test_runtime_interface_linear_is_none():
    assert lay.runtime_interface(
            lp.make_linear_layout("i", "n"), ("i",)) is None
    ary = lp.make_array(
            TRIANGLE,
            lp.make_linear_layout(PACKED_TRIANGLE_EXPR, PACKED_TRIANGLE_SIZE))
    assert ary.runtime_interface() is None

# }}}


# {{{ pullback

def test_pullback_strided_slice():
    rect = lp.make_strided_layout(["i", "j"], ["n", 4], [4, 1])
    fmap = nisl.make_map("[n] -> { [k] -> [i, j] : i = 2k + 1 and j = 3 }")
    pulled = lay.pullback_layout(rect, fmap)
    # affine composed address: stays rectangular
    assert isinstance(pulled, lay.RectangularLayout)
    (ax,) = pulled.axes
    assert ax.logical_axis == "k"
    assert ax.stride == 8
    assert pulled.base_offset == 7


def test_pullback_nonaffine_becomes_linear():
    rect = lp.make_strided_layout(["i", "j"], ["n", 4], [4, 1])
    fmap = nisl.make_map(
        "[n] -> { [k] -> [i, j] : i = floor(k/2) and j = 3 }")
    pulled = lay.pullback_layout(rect, fmap)
    assert isinstance(pulled, lay.LinearLayout)
    from pymbolic import evaluate
    for k in range(5):
        assert evaluate(pulled.expr, {"k": k}) == (k//2)*4 + 3
    assert is_expression_equal(pulled.size, var("n")*4)


def test_pullback_unknown_extent_raises():
    rect = lay.RectangularLayout((lay.RectangularPhysicalAxis(
        "i", 0, None, 1),))
    fmap = nisl.make_map("[n] -> { [k] -> [i] : i = floor(k/2) }")
    with pytest.raises(LayoutError, match="unknown"):
        lay.pullback_layout(rect, fmap)


def test_pullback_vector():
    _, _axes, _, v = _vec_setup()
    fmap = nisl.make_map("[n] -> { [k, l] -> [i, j] : i = k and j = 3 - l }")
    pulled = lay.pullback_layout(v, fmap)
    assert isinstance(pulled, lay.VectorLayout)
    assert pulled.length == 4
    assert lay._pw_aff_in_names(pulled.lane_expr) == ("k", "l")
    lane = lay._pw_aff_as_expr(pulled.lane_expr)
    from pymbolic import evaluate
    assert evaluate(lane, {"k": 0, "l": 1}) == 2


def test_pullback_separate_fiber():
    _, axes, c, _ = _vec_setup()
    sep = lp.make_separate_layout(["j"], [4], c, axis_names=axes)
    fmap = nisl.make_map("[n] -> { [k] -> [i, j] : i = k and j = 2 }")
    pulled = lay.pullback_layout(sep, fmap)
    assert isinstance(pulled, lay.SeparateLayout)
    (sel,) = pulled.selector_exprs
    assert lay._pw_aff_as_expr(sel) == 2

    view_shape, _ = make_shape("[n] -> { [k] : 0 <= k < n }")
    dom = view_shape
    acc = LogicalAccess(dom, constantdict({"k": var("k")}))
    lowered = pulled.lower_access(acc, LayoutLoweringContext("a"))
    assert lowered.storage.object_key == (2,)

# }}}


# {{{ logical access and lowering

def _access(index_exprs, dom="[n] -> { [a, b] : 0 <= a < n and 0 <= b < 4 }"):
    return LogicalAccess(nisl.make_set(dom), constantdict(index_exprs))


def test_logical_access_index_map():
    acc = _access({"i": var("a"), "j": var("b")})
    imap = acc.index_map
    assert imap.space.dimtype_to_names[nisl.DimType.in_] == ("a", "b")
    assert imap.space.dimtype_to_names[nisl.DimType.out] == ("i", "j")
    expected = nisl.make_map(
            "[n] -> { [a, b] -> [i, j] : i = a and j = b "
            "and 0 <= a < n and 0 <= b < 4 }")
    assert imap.equals(expected)

    acc = _access({"i": var("a")*var("a"), "j": var("b")})
    with pytest.raises(LayoutError):
        _ = acc.index_map


def test_lower_access_rectangular_and_linear():
    ctx = LayoutLoweringContext("x")
    c = lp.make_c_layout(["i", "j"], ["n", 4])
    lowered = c.lower_access(_access({"i": var("a"), "j": var("b")}), ctx)
    assert lowered.storage.name == "x"
    assert lowered.storage.kind == StorageKind.GLOBAL_BUFFER
    assert lowered.storage.object_key is None
    assert isinstance(lowered.coordinate, LinearCoordinate)
    assert is_expression_equal(lowered.coordinate.element_index,
                               4*var("a") + var("b"))

    lin = lp.make_linear_layout("3*i + j", "3*n")
    lowered = lin.lower_access(_access({"i": var("a"), "j": 1}), ctx)
    assert is_expression_equal(lowered.coordinate.element_index,
                               3*var("a") + 1)

    # auto strides must have been resolved by preprocessing
    auto_rect = lp.make_strided_layout(["i"], ["n"], [lp.auto])
    with pytest.raises(LayoutError):
        auto_rect.lower_access(_access({"i": var("a")}), ctx)


def test_lower_access_image():
    ctx = LayoutLoweringContext("x")
    img = lp.make_image_layout(["i", "j"])
    lowered = img.lower_access(_access({"i": var("a"), "j": 2}), ctx)
    assert lowered.storage.kind == StorageKind.IMAGE
    assert isinstance(lowered.coordinate, ImageCoordinate)
    assert lowered.coordinate.coordinates == (var("a"), 2)


def test_lower_access_vector():
    _, _, _, v = _vec_setup()
    ctx = LayoutLoweringContext("x")
    lowered = v.lower_access(_access({"i": var("a"), "j": 2}), ctx)
    assert isinstance(lowered.coordinate, VectorCoordinate)
    assert lowered.coordinate.selection == ScalarLane(2)
    assert lowered.coordinate.child == LinearCoordinate(var("a"))

    # non-constant lane
    with pytest.raises(LayoutError, match="compile-time"):
        v.lower_access(_access({"i": var("a"), "j": var("b")}), ctx)

    # whole-vector access
    vctx = LayoutLoweringContext("x", vectorization_iname="b",
                                 vectorization_length=4)
    lowered = v.lower_access(_access({"i": var("a"), "j": var("b")}), vctx)
    assert lowered.coordinate.selection == WholeVector()

    # non-identity lane permutation
    with pytest.raises(LayoutError, match="identity"):
        v.lower_access(_access({"i": var("a"), "j": 3 - var("b")}), vctx)


def test_lower_access_separate():
    _, axes, c, _ = _vec_setup()
    sep = lp.make_separate_layout(["j"], [4], c, axis_names=axes)
    ctx = LayoutLoweringContext("x")
    lowered = sep.lower_access(_access({"i": var("a"), "j": 2}), ctx)
    assert lowered.storage.object_key == (2,)
    assert lowered.storage.name == lay.separate_object_name("x", (2,))
    assert lowered.coordinate == LinearCoordinate(var("a"))

    with pytest.raises(LayoutError, match="compile-time"):
        sep.lower_access(_access({"i": var("a"), "j": var("b")}), ctx)

    # constant on the access domain, though not syntactically constant
    lowered = sep.lower_access(
            _access({"i": var("a"), "j": var("b")},
                    dom="[n] -> { [a, b] : 0 <= a < n and b = 1 }"), ctx)
    assert lowered.storage.object_key == (1,)


def test_lower_access_instanced():
    _, axes = make_shape("[n] -> { [g, j] : 0 <= g < n and 0 <= j < 16 }")
    hw = HardwareInstance(InstanceScope.WORKGROUP,
                          (HardwareAxisMapping(0, _proj("g", axes)),))
    inst = lp.make_instanced_layout((hw,), lp.make_c_layout(["j"], [16]))
    lowered = inst.lower_access(
            _access({"g": var("a"), "j": var("b")}), LayoutLoweringContext("x"))
    assert lowered.storage.kind == StorageKind.LOCAL_MEMORY
    assert lowered.storage.instance_scope == InstanceScope.WORKGROUP
    assert lowered.coordinate == LinearCoordinate(var("b"))

# }}}


# {{{ expression mapping, dependencies

def test_map_expressions_protects_axis_names():
    # an axis named like a parameter that is being substituted
    ary = lp.make_array(
            "[m] -> { [n, j] : 0 <= n < m and 0 <= j < m }",
            lp.make_strided_layout(["n", "j"], ["m", "m"], ["m", 1]))
    assert ary.depends_on() == frozenset({"m"})

    mapper = SubstitutionMapper(make_subst_func({"n": 5, "m": var("k") + 1}))
    mapped = ary.map_expressions(mapper)
    assert mapped.axis_names == ("n", "j")
    assert mapped.depends_on() == frozenset({"k"})
    assert mapped.rectangular_shape() == (var("k") + 1, var("k") + 1)

    lin = lp.make_array(
            "[m] -> { [n] : 0 <= n < m }",
            lp.make_linear_layout("2*n + m", "3*m"))
    mapped = lin.map_expressions(mapper)
    assert isinstance(mapped.layout, lay.LinearLayout)
    assert is_expression_equal(mapped.layout.expr,
                               2*var("n") + var("k") + 1)
    assert is_expression_equal(mapped.layout.size, 3*(var("k") + 1))


def test_map_expressions_pw_aff_parameters():
    _, axes = make_shape("[n] -> { [i, j] : 0 <= i < n and 0 <= j < 4 }")
    lane = nisl.make_pw_aff("[q] -> { [i, j] -> [((j + q) mod 4)] }")
    v = lp.make_vector_layout(lane, 4, lp.make_c_layout(["i"], ["n"]),
                              axis_names=axes)
    assert v.depends_on(axes) == frozenset({"q", "n"})

    # 'i' is a logical axis: substituting it must not affect the layout
    mapper = SubstitutionMapper(make_subst_func({"q": var("r"), "i": 17}))
    mapped = v.map_expressions(mapper, axes)
    assert mapped.depends_on(axes) == frozenset({"r", "n"})
    assert lay._pw_aff_in_names(mapped.lane_expr) == ("i", "j")
    assert mapped.child.axes[0].logical_axis == "i"

    mapped = v.map_expressions(
            SubstitutionMapper(make_subst_func({"q": 1})), axes)
    assert mapped.depends_on(axes) == frozenset({"n"})
    assert mapped.lane_expr.equals(
            nisl.make_pw_aff("{ [i, j] -> [((j + 1) mod 4)] }"))


def test_depends_on():
    _, axes, _, v = _vec_setup()
    assert v.depends_on(axes) == frozenset({"n"})
    lin = lp.make_linear_layout("i*s + off", "n*s")
    assert lin.depends_on(("i",)) == frozenset({"s", "off", "n"})
    rect = lp.make_strided_layout(["i"], ["n"], [lp.auto], base_offset=lp.auto)
    assert rect.depends_on(("i",)) == frozenset({"n"})

    ary = lp.make_array(
            TRIANGLE,
            lp.make_linear_layout(PACKED_TRIANGLE_EXPR, PACKED_TRIANGLE_SIZE))
    assert ary.depends_on() == frozenset({"n"})

# }}}


# {{{ equality, hashing, pickling

def test_array_equality_semantic_expressions():
    x = lp.make_array("[n] -> { [i] : 0 <= i < n + 2 }",
                      lp.make_c_layout(["i"], ["n+2"]))
    y = lp.make_array("[n] -> { [i] : 0 <= i < 2 + n }",
                      lp.make_c_layout(["i"], ["2+n"]))
    assert x == y
    assert hash(x) == hash(y)

    z = lp.make_array("[n] -> { [i] : 0 <= i < n + 2 }",
                      lp.make_c_layout(["i"], ["n+3"]))
    assert x != z


def test_array_pickle_and_persistent_hash():
    kb = LoopyKeyBuilder()
    for ary in [
            lp.make_array((10, "n"), order="C"),
            lp.make_array(TRIANGLE, lp.make_linear_layout(
                PACKED_TRIANGLE_EXPR, PACKED_TRIANGLE_SIZE)),
            lp.make_array(*_vec_setup()[0:1], layout=_vec_setup()[3]),
            lp.make_array(lp.auto),
            ]:
        unpickled = pickle.loads(pickle.dumps(ary))
        assert unpickled == ary
        assert kb(unpickled) == kb(ary)

    a = lp.make_array((10, "n"), order="C")
    b = lp.make_array((10, "n"), order="F")
    assert kb(a) != kb(b)


def test_holder_pickle_and_persistent_hash():
    kb = LoopyKeyBuilder()
    holders = [
        lp.GlobalArg("a", np.float32, shape=(10, "n"), dim_tags="f,f"),
        lp.GlobalArg("a", np.float32, shape=(10, 4), dim_tags="c,vec"),
        lp.GlobalArg("a", np.float32, shape=lp.auto),
        lp.TemporaryVariable("t", np.float32, shape=(4, 5),
                             address_space=lp.AddressSpace.LOCAL),
        lp.TemporaryVariable("t", np.float32, shape=lp.auto),
        lp.ArrayArg("tri", np.float32, address_space=lp.AddressSpace.GLOBAL,
                    array=lp.make_array(TRIANGLE, lp.make_linear_layout(
                        PACKED_TRIANGLE_EXPR, PACKED_TRIANGLE_SIZE))),
        ]
    for h in holders:
        unpickled = pickle.loads(pickle.dumps(h))
        assert unpickled == h
        assert kb(unpickled) == kb(h)

# }}}


# {{{ legacy round trips

def test_legacy_global_arg_views():
    g = lp.GlobalArg("a", np.float32, shape=(10, "n"), dim_tags="f,f")
    assert g.shape == (10, var("n"))
    assert g.dim_tags == (FixedStrideArrayDimTag(1), FixedStrideArrayDimTag(10))
    assert g.offset == 0
    assert isinstance(g.array.layout, lay.RectangularLayout)
    assert g.array.linear_strides() == (1, 10)

    g = lp.GlobalArg("a", np.float32, shape=(10, "n"), dim_tags="N0,N1",
                     offset="off")
    assert g.offset == var("off")
    assert g.dim_tags == (FixedStrideArrayDimTag(1), FixedStrideArrayDimTag(10))

    g = lp.GlobalArg("a", np.float32, shape=(10, 4), dim_tags="c,vec")
    assert g.shape == (10, 4)
    assert g.dim_tags == (FixedStrideArrayDimTag(4), VectorArrayDimTag())
    assert isinstance(g.array.layout, lay.VectorLayout)

    g = lp.GlobalArg("a", np.float32, shape=(3, "n"), dim_tags="sep,c")
    assert g.dim_tags == (SeparateArrayArrayDimTag(), FixedStrideArrayDimTag(1))
    assert isinstance(g.array.layout, lay.SeparateLayout)


def test_legacy_temporary_views():
    t = lp.TemporaryVariable("t", np.float32, shape=(4, 5), base_indices=(1, 2))
    assert t.shape == (4, 5)
    assert t.base_indices == (1, 2)
    assert t.array.box() == ((1, 4), (2, 5))

    t = lp.TemporaryVariable("t", np.float32, shape=(4, 5), storage_shape=(8, 5))
    assert t.shape == (4, 5)
    assert t.storage_shape == (8, 5)


def test_legacy_copy_while_shape_auto():
    au = lp.GlobalArg("a", np.float32, shape=lp.auto)
    assert au.array.shape is lp.auto
    assert au.array.layout is lp.auto

    with_tags = au.copy(dim_tags="c,c")
    assert with_tags.array.layout is lp.auto
    assert with_tags.layout_request is not None
    assert len(with_tags.dim_tags) == 2

    with_order = au.copy(order="F")
    assert with_order.order == "F"

    resolved = with_tags.copy(shape=(3, "n"))
    assert resolved.layout_request is None
    assert resolved.shape == (3, var("n"))
    assert isinstance(resolved.array.layout, lay.RectangularLayout)
    assert resolved.array.linear_strides()[1] == 1

    resolved = with_order.copy(shape=(3, "n"))
    assert resolved.dim_tags == (
            FixedStrideArrayDimTag(1), FixedStrideArrayDimTag(3))


def test_legacy_copy_shape():
    g = lp.GlobalArg("a", np.float32, shape=(10, "n"), order="C")
    g2 = g.copy(shape=(20, "n"))
    assert g2.shape == (20, var("n"))


def test_image_and_constant_arg_factories():
    im = lp.ImageArg("im", np.float32, shape=(10, 20))
    assert type(im) is lp.ArrayArg
    assert im.is_image
    assert is_image_arg(im)
    assert isinstance(im.array.layout, lay.ImageLayout)
    assert im.array.storage_kind == StorageKind.IMAGE
    assert im.num_target_axes() == 2

    ca = lp.ConstantArg("c", np.float32, shape=(10,))
    assert type(ca) is lp.ArrayArg
    assert is_constant_arg(ca)
    assert not is_image_arg(ca)
    assert ca.storage_kind == StorageKind.CONSTANT_BUFFER

    g = lp.GlobalArg("g", np.float32, shape=(10,))
    assert not is_constant_arg(g)
    assert not is_image_arg(g)


def test_unchecked_shape_none():
    un = lp.GlobalArg("u", np.float32, shape=None)
    assert un.shape is None
    assert un.array.is_unchecked
    assert un.array.num_axes == 1
    assert un.dim_tags == (FixedStrideArrayDimTag(1),)

    un = lp.GlobalArg("u", np.float32, shape=None,
                      dim_tags="stride:1,stride:n")
    assert un.array.num_axes == 2
    assert un.array.is_unchecked
    assert un.shape is None
    # no extents are known for an unchecked shape
    assert un.array.physical_allocation().objects[0].element_extent is None

# }}}


# {{{ tag_array_axes / set_array_layout

def _box_kernel(shape=(3, "n", 5)):
    return lp.make_kernel(
            "{[i, j, k]: 0 <= i < 3 and 0 <= j < n and 0 <= k < 5}",
            "out[i, j, k] = 2*a[i, j, k]",
            [lp.GlobalArg("a,out", np.float32, shape=shape), ...],
            lang_version=(2018, 2))


@pytest.mark.parametrize("tags", [
    "c,c,c", "f,f,f", "N1,N2,N0", "N0,N1,N2", "stride:40,stride:5,stride:1",
    "c,stride:auto,c", "sep,c,c", "sep,c,vec", "c,c,vec", "sep,f,f",
    ])
def test_tag_array_axes_matches_legacy(tags):
    knl = _box_kernel()
    old = knl.default_entrypoint.arg_dict["a"]
    legacy = old.copy(dim_tags=tags)

    new = lp.tag_array_axes(knl, "a", tags).default_entrypoint.arg_dict["a"]
    assert new.layout_request is None
    assert new.array.shape == legacy.array.shape

    def chain(layout):
        result = []
        while layout is not None:
            result.append(type(layout))
            layout = getattr(layout, "child", None)
        return result

    assert chain(new.array.layout) == chain(legacy.array.layout)

    # strides may be spelled differently (e.g. n vs. (5*n)//5)
    from pymbolic import evaluate

    def ev(x):
        return x if x is lp.auto else evaluate(x, {"n": 7})

    assert ([ev(s) for s in new.array.linear_strides()]
            == [ev(s) for s in legacy.array.linear_strides()])
    assert ([type(t) for t in new.dim_tags]
            == [type(t) for t in legacy.dim_tags])
    assert new.offset == legacy.offset


def test_tag_array_axes_layout_structure():
    knl = _box_kernel()

    a = lp.tag_array_axes(knl, "a", "sep,c,vec").default_entrypoint.arg_dict["a"]
    layout = a.array.layout
    assert isinstance(layout, lay.SeparateLayout)
    assert layout.selector_axes() == ("_lpy_s0",)
    assert layout.selector_extents == (3,)
    assert isinstance(layout.child, lay.VectorLayout)
    assert layout.child.lane_axis() == "_lpy_s2"
    assert layout.child.length == 5
    assert isinstance(layout.child.child, lay.RectangularLayout)

    a = lp.tag_array_axes(knl, "a", "f,f,f").default_entrypoint.arg_dict["a"]
    assert a.array.layout.is_contiguous("F")


def test_tag_array_axes_padding():
    knl = _box_kernel()
    a = lp.tag_array_axes(knl, "a", "c,c,c(pad=8)"
                          ).default_entrypoint.arg_dict["a"]
    assert a.array.linear_strides() == (8*var("n"), 8, 1)


def test_tag_array_axes_temporary():
    knl = lp.make_kernel(
            "{[i, j]: 0 <= i < 4 and 0 <= j < 5}",
            """
            <> t[i, j] = 2*i + j
            out[i, j] = t[i, j]
            """,
            [lp.GlobalArg("out", np.float32, shape=(4, 5)), ...],
            lang_version=(2018, 2))
    knl = lp.set_temporary_address_space(knl, "t", "private")
    knl = lp.tag_array_axes(knl, "t", "f,f")
    t = knl.default_entrypoint.temporary_variables["t"]
    assert t.layout_request is None
    assert t.array.linear_strides() == (1, 4)


def test_tag_array_axes_auto_shape_defers():
    knl = lp.make_kernel(
            "{[i]: 0 <= i < n}",
            "out[i] = 2*a[i]",
            [lp.GlobalArg("a,out", np.float32, shape=("n",)), ...],
            lang_version=(2018, 2))
    # replace 'a' by an array of unknown shape at the IR level
    kernel = knl.default_entrypoint
    kernel = kernel.copy(args=[
        lp.GlobalArg("a", np.float32, shape=lp.auto, dim_names=("k",))
        if arg.name == "a"
        else arg for arg in kernel.args])
    knl = knl.with_kernel(kernel)

    knl = lp.tag_array_axes(knl, "a", "c")
    a = knl.default_entrypoint.arg_dict["a"]
    assert a.array.shape is lp.auto
    assert a.array.layout is lp.auto
    assert a.layout_request is not None
    assert len(a.dim_tags) == 1

    # once the shape is known, the pending request becomes a layout
    a = a.copy(shape=("n",))
    assert a.layout_request is None
    assert a.array.linear_strides() == (1,)


def test_tag_array_axes_non_box_raises():
    knl = _triangle_kernel()
    with pytest.raises(LoopyError, match="set_array_layout"):
        lp.tag_array_axes(knl, "a", "c,c")


def _triangle_kernel():
    """A kernel whose arrays *a* and *out* have a triangular logical shape and
    no layout yet. Built at the IR level, because kernel creation does not
    yet accept non-box argument shapes."""
    knl = lp.make_kernel(
            "{[i, j]: 0 <= i <= j < n}",
            "out[i, j] = 2*a[i, j]",
            [lp.GlobalArg("a,out", np.float32, shape=("n", "n"),
                          dim_names=("i", "j")),
             lp.ValueArg("n", np.int32)],
            lang_version=(2018, 2))
    kernel = knl.default_entrypoint
    tri = lp.make_array(TRIANGLE)
    kernel = kernel.copy(args=[
        arg.copy(array=tri, layout_request=None)
        if arg.name in ("a", "out") else arg
        for arg in kernel.args])
    return knl.with_kernel(kernel)


def test_make_kernel_with_triangular_arg():
    lp.make_kernel(
            "{[i, j]: 0 <= i <= j < n}",
            "out[i, j] = 2*a[i, j]",
            [lp.ArrayArg("a,out", np.float32,
                         address_space=lp.AddressSpace.GLOBAL,
                         array=lp.make_array(TRIANGLE, lp.make_linear_layout(
                             PACKED_TRIANGLE_EXPR, PACKED_TRIANGLE_SIZE))),
             lp.ValueArg("n", np.int32)],
            lang_version=(2018, 2))


def test_set_array_layout_packed_triangle():
    knl = _triangle_kernel()
    lin = lp.make_linear_layout(PACKED_TRIANGLE_EXPR, PACKED_TRIANGLE_SIZE)
    knl = lp.set_array_layout(knl, "a, out", lin)

    for name in ["a", "out"]:
        a = knl.default_entrypoint.arg_dict[name]
        assert a.layout_request is None
        assert a.array.layout == lin
        assert a.array.shape == make_shape(TRIANGLE)[0]
        assert a.array.axis_names == ("i", "j")
        assert a.dim_tags is None
        with pytest.raises(LoopyError):
            _ = a.shape
        (obj,) = a.array.physical_allocation().objects
        assert is_expression_equal(
                obj.element_extent, (var("n")*(var("n") + 1)) // 2)


def test_set_array_layout_rectangular_on_triangle():
    # a rectangular container for a triangle: holes remain unused
    knl = lp.set_array_layout(_triangle_kernel(), ["a"],
                              lp.make_c_layout(["i", "j"], ["n", "n"]))
    a = knl.default_entrypoint.arg_dict["a"]
    assert a.array.linear_strides() == (var("n"), 1)
    assert a.array.box() is None


def test_set_array_layout_validates():
    knl = _triangle_kernel()
    with pytest.raises(LayoutError, match="not a logical axis"):
        lp.set_array_layout(knl, "a", lp.make_c_layout(["i", "k"], ["n", "n"]))
    with pytest.raises(LayoutError, match="outside"):
        lp.set_array_layout(knl, "a", lp.make_vector_layout(
            "j", 4, lp.make_c_layout(["i"], ["n"]), axis_names=["i", "j"]))
    with pytest.raises(TypeError):
        lp.set_array_layout(knl, "a", "c,c")


def test_set_array_layout_aligns_by_name():
    knl = _box_kernel(shape=(4, "n", 5))
    names = knl.default_entrypoint.arg_dict["a"].array.axis_names
    # lane expression with dimensions spelled in a different order
    lane = nisl.make_pw_aff(
            f"{{ [{names[2]}, {names[1]}, {names[0]}] -> [({names[0]})] }}")
    layout = lay.VectorLayout(
            lane, 4, lp.make_c_layout(names[1:], ["n", 5]))
    knl = lp.set_array_layout(knl, "a", layout)
    a = knl.default_entrypoint.arg_dict["a"]
    assert lay._pw_aff_in_names(a.array.layout.lane_expr) == names
    assert a.dim_tags == (VectorArrayDimTag(),
                          FixedStrideArrayDimTag(20), FixedStrideArrayDimTag(4))


def test_set_array_layout_auto_shape():
    knl = lp.make_kernel(
            "{[i]: 0 <= i < n}",
            """
            <> t[i] = 2*i
            out[i] = t[i]
            """,
            [lp.GlobalArg("out", np.float32, shape=("n",)), ...],
            lang_version=(2018, 2))
    t = knl.default_entrypoint.temporary_variables["t"]
    layout = lp.make_c_layout(t.array.axis_names, ["n"])
    knl = lp.set_array_layout(knl, "t", layout)
    t = knl.default_entrypoint.temporary_variables["t"]
    assert t.array.layout == layout
    assert t.layout_request is None

# }}}


def test_padded_c_tag_strides_agree():
    # regression: legacy dim tag conversion computed ceil(s/N)*s
    a = lp.GlobalArg("a", np.float32, shape=(5, 3), dim_tags="c,c(pad=4)")
    assert [t.stride for t in a.dim_tags] == [4, 1]

    knl = lp.make_kernel("{[i,j]: 0<=i<5 and 0<=j<3}", "a[i,j] = 1",
                         [lp.GlobalArg("a", np.float32, shape=(5, 3))])
    knl = lp.tag_array_axes(knl, "a", "c,c(pad=4)")
    assert [t.stride
            for t in knl.default_entrypoint.arg_dict["a"].dim_tags] == [4, 1]


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        exec(sys.argv[1])
    else:
        from pytest import main
        main([__file__])

# vim: foldmethod=marker
