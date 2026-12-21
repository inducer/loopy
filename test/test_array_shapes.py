"""Tests for polyhedral logical shapes: bounds checking against exact shape
sets and exact shape inference for temporaries."""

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

import logging
import warnings

import numpy as np
import pytest

import namedisl as nisl
import pyopencl as cl
from pyopencl.tools import (  # ruff: ignore[unused-import]
    pytest_generate_tests_for_pyopencl as pytest_generate_tests,
)

import loopy as lp
from loopy.diagnostic import LoopyError, LoopyIndexError, LoopyWarning
from loopy.kernel.array_value import make_array
from loopy.kernel.layout import RectangularLayout, make_c_layout
from loopy.version import LOOPY_USE_LANGUAGE_VERSION_2018_2  # ruff: ignore[unused-import]


logger = logging.getLogger(__name__)


TRIANGLE = "[n] -> { [i, j] : 0 <= i <= j < n }"
DIAMOND = ("[n] -> { [i, j] : -n <= i <= n and -n <= j <= n "
           "and -n <= i + j <= n and -n <= i - j <= n }")


def _shaped_arg(name, shape, extents, origins=None, axes=("i", "j")):
    return lp.GlobalArg(name, np.float64,
            array=make_array(shape, layout=make_c_layout(
                list(axes), list(extents), origins)))


def _check_bounds(knl):
    lp.check.check_bounds(knl)


# {{{ bounds checking against nonrectangular argument shapes

def _make_tri_kernel(insn, domain="{[i,j]: 0<=i<n and 0<=j<n}"):
    return lp.make_kernel(domain, insn, [
        _shaped_arg("a", TRIANGLE, ["n", "n"]),
        lp.GlobalArg("out", np.float64, shape=("n", "n")),
        lp.ValueArg("n", np.int32)],
        assumptions="n >= 2")


def test_triangle_in_bounds():
    _check_bounds(_make_tri_kernel("out[i, j] = a[i, j] {if=i<=j}"))
    _check_bounds(_make_tri_kernel("out[i, j] = a[i, j]",
                                   domain="{[i,j]: 0<=i<=j<n}"))
    # transposed access to the triangle
    _check_bounds(_make_tri_kernel("out[i, j] = a[j, i]",
                                   domain="{[i,j]: 0<=j<=i<n}"))


def test_triangle_out_of_bounds():
    # (j, i) with i < j lies inside the bounding box, outside the triangle
    with pytest.raises(LoopyIndexError, match=r"array 'a'"):
        _check_bounds(_make_tri_kernel("out[i, j] = a[j, i]",
                                       domain="{[i,j]: 0<=i<j<n}"))

    with pytest.raises(LoopyIndexError, match=r"'insn'"):
        _check_bounds(_make_tri_kernel("out[i, j] = a[i, j]"))

    # a single point inside the box but outside the triangle
    with pytest.raises(LoopyIndexError):
        _check_bounds(_make_tri_kernel("out[0, 0] = a[1, 0]",
                                       domain="{[i]: 0<=i<1}"))
    # valid point
    _check_bounds(_make_tri_kernel("out[0, 0] = a[0, 1]",
                                   domain="{[i]: 0<=i<1}"))


def test_diamond():
    def mk(insn, domain):
        return lp.make_kernel(domain, insn, [
            _shaped_arg("a", DIAMOND, ["2*n+1", "2*n+1"], ["-n", "-n"]),
            lp.GlobalArg("out", np.float64, shape=("2*n+1", "2*n+1")),
            lp.ValueArg("n", np.int32)],
            assumptions="n >= 0")

    # diamond iteration domain: in bounds
    _check_bounds(mk("out[i+n, j+n] = a[i, j]",
                     "[n] -> {[i,j]: -n <= i + j <= n and -n <= i - j <= n}"))
    # corner of the bounding box: out of bounds
    with pytest.raises(LoopyIndexError):
        _check_bounds(mk("out[0, 0] = a[-n, -n]", "{[i]: 0<=i<1}"))
    # tip of the diamond: in bounds
    _check_bounds(mk("out[0, 0] = a[-n, 0]", "{[i]: 0<=i<1}"))


def test_union_shape():
    shape = "[n] -> { [i] : 0 <= i < n or 2n <= i < 3n }"
    knl = lp.make_kernel("{[i]: 0<=i<n}", """
        out[i] = a[i] + a[i + 2*n]
        """, [
            _shaped_arg("a", shape, ["3*n"], axes=("i",)),
            lp.GlobalArg("out", np.float64, shape=("n",)),
            lp.ValueArg("n", np.int32)])
    _check_bounds(knl)

    knl = lp.make_kernel("{[i]: 0<=i<n}", """
        out[i] = a[i + n]
        """, [
            _shaped_arg("a", shape, ["3*n"], axes=("i",)),
            lp.GlobalArg("out", np.float64, shape=("n",)),
            lp.ValueArg("n", np.int32)])
    with pytest.raises(LoopyIndexError):
        _check_bounds(knl)


def test_nonzero_lower_bound_arg_shape():
    shape = "[n] -> { [i] : 1 <= i <= n }"

    def mk(insn):
        return lp.make_kernel("{[i]: 1<=i<=n}", insn, [
            _shaped_arg("a", shape, ["n"], ["1"], axes=("i",)),
            lp.GlobalArg("out", np.float64, shape=("n+1",)),
            lp.ValueArg("n", np.int32)])

    _check_bounds(mk("out[i] = a[i]"))
    with pytest.raises(LoopyIndexError):
        _check_bounds(mk("out[i] = a[i-1]"))


def test_shape_parameter_not_in_domain():
    # 'm' only occurs in the shape of 'a', not in the domain
    def mk(insn):
        return lp.make_kernel("{[i]: 0<=i<10}", insn, [
            lp.GlobalArg("a", np.float64, shape=("m",)),
            lp.GlobalArg("out", np.float64, shape=(10,)),
            lp.ValueArg("m", np.int32)],
            assumptions="m >= 20")

    _check_bounds(mk("out[i] = a[i]"))
    _check_bounds(mk("out[i] = a[i+10]"))
    with pytest.raises(LoopyIndexError):
        _check_bounds(mk("out[i] = a[i+11]"))


@pytest.mark.parametrize("n", [0, 1])
def test_empty_and_singleton_extents(n):
    knl = lp.make_kernel(f"{{[i]: 0<=i<{n}}}", "out[i] = a[i]", [
        lp.GlobalArg("a", np.float64, shape=(n,)),
        lp.GlobalArg("out", np.float64, shape=(n,))])
    _check_bounds(knl)

    knl = lp.make_kernel(f"{{[i]: 0<=i<{n}}}", "out[i] = a[i+1]", [
        lp.GlobalArg("a", np.float64, shape=(n,)),
        lp.GlobalArg("out", np.float64, shape=(n,))])
    if n == 0:
        # empty domain: no accesses at all
        _check_bounds(knl)
    else:
        with pytest.raises(LoopyIndexError):
            _check_bounds(knl)


def test_empty_shape_set():
    knl = lp.make_kernel("{[i]: 0<=i<4}", "out[i] = a[i]", [
        _shaped_arg("a", "{ [i] : 1 = 0 }", [0], axes=("i",)),
        lp.GlobalArg("out", np.float64, shape=(4,))])
    with pytest.raises(LoopyIndexError):
        _check_bounds(knl)


def test_unchecked_shape_passes():
    knl = lp.make_kernel("{[i]: 0<=i<n}", "out[i] = a[i+1000]", [
        lp.GlobalArg("a", np.float64, shape=None),
        lp.GlobalArg("out", np.float64, shape=("n",))])
    assert knl.default_entrypoint.arg_dict["a"].array.is_unchecked
    _check_bounds(knl)


def test_non_affine_access_skipped():
    knl = lp.make_kernel("{[i]: 0<=i<n}", "out[i] = a[i*i]", [
        lp.GlobalArg("a", np.float64, shape=("n",)),
        lp.GlobalArg("out", np.float64, shape=("n",))])
    _check_bounds(knl)


def test_shape_parameter_must_be_readonly():
    knl = lp.make_kernel("{[i]: 0<=i<10}", """
        out[i] = a[i]
        m = 5 {id=wm}
        """, [
            lp.GlobalArg("a", np.float64, shape=(10,)),
            lp.GlobalArg("out", np.float64, shape=("m",)),
            lp.ValueArg("m", np.int32)])
    from loopy.check import check_that_shapes_and_strides_are_arguments
    with pytest.raises(LoopyError, match="read-only"):
        check_that_shapes_and_strides_are_arguments(knl.default_entrypoint)

# }}}


# {{{ shape inference for temporaries

def _infer(insns, domain, args, **kwargs):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        knl = lp.make_kernel(domain, insns, args, **kwargs)
    return knl, [str(wi.message) for wi in w
                 if issubclass(wi.category, LoopyWarning)]


def test_inferred_triangular_temporary_shape():
    knl, warns = _infer("""
        <> t[i, j] = 2*a[i, j]
        out[i, j] = t[i, j]
        """, "{[i,j]: 0<=i<=j<n}", [
            lp.GlobalArg("a,out", np.float64, shape=("n", "n")), ...])

    tv = knl.default_entrypoint.temporary_variables["t"]
    expected = nisl.make_set(
            "[n] -> { [_lpy_s0, _lpy_s1] : 0 <= _lpy_s0 <= _lpy_s1 < n }")
    assert tv.array.shape.equals(expected)

    layout = tv.array.layout
    assert isinstance(layout, RectangularLayout)
    assert [ax.logical_axis for ax in layout.axes] == ["_lpy_s0", "_lpy_s1"]
    assert [str(ax.extent) for ax in layout.axes] == ["n", "n"]
    assert [ax.origin for ax in layout.axes] == [0, 0]
    # C order
    assert [str(ax.stride) for ax in layout.axes] == ["n", "1"]

    # no legacy layout request remains
    assert tv.layout_request is None

    assert any("temp_layout_overapproximates_shape" in w and "'t'" in w
               for w in warns)

    # an additional transposed access widens the inferred shape to the
    # union of both access ranges, i.e. the full box
    knl2 = lp.make_kernel("{[i,j]: 0<=i<=j<n}", """
        <> t[i, j] = 2*a[i, j]
        out[i, j] = t[j, i]
        """, [lp.GlobalArg("a,out", np.float64, shape=("n", "n")), ...],
        silenced_warnings=["temp_layout_overapproximates_shape"])
    tv2 = knl2.default_entrypoint.temporary_variables["t"]
    assert tv2.array.shape.equals(nisl.make_set(
            "[n] -> { [_lpy_s0, _lpy_s1] : 0 <= _lpy_s0 < n and 0 <= _lpy_s1 < n }"))


def test_inferred_box_temporary_no_warning():
    knl, warns = _infer("""
        <> t[i, j] = 2*a[i, j]
        out[i, j] = t[i, j]
        """, "{[i,j]: 0<=i,j<n}", [
            lp.GlobalArg("a,out", np.float64, shape=("n", "n")), ...])
    tv = knl.default_entrypoint.temporary_variables["t"]
    assert tv.array.rectangular_shape() is not None
    assert tv.shape == (lp.symbolic.parse("n"), lp.symbolic.parse("n"))
    assert not any("temp_layout_overapproximates_shape" in w for w in warns)


def test_inferred_nonzero_base_temporary_shape():
    knl, _ = _infer("""
        <> t[i+1] = 2*a[i]
        out[i] = t[i+1]
        """, "{[i]: 0<=i<n}", [
            lp.GlobalArg("a,out", np.float64, shape=("n",)), ...])
    tv = knl.default_entrypoint.temporary_variables["t"]
    assert tv.array.shape.equals(
            nisl.make_set("[n] -> { [_lpy_s0] : 1 <= _lpy_s0 <= n }"))
    layout = tv.array.layout
    assert isinstance(layout, RectangularLayout)
    ax, = layout.axes
    assert ax.origin == 1
    assert str(ax.extent) == "n"
    assert tv.base_indices == (1,)
    assert tv.storage_shape is None

    # bounds checking uses the exact shape (with nonzero origin)
    _check_bounds(knl)


def test_inferred_shape_with_named_axes_and_f_order():
    knl, _ = _infer("""
        t[i, j] = 2*a[i, j]
        out[i, j] = t[i, j]
        """, "{[i,j]: 0<=i<n and 0<=j<m}", [
            lp.GlobalArg("a,out", np.float64, shape=("n", "m")),
            lp.TemporaryVariable("t", np.float64, shape=lp.auto,
                                 dim_names=("x", "y"), order="F"),
            ...])
    tv = knl.default_entrypoint.temporary_variables["t"]
    assert tv.array.axis_names == ("x", "y")
    assert tv.array.shape.equals(nisl.make_set(
        "[n, m] -> { [x, y] : 0 <= x < n and 0 <= y < m }"))
    layout = tv.array.layout
    from loopy.symbolic import is_expression_equal, parse
    assert all(is_expression_equal(ax.stride, parse(st))
               for ax, st in zip(layout.axes, ["1", "n"], strict=True))


def test_inferred_shape_non_affine_access_fails():
    with pytest.raises(LoopyError, match=r"temporary 't'.*quasi-affine"):
        lp.make_kernel("{[i]: 0<=i<n}", """
            <> t[i] = 2*a[i]
            out[i] = t[i*i]
            """, [lp.GlobalArg("a,out", np.float64, shape=("n",)), ...])


def test_inferred_scalar_temporary():
    knl, _ = _infer("""
        <> t = 2*a[i]
        out[i] = t
        """, "{[i]: 0<=i<n}", [
            lp.GlobalArg("a,out", np.float64, shape=("n",)), ...])
    tv = knl.default_entrypoint.temporary_variables["t"]
    assert tv.shape == ()
    assert tv.array.num_axes == 0


def test_inferred_temporary_triangular_execution(ctx_factory):
    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)

    knl = lp.make_kernel("{[i,j]: 0<=i<=j<n}", """
        <> t[i, j] = 2*a[i, j]
        out[i, j] = t[i, j]
        """, [lp.GlobalArg("a,out", np.float64, shape=("n", "n")), ...],
        silenced_warnings=["temp_layout_overapproximates_shape"])
    knl = lp.fix_parameters(knl, n=7)

    a = np.random.default_rng(seed=17).random((7, 7))
    out = np.zeros((7, 7))
    _, (out,) = knl(queue, a=a, out=out)
    mask = np.triu(np.ones((7, 7), dtype=bool))
    assert np.allclose(out[mask], 2*a[mask])


def test_inferred_nonzero_base_temporary_execution(ctx_factory):
    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)

    knl = lp.make_kernel("{[i]: 0<=i<n}", """
        <double> t[i+3] = 2*a[i]
        out[i] = t[i+3]
        """, [lp.GlobalArg("a,out", np.float64, shape=("n",)), ...])
    knl = lp.fix_parameters(knl, n=16)
    knl = lp.set_temporary_address_space(knl, "t", "private")

    tv = knl.default_entrypoint.temporary_variables["t"]
    assert tv.nbytes == 16*8

    # The generated code must index the allocation of 16 elements relative
    # to the layout origin 3.
    code = lp.generate_code_v2(knl).device_code()
    assert "t[i]" in code.replace(" ", "")

    a = np.random.default_rng(seed=17).random(16)
    _, (out,) = knl(queue, a=a)
    assert np.allclose(out, 2*a)

# }}}


# {{{ argument shape guessing

def test_guessed_arg_shape_is_zero_based_box():
    knl = lp.make_kernel("{[i]: 0<=i<n}", "out[i] = a[i+2]", [
        lp.GlobalArg("a", np.float64, shape=lp.auto),
        lp.GlobalArg("out", np.float64, shape=("n",))])
    a = knl.default_entrypoint.arg_dict["a"]
    assert a.array.shape.equals(
            nisl.make_set("[n] -> { [_lpy_s0] : 0 <= _lpy_s0 < n + 2 }"))


def test_guessed_arg_shape_undetermined_1d_is_unchecked():
    knl = lp.make_kernel("{[i]: 0<=i<n}", "out[i] = a[i*i]", [
        lp.GlobalArg("a", np.float64, shape=lp.auto),
        lp.GlobalArg("out", np.float64, shape=("n",))])
    a = knl.default_entrypoint.arg_dict["a"]
    assert a.array.is_unchecked
    assert a.array.num_axes == 1

# }}}


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        exec(sys.argv[1])
    else:
        from pytest import main
        main([__file__])

# vim: foldmethod=marker
