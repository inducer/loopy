"""Tests for the late lowering of separate layouts (``sep`` axes)."""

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

import re

import numpy as np
import pytest

import pyopencl as cl
import pyopencl.array as cl_array
from pymbolic import var
from pyopencl.tools import (  # ruff:ignore[unused-import]
    pytest_generate_tests_for_pyopencl as pytest_generate_tests,
)

import loopy as lp
from loopy.kernel.array import (
    get_abi_var_descriptor,
    lower_array_access,
    make_separate_object_arg,
)
from loopy.kernel.layout import (
    LinearCoordinate,
    LinearLayout,
    RectangularLayout,
    ScalarLane,
    SeparateLayout,
    VectorCoordinate,
    VectorLayout,
    make_linear_layout,
    make_separate_layout,
)
from loopy.version import (
    LOOPY_USE_LANGUAGE_VERSION_2018_2,  # ruff:ignore[unused-import]
)


_rng = np.random.default_rng(seed=23)


def _nows(s: str) -> str:
    return re.sub(r"\s+", "", s)


def _signature(code: str) -> str:
    (sig,) = re.findall(r"loopy_kernel\((.*?)\)\s*\{", code, re.DOTALL)
    return _nows(sig)


def _sep_kernel(x_tags="sep,C"):
    knl = lp.make_kernel(
            "{[k, i]: 0<=k<3 and 0<=i<m}",
            "x[k, i] = (k+1)*y[i]",
            [lp.GlobalArg("x", np.float64, shape=(3, "m"), dim_tags=x_tags),
             lp.GlobalArg("y", np.float64, shape=("m",)),
             "..."])
    return lp.tag_inames(knl, "k:unr")


def test_separate_array_stays_one_array():
    knl = _sep_kernel()
    pknl = lp.preprocess_kernel(knl).default_entrypoint

    # no materialized per-object arguments
    assert not any(name.startswith("x_s") for name in pknl.arg_dict)
    x = pknl.arg_dict["x"]
    assert isinstance(x.array.layout, SeparateLayout)
    assert x.array.layout.object_keys() == ((0,), (1,), (2,))
    assert x.shape == (3, var("m"))

    # the allocation describes one object per selector value
    alloc = x.array.physical_allocation()
    assert [obj.object_key for obj in alloc.objects] == [(0,), (1,), (2,)]

    # linearization and checks see one logical array
    lin = lp.linearize(lp.preprocess_kernel(knl)).default_entrypoint
    assert not any(name.startswith("x_s") for name in lin.arg_dict)

    from loopy.schedule.tools import get_kernel_arg_info
    kai = get_kernel_arg_info(lin)
    assert list(kai.passed_arg_names)[:3] == ["x_s0", "x_s1", "x_s2"]
    assert {"x_s0", "x_s1", "x_s2"} <= kai.written_names

    obj = get_abi_var_descriptor(lin, "x_s1")
    assert obj.name == "x_s1"
    assert obj.array.axis_names == (x.array.axis_names[1],)
    assert obj.shape == (var("m"),)
    assert isinstance(obj.array.layout, RectangularLayout)


def test_separate_parameter_list():
    knl = _sep_kernel()
    code = lp.generate_code_v2(knl).device_code()
    sig = _signature(code)
    assert sig.startswith(
            "__globaldouble*__restrict__x_s0,"
            "__globaldouble*__restrict__x_s1,"
            "__globaldouble*__restrict__x_s2,"
            "__globaldoubleconst*__restrict__y,"), sig
    for k in range(3):
        assert f"x_s{k}[i]=" in _nows(code)


def test_separate_auto_strides_per_object(ctx_factory: cl.CtxFactory):
    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)

    knl = _sep_kernel("sep,stride:auto")
    knl = lp.set_options(knl, return_dict=True)

    # Each storage object gets its own runtime stride argument.
    pknl = lp.preprocess_kernel(knl).default_entrypoint
    assert {"x_s0_stride0", "x_s1_stride0", "x_s2_stride0"} <= set(pknl.arg_dict)
    assert not any(name in pknl.arg_dict for name in ["x_s0", "x_s1", "x_s2"])
    obj = make_separate_object_arg(pknl.arg_dict["x"], (1,))
    assert obj.array.layout.axes[0].stride == var("x_s1_stride0")

    code = lp.generate_code_v2(knl).device_code()
    assert "x_s2[x_s2_stride0*i]=" in _nows(code)

    m = 7
    y = _rng.random(m)
    big = [cl_array.zeros(queue, 2*m, np.float64) for _ in range(3)]
    # objects of different strides, passed by name
    xs = [big[0][::2], big[1][:m], big[2][::2]]
    _evt, out = knl(queue, y=y, x_s0=xs[0], x_s1=xs[1], x_s2=xs[2])
    for k in range(3):
        assert out[f"x_s{k}"] is xs[k]
    np.testing.assert_allclose(big[0].get()[::2], 1*y)
    np.testing.assert_allclose(big[1].get()[:m], 2*y)
    np.testing.assert_allclose(big[2].get()[::2], 3*y)


def test_separate_execution_packed_and_by_name(ctx_factory: cl.CtxFactory):
    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)

    knl = _sep_kernel()
    m = 10
    y = _rng.random(m)

    # packed under the logical name
    xs = [cl_array.empty(queue, m, np.float64) for _ in range(3)]
    _evt, out = knl(queue, x=xs, y=y)
    for k in range(3):
        assert out[k] is xs[k]
        np.testing.assert_allclose(xs[k].get(), (k+1)*y)

    # by object name
    xs = [cl_array.empty(queue, m, np.float64) for _ in range(3)]
    _evt, out = knl(queue, x_s0=xs[0], x_s1=xs[1], x_s2=xs[2], y=y)
    for k in range(3):
        np.testing.assert_allclose(xs[k].get(), (k+1)*y)

    # input separate array with per-object (auto) offsets
    knl2 = lp.make_kernel(
            "{[k, i]: 0<=k<2 and 0<=i<m}",
            "z[k, i] = 2*w[k, i]",
            [lp.GlobalArg("w", np.float64, shape=(2, "m"), dim_tags="sep,C",
                          offset=lp.auto),
             lp.GlobalArg("z", np.float64, shape=(2, "m")),
             "..."])
    knl2 = lp.tag_inames(knl2, "k:unr")
    code = _nows(lp.generate_code_v2(knl2).device_code())
    assert "w_s1[i+w_s1_offset]" in code

    w = cl_array.to_device(queue, _rng.random((2, m)))
    _evt, (z,) = knl2(queue, w=[w[0], w[1]])
    np.testing.assert_allclose(z.get(), 2*w.get())


def test_separate_of_vector(ctx_factory: cl.CtxFactory):
    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)

    knl = lp.make_kernel(
            "{[k, i, j]: 0<=k<2 and 0<=i<n and 0<=j<4}",
            "out[k, i, j] = 3*a[k, i, j]",
            [lp.GlobalArg("a", np.float32, shape=(2, "n", 4),
                          dim_tags="sep,c,vec"),
             lp.GlobalArg("out", np.float32, shape=(2, "n", 4)),
             "..."])
    knl = lp.tag_inames(knl, {"k": "unr", "j": "unr"})

    pknl = lp.preprocess_kernel(knl).default_entrypoint
    a = pknl.arg_dict["a"]
    assert isinstance(a.array.layout, SeparateLayout)
    assert isinstance(a.array.layout.child, VectorLayout)
    obj = make_separate_object_arg(a, (1,))
    assert isinstance(obj.array.layout, VectorLayout)
    assert obj.array.num_axes == 2

    lowered = lower_array_access(pknl, a, (1, var("i"), 2),
            pknl.get_inames_domain(frozenset({"i"})), None)
    assert lowered.storage.name == "a_s1"
    assert lowered.storage.object_key == (1,)
    assert lowered.coordinate == VectorCoordinate(
            LinearCoordinate(var("i")), ScalarLane(2))

    code = lp.generate_code_v2(knl).device_code()
    sig = _signature(code)
    assert "__globalfloat4const*__restrict__a_s0" in sig
    assert "__globalfloat4const*__restrict__a_s1" in sig
    assert "a_s1[i].s2" in _nows(code)

    n = 5
    a_host = _rng.random((2, n, 4)).astype(np.float32)
    objs = [cl_array.to_device(queue, a_host[k].copy()) for k in range(2)]
    _evt, (out,) = knl(queue, a=objs)
    np.testing.assert_allclose(out.get(), 3*a_host, rtol=1e-6)


def test_separate_nonconstant_selector():
    knl = lp.make_kernel(
            "{[k, i]: 0<=k<3 and 0<=i<m}",
            "x[k, i] = (k+1)*y[i]",
            [lp.GlobalArg("x", np.float64, shape=(3, "m"), dim_tags="sep,C"),
             lp.GlobalArg("y", np.float64, shape=("m",)),
             "..."])
    # 'k' is not unrolled: the selector is not a compile-time constant.
    with pytest.raises(lp.LoopyError, match="selector"):
        lp.generate_code_v2(knl)


def test_separate_general_selector():
    # selector that is not a projection onto a logical axis
    knl = lp.make_kernel(
            "{[i]: 0<=i<4}",
            "x[i] = i",
            [lp.GlobalArg("x", np.float64, shape=(4,)), "..."])
    axes = knl.default_entrypoint.arg_dict["x"].array.axis_names
    layout = make_separate_layout(
            [f"{axes[0]} % 2"], [2],
            make_linear_layout(f"{axes[0]} // 2", 2),
            axis_names=axes)
    knl = lp.set_array_layout(knl, "x", layout)
    knl = lp.tag_inames(knl, "i:unr")

    pknl = lp.preprocess_kernel(knl).default_entrypoint
    obj = make_separate_object_arg(pknl.arg_dict["x"], (1,))
    assert obj.name == "x_s1"
    assert obj.array.axis_names == axes
    assert isinstance(obj.array.layout, LinearLayout)

    code = _nows(lp.generate_code_v2(knl).device_code())
    assert "x_s0[0]=(double)(0.0)" in code
    assert "x_s1[0]=(double)(1.0)" in code
    assert "x_s0[1]=(double)(2.0)" in code
    assert "x_s1[1]=(double)(3.0)" in code


def _callee():
    return lp.make_function(
            "{[i]: 0<=i<n}",
            "out[i] = 2*inp[i]",
            [lp.GlobalArg("out", np.float64, shape=("n",), is_output=True),
             lp.GlobalArg("inp", np.float64, shape=("n",), is_output=False),
             lp.ValueArg("n", np.int32)],
            name="twice")


def test_separate_callable_fixed_selector(ctx_factory: cl.CtxFactory):
    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)

    caller = lp.make_kernel(
            "{[k, i]: 0<=k<3 and 0<=i<m}",
            "[i]: y[k, i] = twice([i]: x[k, i], m)",
            [lp.GlobalArg("x", np.float64, shape=(3, "m"), dim_tags="sep,C"),
             lp.GlobalArg("y", np.float64, shape=(3, "m")),
             "..."])
    caller = lp.tag_inames(caller, "k:unr")
    knl = lp.merge([caller, _callee()])

    # The callee only sees one storage object.
    from loopy.kernel.function_interface import CallableKernel
    pknl = lp.preprocess_kernel(knl)
    callee = next(clbl for clbl in pknl.callables_table.values()
                  if isinstance(clbl, CallableKernel)
                  and clbl.subkernel.name.startswith("twice"))
    for descr in callee.arg_id_to_descr.values():
        if hasattr(descr, "array"):
            assert not isinstance(descr.array.layout, SeparateLayout)

    code = _nows(lp.generate_code_v2(knl).device_code())
    for k in range(3):
        assert f"x_s{k}" in code

    m = 6
    xs = [cl_array.to_device(queue, _rng.random(m)) for _ in range(3)]
    _evt, (y,) = knl(queue, x=xs)
    for k in range(3):
        np.testing.assert_allclose(y.get()[k], 2*xs[k].get())


def test_separate_callable_constant_selector():
    caller = lp.make_kernel(
            "{[i]: 0<=i<m}",
            "[i]: y[i] = twice([i]: x[2, i], m)",
            [lp.GlobalArg("x", np.float64, shape=(3, "m"), dim_tags="sep,C"),
             lp.GlobalArg("y", np.float64, shape=("m",)),
             "..."])
    knl = lp.merge([caller, _callee()])
    code = _nows(lp.generate_code_v2(knl).device_code())
    assert "&(x_s2[0])" in code, code


def test_separate_callable_swept_selector_rejected():
    caller = lp.make_kernel(
            "{[k, i]: 0<=k<3 and 0<=i<m}",
            "[k]: y[k, i] = twice([k]: x[k, i], 3)",
            [lp.GlobalArg("x", np.float64, shape=(3, "m"), dim_tags="sep,C"),
             lp.GlobalArg("y", np.float64, shape=(3, "m")),
             "..."])
    knl = lp.merge([caller, _callee()])
    with pytest.raises(lp.LoopyError, match="selector"):
        lp.generate_code_v2(knl)


def test_separate_name_collision_still_detected():
    knl = lp.make_kernel(
            "{[k, i]: 0<=k<2 and 0<=i<m}",
            "x[k, i] = x_s0[i]",
            [lp.GlobalArg("x", np.float64, shape=(2, "m"), dim_tags="sep,C"),
             lp.GlobalArg("x_s0", np.float64, shape=("m",)),
             "..."])
    knl = lp.tag_inames(knl, "k:unr")
    with pytest.raises(lp.LoopyError, match="conflicts"):
        lp.preprocess_kernel(knl)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        exec(sys.argv[1])
    else:
        from pytest import main
        main([__file__])

# vim: foldmethod=marker
