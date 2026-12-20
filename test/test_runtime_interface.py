"""Tests for host-side (runtime wrapper) argument handling driven by
:func:`loopy.kernel.layout.runtime_interface`: parameter inference,
argument validation and output allocation."""
from __future__ import annotations


__copyright__ = "Copyright (C) 2026 Andreas Kloeckner"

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

import numpy as np
import pytest

import pyopencl as cl
import pyopencl.array as cla
from pyopencl.tools import (  # ruff:ignore[unused-import]
    pytest_generate_tests_for_pyopencl as pytest_generate_tests,
)

import loopy as lp
from loopy.kernel.array_value import make_array
from loopy.kernel.layout import (
    ParameterEquation,
    make_c_layout,
    make_linear_layout,
    make_vector_layout,
    runtime_interface,
)
from loopy.version import (
    LOOPY_USE_LANGUAGE_VERSION_2018_2,  # ruff:ignore[unused-import]
)


logger = logging.getLogger(__name__)


_RNG = np.random.default_rng(seed=17)


TRI_SHAPE = "[n] -> {[i, j]: 0 <= j <= i < n}"


def _replace_args(t_unit: lp.TranslationUnit, args) -> lp.TranslationUnit:
    # Kernel creation still consults legacy array views (shape guessing,
    # default order), so arrays with explicit non-legacy layouts are swapped
    # in after creation.
    knl = t_unit.default_entrypoint
    new_args = {arg.name: arg for arg in args}
    return t_unit.with_kernel(knl.copy(
        args=[
            new_args[arg.name].copy(
                is_input=arg.is_input, is_output=arg.is_output)
            if arg.name in new_args else arg
            for arg in knl.args]))


def _tri_arg(name: str) -> lp.ArrayArg:
    return lp.GlobalArg(name, np.float64,
            array=make_array(TRI_SHAPE, axis_names=("i", "j"),
                             layout=make_c_layout(["i", "j"], ["n", "n"])))


def _host(ary):
    return ary.get() if isinstance(ary, cla.Array) else ary


# {{{ interface construction

def test_interface_rectangular():
    arg = lp.GlobalArg("a", np.float32, shape=("n+2", "m"), order="C")
    ri = arg.array.runtime_interface(arg.dtype, None)
    assert ri is not None
    assert len(ri.physical_shape) == 2
    kinds = {(eqn.kind, eqn.axis) for eqn in ri.equations}
    assert ("shape", 0) in kinds
    assert ("shape", 1) in kinds
    assert ("stride", 0) in kinds
    assert ("stride", 1) in kinds
    assert ("offset", None) in kinds
    assert all(isinstance(eqn, ParameterEquation) for eqn in ri.equations)


def test_interface_triangular_container():
    arg = _tri_arg("a")
    from pymbolic import var
    ri = arg.array.runtime_interface(arg.dtype, None)
    assert ri is not None
    assert ri.physical_shape == (var("n"), var("n"))


def test_interface_linear_layout_is_none():
    arg = lp.GlobalArg("a", np.float32,
            array=make_array("[n] -> {[i]: 0 <= i < n}", axis_names=("i",),
                             layout=make_linear_layout("2*i", "2*n")))
    assert arg.array.runtime_interface(arg.dtype, None) is None


def test_interface_vector_3():
    # 3-vectors: padded to 4 in the host strides, lane axis has stride 1.
    lay = make_vector_layout("j", 3, make_c_layout(["i"], ["n"]),
                             axis_names=["i", "j"])
    from pymbolic import var
    ri = runtime_interface(lay, ["i", "j"], lp.to_loopy_type(np.float32), None)
    assert ri is not None
    assert ri.physical_shape == (var("n"), 3)
    assert ri.strides == (4, 1)

# }}}


# {{{ parameter inference

def test_infer_from_rectangular(ctx_factory: cl.CtxFactory):
    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)

    knl = lp.make_kernel(
            "{[i, j]: 0 <= i < n and 0 <= j < m}",
            "b[i, j] = 2*a[i, j]",
            [lp.GlobalArg("a,b", np.float32, shape=("n", "m")), ...])

    a = _RNG.random((5, 7)).astype(np.float32)
    _evt, (b,) = knl(queue, a=a)
    assert b.shape == (5, 7)
    assert np.allclose(_host(b), 2*a)


def test_infer_from_shifted_extent(ctx_factory: cl.CtxFactory):
    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)

    knl = lp.make_kernel(
            "{[i]: 0 <= i < n}",
            "b[i] = a[i+1] + a[i] + a[i+2]",
            [lp.GlobalArg("a", np.float32, shape=("n+2",)),
             lp.GlobalArg("b", np.float32, shape=("n",)),
             ...])

    a = _RNG.random(10).astype(np.float32)
    _evt, (b,) = knl(queue, a=a)
    assert b.shape == (8,)
    assert np.allclose(_host(b), a[:-2] + a[1:-1] + a[2:])


def test_infer_from_strides(ctx_factory: cl.CtxFactory):
    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)

    knl = lp.make_kernel(
            "{[i, j]: 0 <= i < n and 0 <= j < 3}",
            "b[i, j] = a[i, j]",
            [lp.GlobalArg("a", np.float32, shape=("n", 3),
                          strides=("lda", 1)),
             lp.GlobalArg("b", np.float32, shape=("n", 3)),
             lp.ValueArg("n,lda", np.int32)])

    base = _RNG.random((4, 10)).astype(np.float32)
    a = cla.to_device(queue, base)[:, :3]
    _evt, (b,) = knl(queue, a=a)
    assert np.allclose(_host(b), base[:, :3])

    gen_code = lp.generate_code_v2(knl).device_code()
    assert "lda" in gen_code


def test_inference_shape_preferred_over_stride():
    # For C order (n, m), m appears in both shape[1] and strides[0]. The
    # shape fact must be preferred: strides are less reliable.
    knl = lp.make_kernel(
            "{[i, j]: 0 <= i < n and 0 <= j < m}",
            "b[i, j] = 2*a[i, j]",
            [lp.GlobalArg("a", np.float32, shape=("n", "m"), order="C"),
             lp.GlobalArg("b", np.float32, shape=("n", "m"), order="C"),
             ...],
            target=lp.ExecutableCTarget())
    knl = lp.set_options(knl, skip_arg_checks=True)

    buf = np.zeros(10000, np.float32)
    # shape says m == 2, strides[0] would say m == 1000
    a = np.lib.stride_tricks.as_strided(buf, (3, 2), (4000, 4))
    _evt, (b,) = knl(a=a)
    assert b.shape == (3, 2)


# }}}


# {{{ allocation and validation

def test_output_allocation(ctx_factory: cl.CtxFactory):
    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)

    knl = lp.make_kernel(
            "{[i, j]: 0 <= i < n and 0 <= j < m}",
            "b[i, j] = i + 10*j",
            [lp.GlobalArg("b", np.float32, shape=("n", "m"), order="F"),
             lp.ValueArg("n,m", np.int32)])

    _evt, (b,) = knl(queue, n=3, m=4)
    assert b.shape == (3, 4)
    assert b.strides == (4, 12)
    i, j = np.meshgrid(np.arange(3), np.arange(4), indexing="ij")
    assert np.allclose(_host(b), i + 10*j)


def test_shape_and_stride_validation(ctx_factory: cl.CtxFactory):
    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)

    knl = lp.make_kernel(
            "{[i, j]: 0 <= i < 4 and 0 <= j < 5}",
            "b[i, j] = 2*a[i, j]",
            [lp.GlobalArg("a,b", np.float32, shape=(4, 5), order="C")])

    with pytest.raises(ValueError, match="shape mismatch"):
        knl(queue, a=np.zeros((5, 4), np.float32))

    with pytest.raises(ValueError, match="strides mismatch"):
        knl(queue, a=cla.zeros(queue, (4, 5), np.float32, order="F"))


def test_skip_arg_checks(ctx_factory: cl.CtxFactory):
    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)

    knl = lp.make_kernel(
            "{[i]: 0 <= i < n}",
            "b[i] = 2*a[i]",
            [lp.GlobalArg("a,b", np.float32, shape=("n",)), ...])
    knl_nochk = lp.set_options(knl, skip_arg_checks=True)

    a = np.arange(10, dtype=np.float32)
    _evt, (b,) = knl_nochk(queue, a=cla.to_device(queue, a), n=10)
    assert np.allclose(_host(b), 2*a)

    # with checks, a wrongly-sized array is caught; without, it is not.
    b_wrong = cla.zeros(queue, 12, np.float32)
    with pytest.raises(ValueError, match="shape mismatch"):
        knl(queue, a=cla.to_device(queue, a), b=b_wrong)
    knl_nochk(queue, a=cla.to_device(queue, a), b=b_wrong, n=10)
    assert np.allclose(b_wrong.get()[:10], 2*a)

# }}}


# {{{ triangular shape, rectangular container

def _make_tri_kernel(target=None):
    t_unit = lp.make_kernel(
            "{[i, j]: 0 <= j <= i < n}",
            "b[i, j] = 2*a[i, j]",
            [lp.GlobalArg("a,b", np.float64, shape=("n", "n")),
             lp.ValueArg("n", np.int32)],
            target=target)
    return _replace_args(t_unit, [_tri_arg("a"), _tri_arg("b")])


def test_triangular_container_pyopencl(ctx_factory: cl.CtxFactory):
    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)

    knl = _make_tri_kernel()
    n = 6
    a = _RNG.random((n, n))
    _evt, (b,) = knl(queue, a=a)
    assert b.shape == (n, n)
    assert np.allclose(np.tril(_host(b)), np.tril(2*a))


def test_triangular_container_c():
    knl = _make_tri_kernel(lp.ExecutableCTarget())
    n = 6
    a = _RNG.random((n, n))
    _evt, (b,) = knl(a=a)
    assert b.shape == (n, n)
    assert np.allclose(np.tril(b), np.tril(2*a))

# }}}


# {{{ linear layout (no runtime interface)

def _make_linear_kernel():
    lin = make_array("[n] -> {[i]: 0 <= i < n}", axis_names=("i",),
                     layout=make_linear_layout("2*i", "2*n"))
    t_unit = lp.make_kernel(
            "{[i]: 0 <= i < n}",
            "b[i] = 3*a[i]",
            [lp.GlobalArg("a,b", np.float32, shape=("n",)),
             lp.ValueArg("n", np.int32)])
    return _replace_args(t_unit, [lp.GlobalArg("a", np.float32, array=lin)])


def test_linear_layout_unsupplied_output_raises(ctx_factory: cl.CtxFactory):
    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)

    lin = make_array("[n] -> {[i]: 0 <= i < n}", axis_names=("i",),
                     layout=make_linear_layout("2*i", "2*n"))
    knl = lp.make_kernel(
            "{[i]: 0 <= i < n}",
            "b[i] = 3*a[i]",
            [lp.GlobalArg("a,b", np.float32, shape=("n",)),
             lp.ValueArg("n", np.int32)])
    knl = _replace_args(knl, [lp.GlobalArg("b", np.float32, array=lin)])

    with pytest.raises(RuntimeError,
                       match="written argument 'b' has no runtime array "
                             "interface and must be supplied"):
        knl(queue, a=np.zeros(5, np.float32))


def test_linear_layout_input(ctx_factory: cl.CtxFactory):
    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)

    knl = _make_linear_kernel()
    n = 7
    a = _RNG.random(2*n).astype(np.float32)
    # n cannot be inferred from 'a' (no runtime interface): pass it.
    _evt, (b,) = knl(queue, a=a, n=n)
    assert np.allclose(_host(b), 3*a[::2])

# }}}


# {{{ wrapper-level tests (independent of preprocessing/codegen)

def _make_c_wrapper(t_unit):
    """Generate just the parameter-finding and argument-setup part of the C
    execution wrapper for the (unpreprocessed) entrypoint of *t_unit* and
    return it as a function returning a dict of all arguments."""
    from pytools.py_codegen import PythonFunctionGenerator

    from loopy.schedule.tools import KernelArgInfo
    from loopy.target.c.c_execution import CExecutionWrapperGenerator

    knl = t_unit.default_entrypoint
    names = [arg.name for arg in knl.args]
    kai = KernelArgInfo(passed_arg_names=names,
                        written_names=frozenset(knl.get_written_variables()))
    wgen = CExecutionWrapperGenerator()
    gen = PythonFunctionGenerator("wrapper", [f"{n}=None" for n in names])
    wgen.target_specific_preamble(gen)
    wgen.generate_integer_arg_finding_from_array_data(gen, knl, kai)
    wgen.generate_value_arg_check(gen, knl, kai)
    wgen.generate_arg_setup(gen, knl, kai)
    gen("return {%s}" % ", ".join(f"{n!r}: {n}" for n in names))
    return gen.get_function()


def test_wrapper_triangular_container():
    t_unit = lp.make_kernel(
            "{[i, j]: 0 <= j <= i < n}",
            "b[i, j] = 2*a[i, j]",
            [lp.GlobalArg("a,b", np.float64, shape=("n", "n")),
             lp.ValueArg("n", np.int32)],
            target=lp.ExecutableCTarget())
    t_unit = _replace_args(t_unit, [_tri_arg("a"), _tri_arg("b")])
    wrapper = _make_c_wrapper(t_unit)

    a = np.zeros((5, 5))
    result = wrapper(a=a)
    # n inferred from the rectangular container, output allocated as (n, n)
    assert result["n"] == 5
    assert result["b"].shape == (5, 5)
    assert result["b"].dtype == np.float64

    with pytest.raises(ValueError, match="shape mismatch"):
        wrapper(a=a, b=np.zeros((5, 4)))


def test_wrapper_linear_layout():
    lin = make_array("[n] -> {[i]: 0 <= i < n}", axis_names=("i",),
                     layout=make_linear_layout("2*i", "2*n"))
    t_unit = lp.make_kernel(
            "{[i]: 0 <= i < n}",
            "b[i] = 3*a[i]",
            [lp.GlobalArg("a,b", np.float32, shape=("n",)),
             lp.ValueArg("n", np.int32)],
            target=lp.ExecutableCTarget())

    # linear-layout input: no checks, no inference from it
    wrapper = _make_c_wrapper(
            _replace_args(t_unit, [lp.GlobalArg("a", np.float32, array=lin)]))
    a = np.zeros((2, 7), np.float32)
    # n cannot be inferred from 'a'
    with pytest.raises(TypeError, match="value argument 'n' was not given"):
        wrapper(a=a)
    result = wrapper(a=a, n=7)
    assert result["b"].shape == (7,)

    # linear-layout output: must be supplied
    wrapper = _make_c_wrapper(
            _replace_args(t_unit, [lp.GlobalArg("b", np.float32, array=lin)]))
    a = np.zeros(5, np.float32)
    with pytest.raises(RuntimeError,
                       match="written argument 'b' has no runtime array "
                             "interface and must be supplied"):
        wrapper(a=a)
    b = np.zeros(10, np.float32)
    result = wrapper(a=a, b=b)
    assert result["n"] == 5
    assert result["b"] is b

# }}}


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        exec(sys.argv[1])
    else:
        from pytest import main
        main([__file__])

# vim: foldmethod=marker
