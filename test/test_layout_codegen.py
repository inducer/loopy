"""Tests for layout-driven access lowering in code generation."""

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
from loopy.kernel.array import lower_array_access
from loopy.kernel.array_value import make_array
from loopy.kernel.layout import (
    LinearCoordinate,
    ScalarLane,
    StorageKind,
    VectorCoordinate,
    WholeVector,
    make_linear_layout,
)
from loopy.version import (
    LOOPY_USE_LANGUAGE_VERSION_2018_2,  # ruff:ignore[unused-import]
)


_rng = np.random.default_rng(seed=17)


def _device_code(knl) -> str:
    return lp.generate_code_v2(knl).device_code()


def _nows(s: str) -> str:
    return re.sub(r"\s+", "", s)


# {{{ rectangular layouts

@pytest.mark.parametrize(("arg_kwargs", "expected"), [
    ({"shape": ("n", "m"), "order": "C"}, "a[m*i+j]"),
    ({"shape": ("n", "m"), "order": "F"}, "a[i+n*j]"),
    ({"shape": ("n", "m"), "strides": (1, 7)}, "a[i+7*j]"),
    ({"shape": ("n", "m"), "order": "C", "offset": 5}, "a[5+m*i+j]"),
    ])
def test_rectangular_access(arg_kwargs, expected):
    knl = lp.make_kernel(
            "{[i,j]: 0<=i<n and 0<=j<m}",
            "out[i, j] = a[i, j]",
            [lp.GlobalArg("a", np.float32, **arg_kwargs),
             lp.GlobalArg("out", np.float32, shape=("n", "m")),
             "..."])
    code = _nows(_device_code(knl))
    assert expected in code, code


def test_rectangular_symbolic_strides_and_offset():
    knl = lp.make_kernel(
            "{[i,j]: 0<=i<n and 0<=j<m}",
            "out[i, j] = a[i, j]",
            [lp.GlobalArg("a", np.float32, shape=("n", "m"),
                          dim_tags="stride:auto,stride:auto", offset=lp.auto),
             lp.GlobalArg("out", np.float32, shape=("n", "m")),
             "..."])
    knl = lp.preprocess_kernel(knl)
    a = knl.default_entrypoint.arg_dict["a"]
    (stride0, stride1) = [s.name for s in a.array.linear_strides()]
    offset = a.offset
    code = _nows(_device_code(knl))
    assert f"a[{offset}+{stride0}*i+{stride1}*j]" in code, code


def test_rectangular_execution(ctx_factory: cl.CtxFactory):
    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)

    knl = lp.make_kernel(
            "{[i,j]: 0<=i<n and 0<=j<m}",
            "out[i, j] = 2*a[i, j]",
            [lp.GlobalArg("a", np.float64, shape=("n", "m"), offset=lp.auto),
             lp.GlobalArg("out", np.float64, shape=("n", "m")),
             "..."])

    a_full = cl_array.to_device(queue, _rng.random((20, 11)))
    a = a_full[3:10]  # nonzero offset
    _evt, (out,) = knl(queue, a=a)
    np.testing.assert_allclose(out.get(), 2*a.get())

# }}}


# {{{ temporaries with nonzero origin

def test_temporary_with_nonzero_origin(ctx_factory: cl.CtxFactory):
    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)

    knl = lp.make_kernel(
            "{[i]: 3<=i<10}",
            """
            tmp[i] = 2*a[i]
            out[i] = tmp[i]
            """,
            [lp.TemporaryVariable("tmp", np.float64, shape=(7,),
                                  base_indices=(3,),
                                  address_space=lp.AddressSpace.PRIVATE),
             lp.GlobalArg("a,out", np.float64, shape=(10,)),
             ],
            seq_dependencies=True)

    tmp = knl.default_entrypoint.temporary_variables["tmp"]
    assert tmp.base_indices == (3,)

    # FIXME: The bounds check does not yet account for the origin of the
    # temporary's shape.
    knl = lp.set_options(knl, enforce_array_accesses_within_bounds="no_check")

    code = _nows(_device_code(knl))
    assert "doubletmp[7];" in code, code
    assert "tmp[-3+i]" in code, code

    a = _rng.random(10)
    _evt, (out,) = knl(queue, a=a, out=np.zeros(10))
    np.testing.assert_allclose(out[3:], 2*a[3:])


def test_base_storage_offset_in_element_index(ctx_factory: cl.CtxFactory):
    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)

    knl = lp.make_kernel(
            "{[i]: 0<=i<n}",
            """
            tmp1[i] = 2*a[i]
            tmp2[i] = 3*a[i]
            out[i] = tmp1[i] + tmp2[i]
            """,
            [*(lp.TemporaryVariable(name, np.float64, shape=("n",),
                                    base_storage="bs",
                                    address_space=lp.AddressSpace.GLOBAL)
               for name in ["tmp1", "tmp2"]),
             lp.GlobalArg("a,out", np.float64, shape=("n",)),
             "..."],
            seq_dependencies=True)
    knl = lp.allocate_temporaries_for_base_storage(knl, aliased=False)
    entry = knl.default_entrypoint
    offsets = {name: entry.temporary_variables[name].offset
               for name in ["tmp1", "tmp2"]}
    assert offsets["tmp1"] == 0
    from loopy.symbolic import flatten
    assert flatten(offsets["tmp2"]) == var("n")
    tmp_with_offset = "tmp2"

    code = _nows(_device_code(knl))
    # the offset is applied exactly once, in the access, and not in the
    # declaration of the pointer into base storage
    assert f"{tmp_with_offset}[n+i]" in code, code
    assert "+n)" not in code, code

    a = _rng.random(10)
    _evt, (out,) = knl(queue, a=a)
    np.testing.assert_allclose(out, 5*a)

# }}}


# {{{ vector layouts

def _vector_kernel(inner_tag):
    knl = lp.make_kernel(
            "{[i]: 0<=i<n}",
            "out[i] = 2*a[i]",
            [lp.GlobalArg("a,out", np.float32, shape=("n",)), "..."],
            assumptions="n mod 4 = 0 and n >= 4")
    knl = lp.split_iname(knl, "i", 4, inner_tag=inner_tag)
    knl = lp.split_array_axis(knl, "a,out", axis_nr=0, count=4)
    knl = lp.tag_array_axes(knl, "a,out", "C,vec")
    return knl


def test_vector_whole_vector_access():
    code = _nows(_device_code(_vector_kernel("vec")))
    assert "out[i_outer]=2.0f*a[i_outer];" in code, code
    assert "float4" in code


def test_vector_scalar_lane_access():
    code = _nows(_device_code(_vector_kernel("unr")))
    for lane in range(4):
        assert f"out[i_outer].s{lane}=2.0f*a[i_outer].s{lane};" in code, code


def test_vector_lowered_access_records():
    knl = _vector_kernel("vec")
    knl = lp.preprocess_kernel(knl).default_entrypoint
    a = knl.arg_dict["a"]

    from loopy.codegen import UnvectorizableError, VectorizationInfo

    lowered = lower_array_access(knl, a, (var("i_outer"), var("i_inner")),
            knl.get_inames_domain(frozenset({"i_outer", "i_inner"})),
            VectorizationInfo(iname="i_inner", length=4))
    assert lowered.storage.name == "a"
    assert lowered.storage.kind == StorageKind.GLOBAL_BUFFER
    assert isinstance(lowered.coordinate, VectorCoordinate)
    assert isinstance(lowered.coordinate.selection, WholeVector)

    impl = knl.get_inames_domain(frozenset({"i_outer", "i_inner"}))
    impl = impl & impl.var_pw_affs["i_inner"].eq_set(impl.var_pw_affs[0] + 2)
    lowered = lower_array_access(knl, a, (var("i_outer"), var("i_inner")),
                                 impl, None)
    assert lowered.coordinate == VectorCoordinate(
            LinearCoordinate(var("i_outer")), ScalarLane(2))

    # a lane that is not a compile-time constant cannot be lowered; during
    # vectorized code generation this must trigger the unrolling fallback
    with pytest.raises(UnvectorizableError):
        lower_array_access(knl, a, (var("i_outer"), 3 - var("i_inner")),
            knl.get_inames_domain(frozenset({"i_outer", "i_inner"})),
            VectorizationInfo(iname="i_inner", length=4))
    with pytest.raises(lp.LoopyError):
        lower_array_access(knl, a, (var("i_outer"), var("i_inner")),
            knl.get_inames_domain(frozenset({"i_outer", "i_inner"})), None)


def test_vector_fallback_to_unrolling():
    # The reversed lane order is not the identity permutation, so
    # vectorization falls back to unrolling.
    knl = lp.make_kernel(
            "{[i,j]: 0<=i<n and 0<=j<4}",
            "out[i, j] = 2*a[i, 3-j]",
            [lp.GlobalArg("a,out", np.float32, shape=("n", 4)), "..."])
    knl = lp.tag_array_axes(knl, "a,out", "C,vec")
    knl = lp.tag_inames(knl, {"j": "vec"})
    code = _nows(_device_code(knl))
    assert "out[i].s0=2.0f*a[i].s3;" in code, code
    assert "out[i].s3=2.0f*a[i].s0;" in code, code


def test_vector_execution(ctx_factory: cl.CtxFactory):
    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)

    knl = _vector_kernel("unr")
    n = 16
    a = _rng.random(n, dtype=np.float32)
    _evt, (out,) = knl(queue, a=a.reshape(-1, 4), n=n)
    np.testing.assert_allclose(out.reshape(-1), 2*a, rtol=1e-6)

# }}}


# {{{ separate layouts

def test_separate_selector_access(ctx_factory: cl.CtxFactory):
    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)

    knl = lp.make_kernel(
            "{[k, i]: 0<=k<3 and 0<=i<m}",
            "x[k, i] = (k+1)*y[i]",
            [lp.GlobalArg("x", np.float64, shape=(3, "m"), dim_tags="sep,C"),
             lp.GlobalArg("y", np.float64, shape=("m",)),
             "..."])
    knl = lp.tag_inames(knl, "k:unr")

    code = _nows(_device_code(knl))
    for k in range(3):
        assert f"x_s{k}[i]=" in code, code

    pknl = lp.preprocess_kernel(knl).default_entrypoint
    x = pknl.arg_dict["x"]
    lowered = lower_array_access(pknl, x, (2, var("i")),
            pknl.get_inames_domain(frozenset({"i"})), None)
    assert lowered.storage.name == "x_s2"
    assert lowered.storage.object_key == (2,)
    assert lowered.coordinate == LinearCoordinate(var("i"))

    with pytest.raises(lp.LoopyError):
        lower_array_access(pknl, x, (var("k"), var("i")),
                pknl.get_inames_domain(frozenset({"k", "i"})), None)

    m = 10
    y = _rng.random(m)
    xs = [cl_array.empty(queue, m, np.float64) for _ in range(3)]
    _evt, _out = knl(queue, x=xs, y=y)
    for k in range(3):
        np.testing.assert_allclose(xs[k].get(), (k+1)*y)


def test_separate_name_collision():
    knl = lp.make_kernel(
            "{[k, i]: 0<=k<2 and 0<=i<m}",
            "x[k, i] = x_s0[i]",
            [lp.GlobalArg("x", np.float64, shape=(2, "m"), dim_tags="sep,C"),
             lp.GlobalArg("x_s0", np.float64, shape=("m",)),
             "..."])
    knl = lp.tag_inames(knl, "k:unr")
    with pytest.raises(lp.LoopyError, match="conflicts"):
        lp.preprocess_kernel(knl)

# }}}


# {{{ user-supplied linear layouts

def _make_kernel_with_array(domain, insns, name, array, other_args):
    """Build a kernel, then replace argument *name*'s array by *array*."""
    knl = lp.make_kernel(domain, insns,
            [lp.GlobalArg(name, np.float64, shape=lp.auto), *other_args])
    entry = knl.default_entrypoint
    return knl.with_kernel(entry.copy(args=[
        arg.copy(array=array) if arg.name == name else arg
        for arg in entry.args]))


def test_linear_layout_lowering_packed_triangular():
    tri = make_array("[n] -> {[i,j]: 0<=j<=i<n}",
            make_linear_layout("(i*(i+1))//2 + j", "(n*(n+1))//2"),
            axis_names=("i", "j"))
    a = lp.ArrayArg("a", np.float64, array=tri,
                    address_space=lp.AddressSpace.GLOBAL)
    assert a.array is tri

    knl = lp.make_kernel("{[i,j]: 0<=j<=i<n}", "out[i, j] = 1",
            [lp.GlobalArg("out", np.float64, shape=("n", "n")), "..."])
    knl = knl.default_entrypoint

    lowered = lower_array_access(knl, a, (var("i") + 1, var("j")))
    assert lowered.storage.name == "a"
    coord = lowered.coordinate
    assert isinstance(coord, LinearCoordinate)

    from pymbolic import evaluate
    for i in range(5):
        for j in range(i+1):
            assert evaluate(coord.element_index, {"i": i-1, "j": j}) == (
                    (i*(i+1))//2 + j)


def test_linear_layout_execution(ctx_factory: cl.CtxFactory):
    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)

    # 4x4-tiled storage of an 8x8 array
    n = 8
    tiled = make_array((n, n),
            make_linear_layout(
                "(i//4)*32 + (j//4)*16 + (i%4)*4 + j%4", n*n),
            axis_names=("i", "j"))
    knl = _make_kernel_with_array(
            "{[i,j]: 0<=i,j<8}", "out[i, j] = 2*a[i, j]", "a", tiled,
            [lp.GlobalArg("out", np.float64, shape=(n, n))])

    code = _nows(_device_code(knl))
    assert "a[" in code

    a_log = _rng.random((n, n))
    a_phys = np.empty(n*n)
    for i in range(n):
        for j in range(n):
            a_phys[(i//4)*32 + (j//4)*16 + (i % 4)*4 + j % 4] = a_log[i, j]

    knl = lp.set_options(knl, skip_arg_checks=True)
    _evt, (out,) = knl(queue, a=a_phys, out=np.zeros((n, n)))
    np.testing.assert_allclose(out, 2*a_log)

# }}}


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        exec(sys.argv[1])
    else:
        from pytest import main
        main([__file__])

# vim: foldmethod=marker
