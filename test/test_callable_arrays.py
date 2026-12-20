"""Tests for array argument descriptors of callable kernels, which hold an
:class:`loopy.kernel.array_value.Array` obtained by pulling back the source
layout through a :class:`loopy.SubArrayRef`."""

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

import numpy as np
import pytest

import pyopencl as cl
from pyopencl.tools import (  # ruff:ignore[unused-import]
    pytest_generate_tests_for_pyopencl as pytest_generate_tests,
)

import loopy as lp
from loopy.diagnostic import LoopyError
from loopy.kernel.data import AddressSpace
from loopy.kernel.function_interface import (
    ArrayArgDescriptor,
    get_arg_descriptor_for_expression,
    make_array_arg_descriptor,
)
from loopy.symbolic import SubArrayRef
from loopy.version import (
    LOOPY_USE_LANGUAGE_VERSION_2018_2,  # ruff:ignore[unused-import]
)


def _sar_descriptors(knl):
    """Return descriptors for all sub-array refs among the parameters and
    assignees of call instructions in *knl* (a :class:`LoopKernel`), keyed by
    the string form of the sub-array ref."""
    from loopy.kernel.instruction import CallInstruction
    result = {}
    for insn in knl.instructions:
        if not isinstance(insn, CallInstruction):
            continue
        for expr in (*insn.expression.parameters, *insn.assignees):
            if isinstance(expr, SubArrayRef):
                result[str(expr)] = get_arg_descriptor_for_expression(knl, expr)
    return result


def _single_descriptor(domain, insn, args):
    knl = lp.make_kernel(domain, insn, args, name="caller")
    descrs = _sar_descriptors(knl.default_entrypoint)
    return knl.default_entrypoint, descrs


# {{{ descriptor value semantics / compatibility

def test_descriptor_equality_and_hash():
    d1 = make_array_arg_descriptor(shape=(4, 5),
                                   address_space=AddressSpace.GLOBAL)
    d2 = make_array_arg_descriptor(shape=(4, 5),
                                   address_space=AddressSpace.GLOBAL)
    assert d1 == d2
    assert hash(d1) == hash(d2)
    assert d1.array == d2.array

    d3 = make_array_arg_descriptor(shape=(4, 6),
                                   address_space=AddressSpace.GLOBAL)
    assert d1 != d3

    d4 = make_array_arg_descriptor(shape=(4, 5),
                                   address_space=AddressSpace.LOCAL)
    assert d1 != d4

    # persistent hashing is deterministic
    from loopy.tools import LoopyKeyBuilder
    kb = LoopyKeyBuilder()
    assert kb(d1) == kb(d2)
    assert kb(d1) != kb(d3)


def test_descriptor_from_identical_sub_array_refs_equal():
    _knl, descrs = _single_descriptor(
            "{[i, j]: 0<=i<10 and 0<=j<10}",
            """
            [i]: y[i] = f([i]: x[i])
            [j]: z[j] = f([j]: x[j])
            """,
            [lp.GlobalArg("x,y,z", dtype=np.float64, shape=(10,)), ...])
    d_i = descrs["[i]: x[i]"]
    d_j = descrs["[j]: x[j]"]
    assert d_i == d_j
    assert hash(d_i) == hash(d_j)


def test_old_spelling_descriptor_construction():
    from loopy.kernel.array import FixedStrideArrayDimTag as FixedStride

    d = make_array_arg_descriptor(
            shape=(3, 4), address_space=AddressSpace.GLOBAL,
            dim_tags=(FixedStride(1), FixedStride(3)))
    assert isinstance(d, ArrayArgDescriptor)
    assert d.shape == (3, 4)
    assert d.array.rectangular_shape() == (3, 4)
    assert tuple(t.stride for t in d.dim_tags) == (1, 3)
    assert d.array.linear_strides() == (1, 3)
    assert d.address_space == AddressSpace.GLOBAL

    # default dim_tags: C order
    d = make_array_arg_descriptor(shape=(3, 4),
                                  address_space=AddressSpace.GLOBAL)
    assert d.array.linear_strides() == (4, 1)

    # legacy copy() keyword arguments
    d2 = d.copy(shape=(5, 4))
    assert d2.shape == (5, 4)
    assert d2.array.linear_strides() == (4, 1)

    d3 = d.copy(dim_tags=(FixedStride(1), FixedStride(3)))
    assert d3.array.linear_strides() == (1, 3)

    # symbolic extents; map_expr and depends_on act on parameters
    d = make_array_arg_descriptor(shape=("n", "m"),
                                  address_space=AddressSpace.GLOBAL)
    assert d.depends_on() == frozenset({"n", "m"})
    from pymbolic import var
    from pymbolic.mapper.substitutor import make_subst_func

    from loopy.symbolic import SubstitutionMapper
    mapped = d.map_expr(SubstitutionMapper(make_subst_func(
        {"n": var("_lpy_arg"), "m": var("m_callee")})))
    assert mapped.depends_on() == frozenset({"_lpy_arg", "m_callee"})
    assert mapped.shape == (var("_lpy_arg"), var("m_callee"))

    # An unknown shape is not a descriptor
    with pytest.raises(LoopyError):
        make_array_arg_descriptor(shape=None,
                                  address_space=AddressSpace.GLOBAL)
    with pytest.raises(TypeError):
        ArrayArgDescriptor(array=(3, 4),  # pyright: ignore[reportArgumentType]
                           address_space=AddressSpace.GLOBAL)

# }}}


# {{{ sub-array ref -> descriptor

def test_sar_descriptor_positive_nonunit_negative_steps():
    _knl, descrs = _single_descriptor(
            "{[i, j, k]: 0<=i<10 and 0<=j<3 and 0<=k<5}",
            """
            [i]: y[i] = f([i]: x[i])
            [j]: y[j] = g([j]: x[3*j + 1])
            [k]: y[k] = h([k]: x[9 - 2*k])
            """,
            [lp.GlobalArg("x,y", dtype=np.float64, shape=(10,)), ...])

    d = descrs["[i]: x[i]"]
    assert d.shape == (10,)
    assert d.array.linear_strides() == (1,)

    d = descrs["[j]: x[3*j + 1]"]
    assert d.shape == (3,)
    assert d.array.linear_strides() == (3,)

    (d,) = [v for k, v in descrs.items() if k.startswith("[k]: x[")]
    assert d.shape == (5,)
    assert d.array.linear_strides() == (-2,)
    # relative to the base pointer (the call passes &x[9])
    from loopy.kernel.layout import layout_terminal
    assert layout_terminal(d.array.layout).base_offset == 0


def test_sar_descriptor_2d_block_of_3d_array():
    _knl, descrs = _single_descriptor(
            "{[i, j, k]: 0<=i<4 and 0<=j<5 and 0<=k<6}",
            """
            [i, k]: y[i, j, k] = f([i, k]: x[i, j, k])
            """,
            [lp.GlobalArg("x,y", dtype=np.float64, shape=(4, 5, 6)), ...])
    d = descrs["[i,k]: x[i, j, k]"]
    assert d.shape == (4, 6)
    assert d.array.linear_strides() == (30, 1)
    assert d.depends_on() == frozenset()


def test_sar_descriptor_symbolic_and_offset_bases():
    # parameters in shapes; nonzero base of the swept iname
    _knl, descrs = _single_descriptor(
            "{[i, j]: 1<=i<n and 0<=j<m}",
            """
            [i]: y[i, j] = f([i]: x[i, j])
            """,
            [lp.GlobalArg("x,y", dtype=np.float64, shape=("n", "m")), ...])
    d = descrs["[i]: x[i, j]"]
    from pymbolic import var
    assert d.array.box() is not None
    (ext,) = d.array.rectangular_shape()
    from loopy.symbolic import is_expression_equal
    assert is_expression_equal(ext, var("n") - 1)
    assert d.array.linear_strides() == (var("m"),)
    assert d.depends_on() == frozenset({"n", "m"})


def test_sar_descriptor_quasi_affine_identity():
    _knl, descrs = _single_descriptor(
            "{[i]: 0<=i<6}",
            """
            [i]: y[i//2, i%2] = f([i]: x[i//2, i%2])
            """,
            [lp.GlobalArg("x,y", dtype=np.float64, shape=(3, 2)), ...])
    d = descrs["[i]: x[i // 2, i % 2]"]
    assert d.shape == (6,)
    assert d.array.linear_strides() == (1,)


def test_sar_out_of_bounds_raises():
    knl = lp.make_kernel(
            "{[i]: 0<=i<10}",
            """
            [i]: y[i] = f([i]: x[i+1])
            """,
            [lp.GlobalArg("x,y", dtype=np.float64, shape=(10,)), ...],
            name="caller")
    with pytest.raises(LoopyError, match="not contained in the shape"):
        _sar_descriptors(knl.default_entrypoint)

    # In-bounds variant is accepted
    knl = lp.make_kernel(
            "{[i]: 0<=i<9}",
            """
            [i]: y[i] = f([i]: x[i+1])
            """,
            [lp.GlobalArg("x", dtype=np.float64, shape=(10,)),
             lp.GlobalArg("y", dtype=np.float64, shape=(9,)), ...],
            name="caller")
    (d_x, _d_y) = _sar_descriptors(knl.default_entrypoint).values()
    assert d_x.shape == (9,)


def test_sar_out_of_bounds_nonbox_source_raises():
    # A point inside the bounding box of the source shape, but outside the
    # (triangular) shape itself.
    tri = "{[a, b]: 0<=a<4 and 0<=b<=a}"
    from loopy.kernel.array_value import make_array
    from loopy.kernel.layout import make_c_layout

    def make(insn):
        arr = make_array(tri, layout=make_c_layout(("a", "b"), (4, 4)))
        knl = lp.make_kernel(
                "{[i, j]: 0<=i<4 and 0<=j<4}",
                insn,
                [lp.GlobalArg("x", dtype=np.float64, shape=(4, 4)),
                 lp.GlobalArg("y", dtype=np.float64, shape=(4,)), ...],
                name="caller").default_entrypoint
        return knl.copy(args=[
            arg.copy(array=arr, layout_request=None) if arg.name == "x"
            else arg
            for arg in knl.args])

    # the diagonal is inside the triangle
    descrs = _sar_descriptors(make("[i]: y[i] = f([i]: x[i, i])"))
    assert descrs["[i]: x[i, i]"].array.linear_strides() == (5,)

    # row 1 of the bounding box leaves the triangle
    with pytest.raises(LoopyError, match="not contained in the shape"):
        _sar_descriptors(make("[i]: y[i] = f([i]: x[1, i])"))


def test_sar_non_injective_raises():
    knl = lp.make_kernel(
            "{[i]: 0<=i<10}",
            """
            [i]: y[i] = f([i]: x[i//2])
            """,
            [lp.GlobalArg("x", dtype=np.float64, shape=(5,)),
             lp.GlobalArg("y", dtype=np.float64, shape=(10,)), ...],
            name="caller")
    with pytest.raises(LoopyError, match="more than once"):
        _sar_descriptors(knl.default_entrypoint)


def test_sar_non_quasi_affine_raises():
    knl = lp.make_kernel(
            "{[i]: 0<=i<3}",
            """
            [i]: y[i] = f([i]: x[i*i])
            """,
            [lp.GlobalArg("x", dtype=np.float64, shape=(10,)),
             lp.GlobalArg("y", dtype=np.float64, shape=(3,)), ...],
            name="caller")
    with pytest.raises(LoopyError, match="quasi-affine"):
        _sar_descriptors(knl.default_entrypoint)

# }}}


# {{{ end-to-end

def test_callee_receives_2d_block_of_3d_array(ctx_factory: cl.CtxFactory):
    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)
    rng = np.random.default_rng(seed=42)

    callee = lp.make_function(
            "{[p, q]: 0<=p<4 and 0<=q<6}",
            """
            b[p, q] = 2*a[p, q] + p
            """, name="callee")

    caller = lp.make_kernel(
            "{[i, j, k]: 0<=i<4 and 0<=j<5 and 0<=k<6}",
            """
            [i, k]: y[i, j, k] = callee([i, k]: x[i, j, k])
            """,
            [lp.GlobalArg("x,y", dtype=np.float64, shape=(4, 5, 6)), ...])
    t_unit = lp.merge([caller, callee])

    t_unit_descr = lp.infer_arg_descr(t_unit)
    a = t_unit_descr["callee"].arg_dict["a"]
    assert a.shape == (4, 6)
    assert a.array.linear_strides() == (30, 1)
    clbl = t_unit_descr.callables_table["callee"]
    assert clbl.arg_id_to_descr[0].array.linear_strides() == (30, 1)

    x = rng.random(size=(4, 5, 6))
    _evt, (y,) = t_unit(queue, x=x)
    np.testing.assert_allclose(
            y, 2*x + np.arange(4).reshape(4, 1, 1))


def test_callee_with_negative_and_nonunit_steps(ctx_factory: cl.CtxFactory):
    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)

    callee = lp.make_function(
            "{[p]: 0<=p<5}",
            """
            b[p] = a[p] + 100*p
            """, name="callee")

    caller = lp.make_kernel(
            "{[i, i_init]: 0<=i<5 and 0<=i_init<10}",
            """
            y[i_init] = -1 {id=init}
            [i]: y[9 - 2*i] = callee([i]: x[2*i + 1]) {dep=init}
            """,
            [lp.GlobalArg("x,y", dtype=np.float64, shape=(10,)), ...])
    t_unit = lp.merge([caller, callee])

    x = np.arange(10, dtype=np.float64)
    _evt, (y,) = t_unit(queue, x=x)

    expected = -np.ones(10)
    expected[9::-2] = x[1::2] + 100*np.arange(5)
    np.testing.assert_allclose(y, expected)

# }}}


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        exec(sys.argv[1])
    else:
        from pytest import main
        main([__file__])

# vim: foldmethod=marker
