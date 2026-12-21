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

import pymbolic.primitives as p
from pyopencl.tools import (  # ruff:ignore[unused-import]
    pytest_generate_tests_for_pyopencl as pytest_generate_tests,
)

import loopy as lp
from loopy.kernel.layout import (
    InstancedLayout,
    InstanceScope,
    LayoutError,
    StorageKind,
)
from loopy.symbolic import LocalHardwareAxisIndex
from loopy.transform.storage_instances import instance_axis_name
from loopy.version import LOOPY_USE_LANGUAGE_VERSION_2018_2  # ruff: ignore[unused-import]


def _explicit(t_unit):
    t_unit = lp.preprocess_kernel(t_unit)
    t_unit = lp.linearize(t_unit)
    return lp.make_storage_instances_explicit(t_unit)


def _tiled_matmul():
    knl = lp.make_kernel(
            "{[i,j,k]: 0<=i,j,k<n}",
            "c[i, j] = sum(k, a[i, k]*b[k, j])",
            [lp.GlobalArg("a,b,c", np.float32, shape=("n", "n")),
             lp.ValueArg("n", np.int32)],
            target=lp.PyOpenCLTarget())
    knl = lp.split_iname(knl, "i", 16, outer_tag="g.0", inner_tag="l.1")
    knl = lp.split_iname(knl, "j", 16, outer_tag="g.1", inner_tag="l.0")
    knl = lp.split_iname(knl, "k", 16)
    knl = lp.add_prefetch(knl, "a", ["k_inner", "i_inner"],
                          default_tag="l.auto")
    knl = lp.add_prefetch(knl, "b", ["j_inner", "k_inner"],
                          default_tag="l.auto")
    return lp.add_inames_for_unused_hw_axes(knl)


def test_local_and_private_get_instance_axes():
    t_unit = _explicit(_tiled_matmul())
    knl = t_unit.default_entrypoint
    assert knl.storage_instances_explicit

    g0, g1 = instance_axis_name(False, 0), instance_axis_name(False, 1)
    l0, l1 = instance_axis_name(True, 0), instance_axis_name(True, 1)

    a_fetch = knl.temporary_variables["a_fetch"]
    assert isinstance(a_fetch.array.layout, InstancedLayout)
    assert a_fetch.array.axis_names[:2] == (g0, g1)
    assert a_fetch.array.storage_kind == StorageKind.LOCAL_MEMORY
    assert a_fetch.array.instance_scope == InstanceScope.WORKGROUP
    # user-facing request is retained
    assert a_fetch.address_space == lp.AddressSpace.LOCAL

    acc, = [tv for name, tv in knl.temporary_variables.items()
            if name.startswith("acc")]
    assert acc.array.axis_names == (g0, g1, l0, l1)
    assert acc.array.storage_kind == StorageKind.PRIVATE_MEMORY
    assert acc.array.instance_scope == InstanceScope.WORK_ITEM

    # instance shape is the grid
    assert acc.array.rectangular_shape()[2:] == (16, 16)

    # per-instance allocation excludes instance axes
    alloc = a_fetch.array.physical_allocation()
    obj, = alloc.objects
    assert obj.kind == StorageKind.LOCAL_MEMORY
    assert obj.element_extent == 256
    assert alloc.instance_scope == InstanceScope.WORKGROUP
    acc_obj, = acc.array.physical_allocation().objects
    assert acc_obj.element_extent == 1

    # accesses: current hardware IDs, iname-based where available,
    # hardware index otherwise
    update = knl.id_to_insn["insn_k_outer_k_inner_update"]
    assert update.assignee == p.Variable(acc.name)[
            p.Variable("i_outer"), p.Variable("j_outer"),
            p.Variable("j_inner"), p.Variable("i_inner")]

    from loopy.symbolic import get_dependencies
    fetch = knl.id_to_insn["a_fetch_rule"]
    assert fetch.assignee.index_tuple[0] == p.Variable("i_outer")
    assert "j_outer" in knl.insn_inames(fetch)  # added for unused hw axes
    assert get_dependencies(fetch.assignee.index_tuple[1]) == {"j_outer"}

    # global args untouched
    assert knl.arg_dict["a"].array.storage_kind == StorageKind.GLOBAL_BUFFER


def test_idempotent():
    t_unit = _explicit(_tiled_matmul())
    assert lp.make_storage_instances_explicit(t_unit) is t_unit


def test_hw_index_fallback():
    # instruction not inside the l.0 iname: redundant across work items
    knl = lp.make_kernel(
            "{[i, j]: 0<=i<16 and 0<=j<4}",
            """
            for j
                <> s = 2*j  {id=init}
                for i
                    out[j, i] = s*inp[j, i]  {dep=init}
                end
            end
            """,
            [lp.GlobalArg("inp,out", np.float32, shape=(4, 16))],
            target=lp.PyOpenCLTarget(), seq_dependencies=False)
    knl = lp.tag_inames(knl, {"i": "l.0", "j": "g.0"})
    t_unit = _explicit(knl)
    kernel = t_unit.default_entrypoint
    init = kernel.id_to_insn["init"]
    assert init.assignee.index_tuple == (
            p.Variable("j"), LocalHardwareAxisIndex(0))
    # (Code generation rejects instructions that do not use all hardware
    # axes, except where a callee supplies them.)


def test_nonzero_base_hw_inames(ctx_factory):
    ctx = ctx_factory()
    knl = lp.make_kernel(
            "{[i, k]: 3<=i<19 and 0<=k<4}",
            """
            <float32> t[k] = inp[i] + k
            <float32> loc[i] = sum(k, t[k])
            out[i] = loc[i]
            """,
            [lp.GlobalArg("inp,out", np.float32, shape=(20,))],
            target=lp.PyOpenCLTarget(ctx.devices[0]))
    knl = lp.tag_inames(knl, {"i": "l.0"})
    knl = lp.set_temporary_address_space(knl, "loc", lp.AddressSpace.LOCAL)

    t_unit = _explicit(knl)
    kernel = t_unit.default_entrypoint
    t = kernel.temporary_variables["t"]
    assert isinstance(t.array.layout, InstancedLayout)
    # zero-based hardware ID
    for insn in kernel.instructions:
        for dep in insn.assignee_var_names():
            if dep == "t":
                assert insn.assignee.index_tuple[0] == p.Variable("i") - 3

    code = lp.generate_code_v2(knl).device_code()
    assert "__local float loc[16]" in code or "__local float loc[19]" in code

    import pyopencl as cl
    queue = cl.CommandQueue(ctx)
    inp = np.arange(20, dtype=np.float32)
    _, (out,) = knl(queue, inp=inp, out=np.zeros(20, np.float32))
    ref = inp*4 + 6
    assert np.allclose(out[3:19], ref[3:19])


def _explicit_private_kernel(index_of_other):
    """A hand-built kernel whose private temporary already has explicit
    instance axes, read at instance index *index_of_other*."""
    from loopy.kernel.array_value import make_array
    from loopy.kernel.layout import (
        HardwareAxisMapping,
        HardwareInstance,
        _projection,
        make_c_layout,
        make_instanced_layout,
    )
    names = ("li", "x")
    inst = HardwareInstance(InstanceScope.WORK_ITEM, group_mappings=(),
            local_mappings=(HardwareAxisMapping(0, _projection("li", names)),))
    layout = make_instanced_layout((inst,), make_c_layout(("x",), (2,)))
    array = make_array((16, 2), layout=layout, axis_names=names)
    tmp = lp.TemporaryVariable("tmp", np.float32, array=array,
                               address_space=lp.AddressSpace.PRIVATE)

    knl = lp.make_kernel(
            "{[i]: 0<=i<16}",
            f"""
            tmp[i, 0] = inp[i]  {{id=w}}
            out[i] = tmp[{index_of_other}, 0]  {{dep=w}}
            """,
            [lp.GlobalArg("inp,out", np.float32, shape=(16,)), tmp],
            target=lp.PyOpenCLTarget())
    return lp.tag_inames(knl, {"i": "l.0"})


def test_current_instance_access_accepted():
    knl = _explicit_private_kernel("i")
    code = lp.generate_code_v2(knl).device_code()
    assert "float tmp[2];" in code
    assert "tmp[0] = inp[lid(0)]" in code


def test_noncurrent_access_rejected():
    knl = _explicit_private_kernel("(i + 1) % 16")
    with pytest.raises(LayoutError, match="current work item"):
        lp.generate_code_v2(knl)


def test_matmul_generated_code_unchanged():
    code = lp.generate_code_v2(_tiled_matmul()).device_code()
    assert "__local float a_fetch[16 * 16];" in code
    assert "__local float b_fetch[16 * 16];" in code
    assert "float acc_k_outer_k_inner;" in code
    assert "a_fetch[16 * lid(1) + lid(0)] = " in code
    assert "_lpy_inst" not in code
    assert "_lpy_hw" not in code


def test_matmul_execution(ctx_factory):
    ctx = ctx_factory()
    import pyopencl as cl
    queue = cl.CommandQueue(ctx)
    knl = _tiled_matmul()
    n = 40
    rng = np.random.default_rng(seed=17)
    a = rng.random((n, n), dtype=np.float32)
    b = rng.random((n, n), dtype=np.float32)
    _, (c,) = knl(queue, a=a, b=b)
    assert np.allclose(c, a @ b, rtol=1e-4)


def test_per_instance_array_and_declaration_kind():
    from loopy.kernel.array import per_instance_array, storage_address_space
    t_unit = _explicit(_tiled_matmul())
    knl = t_unit.default_entrypoint
    a_fetch = knl.temporary_variables["a_fetch"]
    view = per_instance_array(a_fetch)
    assert view.shape == (16, 16)
    assert view.array.storage_kind == StorageKind.GLOBAL_BUFFER
    assert storage_address_space(a_fetch) == lp.AddressSpace.LOCAL
    # derived from layout, even if the (transitional) request says otherwise
    lying = a_fetch.copy(address_space=lp.AddressSpace.PRIVATE)
    assert storage_address_space(lying) == lp.AddressSpace.LOCAL


def test_c_target_private_without_hw_axes():
    knl = lp.make_kernel(
            "{[i]: 0<=i<10}",
            """
            <> t = 2*a[i]
            b[i] = t
            """,
            target=lp.CTarget())
    knl = lp.add_dtypes(knl, {"a": np.float64})
    t_unit = _explicit(knl)
    t = t_unit.default_entrypoint.temporary_variables["t"]
    assert t.array.axis_names == ()
    assert t.array.storage_kind == StorageKind.PRIVATE_MEMORY
    code = lp.generate_code_v2(knl).device_code()
    assert "double t;" in code


def test_local_mem_statistics_unchanged():
    knl = _tiled_matmul()
    knl = lp.add_dtypes(knl, {"a,b": np.float32})

    def local_counts(t_unit):
        mem_map = lp.get_mem_access_map(t_unit, subgroup_size=32)
        return {(k.direction, k.variable, str(k.lid_strides)): v.eval_with_dict(
                    {"n": 64})
                for k, v in mem_map.items() if k.mtype == "local"}

    ref = local_counts(knl)
    assert ref
    explicit = _explicit(knl)
    assert explicit.default_entrypoint.storage_instances_explicit
    assert local_counts(explicit) == ref


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        exec(sys.argv[1])
    else:
        from pytest import main
        main([__file__])
