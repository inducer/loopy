"""Liveness of temporaries across generated subkernels, and the persistence
and host allocation derived from it."""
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
from loopy.diagnostic import MissingDefinitionError
from loopy.kernel.layout import StorageKind
from loopy.schedule.liveness import (
    get_global_temporary_live_ranges,
    get_storage_kind,
    get_temporaries_live_across_subkernel_boundaries,
    is_live_across_subkernel_boundary,
    is_loopy_owned,
)
from loopy.schedule.tools import get_subkernel_arg_info
from loopy.version import LOOPY_USE_LANGUAGE_VERSION_2018_2  # ruff: ignore[unused-import]


def _linearize(t_unit):
    t_unit = lp.preprocess_kernel(t_unit)
    return lp.get_one_linearized_kernel(t_unit.default_entrypoint,
                                        t_unit.callables_table)


def _two_global_temporaries_knl():
    knl = lp.make_kernel(
        "{[i,j,k]: 0<=i,j,k<n}",
        """
        tmp[i] = 2*a[i] {id=w}
        ... gbarrier {id=gb, dep=w}
        out[j] = tmp[j] {id=r, dep=gb}
        loc[k] = 3*out[k] {id=w2, dep=r}
        out2[k] = loc[k] {dep=w2}
        """, [
            lp.GlobalArg("a", np.float32, shape="n"),
            lp.GlobalArg("out,out2", np.float32, shape="n", is_input=False),
            lp.TemporaryVariable("tmp", np.float32, shape="n",
                                 address_space=lp.AddressSpace.GLOBAL),
            lp.TemporaryVariable("loc", np.float32, shape="n",
                                 address_space=lp.AddressSpace.GLOBAL),
            "..."])
    for iname in "ijk":
        knl = lp.split_iname(knl, iname, 16, outer_tag="g.0", inner_tag="l.0")
    return knl


def test_global_temporary_passing_follows_liveness(ctx_factory: cl.CtxFactory):
    knl = _two_global_temporaries_knl()
    lin = _linearize(knl)

    from loopy.kernel.tools import get_subkernels
    sk1, sk2 = get_subkernels(lin)

    # tmp: written in subkernel 1, read in subkernel 2
    assert is_live_across_subkernel_boundary(lin, "tmp")
    # loc: used only within subkernel 2
    assert not is_live_across_subkernel_boundary(lin, "loc")

    assert get_storage_kind(lin.temporary_variables["tmp"]) \
        == StorageKind.GLOBAL_BUFFER
    assert is_loopy_owned(lin, "tmp")
    assert not is_loopy_owned(lin, "a")

    assert "tmp" in get_subkernel_arg_info(lin, sk1).passed_temporaries
    assert "tmp" in get_subkernel_arg_info(lin, sk2).passed_temporaries
    # A global temporary used only within one subkernel is still passed to
    # (only) that subkernel: global storage cannot be declared in a device
    # program. (Unchanged from before.)
    assert "loc" not in get_subkernel_arg_info(lin, sk1).passed_temporaries
    assert "loc" in get_subkernel_arg_info(lin, sk2).passed_temporaries

    lrs = get_global_temporary_live_ranges(lin)
    assert set(lrs) == {"tmp", "loc"}
    assert lrs["tmp"].persistent
    assert lrs["tmp"].subkernels == (sk1, sk2)
    assert lrs["tmp"].allocate_before_subkernel == sk1
    assert lrs["tmp"].release_after_subkernel == sk2
    assert not lrs["loc"].persistent
    assert lrs["loc"].subkernels == (sk2,)
    assert lrs["loc"].allocate_before_subkernel == sk2
    assert lrs["loc"].release_after_subkernel == sk2

    # Host code allocates 'loc' only right before the second launch.
    host_code = lp.generate_code_v2(knl).host_code()
    assert host_code.index("loc = allocator(") \
        > host_code.index(f"_lpy_cl_kernels.{sk1}")
    assert host_code.index("loc = allocator(") \
        < host_code.index(f"_lpy_cl_kernels.{sk2}")
    assert "loc.release()" in host_code

    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)
    a = np.arange(37, dtype=np.float32)
    _, (out, out2) = knl(queue, a=a)
    assert np.allclose(out, 2*a)
    assert np.allclose(out2, 6*a)


def test_liveness_host_loop_around_subkernel(ctx_factory: cl.CtxFactory):
    knl = lp.make_kernel(
        "{[k,i]: 0<=k<3 and 0<=i<n}",
        """
        for k
            ... gbarrier {id=gb}
            for i
                acc[i] = (0 if k == 0 else acc[i]) + a[i] {id=upd, dep=gb}
            end
        end
        for i
            out[i] = acc[i] {dep=upd}
        end
        """, [
            lp.GlobalArg("a", np.float32, shape="n"),
            lp.GlobalArg("out", np.float32, shape="n", is_input=False),
            lp.TemporaryVariable("acc", np.float32, shape="n",
                                 address_space=lp.AddressSpace.GLOBAL),
            "..."], seq_dependencies=True)
    knl = lp.tag_inames(knl, {"i": "g.0"})
    lin = _linearize(knl)

    # Carried across launches of the same subkernel by the host loop.
    assert is_live_across_subkernel_boundary(lin, "acc")

    lr = get_global_temporary_live_ranges(lin)["acc"]
    assert lr.persistent
    # The first use is inside a host loop: allocate at program start.
    assert lr.allocate_before_subkernel is None

    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)
    a = np.arange(10, dtype=np.float32)
    _, (out,) = knl(queue, a=a)
    assert np.allclose(out, 3*a)


def test_private_value_live_across_boundary_rejected():
    # The old syntactic check misses this: 't' is both read and written in
    # the second subkernel, but the read comes first and observes the value
    # written by the first subkernel.
    knl = lp.make_kernel(
        "{[i,j]: 0<=i,j<10}",
        """
        for i
            <> t = i {id=w1}
        end
        ... gbarrier {id=gb}
        for j
            out[j] = t {id=r, dep=gb}
            t = 2 {id=w2, dep=r}
        end
        """, seq_dependencies=True)
    knl = lp.add_dtypes(knl, {"out": np.float32})
    lin = _linearize(knl)

    assert get_storage_kind(lin.temporary_variables["t"]) \
        == StorageKind.PRIVATE_MEMORY
    assert "t" in get_temporaries_live_across_subkernel_boundaries(lin)

    with pytest.raises(MissingDefinitionError, match="live across"):
        lp.generate_code_v2(knl)


def test_private_written_in_each_subkernel_accepted():
    knl = lp.make_kernel(
        "{[i,j]: 0<=i,j<10}",
        """
        for i
            <> t = i {id=w1}
            out[i] = t {id=r1}
        end
        ... gbarrier {id=gb}
        for j
            t = 2*j {id=w2, dep=gb}
            out2[j] = t {id=r2}
        end
        """, seq_dependencies=True)
    knl = lp.add_dtypes(knl, {"out,out2": np.float32})
    lin = _linearize(knl)

    assert not is_live_across_subkernel_boundary(
            lin, "t", assume_full_writes=True)
    lp.generate_code_v2(knl)


@pytest.mark.parametrize("address_space", ["private", "local"])
def test_save_and_reload_makes_value_persistent(
        ctx_factory: cl.CtxFactory, address_space):
    knl = lp.make_kernel(
        "{ [i,j]: 0<=i,j<8 }",
        """
        for i, j
            <>t[j] = j
            ... gbarrier
            out[i, j] = t[j]
        end
        """, seq_dependencies=True)
    knl = lp.set_temporary_address_space(knl, "t", address_space)
    knl = lp.tag_inames(knl, {"i": "g.0"})
    if address_space == "local":
        knl = lp.tag_inames(knl, {"j": "l.0"})

    with pytest.raises(MissingDefinitionError):
        lp.generate_code_v2(knl)

    knl = lp.save_and_reload_temporaries(knl)
    lin = lp.get_one_linearized_kernel(knl.default_entrypoint,
                                       knl.callables_table)
    lrs = get_global_temporary_live_ranges(lin)
    (save_slot,) = [name for name in lrs if name.startswith("t_save_slot")]
    assert lrs[save_slot].persistent
    assert "t" not in lrs

    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)
    _, (out,) = knl.with_kernel(lin)(queue)
    assert (out.get() == np.arange(8)[None, :]).all()


def test_initialized_global_constant_not_host_allocated():
    knl = lp.make_kernel(
        "{[i]: 0<=i<4}",
        "out[i] = cst[i]",
        [lp.GlobalArg("out", np.float32, shape=4, is_input=False),
         lp.TemporaryVariable("cst", np.float32, shape=4,
                              address_space=lp.AddressSpace.GLOBAL,
                              initializer=np.arange(4, dtype=np.float32),
                              read_only=True)])
    lin = _linearize(knl)
    assert get_storage_kind(lin.temporary_variables["cst"]) \
        == StorageKind.CONSTANT_BUFFER
    assert get_global_temporary_live_ranges(lin) == {}
    assert "allocator(" not in lp.generate_code_v2(knl).host_code()


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        exec(sys.argv[1])
    else:
        from pytest import main
        main([__file__])
