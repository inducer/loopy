"""Tests for the logical-level write race analysis (two-copy collision
queries), see :func:`loopy.check.check_for_write_races`."""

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

import warnings

import numpy as np
import pytest

import loopy as lp
from loopy.diagnostic import WriteRaceConditionWarning
from loopy.version import LOOPY_USE_LANGUAGE_VERSION_2018_2  # ruff: ignore[unused-import]


def _race_warnings(t_unit) -> list[str]:
    from loopy.check import check_for_write_races

    t_unit = lp.preprocess_kernel(t_unit)
    with warnings.catch_warnings(record=True) as warn_list:
        warnings.simplefilter("always")
        check_for_write_races(t_unit)

    return [str(w.message) for w in warn_list
            if issubclass(w.category, WriteRaceConditionWarning)]


def _assert_race(t_unit, *, exact: bool = True) -> None:
    msgs = _race_warnings(t_unit)
    assert msgs, "expected a write race warning"
    if exact:
        assert any("contains a write race" in msg for msg in msgs), msgs
    else:
        assert any("may contain a write race" in msg for msg in msgs), msgs


def _assert_no_race(t_unit) -> None:
    msgs = _race_warnings(t_unit)
    assert not msgs, msgs


# {{{ 1D global arrays

@pytest.mark.parametrize(("subscript", "racing"), [
    ("i", False),
    ("2*i", False),
    ("i + 3", False),
    ("i % 2", True),
    ("i - i", True),
    ("i // 2", True),
    ("0", True),
    ])
@pytest.mark.parametrize("tag", ["l.0", "g.0", "ilp"])
def test_1d_global(subscript, racing, tag):
    t_unit = lp.make_kernel(
            "{[i]: 0<=i<16}",
            f"a[{subscript}] = i",
            [lp.GlobalArg("a", np.float32, shape=(64,))])
    t_unit = lp.tag_inames(t_unit, {"i": tag})

    if racing:
        _assert_race(t_unit)
    else:
        _assert_no_race(t_unit)


def test_sequential_iname_does_not_race():
    t_unit = lp.make_kernel(
            "{[i]: 0<=i<16}",
            "a[i % 2] = i",
            [lp.GlobalArg("a", np.float32, shape=(2,))])
    _assert_no_race(t_unit)


def test_single_iteration_parallel_iname_does_not_race():
    t_unit = lp.make_kernel(
            "{[i]: 0<=i<1}",
            "a[0] = i",
            [lp.GlobalArg("a", np.float32, shape=(1,))])
    t_unit = lp.tag_inames(t_unit, {"i": "l.0"})
    _assert_no_race(t_unit)


def test_split_modulo_injective():
    # i % 4 == i_inner after the split: injective in the parallel iname.
    t_unit = lp.make_kernel(
            "{[i]: 0<=i<64}",
            "a[i % 4] = 1",
            [lp.GlobalArg("a", np.float32, shape=(4,))])
    t_unit = lp.split_iname(t_unit, "i", 4, inner_tag="l.0")
    _assert_no_race(t_unit)

# }}}


# {{{ 2D, only one parallel iname

@pytest.mark.parametrize(("subscript", "racing"), [
    ("i, j", False),
    ("j, i", False),
    ("j, 0", False),
    ("i, 0", True),
    ("i, j % 2", True),
    ("i + j, 0", True),
    ])
def test_2d_one_parallel_iname(subscript, racing):
    t_unit = lp.make_kernel(
            "{[i,j]: 0<=i,j<8}",
            f"a[{subscript}] = i + j",
            [lp.GlobalArg("a", np.float32, shape=(16, 16))])
    t_unit = lp.tag_inames(t_unit, {"j": "l.0"})

    if racing:
        _assert_race(t_unit)
    else:
        _assert_no_race(t_unit)

# }}}


# {{{ symbolic parameters

@pytest.mark.parametrize(("subscript", "racing"), [
    ("i + n", False),
    ("n - 1 - i", False),
    ("i % 2", True),
    ])
def test_symbolic_parameters(subscript, racing):
    t_unit = lp.make_kernel(
            "[n] -> {[i]: 0<=i<n}",
            f"a[{subscript}] = i",
            [lp.GlobalArg("a", np.float32, shape=("2*n",)),
             lp.ValueArg("n", np.int32)],
            assumptions="n >= 2")
    t_unit = lp.tag_inames(t_unit, {"i": "l.0"})

    if racing:
        _assert_race(t_unit)
    else:
        _assert_no_race(t_unit)


@pytest.mark.parametrize(("assumptions", "racing"), [
    ("n <= 1", False),
    ("n >= 0", True),
    ])
def test_assumptions_restrict_collisions(assumptions, racing):
    # Two work items exist only if n >= 2.
    t_unit = lp.make_kernel(
            "[n] -> {[i]: 0<=i<n and i<16}",
            "a[0] = i",
            [lp.GlobalArg("a", np.float32, shape=(1,)),
             lp.ValueArg("n", np.int32)],
            assumptions=assumptions)
    t_unit = lp.tag_inames(t_unit, {"i": "l.0"})

    if racing:
        _assert_race(t_unit)
    else:
        _assert_no_race(t_unit)

# }}}


# {{{ non-quasi-affine subscripts

def test_indirect_subscript_may_race():
    t_unit = lp.make_kernel(
            "{[i]: 0<=i<16}",
            "a[idx[i]] = i",
            [lp.GlobalArg("a", np.float32, shape=(16,)),
             lp.GlobalArg("idx", np.int32, shape=(16,))])
    t_unit = lp.tag_inames(t_unit, {"i": "l.0"})
    _assert_race(t_unit, exact=False)


def test_indirect_subscript_with_injective_axis():
    # The first axis alone separates the work items.
    t_unit = lp.make_kernel(
            "{[i]: 0<=i<16}",
            "a[i, idx[i]] = i",
            [lp.GlobalArg("a", np.float32, shape=(16, 16)),
             lp.GlobalArg("idx", np.int32, shape=(16,))])
    t_unit = lp.tag_inames(t_unit, {"i": "l.0"})
    _assert_no_race(t_unit)

# }}}


# {{{ predicates

def test_predicate_restricts_writers():
    t_unit = lp.make_kernel(
            "{[i]: 0<=i<16}",
            """
            if i == 0
                a[0] = 1
            end
            """,
            [lp.GlobalArg("a", np.float32, shape=(1,))])
    t_unit = lp.tag_inames(t_unit, {"i": "l.0"})
    _assert_no_race(t_unit)

# }}}


# {{{ local arrays

@pytest.mark.parametrize(("subscript", "racing"), [
    ("i", False),
    ("i // 2", True),
    ("i % 2", True),
    ("i - i", True),
    ])
def test_local_array_within_group(subscript, racing):
    t_unit = lp.make_kernel(
            "{[g,i]: 0<=g<4 and 0<=i<16}",
            f"""
            tmp[{subscript}] = i {{id=w}}
            out[g, i] = tmp[i] {{dep=w}}
            """,
            [lp.GlobalArg("out", np.float32, shape=(4, 16)),
             lp.TemporaryVariable("tmp", np.float32, shape=(16,),
                                  address_space=lp.AddressSpace.LOCAL)])
    t_unit = lp.tag_inames(t_unit, {"g": "g.0", "i": "l.0"})

    msgs = [msg for msg in _race_warnings(t_unit) if "'w'" in msg]
    assert bool(msgs) == racing, msgs


def test_local_array_different_groups_do_not_race():
    # Different groups own different storage instances of a local array.
    t_unit = lp.make_kernel(
            "{[g]: 0<=g<4}",
            """
            tmp[0] = g {id=w}
            out[g] = tmp[0] {dep=w}
            """,
            [lp.GlobalArg("out", np.float32, shape=(4,)),
             lp.TemporaryVariable("tmp", np.float32, shape=(1,),
                                  address_space=lp.AddressSpace.LOCAL)])
    t_unit = lp.tag_inames(t_unit, {"g": "g.0"})
    _assert_no_race(t_unit)


def test_global_temporary_different_groups_race():
    t_unit = lp.make_kernel(
            "{[g]: 0<=g<4}",
            """
            tmp[0] = g {id=w}
            out[g] = tmp[0] {dep=w}
            """,
            [lp.GlobalArg("out", np.float32, shape=(4,)),
             lp.TemporaryVariable("tmp", np.float32, shape=(1,),
                                  address_space=lp.AddressSpace.GLOBAL)])
    t_unit = lp.tag_inames(t_unit, {"g": "g.0"})
    msgs = [msg for msg in _race_warnings(t_unit) if "'w'" in msg]
    assert msgs

# }}}


# {{{ private arrays

def test_private_array_across_work_items():
    t_unit = lp.make_kernel(
            "{[g,i]: 0<=g<4 and 0<=i<16}",
            """
            tmp[0] = i {id=w}
            out[g, i] = tmp[0] {dep=w}
            """,
            [lp.GlobalArg("out", np.float32, shape=(4, 16)),
             lp.TemporaryVariable("tmp", np.float32, shape=(1,),
                                  address_space=lp.AddressSpace.PRIVATE)])
    t_unit = lp.tag_inames(t_unit, {"g": "g.0", "i": "l.0"})
    _assert_no_race(t_unit)


@pytest.mark.parametrize(("subscript", "racing"), [
    ("j", False),
    ("j % 2", True),
    ])
def test_private_array_across_vector_lanes(subscript, racing):
    t_unit = lp.make_kernel(
            "{[i,j]: 0<=i<16 and 0<=j<4}",
            f"""
            tmp[{subscript}] = j {{id=w}}
            out[i, j] = tmp[j] {{dep=w}}
            """,
            [lp.GlobalArg("out", np.float32, shape=(16, 4)),
             lp.TemporaryVariable("tmp", np.float32, shape=(4,),
                                  address_space=lp.AddressSpace.PRIVATE)])
    t_unit = lp.tag_inames(t_unit, {"i": "l.0", "j": "vec"})

    msgs = [msg for msg in _race_warnings(t_unit) if "'w'" in msg]
    assert bool(msgs) == racing, msgs


def test_private_scalar_ilp_is_privatized():
    # realize_ilp adds an ILP axis, after which no race remains.
    t_unit = lp.make_kernel(
            "{[j]: 0<=j<16}",
            "<> a = 5 + j",
            [])
    t_unit = lp.tag_inames(t_unit, {"j": "ilp"})
    _assert_no_race(t_unit)

# }}}


# {{{ explicit storage instance axes

def test_explicit_instance_axes_local():
    # A local array whose storage instance is an explicit logical axis indexed
    # by the group iname: the collision query separates groups by itself.
    t_unit = lp.make_kernel(
            "{[g,i]: 0<=g<4 and 0<=i<16}",
            """
            tmp[g, i] = i {id=w}
            tmp[g, i % 2] = i {id=w2, dep=w}
            out[g, i] = tmp[g, i] {dep=w2}
            """,
            [lp.GlobalArg("out", np.float32, shape=(4, 16)),
             lp.TemporaryVariable("tmp", np.float32, shape=(4, 16),
                                  address_space=lp.AddressSpace.LOCAL)])
    t_unit = lp.tag_inames(t_unit, {"g": "g.0", "i": "l.0"})

    msgs = _race_warnings(t_unit)
    assert not [msg for msg in msgs if "'w'" in msg], msgs
    assert [msg for msg in msgs if "'w2'" in msg], msgs

# }}}


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        exec(sys.argv[1])
    else:
        from pytest import main
        main([__file__])

# vim: foldmethod=marker
