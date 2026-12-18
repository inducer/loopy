from __future__ import annotations


__copyright__ = "Copyright (C) 2026 Pablo Brubeck"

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

import loopy as lp


REDUCTION = """
    for i
        for q
            <>t = 0 {id=init}
            for j
                t = t + a[i, j]*b[j, q] {id=update, dep=init}
            end
            y[i, q] = t {id=store, dep=update}
        end
        z[i] = y[i, 0] + y[i, 1] {dep=store}
    end
    """


def make_reduction(domains, instructions=REDUCTION, loop_priority="i,q,j"):
    knl = lp.make_kernel(
        domains, instructions,
        [
            lp.GlobalArg("a", np.float64, shape=(4, 4)),
            lp.GlobalArg("b", np.float64, shape=(4, 2)),
            lp.GlobalArg("y", np.float64, shape=(4, 2)),
            lp.GlobalArg("z", np.float64, shape=(4,)),
            "..."],
        target=lp.ExecutableCTarget(), lang_version=(2018, 2))
    return lp.prioritize_loops(knl, loop_priority)


def evaluate(knl):
    rng = np.random.default_rng(0)
    y = np.ones((4, 2))
    z = np.ones(4)
    knl.executor()(a=rng.random((4, 4)), b=rng.random((4, 2)), y=y, z=z)
    return y, z


@pytest.mark.parametrize("domains", [
    pytest.param(
        ["{[i]: 0<=i<4}", "[i] -> {[j]: 0<=j<4-i}", "{[q]: 0<=q<2}"], id="nested"),
    pytest.param(
        ["{[i]: 0<=i<4}", "{[q]: 0<=q<2}", "[i] -> {[j]: 0<=j<4-i}"], id="interleaved"),
    pytest.param(
        ["{[i, j]: 0<=i and 0<=j and i+j<4}", "{[q]: 0<=q<2}"], id="shared"),
    pytest.param(
        ["{[i, j, q]: 0<=i and 0<=j and i+j<4 and 0<=q<2}"], id="all-shared"),
    pytest.param(
        ["{[i]: 0<=i<4}", "{[q]: 0<=q<2}", "[i] -> {[j]: 0<=j<i}"], id="empty"),
    pytest.param(
        ["{[i]: 0<=i<4}", "{[q]: 0<=q<2}", "[i] -> {[j]: i<=j<4}"], id="nonzero-base"),
    pytest.param(
        ["{[i]: 0<=i<3}", "{[q]: 0<=q<2}", "[i,q] -> {[j]: q<=j<q+3-i}"],
        id="base-depends-on-q"),
    pytest.param(
        ["{[i]: 0<=i<4}", "{[q]: 0<=q<2}", "[i] -> {[j]: 0<=j<3 and j<4-i}"],
        id="two-bounds"),
    pytest.param(
        ["{[i]: 0<=i<4}", "{[q]: 0<=q<2}", "{[j]: 0<=j<4}"], id="constant"),
])
def test_specialize_iname_length(domains):
    ref_knl = make_reduction(domains)
    knl = lp.tag_inames(ref_knl, {"q": lp.UnrollByLengthTag("j")})
    for actual, expected in zip(evaluate(knl), evaluate(ref_knl), strict=True):
        np.testing.assert_allclose(actual, expected, rtol=1e-14)


def test_specialize_empty_loop_preserves_initialization():
    knl = lp.make_kernel(
        ["{[i]: 0<=i<4}", "{[q]: 0<=q<2}", "[i] -> {[j]: 0<=j<0}"],
        """
        for i, q
            y[i, q] = 0 {id=init}
            for j
                y[i, q] = y[i, q] + a[i, j] {dep=init}
            end
        end
        """,
        [lp.GlobalArg("y", np.float64, shape=(4, 2)),
         lp.GlobalArg("a", np.float64, shape=(4, 4))],
        target=lp.ExecutableCTarget(),
        lang_version=(2018, 2))
    knl = lp.tag_inames(knl, {"q": lp.UnrollByLengthTag("j")})
    y = np.ones((4, 2))
    knl.executor()(a=np.ones((4, 4)), y=y)
    np.testing.assert_array_equal(y, 0)


def test_specialized_lengths_are_constant():
    knl = make_reduction(["{[i]: 0<=i<4}", "[i] -> {[j]: 0<=j<4-i}", "{[q]: 0<=q<2}"])
    knl = lp.tag_inames(knl, {"q": lp.UnrollByLengthTag("j")})
    code = lp.generate_code_v2(knl).device_code()
    assert code.count("for (int32_t q =") == 4
    assert "for (int32_t j =" not in code


@pytest.mark.parametrize(("domains", "instructions", "priority", "outer"), [
    pytest.param([], "y[i, 0] = y[i, 0] + a[i, j]", "i,j", "j", id="self"),
    pytest.param(["{[p, q]: 0<=p<=q<2}"], "y[i, q] = y[i, q] + a[i, j]*b[j, p]",
                 "i,q,p,j", "q", id="shared-outer"),
    pytest.param(["{[q]: 0<=q<2}"], "y[i, q] = sum(j, a[i, j]*b[j, q])",
                 "i,q", "q", id="reduction"),
    pytest.param(["{[q]: 0<=q<2}"], "y[i, q] = y[i, q] + a[i, j]",
                 "i,j,q", "q", id="target-outside-nest"),
])
def test_unroll_in_loop_nest(domains, instructions, priority, outer):
    domains = ["{[i]: 0<=i<4}", "[i] -> {[j]: 0<=j<4-i}", *domains]
    ref_knl = make_reduction(domains, instructions, priority)
    knl = lp.tag_inames(ref_knl, {outer: lp.UnrollByLengthTag("j")})
    np.testing.assert_allclose(evaluate(knl)[0], evaluate(ref_knl)[0], rtol=1e-14)


@pytest.mark.parametrize("domains", [
    pytest.param(
        ["{[i]: 0<=i<4}", "[i] -> {[j]: 0<=j<4-i}", "[i, j] -> {[k]: 0<=k<4-i-j}"],
        id="dependent"),
    pytest.param(
        ["{[i]: 0<=i<4}", "[i] -> {[j]: 0<=j<4-i}", "{[k]: 0<=k<4}"],
        id="independent"),
    pytest.param(
        ["{[i]: 0<=i<4}", "[i] -> {[j]: 0<=j<i}", "[i, j] -> {[k]: j<=k<i}"],
        id="empty"),
])
@pytest.mark.parametrize(("instructions", "loop_priority"), [
    pytest.param(
        """
        for i, j
            <>t = 0 {id=init}
            for k
                t = t + a[i, k]*b[j, 0]*b[k, 1] {id=update, dep=init}
            end
            z[i] = z[i] + t {dep=update}
        end
        """, "i,j,k", id="imperfect"),
    pytest.param(
        "z[i] = z[i] + a[i, k]*b[j, 0]*b[k, 1]", "i,j,k", id="perfect"),
    pytest.param(
        "z[i] = z[i] + sum(k, a[i, k]*b[j, 0]*b[k, 1]) {inames=i:j}", "i,j",
        id="reduction"),
])
@pytest.mark.parametrize("unroll_inner", [True, False])
def test_specialize_iname_length_around_inner_loop(
            domains, instructions, loop_priority, unroll_inner):
    ref_knl = make_reduction(domains, instructions, loop_priority)
    targets = ["j", "k"] if unroll_inner else ["j"]
    knl = lp.tag_inames(ref_knl, {i: lp.UnrollByLengthTag(i) for i in targets})
    for actual, expected in zip(evaluate(knl), evaluate(ref_knl), strict=True):
        np.testing.assert_allclose(actual, expected, rtol=1e-14)


def test_multiple_lengths_at_one_loop():
    domains = ["{[i]: 0<=i<4}", "{[q]: 0<=q<2}",
               "[i] -> {[j]: 0<=j<i}", "[i] -> {[k]: 0<=k<4-i}"]
    ref_knl = make_reduction(domains, """
        for i, q
            y[i, q] = 1 {id=init}
            for j
                y[i, q] = y[i, q] + a[i, j] {id=first, dep=init}
            end
            for k
                y[i, q] = y[i, q] + b[k, q] {dep=first}
            end
        end
        """, "i,q")
    knl = lp.tag_inames(ref_knl, {"q": [lp.UnrollByLengthTag("j"),
                                        lp.UnrollByLengthTag("k")]})
    code = lp.generate_code_v2(knl).device_code()
    assert "for (int32_t j =" not in code
    assert "for (int32_t k =" not in code
    np.testing.assert_allclose(evaluate(knl)[0], evaluate(ref_knl)[0])


@pytest.mark.parametrize("domain", [
    "[q] -> {[j]: 0<=j<=q}",
    "[i] -> {[j]: 0<=j<=i and j mod 2 = 0}",
    "[n] -> {[j]: 0<=j<n}",
])
def test_unroll_by_length_fallback(domain):
    knl = make_reduction(["{[i]: 0<=i<4}", "{[q]: 0<=q<2}", domain],
                         "y[i, q] = sum(j, 1.0*j)", "i,q")
    knl = lp.tag_inames(knl, {"q": lp.UnrollByLengthTag("j")})
    assert "for (int32_t j =" in lp.generate_code_v2(knl).device_code()


def test_unroll_with_negative_parameter():
    knl = lp.make_kernel(
        ["{[i]: 0<=i<4}", "[i, n] -> {[j]: n<=j<n+i}"],
        "y[i] = sum(j, j)",
        [lp.GlobalArg("y", np.int32, shape=(4,)), "..."],
        target=lp.ExecutableCTarget(),
        lang_version=(2018, 2))
    knl = lp.tag_inames(knl, {"j": lp.UnrollByLengthTag("j")})
    y = np.ones(4, dtype=np.int32)
    knl.executor()(y=y, n=-3)
    np.testing.assert_array_equal(y, [sum(range(-3, i-3)) for i in range(4)])


@pytest.mark.parametrize(("target", "pragma"), [
    (lp.CTarget(), "#pragma unroll 4"),
    (lp.CWithGNULibcTarget(), "#pragma GCC unroll 4")])
def test_c_unroll_hint(target, pragma):
    knl = lp.make_kernel(
        "{[i]: 0<=i<16}",
        "y[i] = 2*y[i]",
        [lp.GlobalArg("y", np.float64, shape=(16,))],
        target=target,
        lang_version=(2018, 2))
    knl = lp.tag_inames(knl, {"i": "unr_hint.4"})
    assert pragma in lp.generate_code_v2(knl).device_code()


if __name__ == "__main__":
    pytest.main([__file__])

# vim: foldmethod=marker
