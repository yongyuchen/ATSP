"""Regression tests for the certificate exactness contract.

Two certificate bugs were found by external review (2026-11) against commit
cc415cd and are pinned here with concrete 6-city counterexamples:

  1. The early exit ``budget <= 1e-12 -> proved=True`` declared a suboptimal
     tour optimal (0 search nodes) on data scaled by 2**-44, because the true
     gap 6*2**-44 falls below the absolute tolerance.  Fixed: the exit now
     requires the exact condition ``budget <= 0`` and the improvement
     comparisons are strict (no tolerance).

  2. The partial certificate was raised to ``Z_AP + b_arc`` with ``b_arc``
     clamped to the *old* upper bound at round start; after a mid-round
     improvement the certified lower bound could exceed the new incumbent
     (observed: lb_cert=33 above proved optimum 30; review example:
     lb_cert=12 above incumbent 10).  Fixed: the certificate now uses
     min(b_arc, final budget), proves optimality whenever the final budget
     fits inside the enumerated arc set, and lb_cert never exceeds the
     incumbent (clamped to best_cost whenever proved=True).

Contract under test (exact arithmetic; the matrices are integer or dyadic,
hence all comparisons below are exact):
  (A) proved=True  ->  cost == brute-force optimum  (exact equality)
  (B) lb_cert is never above the brute-force optimum
  (C) lb_cert is never above the reported incumbent cost

Run:
    python tests/test_cert_exactness.py
"""
import itertools
import os
import sys
from fractions import Fraction

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "solver"))

import quasipoly_atsp as qa  # noqa: E402

SCALE = 2.0 ** -44

# n=6, integer entries 0..20 (diagonal = inf sentinel), brute-force optimum 30.
# Old code: cost=30 proved=True but lb_cert=33 (above the proved optimum).
C_172 = np.array([
    [np.inf, 16, 11, 18, 19, 13],
    [15, np.inf, 1, 10, 0, 19],
    [7, 8, np.inf, 16, 3, 12],
    [9, 20, 18, np.inf, 15, 5],
    [9, 9, 5, 3, np.inf, 19],
    [6, 1, 7, 13, 0, np.inf],
], dtype=float)

# n=6, integer entries 0..20, brute-force optimum 30.  Scaled by 2**-44 the
# gap 6*2**-44 ~ 3.4e-13 is below the old 1e-12 tolerance: old code returned
# cost=33*2**-44 proved=True with search_nodes=0.
C_S1 = np.array([
    [np.inf, 2, 15, 7, 12, 8],
    [20, np.inf, 16, 3, 7, 15],
    [17, 9, np.inf, 1, 13, 0],
    [15, 6, 1, np.inf, 2, 4],
    [11, 7, 19, 14, np.inf, 5],
    [9, 8, 16, 19, 13, np.inf],
], dtype=float)


# n = 6, costs (2**52 + d_ij) * 2**-53 with thirty distinct d, so every tour
# costs about 3 and the spacing there is 4*2**-53.  Tours that differ by one or
# two units of 2**-53 therefore collapse onto the same float: the old code
# returned cost 3.0000000000000107 with proved=True and search_nodes=0, while
# the exact cost of the returned tour exceeded the exact optimum by 2**-53.
D_ULP6 = np.array([
    [0, 8, 5, 59, 12, 39],
    [17, 0, 56, 21, 54, 16],
    [52, 14, 0, 53, 15, 27],
    [31, 2, 4, 0, 36, 37],
    [40, 57, 19, 49, 0, 38],
    [44, 48, 20, 22, 0, 0],
])


def ulp_matrix(d):
    n = d.shape[0]
    C = np.full((n, n), np.inf)
    for i in range(n):
        for j in range(n):
            if i != j:
                C[i, j] = float(Fraction(2 ** 52 + int(d[i, j]), 2 ** 53))
    return C


def brute_opt(C):
    """Exact optimum as a Fraction: float sums cannot separate ulp-level gaps."""
    n = C.shape[0]
    best = None
    for p in itertools.permutations(range(1, n)):
        t = (0,) + p
        c = qa._tour_cost_exact(C, t)
        if best is None or c < best:
            best = c
    return best


def check_contract(C, kws, tag):
    opt = brute_opt(C)
    r = qa.solve(C, **kws)
    tc = qa._tour_cost_exact(C, r.tour)
    if r.proved:
        assert tc == opt, \
            "%s: proved=True but exact cost %r != optimum %r" % (
                tag, float(tc), float(opt))
    if r.lb_cert is not None:
        assert Fraction(r.lb_cert) <= opt, \
            "%s: lb_cert %r above optimum %r" % (tag, r.lb_cert, float(opt))
        assert Fraction(r.lb_cert) <= tc, \
            "%s: lb_cert %r above incumbent %r" % (tag, r.lb_cert, float(tc))
    assert abs(qa.tour_cost(C, r.tour) - r.cost) < 1e-9, \
        "%s: reported cost disagrees with returned tour" % tag
    return r


def main():
    # 1) the pinned lb_cert counterexample (default limits)
    r = check_contract(C_172, dict(), "C_172 default")
    assert r.proved and r.cost == 30.0 and r.lb_cert == 30.0, \
        "C_172: expected proved optimum 30 with lb_cert 30, got " \
        "cost=%r proved=%r lb_cert=%r" % (r.cost, r.proved, r.lb_cert)
    print("C_172 default: proved=%s cost=%r lb_cert=%r"
          % (r.proved, r.cost, r.lb_cert))

    # 2) the pinned scaled counterexample: exact equality and a real search
    r = check_contract(C_S1 * SCALE, dict(), "C_S1 scaled")
    assert r.proved and r.cost == 30.0 * SCALE, \
        "C_S1 scaled: expected proved optimum 30*2^-44, got %r proved=%r" \
        % (r.cost, r.proved)
    assert r.search_nodes > 0, \
        "C_S1 scaled: a positive gap must be closed by search (nodes>0), " \
        "not by an absolute-tolerance early exit"
    print("C_S1 scaled: proved=%s cost=%r nodes=%d"
          % (r.proved, r.cost, r.search_nodes))

    # 3) truncated search must not deliver a certificate above the incumbent
    r = check_contract(C_172, dict(search_cap=2), "C_172 search_cap=2")
    assert not r.proved, "search_cap=2 must not prove C_172"
    assert r.cost >= 30.0, "incumbent never below optimum"
    print("C_172 search_cap=2: proved=%s cost=%r lb_cert=%r"
          % (r.proved, r.cost, r.lb_cert))

    # 4) small fuzz over integer matrices (exact contract, no tolerance)
    rng = np.random.default_rng(20261130)
    for seed in range(30):
        C = rng.integers(0, 21, size=(6, 6)).astype(float)
        np.fill_diagonal(C, np.inf)
        check_contract(C, dict(), "fuzz default seed=%d" % seed)
        check_contract(C, dict(search_cap=2), "fuzz cap seed=%d" % seed)
    print("30-seed fuzz: contract holds on all 60 runs")

    # 5) ulp witness: exact costs differ, float sums coincide
    C = ulp_matrix(D_ULP6)
    r = check_contract(C, dict(), "C_ULP6")
    assert r.proved, "ulp witness must still be certified"
    assert r.search_nodes > 0, \
        "ulp witness must not be certified without searching (got nodes=0)"
    print("C_ULP6: proved=%s cost=%r nodes=%d lb_cert=%r"
          % (r.proved, r.cost, r.search_nodes, r.lb_cert))

    # 6) the input contract: costs binary64 cannot represent are refused
    #    (4085/4096 + j*2^-56: the j-dependence is two orders of magnitude
    #    below the ulp of the base, so a solver that rounds silently would
    #    certify one matrix while the caller has another in hand)
    bad = np.empty((5, 5), dtype=object)
    for i in range(5):
        for j in range(5):
            bad[i, j] = (Fraction(10 ** 9) if i == j else
                         Fraction(4085, 4096) + Fraction(j, 2 ** 56))
    try:
        qa.solve(bad)
    except ValueError as exc:
        assert "binary64" in str(exc), "unexpected refusal: %r" % (exc,)
        print("unrepresentable input refused: %s" % str(exc)[:70])
    else:
        raise AssertionError("unrepresentable costs must be refused, "
                             "not rounded")

    # dyadic costs are representable and must stay accepted
    ok = np.array([[Fraction(1, 2) if i != j else Fraction(10 ** 9)
                    for j in range(5)] for i in range(5)], dtype=object)
    assert qa.solve(ok).proved, "dyadic input must still be solved"
    print("dyadic input accepted")

    # 7) sub-ulp tours: the three-city matrix in which two tours differ by
    #    2**-54 at magnitude 1.5, so every float sum ties.  The old n<=4 branch
    #    compared float sums and certified the more expensive of the two.
    C3 = np.full((3, 3), 0.5)
    np.fill_diagonal(C3, np.inf)
    C3[2, 1] = 0.5 - 2.0 ** -54
    r = qa.solve(C3)
    assert r.proved, "3-city sub-ulp instance must still be certified"
    assert qa._tour_cost_exact(C3, r.tour) == qa._tour_cost_exact(C3, (0, 2, 1)), \
        "3-city: the cheaper tour (0,2,1) must be the one returned, got %r" % (r.tour,)
    print("3-city sub-ulp: proved=%s tour=%r cost=%r"
          % (r.proved, r.tour, r.cost))

    # 8) the integer guard compares exactly: 2**53 + 1 is not representable
    try:
        qa._as_binary64(np.array([[0, np.int64(2 ** 53 + 1)], [1, 0]]))
    except ValueError:
        print("2**53+1 refused")
    else:
        raise AssertionError("np.int64(2**53+1) must not be rounded to 2**53")
    # A nested Python list is turned into float64 by numpy before the array
    # guard can see it; check the original scalars as well.
    inf = float("inf")
    b = 2 ** 53
    mixed = [[inf, b + 1, b], [b, inf, b], [b, b, inf]]
    try:
        qa._as_binary64(mixed)
    except ValueError:
        print("mixed Python list refused")
    else:
        raise AssertionError("a Python list with 2**53+1 must not be rounded")

    # 9) large binary64 base: at 2**52 the spacing is 32, so 17 added 32
    #    times in float becomes 1024 instead of 544.  The packing search must
    #    not discard the optimal tour by a float prefilter.
    nbig, base = 32, 2.0 ** 52
    CB = np.full((nbig, nbig), base + 4096.0)
    np.fill_diagonal(CB, np.inf)
    for i in range(nbig):
        CB[i, (i + 1) % nbig] = base + 17.0
    CB[0, 2] = base + 33.0
    CB[31, 1] = base + 33.0
    r = qa.solve(CB)
    expected = Fraction(int(base) * nbig + 544)
    assert r.proved and qa._tour_cost_exact(CB, r.tour) == expected, \
        "large-base: proved=%r cost=%r expected %r" % (
            r.proved, float(qa._tour_cost_exact(CB, r.tour)), float(expected))
    print("large-base 32-city: proved=%s cost-base*n=%r"
          % (r.proved, float(qa._tour_cost_exact(CB, r.tour) - int(base) * nbig)))

    # 10) Or-opt acceptance must use exact costs.  At 8192 + k*2^-39 the
    #     float sums report an improvement 52 -> 48 where the exact costs go
    #     51 -> 52; the old code swapped in the worse tour.
    k5 = np.array([[0, 13, 14, 7, 10], [20, 0, 11, 5, 6], [18, 13, 0, 6, 8],
                   [17, 10, 12, 0, 5], [16, 11, 11, 7, 0]], dtype=np.int64)
    C5 = np.ldexp((2 ** 52 + k5).astype(float), -39)
    np.fill_diagonal(C5, np.inf)
    r = qa.solve(C5)
    assert r.proved and r.tour == [0, 1, 2, 3, 4], \
        "8192-scale: expected the exact optimum (0,1,2,3,4), got %r" % (r.tour,)
    print("8192-scale five-city: proved=%s tour=%r" % (r.proved, r.tour))

    # 11) interface edges: a repeated-city warm start is refused, and a sparse
    #     but feasible matrix is solved instead of raising OverflowError.
    try:
        qa.solve(np.ones((6, 6)), init_tour=[0, 1, 0, 1, 0, 1])
    except ValueError:
        print("invalid warm start refused")
    else:
        raise AssertionError("a non-Hamiltonian init_tour must be refused")
    sparse = np.full((3, 3), np.inf)
    sparse[[0, 1, 2], [1, 2, 0]] = 1.0
    r = qa.solve(sparse)
    assert r.proved and r.cost == 3.0 and sorted(r.tour) == [0, 1, 2], \
        "sparse feasible instance: %r" % (r,)
    print("sparse 3-city: proved=%s cost=%r" % (r.proved, r.cost))

    print("all certificate-exactness invariants hold")


if __name__ == "__main__":
    main()
