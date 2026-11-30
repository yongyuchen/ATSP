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


def brute_opt(C):
    n = C.shape[0]
    best = np.inf
    for p in itertools.permutations(range(1, n)):
        t = (0,) + p
        c = sum(C[t[k], t[(k + 1) % n]] for k in range(n))
        if c < best:
            best = c
    return float(best)


def check_contract(C, kws, tag):
    opt = brute_opt(C)
    r = qa.solve(C, **kws)
    if r.proved:
        assert r.cost == opt, \
            "%s: proved=True but cost %r != optimum %r" % (tag, r.cost, opt)
    if r.lb_cert is not None:
        assert r.lb_cert <= opt, \
            "%s: lb_cert %r above optimum %r" % (tag, r.lb_cert, opt)
        assert r.lb_cert <= r.cost, \
            "%s: lb_cert %r above incumbent %r" % (tag, r.lb_cert, r.cost)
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

    print("all certificate-exactness invariants hold")


if __name__ == "__main__":
    main()
