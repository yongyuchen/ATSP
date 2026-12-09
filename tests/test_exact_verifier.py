"""The independent integer verifier is the sole authority for `proved`.

Run: python3 tests/test_exact_verifier.py
"""
import sys
import os
from fractions import Fraction

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "solver"))
import quasipoly_atsp as qa
from exact_basis_replay import certify_result


def ladder(shift):
    """512-city witness from the external review: float cycle-sum error."""
    K, BRANCH = 256, 4
    BASE, WEIGHT, PENALTY = 1 << 48, (1 << 52) + 192, 512
    n = 2 * K
    phi = np.arange(n) ^ 1
    c = np.full((n, n), np.inf)
    c[np.arange(n), phi] = BASE

    def edge(tail, head, weight):
        j = int(phi[head])
        assert tail != j and tail != head and not np.isfinite(c[tail, j])
        assert BASE + weight < 1 << 53
        c[tail, j] = BASE + weight

    sink, helper = n - 1, n - 3
    for i in range(n):
        if i != sink:
            edge(i, sink if i != phi[sink] else helper, 0)
    for j in range(1, K):
        edge(0, 2 * j, WEIGHT)
        edge(2 * j, 2 * j - 2, WEIGHT + (PENALTY if j == BRANCH + 1 else 0))
    for j in range(1, BRANCH + 1):
        edge(0, 2 * j + 1, WEIGHT + 16)
        edge(2 * j + 1, 0 if j == 1 else 2 * j - 1, WEIGHT)
    edge(2 * (BRANCH + 1), 2 * BRANCH + 1, WEIGHT)
    return np.ldexp(c, -shift)


def cost(C, tour):
    t = list(tour)
    return sum((Fraction.from_float(float(C[t[k], t[(k + 1) % len(t)]]))
                for k in range(len(t))), Fraction(0))


def main():
    # 1) the long-cycle witness: solver returns the true optimum and a proof
    C = ladder(0)
    r = qa.solve(C)
    assert r.proved, "512-city long-cycle witness must be certified"
    assert cost(C, r.tour) == Fraction(1297036692682752000), r.cost
    assert Fraction(r.lb_cert) == cost(C, r.tour)
    print("512-city long-cycle: proved, exact cost and bound")

    # 2) the verifier independently recovers the optimum from the released tour
    p = certify_result(qa, C, r)
    assert p.proved and p.cost_exact == Fraction(1297036692682752000)
    print("integer verifier: recovered the optimum independently")

    # 4) a sparse graph with a Hamiltonian tour: warm start still certifies
    Cs = np.full((6, 6), np.inf)
    for i in (0, 2, 4):
        Cs[i, i + 1] = Cs[i + 1, i] = 1.0
        Cs[i + 1, (i + 2) % 6] = 2.0
    rs = qa.solve(Cs, init_tour=[0, 1, 2, 3, 4, 5])
    assert rs.proved and rs.cost == 9.0 and cost(Cs, rs.tour) == 9
    print("sparse 6-city warm start: proved, cost 9")

    # 8th review: the certificate exit is unified.  Search-only mode must
    # not sign, and its bound must be an independently valid one.
    for shift in (0, 52):
        C = ladder(shift)
        r = qa.solve(C, exact_certify=False)
        assert not r.proved and r.certificate_source == "search_only"
        assert Fraction(r.lb_cert) <= cost(C, r.tour)
    print("search-only mode: no proof, safe bound")

    # A sparse ring with cost 2**67 makes the float LP report unbounded; the
    # exact fallback must still certify the unique tour.
    n = 5
    Cr = np.full((n, n), np.inf)
    ids = np.arange(n)
    Cr[ids, (ids + 1) % n] = 2.0 ** 67
    rr = qa.solve(Cr)
    assert rr.proved and cost(Cr, rr.tour) == Fraction(5 * 2 ** 67)
    print("sparse 2**67 ring: exact fallback proved")

    print("all exact-verifier invariants hold")


if __name__ == "__main__":
    main()
