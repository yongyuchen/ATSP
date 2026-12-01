"""Proposition 10: a family on which the search is factorial.

    c[2i-1, 2i] = c[2i, 2i-1] = 0,   all other off-diagonal entries 1,   n even

The pairs form an assignment of cost 0, so Z_AP = 0; a Hamiltonian tour cannot
use both arcs of a pair, hence costs at least one unit per pair, and

    1 -> 2 -> 4 -> 3 -> 6 -> 5 -> ... -> n -> (n-1) -> 1

attains n/2.  So Delta = n/2 >= 1, every non-matching arc passes the reduced-cost
filter, the contracted graph contains the complete digraph on n/2 nodes, and the
number of valid cycles is at least (n/2 - 1)!.

This is the negative half of Section 5.10: the quasi-polynomial guarantee of
Bell and Frieze is not inherited, and the reason is not an artifact of the
implementation -- the object set defined by a bound on total reduced cost can be
factorial, whereas the set defined by a bound on non-basic cardinality cannot.

Reproduces the numbers quoted in the paper:

    n = 8, 12    certified,  292 / 73 818 cycles
    n = 16       the per-round cap of 2e5 binds, proved = False, tour optimal
    n = 20, 24   the cap binds as well

The reference optimum for n <= 16 comes from the exact Held-Karp DP.

Usage:
    python scripts/adversarial_family.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                os.pardir, "solver"))
from quasipoly_atsp import (  # noqa: E402
    build_basis_tree, build_contracted, held_karp, hungarian_with_duals,
    karp_patching, optimal_duals, or_opt, solve, tour_cost,
)


def family(n):
    C = np.ones((n, n))
    np.fill_diagonal(C, 0.0)
    for i in range(0, n, 2):
        C[i, i + 1] = 0.0
        C[i + 1, i] = 0.0
    np.fill_diagonal(C, np.inf)
    return C


def main():
    print(f"{'n':>4} {'Zap':>5} {'UB':>5} {'Delta':>6} {'|A(D)|':>7} "
          f"{'n^2-3n+1':>8} {'cycles':>9} {'nodes':>9} {'proved':>7} "
          f"{'ovf':>6} {'opt?':>5}")
    for n in (8, 10, 12, 16, 20, 24):
        C = family(n)
        phi, _, _ = hungarian_with_duals(C)
        u, v = optimal_duals(C, phi)
        rc = C - u[:, None] - v[None, :]
        rc[~np.isfinite(C)] = np.inf
        Z = float(C[np.arange(n), phi].sum())
        heur, _ = or_opt(C, karp_patching(C, phi))
        UB = float(tour_cost(C, heur))
        D = UB - Z
        extra, _ = build_basis_tree(rc, phi)
        G = build_contracted(n, extra, np.argsort(phi), rc, phi, D)
        r = solve(C, use_local_search=True)
        # The largest enumeration of the ladder: on the sizes where the cap binds
        # this is the capped round, and the rounds after it are the fallbacks that
        # k is narrowed to, which understate the true size of the object set.
        cycles = max((g["cycles"] for g in r.rungs), default=r.n_cycles)
        opt = held_karp(C)[0] if n <= 16 else None
        ok = "n/a" if opt is None else ("yes" if abs(r.cost - opt) < 1e-9 else "NO")
        print(f"{n:4d} {Z:5.1f} {UB:5.1f} {D:6.1f} {len(G.nb_list):7d} "
              f"{n * n - 3 * n + 1:8d} {cycles:9d} {r.search_nodes:9d} "
              f"{str(r.proved):>7} {str(r.overflow):>6} {ok:>5}")
    print("\nn^2-3n+1 counts the non-basic arcs, i.e. the n^2-2n non-matching "
          "arcs minus the\nn-1 tree arcs; the two columns agreeing means the "
          "reduced-cost test retains every\nnon-matching arc, tree arcs "
          "included, and the enumeration faces a digraph on the n matching arcs "
          "whose only\nmissing arcs join the two arcs of the same pair.")


if __name__ == "__main__":
    main()
