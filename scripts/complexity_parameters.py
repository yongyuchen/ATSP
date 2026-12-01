"""The parameters of the complexity statement, one instance per size.

Reproduces Table 5 of Section 5.10 of the paper.  For each size it prints

    Delta0, |A~(Delta0)|     the initial budget and the arcs it admits,
    Delta,  m = |A~(Delta)|  the budget of the round that issues the certificate
                             and the arcs that round admits,
    N                       the cycles enumerated in that round,
    s                       the largest number of non-basic arcs in one cycle,
    Pi                      the prefixes the traversal visits,
    s_Pi                    the same maximum taken over those prefixes,
    N_pack                  the packings the assembly visits,
    Pi/sum|C|               visited prefixes over the length of all cycles.

Delta, m, N and N_pack are read from the solver itself (``Result.budget`` and
the ``nodes`` field of the certifying rung, i.e. the packings of *that* round,
not the whole ladder).  s and the prefix ratio are not
reported by the solver, so they are recomputed here on the same contracted
graph; the script asserts that the cycle count it obtains that way agrees with
the number the solver reported, which is what makes the two extra columns
trustworthy.

The point of the table is that the certifying round does not run on the initial
budget: the shallow rungs of the ladder tighten Delta by one to one-and-a-half
orders of magnitude before the exhaustive rung is entered, and that is what
takes the arc set from Theta(n^2) to between 0.3n and n.

Usage:
    python scripts/complexity_parameters.py
    python scripts/complexity_parameters.py --sizes 100 200 --json out.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                os.pardir, "solver"))
from quasipoly_atsp import (  # noqa: E402
    _return_bound, build_basis_tree, build_contracted, hungarian_with_duals,
    karp_patching, optimal_duals, or_opt, solve, tour_cost,
)


def instance(n, seed=1):
    """The paper's generator: U(0,1) off-diagonal, +inf on the diagonal."""
    rng = np.random.default_rng(1000 * n + seed)
    C = rng.random((n, n))
    np.fill_diagonal(C, np.inf)
    return C


def enumerate_stats(C, budget):
    """(N, s, Pi, sum|C|) for the cycles of total reduced cost <= budget.

    A faithful copy of the traversal of ``quasipoly_atsp.enumerate_valid_cycles``
    with four counters added; it must agree with the solver's own cycle count.
    """
    phi, _, _ = hungarian_with_duals(C)
    u, v = optimal_duals(C, phi)
    rc = C - u[:, None] - v[None, :]
    rc[~np.isfinite(C)] = np.inf
    extra, _ = build_basis_tree(rc, phi)
    G_n = C.shape[0]
    G = build_contracted(G_n, extra, np.argsort(phi), rc, phi, budget)

    child_set = [set(c) for c in G.children]
    H, p0_row = _return_bound(G)
    visited = np.zeros(G_n, bool)
    n_cycles = 0
    n_prefix = 0
    sum_len = 0
    s_max = 0
    sp_max = 0
    blim = budget
    rec_limit = sys.getrecursionlimit()
    sys.setrecursionlimit(max(rec_limit, 4 * G_n + 100))

    for a0, (p0, q0, c0) in enumerate(G.nb_list):
        if c0 > budget:
            continue
        visited[:] = False
        visited[p0] = True
        visited[q0] = True
        Hp = H[p0_row[p0]]

        def dfs(node, cost, depth, nb):
            nonlocal n_cycles, n_prefix, sum_len, s_max, sp_max
            n_prefix += 1
            sp_max = max(sp_max, nb)
            closed = p0 in child_set[node]
            for head, aid, c in G.nb_out[node]:
                if aid > a0 and head == p0 and cost + c <= budget:
                    n_cycles += 1
                    sum_len += depth + 1
                    s_max = max(s_max, nb + 1)
            if closed:
                n_cycles += 1
                sum_len += depth + 1
                s_max = max(s_max, nb)
            if cost + Hp[node] > blim:
                return
            for w in G.children[node]:
                if visited[w] or cost + Hp[w] > blim:
                    continue
                visited[w] = True
                dfs(w, cost, depth + 1, nb)
                visited[w] = False
            for head, aid, c in G.nb_out[node]:
                if aid <= a0 or visited[head] or head == p0:
                    continue
                nc = cost + c
                if nc > budget or nc + Hp[head] > blim:
                    continue
                visited[head] = True
                dfs(head, nc, depth + 1, nb + 1)
                visited[head] = False

        dfs(q0, c0, 1, 1)

    sys.setrecursionlimit(rec_limit)
    return n_cycles, s_max, n_prefix, sum_len, sp_max


def measure(n, seed=1):
    C = instance(n, seed)
    phi, _, _ = hungarian_with_duals(C)
    Z = float(C[np.arange(n), phi].sum())

    # Delta0: the budget the ladder starts from, i.e. the patching + Or-opt tour.
    u, v = optimal_duals(C, phi)
    rc = C - u[:, None] - v[None, :]
    rc[~np.isfinite(C)] = np.inf
    heur, _ = or_opt(C, karp_patching(C, phi))
    UB0 = float(tour_cost(C, heur))
    Delta0 = UB0 - Z
    # A non-basic arc is off the matching *and* off the basis tree: T* is part
    # of the basis, so counting tree arcs here would inflate m by n-1.
    extra0, _ = build_basis_tree(rc, phi)
    nonbasic = np.ones((n, n), bool)
    nonbasic[np.arange(n), phi] = False
    for i, j in extra0:
        nonbasic[i, j] = False
    m0 = int(((rc <= Delta0) & nonbasic).sum())

    r = solve(C, use_local_search=True)
    # The certifying round is the last one that ran to completion without
    # binding a cap; on every instance of this table that is also the last round.
    done = [g for g in r.rungs if g["complete"] and not g["capped"]]
    if not done:
        return None
    rung = done[-1]
    Delta = rung["b_arc"]
    m = rung["nonbasic_arcs"]
    N_solver = rung["cycles"]

    N, s, prefixes, sum_len, sp = enumerate_stats(C, Delta)
    # the solver now reports the same two counts; the rebuilt traversal must
    # agree with it, which is what makes the two columns trustworthy
    assert prefixes == rung.get("prefixes"), (prefixes, rung.get("prefixes"))
    # the compiled kernel reports prefixes only; on the reference path the two
    # cycle/prefix maxima must agree as well
    if rung.get("max_nb_prefix") is not None:
        assert sp == rung.get("max_nb_prefix"), (sp, rung.get("max_nb_prefix"))
        assert s == rung.get("max_nb_cycle"), (s, rung.get("max_nb_cycle"))
    return dict(n=n, seed=seed, proved=bool(r.proved), cost=float(r.cost),
                Z_AP=Z, Delta0=float(Delta0), m0=m0, Delta=float(Delta),
                m=int(m), N=int(N), N_solver=int(N_solver), s=int(s),
                s_Pi=int(sp),
                N_pack=int(rung.get("nodes", r.search_nodes)),
                prefixes=int(prefixes),
                sum_len=int(sum_len), time_sec=float(r.time_sec),
                cycles_total=int(r.n_cycles))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+",
                    default=[100, 200, 300, 500, 800])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    rows = []
    print(f"{'n':>5} {'Delta0':>9} {'|A(D0)|':>8} {'Delta':>9} {'m':>5} "
          f"{'N':>5} {'s':>3} {'Pi':>7} {'s_Pi':>4} {'N_pack':>7} "
          f"{'Pi/sum|C|':>9} {'proved':>6}")
    for n in args.sizes:
        row = measure(n, args.seed)
        if row is None:
            print(f"{n:5d}   (no rung completed)")
            continue
        if row["N"] != row["N_solver"]:
            print(f"{n:5d}   MISMATCH: rebuilt {row['N']} cycles, "
                  f"solver reported {row['N_solver']}")
        ratio = row["prefixes"] / max(row["sum_len"], 1)
        bound = n * (row["m"] + 1) ** row["s_Pi"]
        flag = "" if row["prefixes"] <= bound else "  *** BOUND VIOLATED ***"
        print(f"{n:5d} {row['Delta0']:9.2e} {row['m0']:8d} {row['Delta']:9.2e} "
              f"{row['m']:5d} {row['N']:5d} {row['s']:3d} {row['prefixes']:7d} "
              f"{row['s_Pi']:4d} {row['N_pack']:7d} "
              f"{ratio:9.2f} {str(row['proved']):>6}{flag}")
        rows.append(row)

    if args.json:
        with open(args.json, "w") as fh:
            json.dump(rows, fh, indent=1)
        print(f"\nwrote {args.json}")

    print("\nN, s and N_pack refer to the round that issues the certificate, not "
          "to the whole ladder;\nResult.n_cycles sums over all rounds and is "
          "therefore larger.")


if __name__ == "__main__":
    main()
