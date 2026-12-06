#!/usr/bin/env python3
"""What the choice of dual vertex does change: the ladder in between.

dual_face_reproducer.py shows that the cycle set of the certifying rung is the same for
every vertex of the optimal face.  The vertex still decides which arcs enter the
partial rungs of the k-ladder, so the work spent before the certifying rung --
and the incumbent found on the way, hence the final budget -- may depend on it.
This runs the production solve() once per sampled vertex and records, per
instance, the spread of

    total cycles enumerated over all rungs   (r.n_cycles)
    packing nodes visited                     (r.search_nodes)
    final budget                              (r.budget)
    cost, proved                              (must not change)

Usage:  python3 ml_postmortem_ladder.py
"""
import sys

import numpy as np

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "solver"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import quasipoly_atsp as qa  # noqa: E402
import dual_face_reproducer as mp  # noqa: E402


def ladder_under(C, u, v, tl=120.0):
    orig = qa.optimal_duals
    qa.optimal_duals = lambda C_, phi_, hung0=None, verbose=False, **kw: (u, v)
    try:
        return qa.solve(C, time_limit=tl)
    finally:
        qa.optimal_duals = orig


def main():
    jobs = [(100, 1), (200, 1), (200, 2), (300, 1), (300, 3), (500, 1), (500, 3)]
    mp.P("== ladder work per vertex (production solve(), dual swapped) ==")
    mp.P(f"{'instance':>9} {'n':>4} | {'cycles: min':>11} {'med':>7} {'max':>8} "
         f"{'max/min':>7} | {'nodes: min':>10} {'med':>6} {'max':>8} {'max/min':>7} "
         f"| {'#budgets':>8} {'#costs':>6} {'#proved':>7} | verts")
    for n, s in jobs:
        C = mp.random_instance(n, s)
        pr = mp.prep(C)
        verts = mp.vertices_of(pr, n_root=12, n_tie=4)
        u_h, v_h = pr["u_h"], pr["v_h"]
        cyc, nod, bud, cost, proved = [], [], [], [], []
        for _, w, _, _ in verts:      # every vertex already passed the three tests
            dv = np.empty(n)
            dv[pr["phi"]] = -w
            r = ladder_under(C, u_h + w, v_h + dv)
            cyc.append(int(r.n_cycles))
            nod.append(int(r.search_nodes))
            bud.append(round(float(r.budget), 12))
            cost.append(float(r.cost))
            proved.append(bool(r.proved))
        cyc, nod = np.array(cyc, dtype=float), np.array(nod, dtype=float)
        mp.P(f"{'rnd%ds%d' % (n, s):>9} {n:>4} | {cyc.min():11.0f} "
             f"{np.median(cyc):7.0f} {cyc.max():8.0f} {cyc.max() / max(cyc.min(), 1):7.2f} "
             f"| {nod.min():10.0f} {np.median(nod):6.0f} {nod.max():8.0f} "
             f"{nod.max() / max(nod.min(), 1):7.2f} "
             f"| {len(set(bud)):>8} {len(set(cost)):>6} "
             f"{sum(proved):>3}/{len(proved):<3} | {len(verts)}")


if __name__ == "__main__":
    main()
