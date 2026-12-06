#!/usr/bin/env python3
"""Post-mortem of the learned-selector idea (2026-10-18, Phase 24c).

The only place where a learned component could act on this pipeline is the
choice of an optimal dual vertex: it changes the reduced costs, hence |A~(Delta)|
and the shape of the k-ladder.  A predictor would be trained to pick the vertex
with the smallest |A~|.  The 2026-10-18 experiment measured |A~| at the *initial*
gap and cycle counts at *partial* rungs (k_nb = 64/128/256), found the face
nearly a point, and concluded that the lever is dead.

This script measures what that experiment did not: the cycle count of the
*rung that issues the certificate* (every arc with rc <= Delta, total <= Delta),
vertex by vertex, and asks three questions.

  Q1  Is the cost the selector would minimise a function of the vertex at all?
      For a node cycle i_0 -> i_1 -> ... -> i_0 of the contracted graph the
      total reduced cost is
          sum_t c(i_t, phi(i_{t+1})) - sum_t c(i_t, phi(i_t)),
      because the matching arcs are tight: a primal quantity that does not
      contain the duals.  Every arc of a cycle with total <= Delta has
      0 <= rc <= Delta under *every* feasible dual, so the arc filter removes
      none of them under any vertex, and the set of cycles with total <= Delta
      is the same for every vertex of the face.

  Q2  Does |A~(Delta)| move while the count does not?  That is the quantity a
      predictor would have been trained on.

  Q3  How far do the potentials move on the face?  A reduced cost shifts by
      w_k - w_i, so the range of w bounds the largest shift any arc can undergo.

Usage:
    python3 dual_face_reproducer.py             # random family, 3 seeds x 5 sizes
    python3 dual_face_reproducer.py --atsplib  # ATSPLIB, budget scaled down until the
                                        # exhaustive rung completes
    python3 dual_face_reproducer.py --sets     # compare the cycle *sets* of two
                                        # vertices arc by arc
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import numpy as np

sys.path.insert(0, os.path.join(ROOT, "solver"))

import quasipoly_atsp as qa  # noqa: E402

TOL = 1e-9
CAP = 3_000_000
TL_PER_VERTEX = 15.0
LOG = None


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    if LOG is not None:
        print(s, file=LOG, flush=True)


def dijkstra_vertex(rc, phi, root, rng=None):
    """repair_duals with a chosen root and optional random tie-breaking."""
    n = rc.shape[0]
    Dm = np.ascontiguousarray(rc[:, phi].T, dtype=float)
    Dm[~np.isfinite(Dm)] = np.inf
    np.fill_diagonal(Dm, np.inf)
    if Dm.min() < 0.0:
        Dm = np.clip(Dm, 0.0, None)
    INF = np.inf
    dist = np.full(n, INF)
    dist[root] = 0.0
    done = np.zeros(n, dtype=bool)
    for _ in range(n - 1):
        cand = np.where(done, INF, dist)
        xs = int(np.argmin(cand))
        if not np.isfinite(cand[xs]):
            break
        if rng is not None:
            ties = np.flatnonzero(cand == cand[xs])
            if ties.size > 1:
                xs = int(ties[int(rng.integers(ties.size))])
        done[xs] = True
        np.minimum(dist, dist[xs] + Dm[xs], out=dist)
    if not np.all(np.isfinite(dist)):
        return None
    w = dist - dist[0]
    dv = np.empty(n, dtype=float)
    dv[phi] = -w
    return w, dv


def accept_dual(C, fin, u_h, v_h, du, dv, phi, scale):
    """The three tests optimal_duals applies: feasible, same objective, tight tree."""
    u1 = u_h + du
    v1 = v_h + dv
    rc1 = np.where(fin, C - u1[:, None] - v1[None, :], np.inf)
    if rc1.min() < -1e-9 * scale:
        return None
    if abs(float(du.sum() + dv.sum())) >= 1e-6 * scale:
        return None
    rc1 = np.clip(rc1, 0.0, None)
    extra, max_rc = qa.build_basis_tree(rc1, phi)
    if max_rc > TOL:
        return None
    return u1, v1, rc1, extra


def prep(C):
    """One assignment solve per instance; the initial gap is the solver's own."""
    n = C.shape[0]
    fin = np.isfinite(C)
    scale = max(1.0, float(np.abs(C[fin]).max()))
    phi, u_h, v_h = qa.hungarian_with_duals(C)
    rc0 = np.clip(np.where(fin, C - u_h[:, None] - v_h[None, :], np.inf),
                  0.0, None)
    Z_AP = float(C[np.arange(n), phi].sum())
    heur = qa.karp_patching(C, phi)
    hcost = qa.tour_cost(C, heur)
    cand, ccost = qa.or_opt(C, heur)
    if ccost < hcost:
        hcost = ccost
    return dict(C=C, n=n, fin=fin, scale=scale, phi=phi, u_h=u_h, v_h=v_h,
                rc0=rc0, Z=Z_AP, budget=hcost - Z_AP)


def nb_mask_of(phi, extra, n):
    m = np.ones((n, n), dtype=bool)
    m[np.arange(n), phi] = False
    for i, j in extra:
        m[i, j] = False
    return m


def count_at(pr, rc, extra, Delta):
    """Cycles with every arc of rc <= Delta and total <= Delta (count only)."""
    n, phi = pr["n"], pr["phi"]
    invphi = np.empty(n, dtype=np.int64)
    invphi[phi] = np.arange(n)
    mask = nb_mask_of(phi, extra, n) & np.isfinite(rc) & (rc <= Delta + TOL)
    m = int(mask.sum())
    slack = 8.0 * n * np.finfo(float).eps * pr["scale"]
    G = qa.build_contracted(n, extra, invphi, rc, phi, Delta, tol=TOL)
    H = qa._return_bound(G)
    cb, _ = qa.cy_backend()
    _, cnt, _, ovf, work = cb.enumerate_cycles_cy(
        G, Delta + slack, cap=CAP, deadline=time.time() + TL_PER_VERTEX,
        use_bound=True, H=H, count_only=True)
    return m, int(cnt), bool(ovf), int(work)


N_ROOT, N_TIE = 20, 8


def vertices_of(pr, n_root=None, n_tie=None, rng=None):
    n_root = N_ROOT if n_root is None else n_root
    n_tie = N_TIE if n_tie is None else n_tie
    """S0 and the sampled vertices of the optimal face that pass the three tests."""
    n = pr["n"]
    u0, v0 = qa.optimal_duals(pr["C"], pr["phi"], hung0=(pr["u_h"], pr["v_h"]))
    w0 = u0 - pr["u_h"]
    rc0 = np.clip(np.where(pr["fin"], pr["C"] - u0[:, None] - v0[None, :], np.inf),
                  0.0, None)
    extra0, _ = qa.build_basis_tree(rc0, pr["phi"])
    verts = [("S0", w0, rc0, extra0)]
    if rng is None:
        rng = np.random.default_rng(20261018)
    for r in np.unique(rng.choice(n - 1, size=min(n_root, n - 1), replace=False) + 1):
        d = dijkstra_vertex(pr["rc0"], pr["phi"], int(r))
        if d is None:
            continue
        acc = accept_dual(pr["C"], pr["fin"], pr["u_h"], pr["v_h"],
                          d[0], d[1], pr["phi"], pr["scale"])
        if acc is not None:
            verts.append(("root", d[0], acc[2], acc[3]))
    for _ in range(n_tie):
        d = dijkstra_vertex(pr["rc0"], pr["phi"], 0, rng=rng)
        if d is None:
            continue
        acc = accept_dual(pr["C"], pr["fin"], pr["u_h"], pr["v_h"],
                          d[0], d[1], pr["phi"], pr["scale"])
        if acc is not None:
            verts.append(("tie", d[0], acc[2], acc[3]))
    return verts


def analyse(tag, C, use_prod=True):
    pr = prep(C)
    n = pr["n"]
    if pr["budget"] <= 0:
        return dict(tag=tag, n=n, Delta=0.0, skipped=True)
    note = ""
    if use_prod:
        # The budget that matters is the one of the certifying round: the shallow
        # rungs tighten the initial gap by 7-43x and at the initial gap the count
        # is in the millions.  The final budget of the production run is held
        # fixed across the vertices of one instance.
        prod = qa.solve(C)
        if prod.proved and prod.budget > 0:
            pr["budget"] = float(prod.budget)
        else:
            return dict(tag=tag, n=n, Delta=0.0, skipped=True)
    else:
        # scale the initial gap down until the exhaustive rung completes
        theta = 1.0
        extra0 = qa.build_basis_tree(pr["rc0"], pr["phi"])[0]
        while theta > 1e-9:
            _, N, ovf, _ = count_at(pr, pr["rc0"], extra0, pr["budget"] * theta)
            if not ovf and 0 < N <= 50_000:
                break
            theta *= 0.25
        pr["budget"] *= theta
        note = f" (budget x{theta:g})"
    Delta = pr["budget"]
    verts = vertices_of(pr)
    rows = [count_at(pr, rc, extra, Delta) for _, _, rc, extra in verts]
    ms = np.array([r[0] for r in rows], dtype=float)
    Ns = np.array([r[1] for r in rows], dtype=float)
    done = np.array([not r[2] for r in rows])
    w_range = max(float(w.max() - w.min()) for _, w, _, _ in verts)
    return dict(tag=tag, n=n, Delta=float(Delta), skipped=False, note=note,
                n_vert=len(rows), n_complete=int(done.sum()),
                m_min=float(ms.min()), m_max=float(ms.max()),
                N_min=float(Ns[done].min()) if done.any() else float("nan"),
                N_max=float(Ns[done].max()) if done.any() else float("nan"),
                N_S0=float(Ns[0]), N_distinct=int(len(set(Ns[done].tolist()))),
                w_range=w_range, w_over_Delta=w_range / Delta,
                all_done=bool(done.all()))


def random_instance(n, seed):
    rng = np.random.default_rng(1000 * n + seed)
    C = rng.random((n, n))
    np.fill_diagonal(C, np.inf)
    return C


HEAD = (f"{'instance':>10} {'n':>4} {'Delta':>9} {'m_min':>7} {'m_max':>7} "
        f"{'m_ratio':>7} {'N_min':>8} {'N_max':>8} {'N_ratio':>7} "
        f"{'#N':>4} {'w_rng/D':>11} {'done':>8}")


def report(r, secs=None):
    if r["skipped"]:
        P(f"{r['tag']:>10} {r['n']:>4}  no positive budget / not certified"
          + (f"  {secs:6.1f}s" if secs is not None else ""))
        return
    P(f"{r['tag']:>10} {r['n']:>4} {r['Delta']:9.4f} {r['m_min']:7.0f} "
      f"{r['m_max']:7.0f} {r['m_max'] / r['m_min']:7.3f} "
      f"{r['N_min']:8.0f} {r['N_max']:8.0f} {r['N_max'] / max(r['N_min'], 1):7.3f} "
      f"{r['N_distinct']:>4} {r['w_over_Delta']:11.4f} "
      f"{r['n_complete']:>3}/{r['n_vert']:<3}{r['note']}"
      + (f"  {secs:6.1f}s" if secs is not None else ""))


def set_check(n=200, seed=2):
    """The cycles themselves, under two vertices, as sets of contracted arcs."""
    C = random_instance(n, seed)
    pr = prep(C)
    prod = qa.solve(C)
    pr["budget"] = float(prod.budget)
    verts = vertices_of(pr)
    w_a, rc_a, extra_a = verts[0][1], verts[0][2], verts[0][3]
    far = max(verts[1:], key=lambda v: float(np.abs(v[1] - w_a).max()))
    rc_b, extra_b = far[2], far[3]
    nn = pr["n"]
    invphi = np.empty(nn, dtype=np.int64)
    invphi[pr["phi"]] = np.arange(nn)
    sets = []
    for rc, extra in ((rc_a, extra_a), (rc_b, extra_b)):
        G = qa.build_contracted(nn, extra, invphi, rc, pr["phi"], pr["budget"],
                                tol=TOL)
        slack = 8.0 * nn * np.finfo(float).eps * pr["scale"]
        cyc, costs, ovf = qa.enumerate_valid_cycles(G, pr["budget"] + slack)
        assert not ovf
        sets.append((cyc, {frozenset(c) for c in cyc}))
    (ca, sa), (cb_, sb) = sets
    shared = len(set(extra_a) & set(extra_b))
    P(f"[sets] {n=} seed={seed} Delta={pr['budget']:.5f}: S0 {len(ca)} cycles, "
      f"other vertex {len(cb_)} cycles; identical arc-sets: "
      f"{len(sa & sb)} of {len(sa | sb)}; trees share {shared} of {len(extra_a)} "
      f"arcs; max |w - w_S0| = {float(np.abs(far[1] - w_a).max()):.5f}")
    # exact exchange values of S0's cycles against their total reduced cost
    worst = 0.0
    phi = pr["phi"]
    for c in ca:
        exchange = sum(float(pr["C"][i, phi[k]]) - float(pr["C"][i, phi[i]])
                        for i, k in c)
        rc_sum = sum(float(rc_a[i, phi[k]]) for i, k in c)
        worst = max(worst, abs(exchange - rc_sum))
    P(f"[sets] max |exchange value - total reduced cost| over S0's cycles = "
      f"{worst:.2e}")
    tree_shift = max(float(rc_b[i, phi[k]]) for i, k in extra_a)
    P(f"[sets] largest reduced cost the other vertex puts on an arc of S0's "
      f"tree = {tree_shift:.5f} (Delta = {pr['budget']:.5f})")


def main():
    global TL_PER_VERTEX
    ap = argparse.ArgumentParser()
    ap.add_argument("--atsplib", action="store_true")
    ap.add_argument("--sets", action="store_true")
    ap.add_argument("--json", default=None)
    ap.add_argument("--log", default=None)
    ap.add_argument("--n-root", type=int, default=20)
    ap.add_argument("--n-tie", type=int, default=8)
    ap.add_argument("--tl", type=float, default=TL_PER_VERTEX)
    ap.add_argument("--only", nargs="*", default=None)
    global LOG
    args = ap.parse_args()
    LOG = open(args.log, "a") if args.log else None
    TL_PER_VERTEX = args.tl
    globals()["N_ROOT"], globals()["N_TIE"] = args.n_root, args.n_tie

    if args.sets:
        for n, s in ((100, 3), (200, 2), (300, 1)):
            set_check(n, s)
        return

    jobs = [(f"rnd{n}s{s}", random_instance(n, s))
            for n in (100, 200, 300, 500, 800) for s in (1, 2, 3)]
    if args.atsplib:
        import atsplib
        for fn in sorted(atsplib.available()):
            nm, C = atsplib.read_atsp(os.path.join(ROOT, "instances", fn))
            jobs.append((nm, np.asarray(C, dtype=float)))
    if args.only:
        jobs = [j for j in jobs if j[0] in set(args.only)]
    P(time.strftime("== %Y-%m-%d %H:%M:%S"), "atsplib" if args.atsplib
      else "random family")
    P(HEAD)
    out = []
    for tag, C in jobs:
        t0 = time.time()
        r = analyse(tag, C, use_prod=not args.atsplib)
        out.append(r)
        report(r, time.time() - t0)
    fin = [r for r in out if not r["skipped"]]
    if not fin:
        P("no instance analysed")
        return
    m_sp = np.array([r["m_max"] / r["m_min"] for r in fin])
    n_sp = np.array([r["N_max"] / max(r["N_min"], 1) for r in fin])
    nd = sum(1 for r in fin if r["N_distinct"] == 1)
    P(f"--- {len(fin)} instances ---")
    P(f"|A~| max/min : median {np.median(m_sp):.3f}  max {m_sp.max():.3f}  "
      f"(>= 1.5 on {int((m_sp >= 1.5).sum())} instances)")
    P(f"N   max/min : median {np.median(n_sp):.3f}  max {n_sp.max():.3f}")
    P(f"cycle count identical on every sampled vertex: {nd} of {len(fin)}")
    if args.json:
        json.dump(out, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
