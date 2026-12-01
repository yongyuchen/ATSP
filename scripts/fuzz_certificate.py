"""Exact-arithmetic fuzz of the certificate contract on the published solver.

Contract under test (no tolerance whatsoever, all comparisons in Fraction):
  (A) if r.proved is True  ->  exact cost of r.tour == opt
  (B) r.lb_cert is not None ->  Fraction(r.lb_cert) <= opt
  (C) r.lb_cert is not None ->  Fraction(r.lb_cert) <= exact cost of r.tour
  (D) Fraction(r.cost) is the exact tour cost, rounded to nearest

Grids:
  - integer entries, n=5..7, default solve()
  - integer entries scaled by 2**-44 (exactly representable), n=6, default
  - integer entries, n=6, solve(search_cap=2)  (truncated-search contract)
  - ulp grids: costs of the form (2**52 + d) * 2**-53 with thirty distinct d.
    Every tour costs about 3.0, so the ulp is 2**-51 and distinct tours
    collide under float summation.  One fixed witness plus a random family;
    this is the grid that catches the 2026-12-01 six-city counterexample.
"""
import itertools
import json
import os
import sys
from fractions import Fraction

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "solver"))
import quasipoly_atsp as qa  # noqa: E402

rng = np.random.default_rng(20261130)

U53 = Fraction(1, 2 ** 53)
BASE = 2 ** 52
OFF6 = [(i, j) for i in range(6) for j in range(6) if i != j]

# Fixed witness found by searching this family (cmp/hunt_ulp_witness.py).
D_WITNESS = np.array([
    [0, 8, 5, 59, 12, 39],
    [17, 0, 56, 21, 54, 16],
    [52, 14, 0, 53, 15, 27],
    [31, 2, 4, 0, 36, 37],
    [40, 57, 19, 49, 0, 38],
    [44, 48, 20, 22, 0, 0],
])


def exact_tour_cost(C, tour):
    n = len(tour)
    return sum((Fraction(float(C[tour[i], tour[(i + 1) % n]]))
                for i in range(n)), Fraction(0))


def brute_opt(C):
    n = C.shape[0]
    best = None
    for perm in itertools.permutations(range(1, n)):
        t = (0,) + perm
        c = exact_tour_cost(C, t)
        if best is None or c < best:
            best = c
    return best


def check(n, kws, gen, tag, jobs):
    viol = []
    for seed in range(jobs):
        C = gen(seed)
        opt = brute_opt(C)
        r = qa.solve(C, **kws)
        rc = exact_tour_cost(C, r.tour)
        bad = []
        if r.cost != float(rc):
            bad.append(f"cost {r.cost!r} != nearest float of exact {float(rc)!r}")
        if r.proved and rc != opt:
            bad.append(f"PROVED but exact cost {float(rc)!r} != opt {float(opt)!r}")
        if r.lb_cert is not None and Fraction(r.lb_cert) > opt:
            bad.append(f"lb_cert {r.lb_cert!r} > opt {float(opt)!r}")
        if r.lb_cert is not None and Fraction(r.lb_cert) > rc:
            bad.append(f"lb_cert {r.lb_cert!r} > incumbent {float(rc)!r}")
        if bad:
            viol.append((seed, r, opt, rc, bad, C.tolist()))
    print(f"[{tag}] n={n} jobs={jobs} violations={len(viol)}")
    for seed, r, opt, rc, bad, C in viol[:6]:
        print(f"  seed={seed} opt={float(opt)!r} cost={r.cost!r} "
              f"proved={r.proved} lb_cert={r.lb_cert!r} nodes={r.search_nodes}")
        print("   ", "; ".join(bad))
    return viol


def gen_int(n, scale):
    def g(seed):
        C = rng.integers(0, 21, size=(n, n)).astype(float)
        np.fill_diagonal(C, 1e9)
        return C * scale
    return g


def make_ulp(d):
    C = np.full((6, 6), np.inf)
    for (i, j) in OFF6:
        C[i, j] = float(Fraction(BASE + int(d[i, j])) * U53)
    return C


def gen_ulp_random(seed):
    r = np.random.default_rng(777000 + seed)
    d = np.zeros((6, 6), dtype=int)
    for (i, j), v in zip(OFF6,
                         r.choice(np.arange(0, 60), size=30, replace=False)):
        d[i, j] = int(v)
    return make_ulp(d)


all_viol = []
all_viol += check(5, dict(), gen_int(5, 1.0), "int-default", 200)
all_viol += check(6, dict(), gen_int(6, 1.0), "int-default", 200)
all_viol += check(7, dict(), gen_int(7, 1.0), "int-default", 100)
all_viol += check(6, dict(), gen_int(6, 2.0 ** -44), "scaled2^-44-default", 200)
all_viol += check(6, dict(search_cap=2), gen_int(6, 1.0), "int-searchcap2", 200)
all_viol += check(6, dict(), lambda s: make_ulp(D_WITNESS), "ulp-fixed", 1)
all_viol += check(6, dict(), gen_ulp_random, "ulp-random", 200)
print("total violations:", len(all_viol))
json.dump([dict(seed=v[0], opt=float(v[2]), cost=v[1].cost,
                exact_cost=float(v[3]), proved=v[1].proved,
                lb_cert=v[1].lb_cert, budget=v[1].budget, Z_AP=v[1].Z_AP,
                nodes=v[1].search_nodes, bad=v[4], C=v[5])
           for v in all_viol],
          open("/home/yongyuchen/atsp/cmp/fuzz_violations.json", "w"),
          indent=1)
print("saved fuzz_violations.json")
