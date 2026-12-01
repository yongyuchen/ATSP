"""Search for a float-summation witness: two tours whose exact costs differ,
yet whose float64 sums (and the assignment bound) coincide, so that the
solver reports proved=True with a zero search.

Family: n = 6, every off-diagonal cost is (2**52 + d_ij) * 2**-53 with thirty
distinct small integers d_ij.  Each arc costs about 0.5 and every tour about
3.0, so the ulp at the tour level is 2**-51 = 4 * 2**-53: tours that differ by
one or two units of 2**-53 collapse onto the same float.  The solver used to
compare float sums, hence declared the cheaper-looking of the two optimal.

Usage:  python scripts/hunt_ulp_witness.py [trials]
Prints the witness matrix (d), the exact optimum and the exact cost of the
tour the solver returns before the fix.  Exit code 0 always; this is a
generator, the regression itself lives in cmp/fuzz_certificate.py.
"""
import itertools
import os
import sys
import time
from fractions import Fraction

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "solver"))
import quasipoly_atsp as qa  # noqa: E402

U53 = Fraction(1, 2 ** 53)
BASE = 2 ** 52
N = 6
OFF = [(i, j) for i in range(N) for j in range(N) if i != j]
TOURS = [[0] + list(p) for p in itertools.permutations(range(1, N))]


def coef(d, tour):
    """Exact tour cost as the integer coefficient of 2**-53."""
    return sum(int(d[tour[k], tour[(k + 1) % len(tour)]])
               for k in range(len(tour)))


def make(d):
    C = np.full((N, N), np.inf)
    for (i, j) in OFF:
        C[i, j] = float(Fraction(BASE + int(d[i, j])) * U53)
    return C


def search(trials=20000, seed=20261201):
    rng = np.random.default_rng(seed)
    t0 = time.time()
    for trial in range(trials):
        d = np.zeros((N, N), dtype=int)
        for (i, j), v in zip(OFF,
                             rng.choice(np.arange(0, 60), size=30, replace=False)):
            d[i, j] = int(v)
        C = make(d)
        opt = min(coef(d, t) for t in TOURS)
        phi, _, _ = qa.hungarian_with_duals(C)
        zap_f = float(C[np.arange(N), phi].sum())
        h = qa.karp_patching(C, phi)
        h, hc = qa.or_opt(C, h)
        h = list(h)
        if hc == zap_f and coef(d, h) > opt:
            return d, phi, h, opt, hc, trial, time.time() - t0
    return None


if __name__ == "__main__":
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    hit = search(trials)
    if hit is None:
        print(f"no witness in {trials} trials")
        raise SystemExit(0)
    d, phi, h, opt, hc, trial, dt = hit
    print(f"witness at trial {trial} ({dt:.1f}s)")
    print("d = np.array([")
    for row in d:
        print("    [" + ", ".join(str(int(x)) for x in row) + "],")
    print("])")
    print("assignment      :", list(map(int, phi)))
    print("heuristic tour  :", h)
    print("exact opt coef  :", N * BASE + opt)
    print("heuristic coef  :", N * BASE + coef(d, h))
    print("float tour cost :", repr(hc))
