"""Verify an ATSP incumbent independently of the floating-point tour finder.

    r = solve(C)
    proof = certify(C, r.tour)  # or pass column_prices=v from the existing AP

Use proof.tour, proof.cost_exact, proof.proved and proof.lb_exact together.
For an existing binary64 lower-bound field, use proof.lb_cert, not float(lb_exact).
This is a separate exact search, not a validation of the original DFS trace.
"""

from dataclasses import dataclass
from fractions import Fraction
import math
from numbers import Integral
from operator import index
import sys

import numpy as np


@dataclass(frozen=True)
class Decision:
    tour: tuple[int, ...]
    cost_exact: Fraction
    lb_exact: Fraction
    proved: bool
    reason: str

    @property
    def lb_cert(self) -> float:
        """Round toward minus infinity, including at the binary64 extremes."""
        try:
            f = float(self.lb_exact)
        except OverflowError:
            return sys.float_info.max if self.lb_exact > 0 else -math.inf
        if Fraction.from_float(f) > self.lb_exact:
            return math.nextafter(f, -math.inf)
        return f


@dataclass(frozen=True)
class Certificate(Decision):
    arc_checks: int


def _ratio(x):
    return (int(x), 1) if isinstance(x, Integral) else float(x).as_integer_ratio()


def _ticks(x, den):
    a, d = _ratio(x)
    return a * (den // d)


def _numeric_array(x, name):
    if not isinstance(x, np.ndarray) or x.dtype.kind not in "iuf":
        raise TypeError(f"{name} must be a NumPy integer or binary floating-point array")
    if np.ma.isMaskedArray(x):
        raise TypeError(f"{name}: masked arrays are not supported; encode missing arcs as +inf")
    if x.dtype.kind == "f" and x.dtype.itemsize > 8:
        raise TypeError(f"{name}: extended-precision floats are not supported")
    return np.asarray(x)


def _validated_candidate(C, tour):
    C = _numeric_array(C, "C")
    if C.ndim != 2 or C.shape[0] != C.shape[1] or len(C) < 2:
        raise ValueError("C must be square with at least two cities")
    n = len(C)
    best = tuple(index(i) for i in tour)
    if sorted(best) != list(range(n)):
        raise ValueError("tour must contain each city exactly once, without a repeated start")
    for i, j in zip(best, best[1:] + best[:1]):
        if not np.isfinite(C[i, j]):
            raise ValueError(f"incumbent uses forbidden arc {i}->{j}")
    return C, best


def _prepare_instance(C, tour, column_prices=None):
    C, best = _validated_candidate(C, tour)
    n = len(C)
    if column_prices is not None:
        column_prices = _numeric_array(column_prices, "column_prices")
        if column_prices.shape != (n,) or not np.isfinite(column_prices).all():
            raise ValueError("column_prices must have one finite value per column")

    # All denominators are powers of two. Use Python integers, not int64.
    den = 1 if column_prices is None else max(_ratio(x)[1] for x in column_prices)
    for i, row in enumerate(C):
        finite = np.isfinite(row)
        invalid = np.isnan(row) | (row < 0)
        invalid[i] = False
        if invalid.any():
            raise ValueError(f"invalid off-diagonal cost in row {i}")
        if C.dtype.kind == "f":
            finite[i] = False
            den = max(den, max((_ratio(x)[1] for x in row[finite]), default=1))
    rows = [[None if i == j or x == math.inf else _ticks(x, den)
             for j, x in enumerate(row)] for i, row in enumerate(C)]
    best_w = sum(rows[i][j] for i, j in zip(best, best[1:] + best[:1]))
    prices = None if column_prices is None else [_ticks(x, den) for x in column_prices]
    return best, best_w, rows, den, prices


def certify(C: np.ndarray, tour, *, column_prices: np.ndarray | None = None,
            max_arc_checks: int = 100_000) -> Certificate:
    """Prove or improve a Hamiltonian tour of a nonnegative cost matrix.

    The entries of C are interpreted exactly as stored. +inf forbids an arc;
    diagonal entries are ignored. Supply the actual matrix used by the solver
    and do not mutate inputs during verification.
    Any finite column prices are safe: row prices are rebuilt exactly. Without
    them we start with the column minima. ``max_arc_checks`` caps search, not
    the quadratic dual construction, sorting the eligible arcs, or wall time.
    Zero checks disables search. A capped search never promotes an unverified bound.
    """
    checks_limit = index(max_arc_checks)
    if checks_limit < 0:
        raise ValueError("max_arc_checks must be nonnegative")
    best, best_w, rows, den, v = _prepare_instance(C, tour, column_prices)
    n = len(rows)
    if v is None:
        v = [min(row[j] for row in rows if row[j] is not None) for j in range(n)]
    lower = sum(v)
    for row in rows:
        ui = min(w - v[j] for j, w in enumerate(row) if w is not None)
        lower += ui
        for j, w in enumerate(row):
            if w is not None:
                row[j] = w - ui - v[j]

    gap = best_w - lower
    checks = 0

    def result(proved, reason):
        cost = lower + gap
        # Nonnegative original costs also give a valid lower bound of zero.
        bound = cost if proved else max(0, lower)
        return Certificate(best, Fraction(cost, den), Fraction(bound, den),
                           proved, reason, checks)

    if gap == 0:
        return result(True, "dual equality")
    if best_w == 0:
        return result(True, "nonnegative costs")
    if checks_limit == 0:
        return result(False, "arc-check limit")

    back = [row[0] for row in rows]
    graph = [sorted((w, j) for j, w in enumerate(row)
                    if j != 0 and w is not None and w < gap) for row in rows]
    del rows
    full = (1 << n) - 1
    path = [0]
    stack = [(1, 0, iter(graph[0]))]  # visited mask, prefix slack, outgoing arcs
    seen = {}
    while stack:
        mask, prefix, edges = stack[-1]
        edge = next(edges, None)
        if edge is None:
            stack.pop()
            path.pop()
            continue
        if checks == checks_limit:
            return result(False, "arc-check limit")
        checks += 1
        w, j = edge
        slack = prefix + w
        if slack >= gap:  # Sorted edges, nonnegative slacks; only strict improvements matter.
            stack.pop()
            path.pop()
            continue
        bit = 1 << j
        if mask & bit:
            continue
        next_mask = mask | bit
        if next_mask == full:
            if back[j] is not None and slack + back[j] < gap:
                gap = slack + back[j]
                best = (*path, j)
                if gap == 0:
                    return result(True, "dual equality")
                if lower + gap == 0:
                    return result(True, "nonnegative costs")
            continue
        # Identical visited set and endpoint give identical possible suffixes.
        key = (next_mask, j)
        previous = seen.get(key)
        if previous is not None and previous <= slack:
            continue
        seen[key] = slack
        path.append(j)
        stack.append((next_mask, slack, iter(graph[j])))

    return result(True, "exact search exhausted")
