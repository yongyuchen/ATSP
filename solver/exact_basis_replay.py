"""Recheck one full incumbent budget using an existing assignment and basis.

    from solver import quasipoly_atsp as qa
    from atsp_basis_replay import certify_result
    p = certify_result(qa, C, qa.solve(C))

If integrating inside the solver, reuse its basis instead of rebuilding it:
``p = replay_basis(C, best_tour, phi, extra)``. ``extra`` is the list of
n-1 (original row, original column) edges from
build_basis_tree; phi[i] is a column. No floating bound, reduced cost, cycle
list, or claim of exhaustiveness from the original solver is trusted.
An infeasible basis or a work limit returns only a valid lower bound, unless
the incumbent independently attains that bound. The two limits are counts,
not seconds. Use certify(C, p.tour) as a separate fallback if desired.
"""

from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction
from operator import index

import numpy as np

from exact_certificate import Decision, _prepare_instance, _validated_candidate, certify
from exact_live_cycles import Counts, DistanceLimitReached, live_cycles


@dataclass(frozen=True)
class Replay(Decision):
    cycles_listed: int
    distance_searches: int
    packing_checks: int


def certify_result(qa, C, result) -> Decision:
    """Public 2efce07 adapter: only the candidate tour is taken from Result.

    With no reusable internal variables, this convenience entry point repeats
    the floating-point basis proposal. On a work limit it returns unproved
    rather than silently starting a new proof budget.
    """
    C, t = _validated_candidate(C, result.tour)
    if len(C) <= 4:
        return certify(C, t)
    proposal = C.astype(float, copy=True)
    np.fill_diagonal(proposal, np.inf)
    if np.isnan(proposal).any() or (proposal < 0).any():
        raise ValueError("off-diagonal costs must be nonnegative and not NaN")
    phi, hu, hv = qa.hungarian_with_duals(proposal)
    u, v = qa.optimal_duals(proposal, phi, hung0=(hu, hv))
    rc_proposal = np.maximum(0., proposal - u[:, None] - v)
    extra, _ = qa.build_basis_tree(rc_proposal, phi)
    if not all(np.isfinite(C[i, j]) for i, j in extra):
        return certify(C, t, column_prices=v)
    p = replay_basis(C, t, phi, extra)
    if not p.proved and p.reason == "basis not dual feasible":
        return certify(C, p.tour, column_prices=v)
    return p


def _one_tour(succ):
    t = []
    i = 0
    while len(t) < len(succ):
        t.append(i)
        i = succ[i]
        if i == 0:
            return tuple(t) if len(t) == len(succ) else None
    raise ArithmeticError("successor map is not a permutation")


def replay_basis(C, tour, phi, extra, *, max_distance_searches=200_000,
                 max_packing_checks=2_000_000) -> Replay:
    best, best_w, rows, den, _ = _prepare_instance(C, tour)
    n = len(rows)
    phi = tuple(map(index, phi))
    if sorted(phi) != list(range(n)):
        raise ValueError("phi must be a permutation")
    extra = [(index(i), index(j)) for i, j in extra]
    if len(extra) != n - 1:
        raise ValueError("expected n-1 extra (original row, original column) arcs")
    max_distance_searches, max_packing_checks = map(index, (max_distance_searches, max_packing_checks))
    if min(max_distance_searches, max_packing_checks) < 0:
        raise ValueError("work limits must be nonnegative")
    adj = [[] for _ in range(2*n)]
    for i, j in [*enumerate(phi), *extra]:
        if not (0 <= i < n and 0 <= j < n) or rows[i][j] is None:
            raise ValueError("basis contains an invalid or forbidden arc")
        adj[i].append((n+j, rows[i][j]))
        adj[n+j].append((i, rows[i][j]))
    prices = [None] * (2*n)
    prices[0] = 0
    todo = [0]
    while todo:
        a = todo.pop()
        for b, w in adj[a]:
            if prices[b] is None:
                prices[b] = w - prices[a]
                todo.append(b)
    if None in prices:
        raise ValueError("matching and extra arcs must span the bipartite graph")
    # A connected graph on 2n vertices with 2n-1 supplied edges is a tree.
    base = sum(prices)
    gap = best_w - base
    inv = [0]*n
    for i, j in enumerate(phi):
        inv[j] = i
    tree = {(i, inv[j]) for i, j in extra}
    weights = dict.fromkeys(tree, 0)
    nb = []
    correction = 0
    for i, row in enumerate(rows):
        min_rc = 0  # matching arc is tight
        for j, w in enumerate(row):
            if w is None:
                continue
            rc = w - prices[i] - prices[n+j]
            min_rc = min(min_rc, rc)
            k = inv[j]
            if k != i and 0 <= rc < gap and (i, k) not in tree:
                nb.append((i, k, rc))
                weights[i, k] = rc
        correction += min_rc

    counts = Counts()
    cycles = []
    checks = 0

    def finish(proved, lower, reason):
        return Replay(best, Fraction(best_w, den), Fraction(lower, den),
                      proved, reason, len(cycles), counts.distance_searches, checks)

    if correction < 0:
        lower = max(0, base + correction)  # row-wise projection to a feasible dual
        return finish(best_w == lower, lower, "projected dual equality" if best_w == lower
                      else "basis not dual feasible")
    if gap == 0:
        return finish(True, best_w, "exact basis equality")
    alt = _one_tour(phi)
    if alt is not None:
        best, best_w = alt, base
        return finish(True, base, "assignment is a tour")

    labels = [-1]*n
    groups = 0
    for i in range(n):
        if labels[i] != -1:
            continue
        j = i
        while labels[j] == -1:
            labels[j] = groups
            j = phi[j]
        groups += 1
    full_cover = (1 << groups) - 1
    nb.sort(key=lambda e: (e[2], e[0], e[1]))
    try:
        for t in live_cycles(n, tree, nb, gap-1, counts=counts,
                             max_distance_searches=max_distance_searches):
            w = sum(weights[a, b] for a, b in zip(t, t[1:] + t[:1]))
            mask = sum(1 << i for i in t)
            cover = 0
            for i in t:
                cover |= 1 << labels[i]
            cycles.append((w, mask, cover, t))
    except DistanceLimitReached:
        return finish(False, base, "residual distance-search limit")

    cycles.sort(key=lambda c: c[0])
    covering = [[] for _ in range(groups)]
    for idx, (_, _, cover, _) in enumerate(cycles):
        while cover:
            bit = cover & -cover
            covering[bit.bit_length()-1].append(idx)
            cover ^= bit

    # Each packing occurs once in increasing cycle index. Coverage is a
    # necessary condition only; explicitly test the composed permutation.
    stack = [(0, 0, 0, 0, ())]
    while stack:
        start, used, covered, spent, chosen = stack.pop()
        if spent >= gap:
            continue
        missing = full_cover & ~covered
        if not missing:
            succ = list(phi)
            for idx in chosen:
                t = cycles[idx][3]
                for a, b in zip(t, t[1:] + t[:1]):
                    succ[a] = phi[b]
            candidate = _one_tour(succ)
            if candidate is not None:
                actual = sum(rows[a][b] for a, b in zip(candidate, candidate[1:] + candidate[:1]))
                if actual != base + spent:
                    raise ArithmeticError("packing cost does not equal exact tour cost")
                best, best_w, gap = candidate, actual, spent
                if not gap:
                    return finish(True, best_w, "exact basis equality")
                continue  # nonnegative additions cannot improve this tour
        possible = True
        while missing:
            bit = missing & -missing
            hits = covering[bit.bit_length()-1]
            pos = bisect_left(hits, start)
            if pos == len(hits) or spent + cycles[hits[pos]][0] >= gap:
                possible = False
                break
            missing ^= bit
        if not possible:
            continue
        for idx in range(start, len(cycles)):
            if checks == max_packing_checks:
                return finish(False, base, "packing-check limit")
            checks += 1
            w, mask, cover, _ = cycles[idx]
            if spent + w >= gap:
                break
            if not used & mask:
                stack.append((idx+1, used | mask, covered | cover, spent+w, (*chosen, idx)))
    return finish(True, best_w, "exact full-budget packing exhausted")
