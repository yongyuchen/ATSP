"""Alternative contracted-cycle enumeration; not an ATSP certificate on its own.

live_cycles(n, tree, nonbasic, budget) yields simple directed cycles as tuples
of vertices without a repeated start. Tree arcs (i,j) cost zero. Non-basic
arcs (i,j,weight) are in canonical ID order. Weights and budget are exact
nonnegative integer ticks in the SAME unit; do not round float costs to use
this interface. The input tree may be any oriented forest.
"""

from dataclasses import dataclass
from heapq import heappop, heappush
from operator import index


@dataclass
class Counts:
    live_prefixes: int = 0
    distance_searches: int = 0


class DistanceLimitReached(Exception):
    """Enumeration stopped before exhaustion; no completeness claim is valid."""


def live_cycles(n, tree, nonbasic, budget, *, counts=None, max_distance_searches=None):
    n, budget = index(n), index(budget)
    if n < 1 or budget < 0:
        raise ValueError("n must be positive and budget nonnegative")
    counts = Counts() if counts is None else counts
    if max_distance_searches is not None:
        max_distance_searches = index(max_distance_searches)
        if max_distance_searches < 0:
            raise ValueError("max_distance_searches must be nonnegative")
    out = [[] for _ in range(n)]
    rev = [[] for _ in range(n)]
    pairs = set()
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i

    def add(i, j, w, aid):
        i, j, w = index(i), index(j), index(w)
        if not (0 <= i < n and 0 <= j < n) or i == j or (i, j) in pairs:
            raise ValueError(f"invalid or duplicate contracted arc {i}->{j}")
        if w < 0:
            raise ValueError("negative reduced cost")
        pairs.add((i, j))
        out[i].append((j, w, aid))
        rev[j].append((i, w, aid))
        return i, j, w

    for i, j in tree:
        i, j, _ = add(i, j, 0, -1)
        a, b = find(i), find(j)
        if a == b:
            raise ValueError("tree arcs do not form an undirected forest")
        parent[a] = b
    roots = [add(i, j, w, aid) for aid, (i, j, w) in enumerate(nonbasic)]

    def distances(root, blocked, first, left):
        """Return-to-root costs with old prefix vertices and earlier arcs excluded."""
        if max_distance_searches is not None and counts.distance_searches >= max_distance_searches:
            raise DistanceLimitReached("residual distance-search limit")
        counts.distance_searches += 1
        dist = {root: 0}
        heap = [(0, root)]
        while heap:
            cost, v = heappop(heap)
            if cost != dist[v]:
                continue
            for u, w, aid in rev[v]:
                if blocked & (1 << u) or (aid != -1 and aid <= first):
                    continue
                val = cost + w
                old = dist.get(u)
                if val <= left and (old is None or val < old):
                    dist[u] = val
                    heappush(heap, (val, u))
        return dist

    for first, (root, q, initial) in enumerate(roots):
        if initial > budget or q not in distances(root, 0, first, budget - initial):
            continue
        root_bit = 1 << root

        def choices(v, mask, spent):
            counts.live_prefixes += 1
            left = budget - spent
            d = distances(root, mask ^ root_bit, first, left)
            return iter([(j, w) for j, w, aid in out[v] if (aid == -1 or aid > first)
                         and j in d and w + d[j] <= left])

        mask = root_bit | (1 << q)
        path = [root, q]
        stack = [(mask, initial, choices(q, mask, initial))]
        while stack:
            mask, spent, edges = stack[-1]
            edge = next(edges, None)
            if edge is None:
                stack.pop()
                path.pop()
                continue
            j, w = edge
            if j == root:
                yield tuple(path)
                continue
            path.append(j)
            next_mask, next_spent = mask | (1 << j), spent + w
            stack.append((next_mask, next_spent, choices(j, next_mask, next_spent)))
