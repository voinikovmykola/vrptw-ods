"""Ruin-and-recreate local search for the VRPTW with outage-dependent service times.

A plan is a route matrix ``R`` with ``m + 1`` rows: rows ``0..m-1`` are the
vehicle routes, row ``m`` is the pool of unserved customers (the set U of
objective (3)), and ``length[r]`` is the number of customers in row ``r``. The
cost of a route is given by a timing rule of ``timing.py``; the pool costs
M per customer.

Search (Section 3, search procedure): a random initial order is inserted greedily, improved by
first-improvement local search (relocation within and between routes and to or
from the pool, 2-opt* tail exchange, intra-route 2-opt), and then, in each
iteration, the customers closest to a random seed customer are removed and
reinserted, followed by the same local search. A new plan is kept only if it
is better.

The search draws its random numbers from NumPy's legacy generator inside Numba,
seeded at the start of ``solve``. Numba keeps that state per process and
separately from NumPy, so a call with the same seed is reproducible. The
article's results were computed with this stream; replacing it by
``numpy.random.Generator`` would change every plan.
"""

from __future__ import annotations

import numba as nb
import numpy as np

from .checks import INFEASIBLE, INSERTION_TOL, MOVE_TOL, UNSERVED_PENALTY
from .timing import N_METRICS, evaluate_route

# Noise added to the distances of the related removal, minutes, so that repeated
# iterations from the same seed customer remove different neighbours.
REMOVAL_NOISE_MIN = 5.0


@nb.njit(cache=True)
def row_cost(routes, length, r, m, timing, weight, data, out):
    if r == m:
        return UNSERVED_PENALTY * length[r]
    return evaluate_route(routes[r], length[r], timing, weight, data, out)


@nb.njit(cache=True)
def best_insertion(routes, length, cost, m, timing, weight, data):
    """Insert pool customers one at a time at the cheapest feasible position."""
    out = np.zeros(N_METRICS)
    buf = np.empty(routes.shape[1], dtype=np.int64)
    while True:
        best = 0.0
        best_p = -1
        best_r = -1
        best_pos = -1
        for pp in range(length[m]):
            i = routes[m, pp]
            for r in range(m):
                for pos in range(length[r] + 1):
                    ln = 0
                    for k in range(pos):
                        buf[ln] = routes[r, k]
                        ln += 1
                    buf[ln] = i
                    ln += 1
                    for k in range(pos, length[r]):
                        buf[ln] = routes[r, k]
                        ln += 1
                    new_cost = evaluate_route(buf, ln, timing, weight, data, out)
                    if new_cost >= INFEASIBLE:
                        continue
                    delta = new_cost - cost[r] - UNSERVED_PENALTY
                    if delta < best - INSERTION_TOL:
                        best = delta
                        best_p = pp
                        best_r = r
                        best_pos = pos
        if best_p < 0:
            break
        i = routes[m, best_p]
        for k in range(best_p, length[m] - 1):
            routes[m, k] = routes[m, k + 1]
        length[m] -= 1
        cost[m] = UNSERVED_PENALTY * length[m]
        for k in range(length[best_r], best_pos, -1):
            routes[best_r, k] = routes[best_r, k - 1]
        routes[best_r, best_pos] = i
        length[best_r] += 1
        cost[best_r] = evaluate_route(routes[best_r], length[best_r], timing, weight, data, out)


@nb.njit(cache=True)
def local_search(routes, length, cost, m, timing, weight, data):
    """First-improvement descent: relocation, 2-opt*, intra-route 2-opt, until no move helps."""
    out = np.zeros(N_METRICS)
    width = routes.shape[1]
    b1 = np.empty(width, dtype=np.int64)
    b2 = np.empty(width, dtype=np.int64)
    improved = True
    while improved:
        improved = False
        # Relocation of one customer, including moves to and from the pool.
        for r1 in range(m + 1):
            p = 0
            while p < length[r1]:
                i = routes[r1, p]
                l1 = 0
                for k in range(length[r1]):
                    if k != p:
                        b1[l1] = routes[r1, k]
                        l1 += 1
                if r1 == m:
                    c1 = UNSERVED_PENALTY * l1
                else:
                    c1 = evaluate_route(b1, l1, timing, weight, data, out)
                moved = False
                if c1 < INFEASIBLE:
                    for r2 in range(m + 1):
                        if r2 == r1:
                            if r1 == m:
                                continue
                            for pos in range(l1 + 1):
                                if pos == p:
                                    continue
                                ln = 0
                                for k in range(pos):
                                    b2[ln] = b1[k]
                                    ln += 1
                                b2[ln] = i
                                ln += 1
                                for k in range(pos, l1):
                                    b2[ln] = b1[k]
                                    ln += 1
                                new_cost = evaluate_route(b2, ln, timing, weight, data, out)
                                if new_cost < cost[r1] - MOVE_TOL:
                                    for k in range(ln):
                                        routes[r1, k] = b2[k]
                                    cost[r1] = new_cost
                                    moved = True
                                    break
                        elif r2 == m:
                            delta = c1 + UNSERVED_PENALTY * (length[m] + 1) - cost[r1] - cost[m]
                            if delta < -MOVE_TOL:
                                routes[m, length[m]] = i
                                length[m] += 1
                                cost[m] = UNSERVED_PENALTY * length[m]
                                for k in range(l1):
                                    routes[r1, k] = b1[k]
                                length[r1] = l1
                                cost[r1] = c1
                                moved = True
                        else:
                            for pos in range(length[r2] + 1):
                                ln = 0
                                for k in range(pos):
                                    b2[ln] = routes[r2, k]
                                    ln += 1
                                b2[ln] = i
                                ln += 1
                                for k in range(pos, length[r2]):
                                    b2[ln] = routes[r2, k]
                                    ln += 1
                                new_cost = evaluate_route(b2, ln, timing, weight, data, out)
                                if new_cost >= INFEASIBLE:
                                    continue
                                if new_cost + c1 < cost[r1] + cost[r2] - MOVE_TOL:
                                    for k in range(ln):
                                        routes[r2, k] = b2[k]
                                    length[r2] = ln
                                    cost[r2] = new_cost
                                    for k in range(l1):
                                        routes[r1, k] = b1[k]
                                    length[r1] = l1
                                    cost[r1] = c1
                                    moved = True
                                    break
                        if moved:
                            break
                if moved:
                    improved = True
                else:
                    p += 1
        # 2-opt*: exchange the tails of two routes.
        for r1 in range(m):
            for r2 in range(r1 + 1, m):
                done = False
                for a in range(length[r1] + 1):
                    for b in range(length[r2] + 1):
                        if (a == 0 and b == 0) or (a == length[r1] and b == length[r2]):
                            continue
                        l1 = 0
                        for k in range(a):
                            b1[l1] = routes[r1, k]
                            l1 += 1
                        for k in range(b, length[r2]):
                            b1[l1] = routes[r2, k]
                            l1 += 1
                        n1 = evaluate_route(b1, l1, timing, weight, data, out)
                        if n1 >= INFEASIBLE:
                            continue
                        l2 = 0
                        for k in range(b):
                            b2[l2] = routes[r2, k]
                            l2 += 1
                        for k in range(a, length[r1]):
                            b2[l2] = routes[r1, k]
                            l2 += 1
                        n2 = evaluate_route(b2, l2, timing, weight, data, out)
                        if n2 >= INFEASIBLE:
                            continue
                        if n1 + n2 < cost[r1] + cost[r2] - MOVE_TOL:
                            for k in range(l1):
                                routes[r1, k] = b1[k]
                            for k in range(l2):
                                routes[r2, k] = b2[k]
                            length[r1] = l1
                            length[r2] = l2
                            cost[r1] = n1
                            cost[r2] = n2
                            improved = True
                            done = True
                            break
                    if done:
                        break
        # Intra-route 2-opt: reverse a segment.
        for r in range(m):
            done = False
            for a in range(length[r] - 1):
                for b in range(a + 1, length[r]):
                    for k in range(length[r]):
                        b1[k] = routes[r, k]
                    lo = a
                    hi = b
                    while lo < hi:
                        tmp = b1[lo]
                        b1[lo] = b1[hi]
                        b1[hi] = tmp
                        lo += 1
                        hi -= 1
                    new_cost = evaluate_route(b1, length[r], timing, weight, data, out)
                    if new_cost < cost[r] - MOVE_TOL:
                        for k in range(length[r]):
                            routes[r, k] = b1[k]
                        cost[r] = new_cost
                        improved = True
                        done = True
                        break
                if done:
                    break


@nb.njit(cache=True)
def solve(n, m, timing, weight, iterations, ruin_share, seed, data):
    """Best plan found from search seed ``seed``: route matrix, lengths and objective (3)."""
    np.random.seed(seed)
    routes = np.zeros((m + 1, n + 2), dtype=np.int64)
    length = np.zeros(m + 1, dtype=np.int64)
    cost = np.zeros(m + 1)
    order = np.random.permutation(n) + 1
    for k in range(n):
        routes[m, k] = order[k]
    length[m] = n
    cost[m] = UNSERVED_PENALTY * n
    best_insertion(routes, length, cost, m, timing, weight, data)
    local_search(routes, length, cost, m, timing, weight, data)
    best_routes = routes.copy()
    best_length = length.copy()
    best_cost = cost.sum()
    out = np.zeros(N_METRICS)
    n_remove = max(2, int(ruin_share * n))
    travel = data[0]
    for _ in range(iterations):
        routes2 = best_routes.copy()
        length2 = best_length.copy()
        cost2 = np.zeros(m + 1)
        # Related removal: a random seed customer and its nearest neighbours.
        seed_customer = np.random.randint(1, n + 1)
        distance = np.empty(n)
        for j in range(1, n + 1):
            distance[j - 1] = (
                travel[seed_customer, j]
                + travel[j, seed_customer]
                + np.random.random() * REMOVAL_NOISE_MIN
            )
        removed = np.argsort(distance)[:n_remove] + 1
        mark = np.zeros(n + 1, dtype=np.bool_)
        for j in removed:
            mark[j] = True
        for r in range(m + 1):
            ln = 0
            for k in range(length2[r]):
                if not mark[routes2[r, k]]:
                    routes2[r, ln] = routes2[r, k]
                    ln += 1
            length2[r] = ln
        for j in removed:
            routes2[m, length2[m]] = j
            length2[m] += 1
        for r in range(m + 1):
            cost2[r] = row_cost(routes2, length2, r, m, timing, weight, data, out)
        best_insertion(routes2, length2, cost2, m, timing, weight, data)
        local_search(routes2, length2, cost2, m, timing, weight, data)
        if cost2.sum() < best_cost - MOVE_TOL:
            best_routes = routes2
            best_length = length2
            best_cost = cost2.sum()
    return best_routes, best_length, best_cost
