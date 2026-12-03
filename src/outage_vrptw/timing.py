"""Timing of a fixed route: service start times under the outage schedule.

Times are minutes from midnight; node 0 is the depot, nodes 1..n the customers.
Implemented equations and statements of the article:

(1) service time of customer i started at time b,
        s_i(b) = s0_i + min(alpha + eps (f_i - 1), gamma (f_i - 1))  if group q_i is powered at b,
        s_i(b) = s0_i + gamma (f_i - 1)                              otherwise,
    with ``lift_time = min(alpha + eps (f_i - 1), gamma (f_i - 1))`` and
    ``stair_time = gamma (f_i - 1)`` precomputed per customer (``model.py``).
    Customers who are not outage-affected (``model.py``: first floor, backup
    power, no elevator, or stairs at least as fast as the elevator) have group -1
    and a service time independent of power. F_r counts f_i - 1 only for
    outage-affected customers whose service starts without power.
(2) route feasibility: b_p >= max(a_p, e_i), b_p <= l_i,
    a_{p+1} = b_p + s_i(b_p) + tau_{i,i+1}, a_1 = d_r + tau_{0,i_1}; the departure
    d_r = max(T0, e_{i_1} - tau_{0,i_1}) is fixed by policy (no idle time at the
    first customer), and the route must return by T_max with duration D_r <= H.
(3) route cost D_r + w F_r; the penalty M |U| is added by the search. With a
    weight w > 0 the earliest-start rule gives the cost of planner P1w.

Proposition 1 (fixed departure): with nondecreasing cost in the completion
times, the earliest-completion schedule is optimal, and two start candidates
per customer suffice: the earliest start a_hat = max(a, e_i) and the first
power-on epoch in (a_hat, l_i]. ``EARLIEST_COMPLETION`` implements it.

Proposition 2: for w >= 0, the label procedure over Pareto labels
(completion time, floors) with the same two candidates returns a schedule of
minimum D_r + w F_r. ``EFFORT_AWARE`` implements it.

The kernels are compiled with Numba. All instance arrays are passed as one
tuple, ``Instance.timing_data()``.
"""

from __future__ import annotations

import numba as nb
import numpy as np

from .checks import DOMINANCE_TOL, INFEASIBLE, LATE_TOL

# Timing rules. Planning rules have hard windows and return INFEASIBLE when a
# window or the shift is violated; execution rules evaluate a given plan, record
# lateness and overtime, and never reject it.
BLIND = 0  # P0 planning: elevator time always (schedule ignored), earliest start
EARLIEST_START = 1  # P1: earliest start, true service times
EARLIEST_COMPLETION = 2  # P2: Proposition 1
HARD_WINDOW = 3  # P3: outage-affected customers only while powered
EXECUTE_EARLIEST_START = 4  # execution of a plan, earliest start
EXECUTE_EARLIEST_COMPLETION = 5  # execution of a plan, Proposition 1 rule
EFFORT_AWARE = 6  # P2w: Proposition 2 with stair weight w

# Entries of the metrics vector ``out`` filled by ``evaluate_route``.
WAIT = 0  # waiting for windows and for power, min
FLOORS = 1  # F_r, floors climbed on stairs because of outages
LATENESS = 2  # sum of max(0, b - l_i), execution rules only, min
POWER_WAITS = 3  # customers at which the start waits for a power-on epoch
OVERTIME = 4  # max(O_H, O_T) of the route, execution rules only, min
OVERTIME_SHIFT = 5  # O_H = max(0, D_r - H), min
OVERTIME_DEADLINE = 6  # O_T = max(0, return - T_max), min
MAX_LABELS = 7  # largest Pareto label set along the route, EFFORT_AWARE only
N_METRICS = 8


@nb.njit(cache=True)
def is_powered(group, t, powered_slots):
    """Whether the elevator of ``group`` works at time ``t`` (group -1: backup power)."""
    if group < 0:
        return True
    k = int(t // 30.0)
    if k < 0 or k >= powered_slots.shape[1]:
        return True
    return powered_slots[group, k] == 1


@nb.njit(cache=True)
def departure_time(route, data):
    travel, earliest = data[0], data[1]
    first = route[0]
    departure = earliest[first] - travel[0, first]
    if departure < data[11]:
        departure = data[11]
    return departure


@nb.njit(cache=True)
def label_route(route, length, weight, data, out):
    """Minimum D_r + w F_r of a route by the label procedure (Proposition 2).

    A label is (completion time, floors, waiting, power waits). Each label has at
    most two children per customer. Labels are kept sorted by time with strictly
    decreasing floors, so their number is at most 1 + the total floors of the
    outage-affected customers of the route; the arrays are sized by that bound
    and never truncate the front.
    """
    (
        travel,
        earliest,
        latest,
        base,
        lift_time,
        stair_time,
        floors,
        group,
        powered_slots,
        power_on,
        n_power_on,
        _,
        return_deadline,
        max_duration,
    ) = data
    for k in range(N_METRICS):
        out[k] = 0.0
    if length == 0:
        return 0.0
    capacity = 1
    for p in range(length):
        if group[route[p]] >= 0:
            capacity += int(floors[route[p]])
    time = np.empty(capacity)
    climbed = np.empty(capacity)
    waited = np.empty(capacity)
    n_waits = np.empty(capacity)
    time2 = np.empty(2 * capacity)
    climbed2 = np.empty(2 * capacity)
    waited2 = np.empty(2 * capacity)
    n_waits2 = np.empty(2 * capacity)
    n_labels = 1
    departure = departure_time(route, data)
    time[0] = departure
    climbed[0] = 0.0
    waited[0] = 0.0
    n_waits[0] = 0.0
    prev = 0
    for p in range(length):
        i = route[p]
        q = group[i]
        c2 = 0
        for k in range(n_labels):
            a = time[k] + travel[prev, i]
            a_hat = a if a > earliest[i] else earliest[i]
            if a_hat > latest[i]:
                continue
            w0 = waited[k] + a_hat - a
            if is_powered(q, a_hat, powered_slots):
                time2[c2] = a_hat + base[i] + lift_time[i]
                climbed2[c2] = climbed[k]
                waited2[c2] = w0
                n_waits2[c2] = n_waits[k]
                c2 += 1
            else:
                time2[c2] = a_hat + base[i] + stair_time[i]
                climbed2[c2] = climbed[k] + floors[i]
                waited2[c2] = w0
                n_waits2[c2] = n_waits[k]
                c2 += 1
                for kk in range(n_power_on[q]):
                    epoch = power_on[q, kk]
                    if epoch > a_hat:
                        if epoch <= latest[i]:
                            time2[c2] = epoch + base[i] + lift_time[i]
                            climbed2[c2] = climbed[k]
                            waited2[c2] = w0 + epoch - a_hat
                            n_waits2[c2] = n_waits[k] + 1.0
                            c2 += 1
                        break
        if c2 == 0:
            return INFEASIBLE
        # Insertion sort by (time, floors); stable, so ties keep generation order.
        for a1 in range(1, c2):
            kt = time2[a1]
            kf = climbed2[a1]
            kw = waited2[a1]
            kn = n_waits2[a1]
            b1 = a1 - 1
            while b1 >= 0 and (time2[b1] > kt or (time2[b1] == kt and climbed2[b1] > kf)):
                time2[b1 + 1] = time2[b1]
                climbed2[b1 + 1] = climbed2[b1]
                waited2[b1 + 1] = waited2[b1]
                n_waits2[b1 + 1] = n_waits2[b1]
                b1 -= 1
            time2[b1 + 1] = kt
            climbed2[b1 + 1] = kf
            waited2[b1 + 1] = kw
            n_waits2[b1 + 1] = kn
        n_labels = 0
        fewest = 1e18
        for j in range(c2):
            if climbed2[j] < fewest - DOMINANCE_TOL:
                time[n_labels] = time2[j]
                climbed[n_labels] = climbed2[j]
                waited[n_labels] = waited2[j]
                n_waits[n_labels] = n_waits2[j]
                n_labels += 1
                fewest = climbed2[j]
        if n_labels > out[MAX_LABELS]:
            out[MAX_LABELS] = n_labels
        prev = i
    best = INFEASIBLE
    for k in range(n_labels):
        t = time[k] + travel[prev, 0]
        if t > return_deadline or t - departure > max_duration:
            continue
        cost = t - departure + weight * climbed[k]
        if cost < best:
            best = cost
            out[WAIT] = waited[k]
            out[FLOORS] = climbed[k]
            out[POWER_WAITS] = n_waits[k]
    return best


@nb.njit(cache=True)
def evaluate_route(route, length, timing, weight, data, out):
    """Cost of ``route[:length]`` under a timing rule; INFEASIBLE if a planning rule fails.

    The cost is D_r + w F_r; ``EFFORT_AWARE`` minimizes it over the start times,
    the other rules fix the starts and add w F_r of the resulting schedule. The
    metrics of the route are written to ``out`` (see the ``out`` indices above).
    """
    if timing == EFFORT_AWARE:
        return label_route(route, length, weight, data, out)
    (
        travel,
        earliest,
        latest,
        base,
        lift_time,
        stair_time,
        floors,
        group,
        powered_slots,
        power_on,
        n_power_on,
        _,
        return_deadline,
        max_duration,
    ) = data
    for k in range(N_METRICS):
        out[k] = 0.0
    if length == 0:
        return 0.0
    departure = departure_time(route, data)
    t = departure
    prev = 0
    for p in range(length):
        i = route[p]
        a = t + travel[prev, i]
        a_hat = a if a > earliest[i] else earliest[i]
        out[WAIT] += a_hat - a
        q = group[i]
        if timing == BLIND:
            if a_hat > latest[i]:
                return INFEASIBLE
            b = a_hat
            c = b + base[i] + lift_time[i]
        elif timing == EARLIEST_START or timing == EXECUTE_EARLIEST_START:
            if a_hat > latest[i]:
                if timing == EARLIEST_START:
                    return INFEASIBLE
                out[LATENESS] += a_hat - latest[i]
            b = a_hat
            if is_powered(q, b, powered_slots):
                c = b + base[i] + lift_time[i]
            else:
                c = b + base[i] + stair_time[i]
                out[FLOORS] += floors[i]
        elif timing == EARLIEST_COMPLETION or timing == EXECUTE_EARLIEST_COMPLETION:
            if a_hat > latest[i]:
                if timing == EARLIEST_COMPLETION:
                    return INFEASIBLE
                out[LATENESS] += a_hat - latest[i]
                last_start = a_hat
            else:
                last_start = latest[i]
            b = a_hat
            if is_powered(q, a_hat, powered_slots):
                c = a_hat + base[i] + lift_time[i]
                stairs = False
            else:
                c = a_hat + base[i] + stair_time[i]
                stairs = True
                if q >= 0:
                    for k in range(n_power_on[q]):
                        epoch = power_on[q, k]
                        if epoch > a_hat and epoch <= last_start:
                            c_epoch = epoch + base[i] + lift_time[i]
                            if c_epoch < c:
                                c = c_epoch
                                b = epoch
                                stairs = False
                            # Later epochs give later completions with the same service time.
                            break
            if stairs:
                out[FLOORS] += floors[i]
            if b > a_hat:
                out[WAIT] += b - a_hat
                out[POWER_WAITS] += 1.0
        else:  # HARD_WINDOW
            if a_hat > latest[i]:
                return INFEASIBLE
            if is_powered(q, a_hat, powered_slots):
                b = a_hat
            else:
                b = INFEASIBLE
                for k in range(n_power_on[q]):
                    epoch = power_on[q, k]
                    if epoch > a_hat:
                        b = epoch
                        break
                if b > latest[i]:
                    return INFEASIBLE
                out[WAIT] += b - a_hat
                out[POWER_WAITS] += 1.0
            c = b + base[i] + lift_time[i]
        t = c
        prev = i
    t += travel[prev, 0]
    if t > return_deadline or t - departure > max_duration:
        if timing <= HARD_WINDOW:
            return INFEASIBLE
        overtime = t - return_deadline
        if t - departure - max_duration > overtime:
            overtime = t - departure - max_duration
        out[OVERTIME] = overtime
        if t - departure > max_duration:
            out[OVERTIME_SHIFT] = t - departure - max_duration
        if t > return_deadline:
            out[OVERTIME_DEADLINE] = t - return_deadline
    return t - departure + weight * out[FLOORS]


@nb.njit(cache=True)
def count_late(route, length, timing, data):
    """Customers served after their window under an execution rule.

    The lateness of customer p is the lateness of the prefix of length p minus
    that of the prefix p - 1; the return deadline does not affect lateness.
    """
    out = np.zeros(N_METRICS)
    n_late = 0
    previous = 0.0
    for p in range(1, length + 1):
        evaluate_route(route, p, timing, 0.0, data, out)
        if out[LATENESS] - previous > LATE_TOL:
            n_late += 1
        previous = out[LATENESS]
    return n_late
