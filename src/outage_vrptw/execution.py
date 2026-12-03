"""Visit-level schedules of a route and its execution under another schedule.

``visit_schedule`` reconstructs, in plain Python, the start time and the
elevator or stairs decision at every customer for a timing rule of
``timing.py``. Its cost equals that of the compiled kernel (checked in the
tests); it is used for route-level measures and for the planned decisions of
the causal execution.

``execute_causal`` is the execution policy of the revision and causal noise
experiments. The courier keeps the customer sequence of the plan and the
planned decisions to wait for power, but knows only the schedule the plan was
made with; the actual power state is observed on arrival. At each customer:

- if the elevator works on arrival, or the customer is not outage-affected,
  service starts at once;
- otherwise, if the plan waits for power at this customer and the planning
  schedule has a power-on epoch after the arrival and not after the window end,
  the courier waits until that epoch and then takes the elevator if power has
  actually returned, or the stairs if it has not;
- otherwise the stairs are taken at once.

Lateness and overtime are allowed and recorded, as for P0 in the main experiment.

Air-raid alerts (``alerts``, sorted disjoint intervals) halt the vehicle: travel
and service in progress pause at the start of an alert and resume at its end,
and no service starts during an alert (the start moves to the alert's end, and
the power state is observed then). Waiting for a window or for power is not
affected. Without alerts the arithmetic is exactly that of the plain execution.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .checks import INFEASIBLE, LATE_TOL
from .model import Instance
from .timing import (
    BLIND,
    EARLIEST_COMPLETION,
    EARLIEST_START,
    EFFORT_AWARE,
    EXECUTE_EARLIEST_COMPLETION,
    EXECUTE_EARLIEST_START,
    HARD_WINDOW,
)


@dataclass(frozen=True)
class Visit:
    customer: int
    arrival: float
    start: float
    completion: float
    stairs: bool  # stairs forced by an outage (counts towards F_r)
    waited_for_power: bool


def powered(instance: Instance, customer: int, t: float) -> bool:
    q = instance.group[customer]
    if q < 0:
        return True
    k = int(t // 30.0)
    if k < 0 or k >= instance.powered_slots.shape[1]:
        return True
    return bool(instance.powered_slots[q, k] == 1)


def next_epoch(instance: Instance, customer: int, after: float) -> float | None:
    """First power-on epoch of the customer's group later than ``after``."""
    q = instance.group[customer]
    for k in range(instance.n_power_on[q]):
        if instance.power_on[q, k] > after:
            return float(instance.power_on[q, k])
    return None


def departure(route, instance: Instance) -> float:
    first = route[0]
    return max(instance.params.departure, instance.earliest[first] - instance.travel[0, first])


def finish(route, visits, instance: Instance, weight: float, planning: bool):
    """Route cost (D_r + w F_r) and duration; INFEASIBLE for a planning rule out of bounds."""
    d_r = departure(route, instance)
    back = visits[-1].completion + instance.travel[route[-1], 0]
    p = instance.params
    if planning and (back > p.return_deadline or back - d_r > p.max_duration):
        return INFEASIBLE
    floors = sum(instance.floors[v.customer] for v in visits if v.stairs)
    return back - d_r + weight * floors


def visit_schedule(route, timing: int, instance: Instance, weight: float = 0.0):
    """Visits of ``route`` under a timing rule and the route cost, or (None, INFEASIBLE)."""
    if timing == EFFORT_AWARE:
        return label_schedule(route, weight, instance)
    planning = timing in (BLIND, EARLIEST_START, EARLIEST_COMPLETION, HARD_WINDOW)
    t = departure(route, instance)
    prev = 0
    visits = []
    for i in route:
        a = t + instance.travel[prev, i]
        a_hat = max(a, instance.earliest[i])
        late = a_hat > instance.latest[i]
        if late and planning:
            return None, INFEASIBLE
        base = instance.base[i]
        lift = base + instance.lift_time[i]
        stair = base + instance.stair_time[i]
        on = powered(instance, i, a_hat)
        b, stairs = a_hat, False
        if timing == BLIND:
            c = a_hat + lift
        elif timing in (EARLIEST_START, EXECUTE_EARLIEST_START):
            c, stairs = (a_hat + lift, False) if on else (a_hat + stair, True)
        elif timing in (EARLIEST_COMPLETION, EXECUTE_EARLIEST_COMPLETION):
            c, stairs = (a_hat + lift, False) if on else (a_hat + stair, True)
            if not on:
                epoch = next_epoch(instance, i, a_hat)
                if epoch is not None and epoch <= max(instance.latest[i], a_hat):
                    if epoch + lift < c:
                        b, c, stairs = epoch, epoch + lift, False
        else:  # HARD_WINDOW
            if not on:
                epoch = next_epoch(instance, i, a_hat)
                if epoch is None or epoch > instance.latest[i]:
                    return None, INFEASIBLE
                b = epoch
            c = b + lift
        visits.append(Visit(int(i), a, b, c, stairs, bool(b > a_hat)))
        t, prev = c, i
    return visits, finish(
        route, visits, instance, weight if timing == EFFORT_AWARE else 0.0, planning
    )


def label_schedule(route, weight: float, instance: Instance):
    """Proposition 2 with back-pointers: the visits of a cheapest schedule."""
    d_r = departure(route, instance)
    # A label: (completion, floors, visits so far).
    labels = [(d_r, 0.0, ())]
    prev = 0
    for i in route:
        children = []
        for t, floors, visits in labels:
            a = t + instance.travel[prev, i]
            a_hat = max(a, instance.earliest[i])
            if a_hat > instance.latest[i]:
                continue
            base = instance.base[i]
            if powered(instance, i, a_hat):
                c = a_hat + base + instance.lift_time[i]
                children.append((c, floors, (*visits, Visit(int(i), a, a_hat, c, False, False))))
                continue
            c = a_hat + base + instance.stair_time[i]
            children.append(
                (c, floors + instance.floors[i], (*visits, Visit(int(i), a, a_hat, c, True, False)))
            )
            epoch = next_epoch(instance, i, a_hat)
            if epoch is not None and epoch <= instance.latest[i]:
                c = epoch + base + instance.lift_time[i]
                children.append((c, floors, (*visits, Visit(int(i), a, epoch, c, False, True))))
        if not children:
            return None, INFEASIBLE
        children.sort(key=lambda label: (label[0], label[1]))
        labels, fewest = [], float("inf")
        for label in children:
            if label[1] < fewest - 1e-9:
                labels.append(label)
                fewest = label[1]
        prev = i
    best, best_visits = INFEASIBLE, None
    p = instance.params
    for t, floors, visits in labels:
        back = t + instance.travel[prev, 0]
        if back > p.return_deadline or back - d_r > p.max_duration:
            continue
        cost = back - d_r + weight * floors
        if cost < best:
            best, best_visits = cost, list(visits)
    return best_visits, best


def air_raid_alerts(
    rate: float,
    shift: tuple[float, float],
    duration_min: tuple[float, float],
    rng: np.random.Generator,
) -> list[tuple[float, float]]:
    """Poisson(``rate``) alerts with uniform starts in ``shift`` and uniform durations.

    Overlapping alerts are merged; the result is sorted and disjoint.
    """
    n = int(rng.poisson(rate))
    starts = rng.uniform(*shift, n)
    lengths = rng.uniform(*duration_min, n)
    merged: list[tuple[float, float]] = []
    for start, length in sorted(zip(starts.tolist(), lengths.tolist())):
        end = start + length
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def resume(t: float, alerts) -> float:
    """``t``, or the end of the alert in progress at ``t``."""
    for start, end in alerts:
        if start <= t < end:
            return end
    return t


def halted(start: float, end: float, alerts) -> float:
    """End of an activity planned on [start, end) that pauses during every alert."""
    for a_start, a_end in alerts:
        if a_end <= start:
            continue
        if a_start >= end:
            break
        pause_from = max(a_start, start)
        end += a_end - pause_from
        start = a_end
    return end


def execute_causal(
    route,
    planned_waits: set[int],
    planning: Instance,
    actual: Instance,
    alerts=(),
    visit_counts: bool = False,
) -> dict:
    """Metrics of a route executed under ``actual`` with the decisions planned on ``planning``.

    ``alerts`` halt the vehicle (see the module docstring). With ``visit_counts``
    the metrics also count the visits on stairs (``stair_visits``) and the visits
    served on stairs or late (``stairs_or_late``).
    """
    t = departure(route, planning)
    d_r = t
    prev = 0
    metrics = {
        "wait": 0.0,
        "stair_floors": 0.0,
        "late": 0.0,
        "n_late": 0,
        "waits_for_power": 0,
    }
    if visit_counts:
        metrics.update(stair_visits=0, stairs_or_late=0)
    for i in route:
        a = t + actual.travel[prev, i]
        if alerts:
            a = halted(t, a, alerts)
        a_hat = max(a, actual.earliest[i])
        metrics["wait"] += a_hat - a
        if alerts:
            a_hat = resume(a_hat, alerts)
        base = actual.base[i]
        b, stairs = a_hat, False
        if not powered(actual, i, a_hat):
            epoch = next_epoch(planning, i, a_hat) if i in planned_waits else None
            if epoch is not None and epoch <= actual.latest[i]:
                b = resume(epoch, alerts) if alerts else epoch
                metrics["waits_for_power"] += 1
                metrics["wait"] += epoch - a_hat
                stairs = not powered(actual, i, b)
            else:
                stairs = True
        lateness = b - actual.latest[i]
        late = lateness > LATE_TOL
        if late:
            metrics["late"] += lateness
            metrics["n_late"] += 1
        if visit_counts:
            metrics["stair_visits"] += int(stairs)
            metrics["stairs_or_late"] += int(stairs or late)
        if stairs:
            metrics["stair_floors"] += actual.floors[i]
            t = b + base + actual.stair_time[i]
        else:
            t = b + base + actual.lift_time[i]
        if alerts:
            t = halted(b, t, alerts)
        prev = i
    back = t + actual.travel[prev, 0]
    if alerts:
        back = halted(t, back, alerts)
    p = actual.params
    metrics["duration"] = back - d_r
    metrics["overtime_shift"] = max(0.0, back - d_r - p.max_duration)
    metrics["overtime_deadline"] = max(0.0, back - p.return_deadline)
    metrics["overtime"] = max(metrics["overtime_shift"], metrics["overtime_deadline"])
    return metrics
