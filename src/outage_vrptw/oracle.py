"""Enumeration oracles for the timing of a route, independent of ``timing.py``.

Power is constant within each half-hour slot, so on a slot the completion
b + s_i(b) is smallest at the earliest start the slot allows. Every start
schedule is therefore matched or beaten by one whose starts are all either the
earliest start a_hat or a slot boundary 30 k in (a_hat, l_i]. The oracles use
these candidates and the service time (1) directly from the slot states, not
the power-on epochs or the two-candidate rule of Propositions 1 and 2.
"""

from __future__ import annotations

import numpy as np

from .checks import INFEASIBLE
from .model import Instance, ScenarioParameters, service_arrays
from .schedules import power_on_epochs

SLOT_MIN = 30.0


def powered(instance: Instance, customer: int, t: float) -> bool:
    q = instance.group[customer]
    k = int(t // SLOT_MIN)
    if q < 0 or k < 0 or k >= instance.powered_slots.shape[1]:
        return True
    return bool(instance.powered_slots[q, k])


def service(instance: Instance, customer: int, b: float) -> tuple[float, float]:
    """Service time (1) of a start at ``b`` and the floors climbed on stairs due to an outage.

    Customers who are not outage-affected have group -1 and are always "powered".
    """
    if powered(instance, customer, b):
        return instance.base[customer] + instance.lift_time[customer], 0.0
    return instance.base[customer] + instance.stair_time[customer], float(instance.floors[customer])


def candidate_starts(instance: Instance, customer: int, a_hat: float) -> list[float]:
    """a_hat and every slot boundary in (a_hat, l_i]."""
    starts = [a_hat]
    k = int(a_hat // SLOT_MIN) + 1
    while k * SLOT_MIN <= instance.latest[customer]:
        starts.append(k * SLOT_MIN)
        k += 1
    return starts


def departure(route, instance: Instance) -> float:
    first = route[0]
    return max(instance.params.departure, instance.earliest[first] - instance.travel[0, first])


def close_route(route, completion: float, d_r: float, instance: Instance) -> float:
    back = completion + instance.travel[route[-1], 0]
    p = instance.params
    if back > p.return_deadline or back - d_r > p.max_duration:
        return INFEASIBLE
    return back - d_r


def earliest_completion(route, instance: Instance) -> float:
    """Minimum route duration D_r over all start schedules (hard windows)."""
    d_r = departure(route, instance)
    t, prev = d_r, 0
    for i in route:
        a_hat = max(t + instance.travel[prev, i], instance.earliest[i])
        if a_hat > instance.latest[i]:
            return INFEASIBLE
        t = min(b + service(instance, i, b)[0] for b in candidate_starts(instance, i, a_hat))
        prev = i
    return close_route(route, t, d_r, instance)


def earliest_start(route, instance: Instance) -> float:
    """Route duration when every service starts on arrival (the classical rule)."""
    d_r = departure(route, instance)
    t, prev = d_r, 0
    for i in route:
        a_hat = max(t + instance.travel[prev, i], instance.earliest[i])
        if a_hat > instance.latest[i]:
            return INFEASIBLE
        t = a_hat + service(instance, i, a_hat)[0]
        prev = i
    return close_route(route, t, d_r, instance)


def minimum_weighted_cost(route, weight: float, instance: Instance) -> float:
    """Minimum D_r + w F_r by complete enumeration of the candidate starts."""
    d_r = departure(route, instance)
    best = INFEASIBLE

    def extend(position: int, t: float, floors: float) -> None:
        nonlocal best
        if position == len(route):
            duration = close_route(route, t, d_r, instance)
            if duration < INFEASIBLE:
                best = min(best, duration + weight * floors)
            return
        i = route[position]
        prev = route[position - 1] if position else 0
        a_hat = max(t + instance.travel[prev, i], instance.earliest[i])
        if a_hat > instance.latest[i]:
            return
        for b in candidate_starts(instance, i, a_hat):
            duration, climbed = service(instance, i, b)
            extend(position + 1, b + duration, floors + climbed)

    extend(0, d_r, 0.0)
    return best


def enumeration_size(route, instance: Instance) -> int:
    """Upper bound on the schedules ``minimum_weighted_cost`` enumerates."""
    size = 1
    for i in route:
        size *= 1 + int(max(0.0, instance.latest[i] - instance.earliest[i]) // SLOT_MIN) + 1
    return size


def random_instance(rng: np.random.Generator, n: int, n_groups: int = 4) -> Instance:
    """Small synthetic instance with arrivals and window ends near slot boundaries.

    Floors 1-3 are frequent (there the stairs are faster than the elevator),
    window ends often fall exactly on a slot boundary, some customers have backup
    power, and the power pattern of each group switches at random slots.
    """
    p = ScenarioParameters()
    powered = np.ones((n_groups, 48), dtype=np.int64)
    for q in range(n_groups):
        state = int(rng.integers(0, 2))
        for k in range(48):
            if rng.random() < 0.25:
                state = 1 - state
            powered[q, k] = state
    power_on, n_power_on = power_on_epochs(powered)
    travel = rng.uniform(0.3, 25.0, size=(n + 1, n + 1))
    np.fill_diagonal(travel, 0.0)
    earliest = np.zeros(n + 1)
    latest = np.full(n + 1, 1e9)
    for i in range(1, n + 1):
        start = SLOT_MIN * rng.integers(18, 38)
        earliest[i] = start - rng.choice([0.0, 0.5, rng.uniform(0, SLOT_MIN)])
        width = SLOT_MIN * rng.integers(1, 9)
        latest[i] = start + width - rng.choice([0.0, 0.0, rng.uniform(0, SLOT_MIN)])
    base = np.zeros(n + 1)
    base[1:] = rng.uniform(*p.base_service_min, n)
    floor = np.where(rng.random(n) < 0.5, rng.integers(1, 4, n), rng.integers(4, 26, n))
    group_or_backup = np.where(rng.random(n) < 0.15, -1, rng.integers(0, n_groups, n))
    floors, lift_time, stair_time, group = service_arrays(floor, floor, group_or_backup, p)
    return Instance(
        n=n,
        vehicles=1,
        travel=travel,
        earliest=earliest,
        latest=latest,
        base=base,
        lift_time=lift_time,
        stair_time=stair_time,
        floors=floors,
        group=group,
        building_group=np.concatenate(([-1], group_or_backup)),
        powered_slots=powered,
        power_on=power_on,
        n_power_on=n_power_on,
        building=np.arange(-1, n),
        height=np.concatenate(([0], floor)),
        backup=np.concatenate(([False], group_or_backup < 0)),
        day="synthetic",
        version="synthetic",
        seed=-1,
        params=p,
    )
