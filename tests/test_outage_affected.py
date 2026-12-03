"""Outage-affected customers, the floors counted in F_r, the hard windows of P3, P0s and P1w."""

from dataclasses import replace

import numpy as np
import pytest
from conftest import needs_schedules
from hypothesis import given, settings
from test_timing import routes

from outage_vrptw import oracle
from outage_vrptw.checks import INFEASIBLE, ORACLE_TOL, UNSERVED_PENALTY
from outage_vrptw.experiments import scenario_instance
from outage_vrptw.model import Instance, ScenarioParameters, service_arrays
from outage_vrptw.planners import plan
from outage_vrptw.schedules import power_on_epochs
from outage_vrptw.search import solve
from outage_vrptw.timing import (
    BLIND,
    EARLIEST_COMPLETION,
    EARLIEST_START,
    EFFORT_AWARE,
    EXECUTE_EARLIEST_START,
    FLOORS,
    HARD_WINDOW,
    LATENESS,
    N_METRICS,
    evaluate_route,
)


def affected_floors(params: ScenarioParameters, height: int = 25, group: int = 0) -> list[int]:
    floor = np.arange(1, height + 1)
    _, _, _, q = service_arrays(floor, np.full(height, height), np.full(height, group), params)
    return [int(f) for f in floor if q[f] >= 0]


@pytest.mark.parametrize(("gamma", "lowest"), [(0.3, 7), (0.5, 4), (1.0, 3)])
def test_affected_iff_elevator_strictly_faster(gamma, lowest):
    params = replace(ScenarioParameters(), stair_per_floor=gamma)
    assert affected_floors(params) == list(range(lowest, 26))


def test_backup_power_and_buildings_without_elevator_are_not_affected():
    params = ScenarioParameters()
    assert affected_floors(params, group=-1) == []
    no_lift = replace(params, no_lift_max_floors=5)
    assert affected_floors(no_lift, height=5) == []
    assert affected_floors(no_lift, height=9) == list(range(4, 10))


def one_customer(floor: int, powered: bool) -> Instance:
    """One customer, window 10:00-12:00, in group 0 powered or unpowered all day."""
    p = ScenarioParameters()
    slots = np.full((1, 48), int(powered), dtype=np.int64)
    power_on, n_power_on = power_on_epochs(slots)
    floors, lift_time, stair_time, group = service_arrays(
        np.array([floor]), np.array([25]), np.array([0]), p
    )
    travel = np.array([[0.0, 10.0], [10.0, 0.0]])
    return Instance(
        n=1,
        vehicles=1,
        travel=travel,
        earliest=np.array([0.0, 600.0]),
        latest=np.array([1e9, 720.0]),
        base=np.array([0.0, 3.0]),
        lift_time=lift_time,
        stair_time=stair_time,
        floors=floors,
        group=group,
        building_group=np.array([-1, 0]),
        powered_slots=slots,
        power_on=power_on,
        n_power_on=n_power_on,
        building=np.array([-1, 0]),
        height=np.array([0, 25]),
        backup=np.array([False, False]),
        day="test",
        version="test",
        seed=-1,
        params=p,
    )


def route_floors(instance: Instance, timing: int, weight: float = 0.0) -> tuple[float, float]:
    out = np.zeros(N_METRICS)
    cost = evaluate_route(np.array([1]), 1, timing, weight, instance.timing_data(), out)
    return cost, out[FLOORS]


@pytest.mark.parametrize("timing", [EARLIEST_START, EARLIEST_COMPLETION, EFFORT_AWARE])
def test_floors_count_only_for_affected_customers_without_power(timing):
    assert route_floors(one_customer(3, powered=False), timing, 0.25)[1] == 0.0
    assert route_floors(one_customer(10, powered=False), timing, 0.25)[1] == 9.0
    assert route_floors(one_customer(10, powered=True), timing, 0.25)[1] == 0.0


def test_hard_windows_apply_only_to_affected_customers():
    assert route_floors(one_customer(3, powered=False), HARD_WINDOW)[0] < INFEASIBLE
    assert route_floors(one_customer(10, powered=False), HARD_WINDOW)[0] == INFEASIBLE
    assert route_floors(one_customer(10, powered=True), HARD_WINDOW)[0] < INFEASIBLE


def test_weighted_earliest_start_adds_the_stair_weight():
    instance = one_customer(10, powered=False)
    duration, floors = route_floors(instance, EARLIEST_START)
    assert route_floors(instance, EARLIEST_START, 0.25)[0] == duration + 0.25 * floors


@settings(max_examples=40, deadline=None, derandomize=True)
@given(routes)
def test_pessimistic_blind_plans_are_never_late(params):
    seed, length, _ = params
    rng = np.random.default_rng(seed)
    instance = oracle.random_instance(rng, length + 2)
    result = plan(instance, "P0s", iterations=3)
    assert result.executed["n_late"] == 0
    data = instance.timing_data()
    out = np.zeros(N_METRICS)
    for r in range(instance.vehicles):
        evaluate_route(result.routes[r], result.length[r], EXECUTE_EARLIEST_START, 0.0, data, out)
        assert out[LATENESS] == 0.0


@settings(max_examples=20, deadline=None, derandomize=True)
@given(routes)
def test_search_objective_matches_the_returned_plan(params):
    """Fails if the compiled search inlines another route timing than ``timing.py``."""
    seed, length, weight = params
    instance = oracle.random_instance(np.random.default_rng(seed), length + 3)
    data = instance.timing_data()
    out = np.zeros(N_METRICS)
    for timing in (BLIND, EARLIEST_START, EARLIEST_COMPLETION, HARD_WINDOW, EFFORT_AWARE):
        routes, length_, cost = solve(instance.n, 1, timing, weight, 3, 0.15, 1, data)
        expected = UNSERVED_PENALTY * length_[1]
        expected += evaluate_route(routes[0], length_[0], timing, weight, data, out)
        assert abs(cost - expected) <= ORACLE_TOL


def test_hard_window_search_serves_customers_who_are_not_affected():
    assert plan(one_customer(3, powered=False), "P3", iterations=2).unserved() == []
    assert plan(one_customer(10, powered=False), "P3", iterations=2).unserved() == [1]


@needs_schedules
def test_stair_weight_steers_the_earliest_start_search():
    instance = scenario_instance(50, "mild", 100)
    plain = plan(instance, "P1", iterations=10)
    weighted = plan(instance, "P1w", iterations=10)
    assert weighted.executed["stair_floors"] < plain.executed["stair_floors"]
    assert weighted.restarts[0].executed != plain.restarts[0].executed
