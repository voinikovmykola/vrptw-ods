"""Propositions 1 and 2 against the enumeration oracles, and the Python schedules."""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from outage_vrptw import oracle
from outage_vrptw.checks import INFEASIBLE, ORACLE_TOL
from outage_vrptw.execution import execute_causal, visit_schedule
from outage_vrptw.timing import (
    BLIND,
    EARLIEST_COMPLETION,
    EARLIEST_START,
    EFFORT_AWARE,
    EXECUTE_EARLIEST_COMPLETION,
    EXECUTE_EARLIEST_START,
    FLOORS,
    HARD_WINDOW,
    LATENESS,
    N_METRICS,
    evaluate_route,
)

routes = st.tuples(
    st.integers(0, 2**32 - 1), st.integers(2, 4), st.sampled_from([0.0, 0.1, 0.25, 0.5, 1.0])
)


def same(a, b):
    if a >= INFEASIBLE or b >= INFEASIBLE:
        return a >= INFEASIBLE and b >= INFEASIBLE
    return abs(a - b) <= ORACLE_TOL


def case(seed, length):
    rng = np.random.default_rng(seed)
    instance = oracle.random_instance(rng, length)
    route = rng.permutation(np.arange(1, length + 1)).astype(np.int64)
    return instance, route


@settings(max_examples=400, deadline=None, derandomize=True)
@given(routes)
def test_earliest_completion_matches_oracle(params):
    seed, length, _ = params
    instance, route = case(seed, length)
    out = np.zeros(N_METRICS)
    cost = evaluate_route(route, length, EARLIEST_COMPLETION, 0.0, instance.timing_data(), out)
    assert same(cost, oracle.earliest_completion(route, instance))


@settings(max_examples=400, deadline=None, derandomize=True)
@given(routes)
def test_label_procedure_matches_enumeration(params):
    seed, length, weight = params
    instance, route = case(seed, length)
    out = np.zeros(N_METRICS)
    data = instance.timing_data()
    cost = evaluate_route(route, length, EFFORT_AWARE, weight, data, out)
    assert same(cost, oracle.minimum_weighted_cost(route, weight, instance))
    if weight == 0.0:
        assert same(cost, evaluate_route(route, length, EARLIEST_COMPLETION, 0.0, data, out))


@settings(max_examples=300, deadline=None, derandomize=True)
@given(routes)
def test_earliest_start_is_never_better(params):
    seed, length, _ = params
    instance, route = case(seed, length)
    out = np.zeros(N_METRICS)
    es = evaluate_route(route, length, EARLIEST_START, 0.0, instance.timing_data(), out)
    assert es >= oracle.earliest_completion(route, instance) - ORACLE_TOL


@settings(max_examples=300, deadline=None, derandomize=True)
@given(routes)
def test_visit_schedule_reproduces_kernels(params):
    seed, length, weight = params
    instance, route = case(seed, length)
    out = np.zeros(N_METRICS)
    data = instance.timing_data()
    for timing in (BLIND, EARLIEST_START, EARLIEST_COMPLETION, HARD_WINDOW, EFFORT_AWARE):
        w = weight if timing == EFFORT_AWARE else 0.0
        _, cost = visit_schedule(route, timing, instance, w)
        assert same(cost, evaluate_route(route, length, timing, w, data, out))


@settings(max_examples=300, deadline=None, derandomize=True)
@given(routes)
def test_causal_execution_on_the_planning_schedule_is_the_plan(params):
    seed, length, _ = params
    instance, route = case(seed, length)
    data = instance.timing_data()
    out = np.zeros(N_METRICS)
    for plan_timing, execution_timing in (
        (EARLIEST_START, EXECUTE_EARLIEST_START),
        (EARLIEST_COMPLETION, EXECUTE_EARLIEST_COMPLETION),
    ):
        visits, _ = visit_schedule(route, plan_timing, instance)
        waits = {v.customer for v in visits if v.waited_for_power} if visits else set()
        executed = execute_causal(route, waits, instance, instance)
        cost = evaluate_route(route, length, execution_timing, 0.0, data, out)
        if visits is not None:
            assert abs(executed["duration"] - cost) <= ORACLE_TOL
            assert executed["stair_floors"] == out[FLOORS]
            assert abs(executed["late"] - out[LATENESS]) <= ORACLE_TOL


def test_stairs_faster_than_elevator_on_low_floors():
    """Floors 2-3: waiting for power never helps, because lift_time = min(lift, stairs)."""
    rng = np.random.default_rng(0)
    instance = oracle.random_instance(rng, 4)
    low = instance.floors[1:] <= 2
    assert np.all(instance.lift_time[1:][low] == instance.stair_time[1:][low])
