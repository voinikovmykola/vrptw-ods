"""Emergency outages and air-raid alerts of the robustness experiments."""

import numpy as np
import pytest
from test_outage_affected import one_customer

from outage_vrptw.checks import ORACLE_TOL
from outage_vrptw.execution import air_raid_alerts, execute_causal, halted, resume
from outage_vrptw.schedules import emergency_outage


def test_emergency_outage_hits_the_share_of_groups_for_its_duration():
    power = np.ones((60, 48), dtype=np.int64)
    out, hit, start = emergency_outage(power, 0.25, 2, 18, 36, np.random.default_rng(7))
    assert len(hit) == 15 == len(set(hit.tolist()))
    assert 18 <= start <= 36
    assert np.all(out[hit, start : start + 4] == 0)
    untouched = np.ones_like(out, dtype=bool)
    untouched[np.ix_(hit, range(start, start + 4))] = False
    assert np.array_equal(out[untouched], power[untouched])
    assert power.min() == 1  # the input is not modified


def test_emergency_outage_is_deterministic_and_cut_at_midnight():
    power = np.ones((60, 48), dtype=np.int64)
    a = emergency_outage(power, 0.5, 4, 18, 36, np.random.default_rng(3))
    b = emergency_outage(power, 0.5, 4, 18, 36, np.random.default_rng(3))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[2] == b[2]
    late, hit, _ = emergency_outage(power, 0.5, 4, 46, 46, np.random.default_rng(3))
    assert late.shape == power.shape
    assert (late == 0).sum() == 2 * len(hit)


def test_alerts_are_sorted_disjoint_and_reproducible():
    for seed in range(50):
        alerts = air_raid_alerts(2, (510.0, 1320.0), (30.0, 120.0), np.random.default_rng(seed))
        again = air_raid_alerts(2, (510.0, 1320.0), (30.0, 120.0), np.random.default_rng(seed))
        assert alerts == again
        for (_, e1), (s2, _) in zip(alerts, alerts[1:]):
            assert e1 < s2
        for start, end in alerts:
            assert 510.0 <= start <= 1320.0 and 30.0 <= end - start


@pytest.mark.parametrize(
    ("start", "end", "alerts", "expected"),
    [
        (0.0, 10.0, [], 10.0),
        (0.0, 10.0, [(20.0, 30.0)], 10.0),  # after the activity
        (10.0, 20.0, [(0.0, 10.0)], 20.0),  # ended when the activity starts
        (0.0, 10.0, [(5.0, 15.0)], 20.0),  # pauses at 5, resumes at 15
        (6.0, 10.0, [(5.0, 15.0)], 19.0),  # starts during the alert
        (0.0, 10.0, [(2.0, 4.0), (6.0, 9.0)], 15.0),  # two pauses
        (0.0, 10.0, [(5.0, 8.0), (11.0, 12.0)], 14.0),  # the delay reaches a later alert
    ],
)
def test_halted_activity(start, end, alerts, expected):
    assert halted(start, end, alerts) == expected


def test_resume():
    assert resume(7.0, [(5.0, 15.0)]) == 15.0
    assert resume(15.0, [(5.0, 15.0)]) == 15.0
    assert resume(4.0, [(5.0, 15.0)]) == 4.0


def test_alert_during_travel_delays_the_route_by_its_overlap():
    instance = one_customer(10, powered=True)  # departs 09:50, arrives 10:00
    calm = execute_causal([1], set(), instance, instance)
    alert = execute_causal([1], set(), instance, instance, alerts=[(595.0, 625.0)])
    assert abs(alert["duration"] - calm["duration"] - 30.0) <= ORACLE_TOL
    assert execute_causal([1], set(), instance, instance, alerts=()) == calm


def test_no_service_starts_during_an_alert():
    instance = one_customer(10, powered=True)
    late = execute_causal([1], set(), instance, instance, alerts=[(599.0, 730.0)])
    assert late["n_late"] == 1 and abs(late["late"] - 10.0 - 1.0) <= ORACLE_TOL
