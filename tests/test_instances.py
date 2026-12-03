"""Exported instances load back bit for bit; the archived instances equal the generator.

The generator matches the archive bit for bit on the reference platform (macOS arm64). On
other platforms NumPy may round uniform draws differently in the last bit (fused
multiply-add), so the generator comparison uses a relative tolerance of 1e-12.
"""

from dataclasses import fields, replace

import numpy as np
from conftest import needs_schedules

from outage_vrptw import design, paths
from outage_vrptw.experiments import instance_name, scenario_instance
from outage_vrptw.model import ScenarioParameters, export_instance, load_instance
from outage_vrptw.planners import plan
from outage_vrptw.schedules import load_day_schedule


def assert_same(a, b, rtol=0.0):
    for f in fields(a):
        x, y = getattr(a, f.name), getattr(b, f.name)
        if isinstance(x, np.ndarray):
            assert x.dtype == y.dtype or x.dtype.kind == y.dtype.kind, f.name
            if rtol and x.dtype.kind == "f":
                assert np.allclose(x, y, rtol=rtol, atol=0.0), f.name
            else:
                assert np.array_equal(x, y), f.name
        else:
            assert x == y, f.name


@needs_schedules
def test_round_trip_is_exact(tmp_path):
    params = replace(ScenarioParameters(), no_lift_max_floors=5, pre_outage_buffer_slots=1)
    instance = scenario_instance(30, "severe", 7, params)
    schedule = load_day_schedule(paths.SCHEDULES, design.DAYS["severe"])
    export_instance(instance, tmp_path / "i.json", schedule)
    assert_same(instance, load_instance(tmp_path / "i.json", paths.SCHEDULES))


@needs_schedules
def test_archived_instance_equals_generator_and_gives_the_same_plan():
    loaded = load_instance(paths.INSTANCES / instance_name(50, "moderate", 1), paths.SCHEDULES)
    generated = scenario_instance(50, "moderate", design.INSTANCE_SEED_BASE + 1)
    assert_same(loaded, generated, rtol=1e-12)
    a = plan(loaded, "P2w", iterations=3)
    b = plan(generated, "P2w", iterations=3)
    assert np.array_equal(a.routes, b.routes) and a.executed == b.executed


@needs_schedules
def test_group_per_cluster_changes_only_groups():
    base = scenario_instance(60, "moderate", 101)
    clustered = scenario_instance(60, "moderate", 101, ScenarioParameters(group_per_cluster=True))
    assert np.array_equal(base.travel, clustered.travel)
    assert np.array_equal(base.floors, clustered.floors)
    assert np.array_equal(base.base, clustered.base)
    assert len(set(clustered.group[1:][clustered.group[1:] >= 0])) < len(
        set(base.group[1:][base.group[1:] >= 0])
    )
