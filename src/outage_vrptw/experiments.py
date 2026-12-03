"""Jobs of the computational experiments (Section 4) and the order of their records.

Each job returns result records (metrics), plan records (routes, unserved
customers, chosen search seed) and runtime records. Runtimes are kept apart
because they are the only values that differ between runs.

Experiments:

- ``main``: the five planners and the baselines P0s and P1w, n = 50, 100, 150,
  three days, five instances each, run from the exported instances in
  ``instances/``. Plans are made on the 08:30 version of the day's schedule and
  executed on the final version; on the mild and moderate days the two versions
  coincide. The executed metrics of the plan of every search seed are kept;
- ``sens``: sensitivity on the moderate day, n = 100 (stair time gamma, buffer
  before outages, no elevator up to five floors, circuity, backup share, stair
  weight, and one outage group per building cluster);
- ``noise``: plans executed under a shifted schedule, as in the article's first
  version: P0 and P1 start on arrival, and P2 re-applies Proposition 1 with the
  shifted schedule, i.e. it knows the shifted power-on epochs (not causal);
- ``noise_causal``: the same shifted schedules with the causal execution of
  ``execution.execute_causal`` for all five planners;
- ``revision``: on the severe day, the only one whose schedule was revised
  after 08:30, plans made on the final version (look-ahead), for comparison
  with the main experiment;
- ``settings``: the stair weight and the search effort on new instances
  (seeds 200-204), to check settings chosen on the instances of the article;
- ``emergency``, ``alerts``: the plans of the main experiment (n = 100, all
  days) executed causally on the final schedule with unannounced emergency
  outages added, or with air-raid alerts that halt the vehicles; each job also
  records the undisturbed execution (level 0).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from . import design, paths
from .execution import air_raid_alerts, execute_causal, visit_schedule
from .model import Instance, ScenarioParameters, generate_instance, load_instance
from .planners import PLANNERS, STARTS_ON_ARRIVAL, PlanResult, evaluate_plan, plan
from .schedules import (
    emergency_outage,
    load_day_schedule,
    power_matrix,
    shift_schedule,
    with_pre_outage_buffer,
)
from .timing import (
    EARLIEST_COMPLETION,
    EFFORT_AWARE,
    EXECUTE_EARLIEST_COMPLETION,
    EXECUTE_EARLIEST_START,
)

EXPERIMENTS = (
    "main",
    "sens",
    "noise",
    "noise_causal",
    "revision",
    "settings",
    "emergency",
    "alerts",
)

# Executed metrics kept for the plan of each search seed in the main experiment.
SEED_FIELDS = ("duration", "stair_floors", "n_late", "late", "unserved")


@dataclass(frozen=True)
class Scale:
    """Size of the design; ``FULL`` is the article, ``QUICK`` a smoke test of the pipeline."""

    sizes: tuple[int, ...] = design.SIZES
    instances: tuple[int, ...] = tuple(design.INSTANCES)
    sensitivity_size: int = design.SENSITIVITY_SIZE
    iterations: int = design.ITERATIONS
    noise_replicates: int = design.NOISE_REPLICATES
    robustness_size: int = design.ROBUSTNESS_SIZE
    robustness_replicates: int = design.ROBUSTNESS_REPLICATES
    settings_size: int = design.SETTINGS_CHECK_SIZE


FULL = Scale()
QUICK = Scale(
    sizes=(20,),
    instances=(0,),
    sensitivity_size=20,
    iterations=5,
    noise_replicates=2,
    robustness_size=20,
    robustness_replicates=2,
    settings_size=20,
)


def instance_name(n: int, day: str, k: int) -> str:
    return f"n{n}_{day}_{k}.json"


def scenario_instance(n, day, seed, params=None, version="final") -> Instance:
    date = design.DAYS[day]
    schedule = load_day_schedule(paths.SCHEDULES, date, version)
    return generate_instance(n, schedule, seed, params, day=date, version=version)


def sensitivity_parameters(factor: str, value) -> tuple[ScenarioParameters, float | None]:
    """Scenario parameters and P2w weight of one sensitivity level."""
    p = ScenarioParameters()
    if factor == "gamma":
        return replace(p, stair_per_floor=value), None
    if factor == "buffer":
        return replace(p, pre_outage_buffer_slots=value), None
    if factor == "nolift5":
        return replace(p, no_lift_max_floors=5 if value else 0), None
    if factor == "circuity":
        return replace(p, circuity=value), None
    if factor == "backup":
        return replace(p, backup_share=value), None
    if factor == "correlated":
        return replace(p, group_per_cluster=bool(value)), None
    if factor == "weight":
        return p, value
    raise ValueError(factor)


def plan_record(key: dict, result: PlanResult, executed_routes: list[dict] | None = None) -> dict:
    """Routes of a plan with their metrics as planned and, if given, as executed."""
    m = len(result.length) - 1
    record = {
        **key,
        "search_seed": result.search_seed,
        "restart_objectives": {str(r.search_seed): r.objective for r in result.restarts},
        "routes": [route["customers"] for route in result.per_route],
        "unserved": result.unserved(),
        "route_metrics": result.per_route,
        "vehicles": m,
    }
    if executed_routes is not None:
        record["executed_route_metrics"] = executed_routes
    return record


def cpu_record(key: dict, result: PlanResult) -> dict:
    return {**key, "cpu": result.cpu}


def morning_version(final: Instance) -> Instance:
    """The same instance under the 08:30 version of its day's schedule."""
    schedule = load_day_schedule(paths.SCHEDULES, final.day, "morning")
    powered = power_matrix(schedule)
    if final.params.pre_outage_buffer_slots:
        powered = with_pre_outage_buffer(powered, final.params.pre_outage_buffer_slots)
    return final.with_power(powered)


def execute(
    result: PlanResult, planner: str, planning: Instance, actual: Instance
) -> tuple[dict, list[dict]]:
    """Totals of a plan made on ``planning`` and executed under ``actual``.

    If the two schedules coincide, the plan is executed as planned (the rule of
    ``PLANNERS``). Otherwise P0, P0s, P1 and P1w start on arrival, and P2, P2w and
    P3 follow ``execution.execute_causal``; both observe the actual power state on
    arrival.
    """
    m = planning.vehicles
    if np.array_equal(planning.powered_slots, actual.powered_slots):
        timing = PLANNERS[planner].execution_timing
        weight = result.weight if timing == EFFORT_AWARE else 0.0
        return evaluate_plan(result.routes, result.length, m, timing, actual, weight)
    if planner in STARTS_ON_ARRIVAL:
        return evaluate_plan(result.routes, result.length, m, EXECUTE_EARLIEST_START, actual)
    return causal_totals(result, planner, planning, actual)


def plan_morning_execute_final(final: Instance, planner: str, **search):
    """Plan on the 08:30 version of the schedule, execute on the final version (Section 4).

    Returns the plan, the executed totals and the executed metrics of each route.
    """
    morning = morning_version(final)
    result = plan(morning, planner, **search)
    return (result, *execute(result, planner, morning, final))


def job_main(args):
    n, day, k, planner, instances_dir, scale = args
    final = load_instance(Path(instances_dir) / instance_name(n, day, k), paths.SCHEDULES)
    morning = morning_version(final)
    result = plan(morning, planner, iterations=scale.iterations)
    executed, executed_routes = execute(result, planner, morning, final)
    key = {"exp": "main", "n": n, "day": day, "inst": k, "planner": planner}
    record = {**key, "m": final.vehicles, **executed}
    record["planned_stair_floors"] = result.executed["stair_floors"]
    record["planned_duration"] = result.executed["duration"]
    record["by_seed"] = {
        str(restart.search_seed): {
            name: value
            for name, value in execute(restart, planner, morning, final)[0].items()
            if name in SEED_FIELDS
        }
        for restart in result.restarts
    }
    m = final.vehicles
    if planner == "P0":
        smart, _ = evaluate_plan(
            result.routes, result.length, m, EXECUTE_EARLIEST_COMPLETION, final
        )
        record["smart_late"] = smart["late"]
        record["smart_n_late"] = smart["n_late"]
    if planner == "P1":
        retimed, _ = evaluate_plan(result.routes, result.length, m, EARLIEST_COMPLETION, morning)
        record["lemma_on_same_routes"] = retimed["duration"]
    return [record], [plan_record(key, result, executed_routes)], [cpu_record(key, result)]


def job_sens(args):
    factor, value, k, planner, scale = args
    params, weight = sensitivity_parameters(factor, value)
    instance = scenario_instance(
        scale.sensitivity_size, design.SENSITIVITY_DAY, design.INSTANCE_SEED_BASE + k, params
    )
    result = plan(instance, planner, weight=weight, iterations=scale.iterations)
    key = {"exp": "sens", "factor": factor, "value": value, "inst": k, "planner": planner}
    return [{**key, **result.executed}], [plan_record(key, result)], [cpu_record(key, result)]


def shifted_instances(instance: Instance, k: int, noise: int, replicates: int):
    for rep in range(replicates):
        rng = np.random.default_rng(1000 * k + rep)
        yield rep, instance.with_power(shift_schedule(instance.powered_slots, noise, rng))


def job_noise(args):
    noise, k, planner, scale = args
    instance = scenario_instance(
        scale.sensitivity_size, design.SENSITIVITY_DAY, design.INSTANCE_SEED_BASE + k
    )
    result = plan(instance, planner, iterations=scale.iterations)
    timing = EXECUTE_EARLIEST_START if planner in STARTS_ON_ARRIVAL else EXECUTE_EARLIEST_COMPLETION
    records = []
    for rep, actual in shifted_instances(instance, k, noise, scale.noise_replicates):
        totals, _ = evaluate_plan(result.routes, result.length, instance.vehicles, timing, actual)
        records.append(
            {"exp": "noise", "noise": noise, "inst": k, "rep": rep, "planner": planner, **totals}
        )
    key = {"exp": "noise", "noise": noise, "inst": k, "planner": planner}
    return records, [], [cpu_record(key, result)]


def planned_waits(result: PlanResult, planner: str, instance: Instance) -> set[int]:
    """Customers at which the plan waits for a power-on epoch."""
    timing = PLANNERS[planner].plan_timing
    waits = set()
    for route in result.per_route:
        visits, _ = visit_schedule(route["customers"], timing, instance, result.weight)
        waits.update(v.customer for v in visits if v.waited_for_power)
    return waits


def causal_totals(
    result: PlanResult,
    planner: str,
    planning: Instance,
    actual: Instance,
    waits: set[int] | None = None,
    alerts=(),
    visit_counts: bool = False,
) -> tuple[dict, list[dict]]:
    if waits is None:
        waits = planned_waits(result, planner, planning)
    totals = {
        "duration": 0.0,
        "wait": 0.0,
        "stair_floors": 0.0,
        "late": 0.0,
        "n_late": 0,
        "waits_for_power": 0,
        "overtime": 0.0,
        "overtime_shift": 0.0,
        "overtime_deadline": 0.0,
        "unserved": len(result.unserved()),
        "infeasible_routes": 0,
        "routes": len(result.per_route),
    }
    if visit_counts:
        totals.update(stair_visits=0, stairs_or_late=0)
    per_route = []
    for route in result.per_route:
        metrics = execute_causal(route["customers"], waits, planning, actual, alerts, visit_counts)
        for name, value in metrics.items():
            totals[name] += value
        per_route.append({"customers": route["customers"], **metrics})
    return totals, per_route


def job_noise_causal(args):
    noise, k, planner, scale = args
    instance = scenario_instance(
        scale.sensitivity_size, design.SENSITIVITY_DAY, design.INSTANCE_SEED_BASE + k
    )
    result = plan(instance, planner, iterations=scale.iterations)
    records = []
    for rep, actual in shifted_instances(instance, k, noise, scale.noise_replicates):
        records.append(
            {
                "exp": "noise_causal",
                "noise": noise,
                "inst": k,
                "rep": rep,
                "planner": planner,
                **causal_totals(result, planner, instance, actual)[0],
            }
        )
    key = {"exp": "noise_causal", "noise": noise, "inst": k, "planner": planner}
    return records, [], [cpu_record(key, result)]


def robustness_plan(args):
    """The main-experiment plan of one instance, its planned waits and the final schedule."""
    day, k, planner, instances_dir, scale = args
    name = instance_name(scale.robustness_size, day, k)
    final = load_instance(Path(instances_dir) / name, paths.SCHEDULES)
    morning = morning_version(final)
    result = plan(morning, planner, iterations=scale.iterations)
    return result, planned_waits(result, planner, morning), morning, final


def disrupted(result, planner, waits, morning, actual, alerts=()) -> dict:
    return causal_totals(result, planner, morning, actual, waits, alerts, visit_counts=True)[0]


def job_emergency(args):
    day, k, planner, _, scale = args
    result, waits, morning, final = robustness_plan(args)
    key = {"exp": "emergency", "day": day, "inst": k, "planner": planner}
    records = [
        {
            **key,
            "share": 0.0,
            "hours": 0,
            "rep": 0,
            **disrupted(result, planner, waits, morning, final),
        }
    ]
    for level, (share, hours) in enumerate(
        (s, h) for s in design.EMERGENCY_SHARES for h in design.EMERGENCY_HOURS
    ):
        for rep in range(scale.robustness_replicates):
            rng = np.random.default_rng(
                [design.EMERGENCY_SEED, design.DAY_ORDER.index(day), k, rep, level]
            )
            powered, hit, start = emergency_outage(
                final.powered_slots, share, hours, *design.EMERGENCY_START_SLOTS, rng
            )
            totals = disrupted(result, planner, waits, morning, final.with_power(powered))
            records.append(
                {**key, "share": share, "hours": hours, "rep": rep, "start_slot": start, **totals}
            )
    return records, [], [cpu_record(key, result)]


def job_alerts(args):
    day, k, planner, _, scale = args
    result, waits, morning, final = robustness_plan(args)
    key = {"exp": "alerts", "day": day, "inst": k, "planner": planner}
    records = [{**key, "rate": 0, "rep": 0, **disrupted(result, planner, waits, morning, final)}]
    shift = (final.params.departure, final.params.return_deadline)
    for level, rate in enumerate(design.ALERT_RATES):
        for rep in range(scale.robustness_replicates):
            rng = np.random.default_rng(
                [design.ALERT_SEED, design.DAY_ORDER.index(day), k, rep, level]
            )
            alerts = air_raid_alerts(rate, shift, design.ALERT_DURATION_MIN, rng)
            totals = disrupted(result, planner, waits, morning, final, alerts)
            records.append(
                {
                    **key,
                    "rate": rate,
                    "rep": rep,
                    "alerts": len(alerts),
                    "alert_min": sum(end - start for start, end in alerts),
                    **totals,
                }
            )
    return records, [], [cpu_record(key, result)]


def job_revision(args):
    """Look-ahead comparison: plan on the final version, as if it had been known at 08:30."""
    n, day, k, planner, instances_dir, scale = args
    final = load_instance(Path(instances_dir) / instance_name(n, day, k), paths.SCHEDULES)
    result = plan(final, planner, iterations=scale.iterations)
    key = {"exp": "revision", "n": n, "day": day, "inst": k, "planner": planner}
    record = {
        **key,
        "changed_slots": int((morning_version(final).powered_slots != final.powered_slots).sum()),
        **result.executed,
    }
    return [record], [plan_record(key, result)], [cpu_record(key, result)]


def job_settings(args):
    day, k, planner, weight, search, scale = args
    iterations, seeds = design.SETTINGS_CHECK_SEARCH[search]
    if scale != FULL:
        iterations = scale.iterations * iterations // design.ITERATIONS
    instance = scenario_instance(scale.settings_size, day, design.NEW_INSTANCE_SEED_BASE + k)
    result, executed, _ = plan_morning_execute_final(
        instance, planner, weight=weight, iterations=iterations, search_seeds=seeds
    )
    key = {
        "exp": "settings",
        "day": day,
        "inst": k,
        "planner": planner,
        "weight": result.weight,
        "search": search,
    }
    return [{**key, **executed}], [plan_record(key, result)], [cpu_record(key, result)]


def jobs(experiment: str, scale: Scale, instances_dir: Path):
    """Job arguments of an experiment, largest instances first for load balance."""
    k_all = scale.instances
    if experiment == "main":
        return [
            (n, day, k, p, str(instances_dir), scale)
            for n in sorted(scale.sizes, reverse=True)
            for day in design.DAY_ORDER
            for k in k_all
            for p in design.MAIN_PLANNERS
        ]
    if experiment == "sens":
        grid = dict(design.SENSITIVITY, correlated=design.CORRELATED_GROUPS)
        return [
            (factor, value, k, p, scale)
            for factor, (levels, planners) in grid.items()
            for value in levels
            for k in k_all
            for p in planners
        ]
    if experiment == "noise":
        return [
            (z, k, p, scale)
            for z in design.NOISE_LEVELS_MIN
            for k in k_all
            for p in design.NOISE_PLANNERS
        ]
    if experiment == "noise_causal":
        return [
            (z, k, p, scale)
            for z in design.NOISE_LEVELS_MIN
            for k in k_all
            for p in design.CAUSAL_NOISE_PLANNERS
        ]
    if experiment in ("emergency", "alerts"):
        return [
            (day, k, p, str(instances_dir), scale)
            for day in design.DAY_ORDER
            for k in k_all
            for p in design.MAIN_PLANNERS
        ]
    if experiment == "revision":
        return [
            (n, "severe", k, p, str(instances_dir), scale)
            for n in sorted(scale.sizes, reverse=True)
            for k in k_all
            for p in design.PLANNER_ORDER
        ]
    if experiment == "settings":
        weighted = [
            (day, k, p, w, "article")
            for day in design.DAY_ORDER
            for k in k_all
            for p, w in [("P1", None), ("P2", None)]
            + [("P2w", w) for w in design.SETTINGS_CHECK_WEIGHTS]
        ]
        effort = [
            (day, k, p, None, search)
            for day in design.DAY_ORDER
            for k in k_all
            for p in design.SETTINGS_CHECK_PLANNERS
            for search in design.SETTINGS_CHECK_SEARCH
            if search != "article"
        ]
        return [(*j, scale) for j in weighted + effort]
    raise ValueError(experiment)


JOBS = {
    "main": job_main,
    "sens": job_sens,
    "noise": job_noise,
    "noise_causal": job_noise_causal,
    "revision": job_revision,
    "settings": job_settings,
    "emergency": job_emergency,
    "alerts": job_alerts,
}

ORDER_FIELDS = (
    "factor",
    "value",
    "noise",
    "share",
    "hours",
    "rate",
    "n",
    "day",
    "inst",
    "rep",
    "planner",
    "weight",
    "search",
)


def sort_key(record: dict) -> tuple:
    """Order of records in the result files: by design factors, planners in article order."""
    key = []
    for name in ORDER_FIELDS:
        value = record.get(name)
        if name == "planner":
            value = design.MAIN_PLANNERS.index(value)
        elif name == "day" and value is not None:
            value = design.DAY_ORDER.index(value)
        elif name == "factor" and value is not None:
            value = [*design.SENSITIVITY, "correlated"].index(value)
        key.append((value is None, value if value is not None else 0))
    return tuple(key)
