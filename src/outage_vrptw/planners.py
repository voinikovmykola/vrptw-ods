"""The planners of the article and the evaluation of their plans.

| Article | Planning rule | Executed with |
|---|---|---|
| P0 schedule-blind | elevator time everywhere, earliest start | earliest start, true times |
| P0s pessimistic schedule-blind | no power all day, earliest start | earliest start, true times |
| P1 earliest-start | earliest start, true times | the same rule |
| P1w weighted earliest-start | earliest start, objective D + w F, w = 0.25 | the same rule |
| P2 earliest-completion | Proposition 1 | the same rule |
| P2w effort-aware | Proposition 2, w = 0.25 min per floor | the same rule |
| P3 hard-window | outage-affected customers only while powered | the same rule |

P0 and P0s ignore the schedule; their plans are executed by a courier who meets
the outages as they come: lateness and overtime are allowed and recorded. P0s
plans with the stair time for every outage-affected customer, so it is never
late, only slower. The other planners know the schedule, and their plans are
feasible as made. P1w separates the effect of the stair weight in the objective
from the exact timing of Proposition 2.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

import numpy as np

from . import design
from .checks import (
    INFEASIBLE,
    INFEASIBLE_PLAN_PENALTY,
    OBJECTIVE_TOL,
    UNSERVED_PENALTY,
    CheckError,
)
from .model import Instance
from .search import solve
from .timing import (
    BLIND,
    EARLIEST_COMPLETION,
    EARLIEST_START,
    EFFORT_AWARE,
    EXECUTE_EARLIEST_COMPLETION,
    EXECUTE_EARLIEST_START,
    FLOORS,
    HARD_WINDOW,
    LATENESS,
    MAX_LABELS,
    N_METRICS,
    OVERTIME,
    OVERTIME_DEADLINE,
    OVERTIME_SHIFT,
    POWER_WAITS,
    WAIT,
    count_late,
    evaluate_route,
)


@dataclass(frozen=True)
class Planner:
    plan_timing: int
    weight: float
    execution_timing: int
    assumes_no_power: bool = False  # plans as if every group were unpowered all day


PLANNERS = {
    "P0": Planner(BLIND, 0.0, EXECUTE_EARLIEST_START),
    "P0s": Planner(EARLIEST_START, 0.0, EXECUTE_EARLIEST_START, assumes_no_power=True),
    "P1": Planner(EARLIEST_START, 0.0, EARLIEST_START),
    "P1w": Planner(EARLIEST_START, 0.25, EARLIEST_START),
    "P2": Planner(EARLIEST_COMPLETION, 0.0, EARLIEST_COMPLETION),
    "P2w": Planner(EFFORT_AWARE, 0.25, EFFORT_AWARE),
    "P3": Planner(HARD_WINDOW, 0.0, HARD_WINDOW),
}

# Planners whose couriers start every service on arrival when the schedule differs.
STARTS_ON_ARRIVAL = ("P0", "P0s", "P1", "P1w")

EXECUTION_RULES = (EXECUTE_EARLIEST_START, EXECUTE_EARLIEST_COMPLETION, EFFORT_AWARE)


def evaluate_plan(
    routes: np.ndarray, length: np.ndarray, m: int, timing: int, instance: Instance, weight=0.0
) -> tuple[dict, list[dict]]:
    """Totals of a plan under a timing rule, and the metrics of each nonempty route.

    ``duration`` is the sum of D_r (the stair weight is removed from the label
    cost), ``stair_floors`` the sum of F_r. Routes that a planning rule rejects
    are counted in ``infeasible_routes`` and left out of the other totals.
    """
    data = instance.timing_data()
    out = np.zeros(N_METRICS)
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
        "unserved": int(length[m]),
        "infeasible_routes": 0,
        "routes": 0,
    }
    per_route = []
    for r in range(m):
        if length[r] == 0:
            continue
        totals["routes"] += 1
        cost = evaluate_route(routes[r], length[r], timing, weight, data, out)
        customers = [int(i) for i in routes[r, : length[r]]]
        if cost >= INFEASIBLE:
            totals["infeasible_routes"] += 1
            per_route.append({"customers": customers, "feasible": False})
            continue
        duration = cost - weight * out[FLOORS]
        n_late = count_late(routes[r], length[r], timing, data) if timing in EXECUTION_RULES else 0
        totals["duration"] += duration
        totals["wait"] += out[WAIT]
        totals["stair_floors"] += out[FLOORS]
        totals["late"] += out[LATENESS]
        totals["waits_for_power"] += int(out[POWER_WAITS])
        totals["overtime"] += out[OVERTIME]
        totals["overtime_shift"] += out[OVERTIME_SHIFT]
        totals["overtime_deadline"] += out[OVERTIME_DEADLINE]
        totals["n_late"] += n_late
        per_route.append(
            {
                "customers": customers,
                "feasible": True,
                "duration": duration,
                "stair_floors": out[FLOORS],
                "late": out[LATENESS],
                "n_late": n_late,
                "overtime_shift": out[OVERTIME_SHIFT],
                "overtime_deadline": out[OVERTIME_DEADLINE],
                "max_labels": int(out[MAX_LABELS]),
            }
        )
    return totals, per_route


def plan_objective(totals: dict, weight: float) -> float:
    """Objective (3) of a plan, used to pick the best of the restarts."""
    return (
        totals["duration"]
        + weight * totals["stair_floors"]
        + UNSERVED_PENALTY * totals["unserved"]
        + (INFEASIBLE_PLAN_PENALTY if totals["infeasible_routes"] else 0)
    )


@dataclass
class PlanResult:
    routes: np.ndarray
    length: np.ndarray
    search_seed: int
    weight: float
    objective: float  # objective (3) under the planning rule
    executed: dict
    per_route: list[dict]
    cpu: float
    restarts: list[PlanResult] = field(default_factory=list)  # one per search seed

    def unserved(self) -> list[int]:
        m = len(self.length) - 1
        return sorted(int(i) for i in self.routes[m, : self.length[m]])


def plan(
    instance: Instance,
    name: str,
    weight: float | None = None,
    iterations: int = design.ITERATIONS,
    search_seeds: tuple[int, ...] = design.SEARCH_SEEDS,
) -> PlanResult:
    """Plan with planner ``name`` and evaluate the plan as executed on ``instance``.

    ``weight`` overrides the stair weight of P2w. The best of the restarts by
    objective (3) under the planning rule is kept; ties keep the first seed.
    Every restart is kept in ``restarts``.
    """
    planner = PLANNERS[name]
    w = planner.weight if weight is None or name != "P2w" else weight
    planning = instance.without_power() if planner.assumes_no_power else instance
    data = planning.timing_data()
    m = instance.vehicles
    execution_weight = w if planner.execution_timing == EFFORT_AWARE else 0.0
    start = time.time()
    restarts = []
    for seed in search_seeds:
        routes, length, search_cost = solve(
            instance.n, m, planner.plan_timing, w, iterations, design.RUIN_SHARE, seed, data
        )
        totals, _ = evaluate_plan(routes, length, m, planner.plan_timing, planning, w)
        objective = plan_objective(totals, w)
        if abs(objective - search_cost) > OBJECTIVE_TOL * max(1.0, objective):
            raise CheckError(
                f"{name}, seed {seed}: the search reports {search_cost}, the plan costs "
                f"{objective}; the compiled search is out of date with timing.py"
            )
        executed, per_route = evaluate_plan(
            routes, length, m, planner.execution_timing, instance, execution_weight
        )
        restarts.append(PlanResult(routes, length, seed, w, objective, executed, per_route, 0.0))
    best = min(restarts, key=lambda r: r.objective)
    return replace(best, cpu=time.time() - start, restarts=restarts)
