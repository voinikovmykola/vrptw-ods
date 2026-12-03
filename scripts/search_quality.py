"""Quality of the search against exhaustive enumeration on small instances.

    python scripts/search_quality.py [--quick]

Single-vehicle instances with ``design.SEARCH_QUALITY_SIZE`` customers are
generated like the main ones (generator seeds 300 + k, the three scenario days,
final schedules). For each instance and stair weight w in
``design.SEARCH_QUALITY_WEIGHTS`` the exact optimum of objective (3),
D + w F + M |U|, is found by enumerating every ordered subset of the customers
with exact route timing (Proposition 1 for w = 0, the label procedure of
Proposition 2 for w > 0). It is compared with the plan of P2 (w = 0) or P2w
(w > 0) found with the search budget of the article (``design.ITERATIONS``
iterations, search seeds ``design.SEARCH_SEEDS``).

Writes ``search_quality.json``: per instance the optimum, the heuristic value,
the customers served by each and the gap 100 (heuristic / optimum - 1); and per
weight the number of instances solved to optimality, the number in which the
search served fewer customers than the optimum, the mean and largest gap of
objective (3), and the mean and largest gap of D + w F over the instances in
which both serve the same number of customers.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations, permutations

import numpy as np

from outage_vrptw import design, paths
from outage_vrptw.checks import INFEASIBLE, ORACLE_TOL, UNSERVED_PENALTY
from outage_vrptw.experiments import scenario_instance
from outage_vrptw.planners import PLANNERS, plan
from outage_vrptw.timing import N_METRICS, evaluate_route


def planner_for(weight: float) -> str:
    return "P2w" if weight > 0 else "P2"


def exact_optimum(instance, weight: float) -> tuple[float, int]:
    """Minimum of D + w F + M |U| over all routes of the single vehicle, and customers served."""
    timing = PLANNERS[planner_for(weight)].plan_timing
    data = instance.timing_data()
    out = np.zeros(N_METRICS)
    customers = range(1, instance.n + 1)
    best, served = UNSERVED_PENALTY * instance.n, 0
    for size in range(1, instance.n + 1):
        penalty = UNSERVED_PENALTY * (instance.n - size)
        for subset in combinations(customers, size):
            for order in permutations(subset):
                route = np.array(order, dtype=np.int64)
                cost = evaluate_route(route, size, timing, weight, data, out)
                if cost < INFEASIBLE and cost + penalty < best:
                    best, served = cost + penalty, size
    return best, served


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    size = 5 if args.quick else design.SEARCH_QUALITY_SIZE
    indices = range(2) if args.quick else design.SEARCH_QUALITY_INSTANCES
    runs = []
    for day in design.DAY_ORDER:
        for k in indices:
            seed = design.SEARCH_QUALITY_SEED_BASE + k
            instance = scenario_instance(size, day, seed)
            if instance.vehicles != 1:
                raise ValueError("search quality instances must have a single vehicle")
            for weight in design.SEARCH_QUALITY_WEIGHTS:
                optimum, served = exact_optimum(instance, weight)
                result = plan(instance, planner_for(weight), weight=weight)
                heuristic = result.objective
                if heuristic < optimum - ORACLE_TOL:
                    raise RuntimeError(f"{day} seed {seed}: the search beat the enumeration")
                gap = 100.0 * (heuristic / optimum - 1.0)
                served_by_search = instance.n - len(result.unserved())
                missed = UNSERVED_PENALTY * (instance.n - served)
                runs.append(
                    {
                        "day": day,
                        "seed": seed,
                        "weight": weight,
                        "optimum": optimum,
                        "heuristic": heuristic,
                        "gap_pct": gap,
                        "served": served,
                        "served_by_search": served_by_search,
                        "route_gap_pct": 100.0 * ((heuristic - missed) / (optimum - missed) - 1.0)
                        if served_by_search == served
                        else None,
                        "optimal": bool(heuristic <= optimum + ORACLE_TOL),
                    }
                )
                print(f"{day} seed {seed} w={weight}: gap {gap:.3f}%", flush=True)
    summary = {}
    for weight in design.SEARCH_QUALITY_WEIGHTS:
        rows = [r for r in runs if r["weight"] == weight]
        gaps = [r["gap_pct"] for r in rows]
        route_gaps = [r["route_gap_pct"] for r in rows if r["route_gap_pct"] is not None]
        summary[str(weight)] = {
            "instances": len(rows),
            "optimal_n": sum(r["optimal"] for r in rows),
            "fewer_served_n": sum(r["served_by_search"] < r["served"] for r in rows),
            "optimum_with_unserved_n": sum(r["served"] < size for r in rows),
            "gap_mean_pct": float(np.mean(gaps)),
            "gap_max_pct": float(np.max(gaps)),
            "same_served_n": len(route_gaps),
            "route_gap_mean_pct": float(np.mean(route_gaps)),
            "route_gap_max_pct": float(np.max(route_gaps)),
        }
    report = {
        "customers": size,
        "vehicles": 1,
        "iterations": design.ITERATIONS,
        "search_seeds": list(design.SEARCH_SEEDS),
        "schedule_version": "final",
        "summary": summary,
        "runs": runs,
    }
    paths.RESULTS.mkdir(parents=True, exist_ok=True)
    (paths.RESULTS / "search_quality.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
