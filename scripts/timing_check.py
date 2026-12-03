"""Check the route timing of Propositions 1 and 2 against enumeration oracles.

    python scripts/timing_check.py [--quick]

Three sets of routes (seeded, see SEED):

1. scenario: random routes of 2-8 customers from the instances with n = 50 of the
   three days (final schedules), 400 per instance;
2. synthetic: random small instances from ``oracle.random_instance`` (floors 1-3,
   fractional arrivals, window ends on slot boundaries, backup power);
3. long: routes of 10-30 customers, sorted by window opening, from the n = 150
   instances, for the size of the label fronts.

For sets 1 and 2 the earliest-completion rule (Proposition 1) is compared with
the oracle that tries every slot boundary, the label procedure with w = 0 with
Proposition 1, and the label procedure with w in {0.1, 0.25, 0.5, 1} with the
complete enumeration of all slot-boundary starts on routes of 2-4 customers.
Writes ``timing_check.json`` and exits with status 1 on any mismatch.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from outage_vrptw import design, oracle, paths
from outage_vrptw.checks import INFEASIBLE, ORACLE_TOL
from outage_vrptw.experiments import scenario_instance
from outage_vrptw.timing import (
    EARLIEST_COMPLETION,
    EARLIEST_START,
    EFFORT_AWARE,
    MAX_LABELS,
    N_METRICS,
    evaluate_route,
)

SEED = 20261127
WEIGHTS = (0.1, 0.25, 0.5, 1.0)
MAX_ENUMERATION = 50_000


def feasible(cost: float) -> bool:
    return cost < INFEASIBLE


def same(a: float, b: float) -> bool:
    return feasible(a) == feasible(b) and (not feasible(a) or abs(a - b) <= ORACLE_TOL)


def check_routes(instances, rng, routes_per_instance, counts):
    out = np.zeros(N_METRICS)
    for instance in instances:
        data = instance.timing_data()
        for _ in range(routes_per_instance):
            length = int(rng.integers(2, min(8, instance.n) + 1))
            route = rng.choice(np.arange(1, instance.n + 1), size=length, replace=False)
            route = route.astype(np.int64)
            optimum = oracle.earliest_completion(route, instance)
            counts["n_routes"] += 1
            if not feasible(optimum):
                continue
            counts["n_feasible"] += 1
            ec = evaluate_route(route, length, EARLIEST_COMPLETION, 0.0, data, out)
            es = evaluate_route(route, length, EARLIEST_START, 0.0, data, out)
            labels0 = evaluate_route(route, length, EFFORT_AWARE, 0.0, data, out)
            counts["n_mismatch"] += not same(ec, optimum)
            counts["n_es_worse"] += bool((not feasible(es)) or es > optimum + ORACLE_TOL)
            counts["n_label_w0_mismatch"] += not same(labels0, ec)
            short = route[: int(rng.integers(2, 5))]
            if oracle.enumeration_size(short, instance) > MAX_ENUMERATION:
                continue
            for w in WEIGHTS:
                brute = oracle.minimum_weighted_cost(short, w, instance)
                labels = evaluate_route(short, len(short), EFFORT_AWARE, w, data, out)
                counts["n_label_checks"] += 1
                counts["n_dp_mismatch"] += not same(labels, brute)
                counts["max_labels"] = max(counts["max_labels"], int(out[MAX_LABELS]))


def long_route_fronts(instances, rng, routes_per_instance, counts):
    out = np.zeros(N_METRICS)
    for instance in instances:
        data = instance.timing_data()
        for _ in range(routes_per_instance):
            length = int(rng.integers(10, 31))
            route = rng.choice(np.arange(1, instance.n + 1), size=length, replace=False)
            route = route[np.argsort(instance.earliest[route], kind="stable")].astype(np.int64)
            evaluate_route(route, length, EFFORT_AWARE, 0.25, data, out)
            counts["long_routes"] += 1
            counts["max_labels_long"] = max(counts["max_labels_long"], int(out[MAX_LABELS]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    rng = np.random.default_rng(SEED)
    per_instance = 20 if args.quick else 400
    seeds = [design.INSTANCE_SEED_BASE + k for k in (range(1) if args.quick else design.INSTANCES)]

    results = {}
    scenario = [scenario_instance(50, day, s) for day in design.DAY_ORDER for s in seeds]
    synthetic = [oracle.random_instance(rng, 4) for _ in range(30 if args.quick else 1500)]
    for name, instances, per in (
        ("scenario", scenario, per_instance),
        ("synthetic", synthetic, 4),
    ):
        counts = dict.fromkeys(
            (
                "n_routes",
                "n_feasible",
                "n_es_worse",
                "n_mismatch",
                "n_label_w0_mismatch",
                "n_label_checks",
                "n_dp_mismatch",
                "max_labels",
            ),
            0,
        )
        check_routes(instances, rng, per, counts)
        results[name] = counts
        print(name, counts, flush=True)

    fronts = {"long_routes": 0, "max_labels_long": 0}
    long_route_fronts(
        [scenario_instance(150, day, s) for day in design.DAY_ORDER for s in seeds],
        rng,
        10 if args.quick else 200,
        fronts,
    )
    print("long", fronts)
    total = {key: sum(r[key] for r in results.values()) for key in results["scenario"]}
    total["max_labels"] = max(r["max_labels"] for r in results.values())
    report = {
        "seed": SEED,
        "weights": list(WEIGHTS),
        "scenario": results["scenario"],
        "synthetic": results["synthetic"],
        "long_routes": fronts,
        "total": total,
    }
    paths.RESULTS.mkdir(parents=True, exist_ok=True)
    (paths.RESULTS / "timing_check.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    bad = total["n_mismatch"] + total["n_label_w0_mismatch"] + total["n_dp_mismatch"]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
