"""Table 2, the numbers of the article and the supplementary summaries.

    python scripts/analyze.py

Reads the result files of ``run_experiments.py`` and ``timing_check.py`` in
``$OUTAGE_VRPTW_RESULTS`` (default results/) and writes there:

- ``numbers.json``: every number of the article under the placeholder key of the
  manuscript (manuscript/EDITLOG.md, section 4), plus confidence intervals and
  test details under ``details``;
- ``table1.csv``, ``table1.md``: Table 2 of the article, main results (n = 100,
  means over five instances; the file name is kept for compatibility;
  with ``--quick`` the reduced design);
- ``summary_by_day_size.csv``: means per day, size and planner (all nine cells);
- ``robustness.csv``: means per level and planner of the emergency and alert
  experiments (Table 3);
- ``route_measures.json``: route-level F_r, stair deliveries, same-building visits.

It also reads ``search_quality.json`` (``search_quality.py``) if present.

Conventions (EDITLOG section 4): relative differences are ratios of totals over
the stated instances; shares are means of per-instance shares; values are as
executed on the final schedule of the day.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from outage_vrptw import design, paths
from outage_vrptw.experiments import FULL, QUICK, instance_name, morning_version
from outage_vrptw.planners import PLANNERS
from outage_vrptw.schedules import mean_outage_hours, power_matrix
from outage_vrptw.stats import block_bootstrap_pct, pooled_pct, wilcoxon_test

SHIFT_SLOTS = range(17, 44)  # 08:30-22:00
DELIVERY_SLOTS = range(18, 42)  # 09:00-21:00
H_MIN = 540.0


def read(experiment: str, name: str = "runs") -> list[dict]:
    path = paths.RESULTS / experiment / f"{name}.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


def pct_reduction(x, y) -> float | None:
    pct = pooled_pct(x, y)
    return None if pct is None else -pct


class Main:
    """Main-experiment records indexed by instance (n, day, k) and planner."""

    def __init__(self, runs, plans, cpu):
        self.by = {(r["n"], r["day"], r["inst"], r["planner"]): r for r in runs}
        self.plans = {(r["n"], r["day"], r["inst"], r["planner"]): r for r in plans}
        self.cpu = cpu
        self.keys = sorted(
            {k[:3] for k in self.by},
            key=lambda k: (k[0], design.DAY_ORDER.index(k[1]), k[2]),
        )

    def col(self, planner, field, select=lambda k: True):
        return [self.by[(*k, planner)][field] for k in self.keys if select(k)]

    def blocks(self, select=lambda k: True):
        """Bootstrap block of each instance: its generator seed 100 + k.

        The seed is shared by the three sizes (the same cluster centres) and the
        three days (the same customers), so the nine instances of a seed form a block.
        """
        return [k[2] for k in self.keys if select(k)]

    def share(self, planner, field, day):
        keys = [k for k in self.keys if k[1] == day]
        return float(np.mean([100 * self.by[(*k, planner)][field] / k[0] for k in keys]))


def table1(main: Main, size: int) -> dict:
    numbers = {}
    for day in design.DAY_ORDER:
        for p in design.MAIN_PLANNERS:
            rows = [main.by[(*k, p)] for k in main.keys if k[:2] == (size, day)]
            if not rows:
                continue
            numbers[f"t1_{day}_{p}_dur"] = float(np.mean([r["duration"] for r in rows])) / 60
            numbers[f"t1_{day}_{p}_floors"] = float(np.mean([r["stair_floors"] for r in rows]))
            numbers[f"t1_{day}_{p}_late"] = float(np.mean([r["n_late"] for r in rows]))
            numbers[f"t1_{day}_{p}_unserved"] = float(np.mean([r["unserved"] for r in rows]))
    # Means over the three days of Table 2, used by the cost estimate of Section 5.
    days = [d for d in design.DAY_ORDER if f"t1_{d}_P1_dur" in numbers]
    if days:

        def day_mean(p, c):
            return float(np.mean([numbers[f"t1_{d}_{p}_{c}"] for d in days]))

        numbers["cost_p0s_minus_p1_dur_h"] = day_mean("P0s", "dur") - day_mean("P1", "dur")
        numbers["cost_p0_minus_p1_dur_h"] = day_mean("P0", "dur") - day_mean("P1", "dur")
        numbers["cost_p1_minus_p2w_floors"] = day_mean("P1", "floors") - day_mean("P2w", "floors")
    return numbers


def write_table1(numbers: dict) -> None:
    header = ["day", "planner", "duration_h", "stair_floors", "late_customers", "unserved"]
    rows = []
    for day in design.DAY_ORDER:
        for p in design.MAIN_PLANNERS:
            if f"t1_{day}_{p}_dur" in numbers:
                rows.append(
                    [day, p]
                    + [numbers[f"t1_{day}_{p}_{c}"] for c in ("dur", "floors", "late", "unserved")]
                )
    with open(paths.RESULTS / "table1.csv", "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows([r[:2] + [f"{v:.4f}" for v in r[2:]] for r in rows])
    lines = [
        "| Day | Planner | Duration, h | Floors on stairs | Late customers | Unserved |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(f"| {r[0]} | {r[1]} | {r[2]:.2f} | {r[3]:.1f} | {r[4]:.1f} | {r[5]:.1f} |")
    (paths.RESULTS / "table1.md").write_text("\n".join(lines) + "\n")


def p0_numbers(main: Main) -> dict:
    late = main.col("P0", "n_late")
    worst_key = max(main.keys, key=lambda k: main.by[(*k, "P0")]["n_late"])
    worst = main.by[(*worst_key, "P0")]
    route_excess = {
        k: [
            r["overtime_shift"]
            for r in main.plans[(*k, "P0")]["executed_route_metrics"]
            if r.get("feasible", True)
        ]
        for k in main.keys
    }
    numbers = {
        "p0_late_inst_n": int(sum(x > 0 for x in late)),
        "p0_late_inst_pct": 100 * sum(x > 0 for x in late) / len(late),
        "p0_late_mean": float(np.mean(late)),
        "p0_worst_inst": f"{worst_key[0]} customers, {worst_key[1]}",
        "p0_worst_late_n": int(worst["n_late"]),
        "p0_worst_lateness_min": float(worst["late"]),
        "p0_overtime_inst_n": int(sum(max(v, default=0) > 0 for v in route_excess.values())),
        "p0_overtime_max_min": float(max(max(v, default=0) for v in route_excess.values())),
        "p0_vs_p1_floors_pct": pooled_pct(
            main.col("P0", "stair_floors"), main.col("P1", "stair_floors")
        ),
        "p0_vs_p1_dur_pct": pooled_pct(main.col("P0", "duration"), main.col("P1", "duration")),
        "p0_vs_p2_floors_pct": pooled_pct(
            main.col("P0", "stair_floors"), main.col("P2", "stair_floors")
        ),
    }
    for day in design.DAY_ORDER:
        numbers[f"p0_late_share_{day}"] = main.share("P0", "n_late", day)
        numbers[f"p3_unserved_share_{day}"] = main.share("P3", "unserved", day)
    numbers["p3_unserved_n150_severe"] = float(
        np.mean(main.col("P3", "unserved", lambda k: k[:2] == (150, "severe")))
    )
    return numbers


def baseline_numbers(main: Main) -> dict:
    """The pessimistic schedule-blind planner P0s and the weighted earliest-start P1w."""
    late = main.col("P0s", "n_late")
    d1, f1 = main.col("P1", "duration"), main.col("P1", "stair_floors")
    d1w, f1w = main.col("P1w", "duration"), main.col("P1w", "stair_floors")
    dw, fw = main.col("P2w", "duration"), main.col("P2w", "stair_floors")
    numbers = {
        "p0s_late_inst_n": int(sum(x > 0 for x in late)),
        "p0s_late_mean": float(np.mean(late)),
        "p0s_unserved_total": int(sum(main.col("P0s", "unserved"))),
        "p0s_vs_p1_dur_pct": pooled_pct(main.col("P0s", "duration"), d1),
        "p0s_vs_p1_floors_pct": pooled_pct(main.col("P0s", "stair_floors"), f1),
        "p0s_vs_p0_dur_pct": pooled_pct(main.col("P0s", "duration"), main.col("P0", "duration")),
        "p0s_vs_p0_floors_pct": pooled_pct(
            main.col("P0s", "stair_floors"), main.col("P0", "stair_floors")
        ),
        "p1w_vs_p1_floors_pct": pct_reduction(f1w, f1),
        "p1w_vs_p1_dur_pct": pooled_pct(d1w, d1),
        "p2w_vs_p1w_floors_pct": pct_reduction(fw, f1w),
        "p2w_vs_p1w_dur_pct": pooled_pct(dw, d1w),
        "p1w_wait_n": int(sum(main.col("P1w", "waits_for_power"))),
    }
    for day in design.DAY_ORDER:
        sel = lambda k, day=day: k[1] == day  # noqa: E731
        numbers[f"p0s_late_share_{day}"] = main.share("P0s", "n_late", day)
        numbers[f"p1w_vs_p1_floors_pct_{day}"] = pct_reduction(
            main.col("P1w", "stair_floors", sel), main.col("P1", "stair_floors", sel)
        )
        numbers[f"p2w_vs_p1w_floors_pct_{day}"] = pct_reduction(
            main.col("P2w", "stair_floors", sel), main.col("P1w", "stair_floors", sel)
        )
    for size in sorted({k[0] for k in main.keys}):
        sel = lambda k, size=size: k[0] == size  # noqa: E731
        for planner, base in (("P2w", "P1"), ("P1w", "P1"), ("P2w", "P1w")):
            tag = f"{planner.lower()}_vs_{base.lower()}"
            numbers[f"{tag}_floors_pct_n{size}"] = pct_reduction(
                main.col(planner, "stair_floors", sel), main.col(base, "stair_floors", sel)
            )
            numbers[f"{tag}_dur_pct_n{size}"] = pooled_pct(
                main.col(planner, "duration", sel), main.col(base, "duration", sel)
            )
        # Totals behind the pooled reduction: which sizes it comes from.
        f1_size = float(sum(main.col("P1", "stair_floors", sel)))
        numbers[f"p1_floors_total_n{size}"] = f1_size
        numbers[f"p2w_floors_saved_n{size}"] = f1_size - float(
            sum(main.col("P2w", "stair_floors", sel))
        )
    numbers["p2w_floors_saved_total"] = float(sum(f1)) - float(sum(fw))
    return numbers


def search_noise_numbers(main: Main) -> dict:
    """Noise level of the search: P2 against P1, and the plans of the two search seeds.

    P1 and P2 differ in a few decisions to wait for power, so their difference is
    mostly the noise of the search. For each planner, the plans of search seeds 2
    and 1 are compared as executed (ratio of totals, and the mean absolute
    per-instance difference of the duration).
    """
    d1, d2 = main.col("P1", "duration"), main.col("P2", "duration")
    f1, f2 = main.col("P1", "stair_floors"), main.col("P2", "stair_floors")
    numbers = {
        "noise_ref_p2_vs_p1_dur_pct": pooled_pct(d2, d1),
        "noise_ref_p2_vs_p1_floors_pct": pooled_pct(f2, f1),
    }
    for day in design.DAY_ORDER:
        sel = lambda k, day=day: k[1] == day  # noqa: E731
        numbers[f"noise_ref_p2_vs_p1_floors_pct_{day}"] = pooled_pct(
            main.col("P2", "stair_floors", sel), main.col("P1", "stair_floors", sel)
        )
    seeds = [str(s) for s in design.SEARCH_SEEDS]
    if not all(set(main.by[(*k, "P1")].get("by_seed", {})) == set(seeds) for k in main.keys):
        return numbers
    details = {}
    for p in design.MAIN_PLANNERS:
        runs = [main.by[(*k, p)]["by_seed"] for k in main.keys]
        first, second = ([r[s] for r in runs] for s in seeds[:2])
        details[p] = {
            "dur_pct": pooled_pct([r["duration"] for r in second], [r["duration"] for r in first]),
            "floors_pct": pooled_pct(
                [r["stair_floors"] for r in second], [r["stair_floors"] for r in first]
            ),
            "dur_abs_mean_pct": float(
                np.mean(
                    [100 * abs(b["duration"] / a["duration"] - 1) for a, b in zip(first, second)]
                )
            ),
            "floors_abs_diff_mean": float(
                np.mean([abs(b["stair_floors"] - a["stair_floors"]) for a, b in zip(first, second)])
            ),
            "selected_seed_counts": {
                s: sum(main.plans[(*k, p)]["search_seed"] == int(s) for k in main.keys)
                for s in seeds
            },
        }
    numbers["seed_noise"] = details
    for p in ("P1", "P2", "P2w"):
        tag = p.lower()
        numbers[f"seed_noise_{tag}_dur_pct"] = details[p]["dur_pct"]
        numbers[f"seed_noise_{tag}_floors_pct"] = details[p]["floors_pct"]
        numbers[f"seed_noise_{tag}_dur_abs_mean_pct"] = details[p]["dur_abs_mean_pct"]
    return numbers


def has_powered_instant(instance, customer: int) -> bool:
    """Whether the customer's group is powered at some moment of the window [e_i, l_i]."""
    q = instance.group[customer]
    if q < 0:
        return True
    first = int(instance.earliest[customer] // 30.0)
    last = int(instance.latest[customer] // 30.0)
    slots = instance.powered_slots.shape[1]
    return any(k < 0 or k >= slots or instance.powered_slots[q, k] for k in range(first, last + 1))


def structural_numbers(main: Main, instances_dir) -> dict:
    """Outage-affected customers, and those whose window has no powered instant at 08:30.

    The second group cannot be served under the hard windows of P3 by any routing;
    the check compares them, instance by instance, with the customers P3 left unserved.
    """
    from outage_vrptw.model import load_instance

    affected_share = []
    structural = {}
    equal = True
    mismatches = 0
    for k in main.keys:
        final = load_instance(instances_dir / instance_name(*k), paths.SCHEDULES)
        morning = morning_version(final)
        customers = range(1, final.n + 1)
        affected_share.append(100 * sum(final.group[i] >= 0 for i in customers) / final.n)
        blocked = {i for i in customers if not has_powered_instant(morning, i)}
        structural[k] = len(blocked)
        if blocked != set(main.plans[(*k, "P3")]["unserved"]):
            equal = False
            mismatches += 1
    numbers = {
        "affected_share_pct": float(np.mean(affected_share)),
        "p3_unserved_equals_structural": equal,
        "p3_structural_mismatch_n": mismatches,
    }
    for day in design.DAY_ORDER:
        keys = [k for k in main.keys if k[1] == day]
        numbers[f"p3_structural_share_{day}"] = float(
            np.mean([100 * structural[k] / k[0] for k in keys])
        )
    return numbers


def voluntary_stair_floors(instance) -> np.ndarray:
    """Floors climbed on stairs regardless of power: elevator not strictly faster, or none."""
    return np.where(
        (instance.floors > 0) & (instance.lift_time >= instance.stair_time), instance.floors, 0.0
    )


def stairs_total_numbers(main: Main, instances_dir, size: int) -> dict:
    """All floors climbed on stairs: F_r plus the climbs taken whatever the power state.

    The voluntary climbs depend only on which customers are served, so they are
    added to the executed F_r of each plan.
    """
    from outage_vrptw.model import load_instance

    for k in main.keys:
        final = load_instance(instances_dir / instance_name(*k), paths.SCHEDULES)
        voluntary = voluntary_stair_floors(final)
        for p in design.MAIN_PLANNERS:
            served = np.ones(final.n + 1, dtype=bool)
            served[0] = False
            served[main.plans[(*k, p)]["unserved"]] = False
            record = main.by[(*k, p)]
            record["stairs_total"] = record["stair_floors"] + float(voluntary[served].sum())
    s1, sw = main.col("P1", "stairs_total"), main.col("P2w", "stairs_total")
    lo, hi = block_bootstrap_pct(sw, s1, main.blocks())
    numbers = {
        "p2w_vs_p1_stairs_total_pct": pct_reduction(sw, s1),
        "ci_lo_p2w_vs_p1_stairs_total_pct": -hi,
        "ci_hi_p2w_vs_p1_stairs_total_pct": -lo,
        "p2w_vs_p2_stairs_total_pct": pct_reduction(sw, main.col("P2", "stairs_total")),
        "p1w_vs_p1_stairs_total_pct": pct_reduction(main.col("P1w", "stairs_total"), s1),
    }
    for p in design.MAIN_PLANNERS:
        numbers[f"stairs_total_mean_{p}"] = float(np.mean(main.col(p, "stairs_total")))
        for day in design.DAY_ORDER:
            rows = main.col(p, "stairs_total", lambda k, day=day: k[:2] == (size, day))
            if rows:
                numbers[f"t1_{day}_{p}_stairs_total"] = float(np.mean(rows))
    return numbers


def main_subset_numbers(main: Main, size: int) -> dict:
    """P2w against P1 on the main instances of the size of the new-seeds check."""
    sel = lambda k: k[0] == size  # noqa: E731
    return {
        f"main_n{size}_p2w_vs_p1_floors_pct": pct_reduction(
            main.col("P2w", "stair_floors", sel), main.col("P1", "stair_floors", sel)
        ),
        f"main_n{size}_p2w_vs_p1_dur_pct": pooled_pct(
            main.col("P2w", "duration", sel), main.col("P1", "duration", sel)
        ),
    }


ROBUSTNESS_METRICS = {
    "late": "n_late",
    "lateness": "late",
    "floors": "stair_floors",
    "dur_h": "duration",
    "stairs_or_late": "stairs_or_late",
}


def robustness_levels(experiment: str) -> list[tuple[str, dict]]:
    """(tag, selector) of each level; level 0 is the undisturbed execution."""
    if experiment == "emergency":
        return [("base", {"share": 0.0, "hours": 0})] + [
            (f"s{round(100 * share)}_h{hours}", {"share": share, "hours": hours})
            for share in design.EMERGENCY_SHARES
            for hours in design.EMERGENCY_HOURS
        ]
    return [("base", {"rate": 0})] + [(f"l{rate}", {"rate": rate}) for rate in design.ALERT_RATES]


def robustness_numbers(main: Main, runs: dict[str, list[dict]], size: int) -> dict:
    """Plans of the main experiment executed with emergency outages or air-raid alerts.

    Means are over the instances and realizations of a level; floor reductions are
    ratios of totals over the same paired records; late differences are
    differences of means. Writes ``robustness.csv``.
    """
    numbers = {}
    rows = []
    base_equal = True
    for experiment, prefix in (("emergency", "emerg"), ("alerts", "alerts")):
        records = runs[experiment]
        if not records:
            continue
        for tag, selector in robustness_levels(experiment):
            level = [r for r in records if all(r.get(f) == v for f, v in selector.items())]
            by_planner = {
                p: sorted(
                    (r for r in level if r["planner"] == p),
                    key=lambda r: (design.DAY_ORDER.index(r["day"]), r["inst"], r["rep"]),
                )
                for p in design.MAIN_PLANNERS
            }
            cell = f"{prefix}_{tag}"
            for p, rs in by_planner.items():
                means = {}
                for name, field in ROBUSTNESS_METRICS.items():
                    scale = 60.0 if name == "dur_h" else 1.0
                    means[name] = float(np.mean([r[field] for r in rs])) / scale
                    numbers[f"{cell}_{p.lower()}_{name}"] = means[name]
                rows.append([experiment, tag, p, len(rs), *means.values()])
                if tag == "base":
                    for r in rs:
                        ref = main.by[(size, r["day"], r["inst"], p)]
                        base_equal &= r["n_late"] == ref["n_late"] and all(
                            abs(r[f] - ref[f]) <= 1e-6 for f in ("duration", "stair_floors")
                        )

            def col(p, field, by_planner=by_planner):
                return [r[field] for r in by_planner[p]]

            for planner, other in (("P2w", "P1"), ("P1w", "P1"), ("P2w", "P1w")):
                tag2 = f"{cell}_{planner.lower()}_vs_{other.lower()}"
                numbers[f"{tag2}_floors_pct"] = pct_reduction(
                    col(planner, "stair_floors"), col(other, "stair_floors")
                )
                numbers[f"{tag2}_late_diff"] = float(
                    np.mean(col(planner, "n_late")) - np.mean(col(other, "n_late"))
                )
            numbers[f"{cell}_p0_vs_p1_late_diff"] = float(
                np.mean(col("P0", "n_late")) - np.mean(col("P1", "n_late"))
            )
            if experiment == "alerts" and tag != "base":
                first = by_planner["P1"]
                numbers[f"{cell}_mean_n"] = float(np.mean([r["alerts"] for r in first]))
                numbers[f"{cell}_mean_min"] = float(np.mean([r["alert_min"] for r in first]))
    if rows:
        numbers["robustness_base_equals_main"] = bool(base_equal)
        with open(paths.RESULTS / "robustness.csv", "w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(
                ["experiment", "level", "planner", "records"]
                + [f"mean_{name}" for name in ROBUSTNESS_METRICS]
            )
            writer.writerows([r[:4] + [f"{v:.4f}" for v in r[4:]] for r in rows])
    return numbers


def search_quality_numbers() -> dict:
    path = paths.RESULTS / "search_quality.json"
    if not path.exists():
        return {}
    report = json.loads(path.read_text())
    numbers = {
        "search_quality": report["summary"],
        "search_quality_customers": report["customers"],
    }
    for weight, summary in report["summary"].items():
        tag = "w" + weight.replace(".", "").rstrip("0") if float(weight) else "w0"
        numbers["search_quality_instances"] = summary["instances"]
        numbers[f"search_quality_{tag}_optimal_n"] = summary["optimal_n"]
        numbers[f"search_quality_{tag}_gap_mean_pct"] = summary["gap_mean_pct"]
        numbers[f"search_quality_{tag}_gap_max_pct"] = summary["gap_max_pct"]
    return numbers


def comparison_numbers(main: Main) -> tuple[dict, dict]:
    d1, d2, dw = (main.col(p, "duration") for p in ("P1", "P2", "P2w"))
    f1, f2, fw = (main.col(p, "stair_floors") for p in ("P1", "P2", "P2w"))
    blocks = main.blocks()
    wilcox_floors = wilcoxon_test(fw, f1)
    wilcox_dur = wilcoxon_test(dw, d1)
    numbers = {
        "p2_vs_p1_dur_pct": abs(pooled_pct(d2, d1)),
        "p2_better_n": int(sum(a < b for a, b in zip(d2, d1))),
        "p2_worse_n": int(sum(a > b for a, b in zip(d2, d1))),
        "p1_retimed_improved_n": int(
            sum(
                main.by[(*k, "P1")]["lemma_on_same_routes"]
                < main.by[(*k, "P1")]["planned_duration"] - 1e-6
                for k in main.keys
            )
        ),
        "p2_wait_n": int(sum(main.col("P2", "waits_for_power"))),
        "p2w_vs_p1_floors_pct": pct_reduction(fw, f1),
        "p2w_vs_p2_floors_pct": pct_reduction(fw, f2),
        "p2w_vs_p1_dur_pct": pooled_pct(dw, d1),
        "p2w_vs_p2_dur_pct": pooled_pct(dw, d2),
        "p_floors": wilcox_floors["p"],
        "p_dur": wilcox_dur["p"],
        "dur_ties_n": wilcox_dur["ties"],
        "p2w_wait_n": int(sum(main.col("P2w", "waits_for_power"))),
    }
    for day in design.DAY_ORDER:
        sel = lambda k, day=day: k[1] == day  # noqa: E731
        numbers[f"p2w_vs_p1_floors_pct_{day}"] = pct_reduction(
            main.col("P2w", "stair_floors", sel), main.col("P1", "stair_floors", sel)
        )

    def ci(x, y, reduction=False):
        lo, hi = block_bootstrap_pct(x, y, blocks)
        return [-hi, -lo] if reduction else [lo, hi]

    details = {
        "wilcoxon_floors_p2w_vs_p1": wilcox_floors,
        "wilcoxon_duration_p2w_vs_p1": wilcox_dur,
        "wilcoxon_floors_p2w_vs_p2": wilcoxon_test(fw, f2),
        "wilcoxon_duration_p2w_vs_p2": wilcoxon_test(dw, d2),
        "wilcoxon_floors_p2w_vs_p1w": wilcoxon_test(fw, main.col("P1w", "stair_floors")),
        "wilcoxon_duration_p2w_vs_p1w": wilcoxon_test(dw, main.col("P1w", "duration")),
        "ci95_block_bootstrap": {
            "p2w_vs_p1_floors_pct": ci(fw, f1, reduction=True),
            "p2w_vs_p2_floors_pct": ci(fw, f2, reduction=True),
            "p2w_vs_p1_dur_pct": ci(dw, d1),
            "p2w_vs_p2_dur_pct": ci(dw, d2),
            "p0_vs_p1_floors_pct": ci(main.col("P0", "stair_floors"), f1),
            "p0_vs_p2_floors_pct": ci(main.col("P0", "stair_floors"), f2),
            "p0_vs_p1_dur_pct": ci(main.col("P0", "duration"), d1),
            "p2_vs_p1_dur_pct_signed": ci(d2, d1),
            "p2_vs_p1_floors_pct_signed": ci(f2, f1),
            "p0s_vs_p1_dur_pct": ci(main.col("P0s", "duration"), d1),
            "p1w_vs_p1_floors_pct": ci(main.col("P1w", "stair_floors"), f1, reduction=True),
            "p1w_vs_p1_dur_pct": ci(main.col("P1w", "duration"), d1),
            "p2w_vs_p1w_floors_pct": ci(fw, main.col("P1w", "stair_floors"), reduction=True),
            "p2w_vs_p1w_dur_pct": ci(dw, main.col("P1w", "duration")),
        },
        "p2_vs_p1_dur_pct_signed": pooled_pct(d2, d1),
        "paired_differences": {
            "floors_p2w_minus_p1": [a - b for a, b in zip(fw, f1)],
            "duration_p2w_minus_p1": [a - b for a, b in zip(dw, d1)],
        },
        "bootstrap": {
            "blocks": "5 generator seeds 100 + k, each with three sizes on three days",
            "n_blocks": len(set(blocks)),
            "replicates": design.BOOTSTRAP_REPLICATES,
            "seed": design.BOOTSTRAP_SEED,
            "interval": "percentile, 95%",
        },
    }
    return numbers, details


def cpu_numbers(main: Main) -> dict:
    by = defaultdict(list)
    for r in main.cpu:
        by[(r["n"], r["planner"])].append(r["cpu"])
    numbers = {}
    for n in sorted({k[0] for k in by}):
        means = [float(np.mean(by[(n, p)])) for p in design.PLANNER_ORDER if (n, p) in by]
        digits = 0 if min(means) >= 10 else 1
        numbers[f"cpu_n{n}"] = f"{min(means):.{digits}f}–{max(means):.{digits}f}"
        numbers[f"cpu_n{n}_by_planner"] = {
            p: float(np.mean(by[(n, p)])) for p in design.MAIN_PLANNERS if (n, p) in by
        }
    return numbers


def sensitivity_numbers(sens: list[dict], t1: dict, size: int) -> dict:
    group = defaultdict(list)
    for r in sens:
        group[(r["factor"], r["value"], r["planner"])].append(r)

    def mean(factor, value, planner, field):
        return float(np.mean([r[field] for r in group[(factor, value, planner)]]))

    def total(factor, value, planner, field):
        return [r[field] for r in sorted(group[(factor, value, planner)], key=lambda r: r["inst"])]

    def unserved_pct(factor, value):
        return float(np.mean([100 * r["unserved"] / size for r in group[(factor, value, "P3")]]))

    if not group:
        return {}
    n = {
        "sens_g03_p1_floors": mean("gamma", 0.3, "P1", "stair_floors"),
        "sens_g03_p2_floors": mean("gamma", 0.3, "P2", "stair_floors"),
        "sens_g03_p2w_floors": mean("gamma", 0.3, "P2w", "stair_floors"),
        "sens_g03_floors_pct": pct_reduction(
            total("gamma", 0.3, "P2w", "stair_floors"), total("gamma", 0.3, "P1", "stair_floors")
        ),
        "sens_g03_dur_pct": pooled_pct(
            total("gamma", 0.3, "P2w", "duration"), total("gamma", 0.3, "P1", "duration")
        ),
        "sens_g10_p1_floors": mean("gamma", 1.0, "P1", "stair_floors"),
        "sens_g10_floors_pct": pct_reduction(
            total("gamma", 1.0, "P2w", "stair_floors"), total("gamma", 1.0, "P1", "stair_floors")
        ),
        "sens_g10_p2_vs_p1_floors_pct": pct_reduction(
            total("gamma", 1.0, "P2", "stair_floors"), total("gamma", 1.0, "P1", "stair_floors")
        ),
        "sens_corr_p2_vs_p1_floors_pct": pct_reduction(
            total("correlated", 1, "P2", "stair_floors"),
            total("correlated", 1, "P1", "stair_floors"),
        ),
        "sens_corr_base_p2w_vs_p1_floors_pct": pct_reduction(
            total("correlated", 0, "P2w", "stair_floors"),
            total("correlated", 0, "P1", "stair_floors"),
        ),
        "sens_g03_p0_late": mean("gamma", 0.3, "P0", "n_late"),
        "sens_g10_p0_late": mean("gamma", 1.0, "P0", "n_late"),
        "sens_b0_p0_late": mean("backup", 0.0, "P0", "n_late"),
        "sens_b50_p0_late": mean("backup", 0.5, "P0", "n_late"),
        "sens_b0_p3_unserved_pct": unserved_pct("backup", 0.0),
        "sens_b50_p3_unserved_pct": unserved_pct("backup", 0.5),
        "sens_b0_p1_floors": mean("backup", 0.0, "P1", "stair_floors"),
        "sens_b50_p1_floors": mean("backup", 0.5, "P1", "stair_floors"),
        "sens_buf30_p1_floors_pct": pooled_pct(
            total("buffer", 1, "P1", "stair_floors"), total("buffer", 0, "P1", "stair_floors")
        ),
        "sens_buf30_p3_unserved_pct": unserved_pct("buffer", 1),
        "sens_nolift_p1_floors_pct": pooled_pct(
            total("nolift5", 1, "P1", "stair_floors"), total("nolift5", 0, "P1", "stair_floors")
        ),
        "sens_circ_p1_dur_pct": pooled_pct(
            total("circuity", 1.417, "P1", "duration"), total("circuity", 1.3, "P1", "duration")
        ),
        "sens_circ_p3_unserved_pct": unserved_pct("circuity", 1.417),
        "sens_corr_p0_late": mean("correlated", 1, "P0", "n_late"),
        "sens_corr_p2w_vs_p1_floors_pct": pct_reduction(
            total("correlated", 1, "P2w", "stair_floors"),
            total("correlated", 1, "P1", "stair_floors"),
        ),
        "sens_corr_p3_unserved_pct": unserved_pct("correlated", 1),
        "w1_floors": mean("weight", 1.0, "P2w", "stair_floors"),
        "w1_dur_h": mean("weight", 1.0, "P2w", "duration") / 60,
    }
    n["w_floors_pct"] = 100 * (1 - n["w1_floors"] / t1["t1_moderate_P2_floors"])
    n["w_dur_pct"] = 100 * (n["w1_dur_h"] / t1["t1_moderate_P2_dur"] - 1)
    n["sens_details"] = {
        f"{f}={v}:{p}": {
            "stair_floors": mean(f, v, p, "stair_floors"),
            "duration_min": mean(f, v, p, "duration"),
            "n_late": mean(f, v, p, "n_late"),
            "unserved": mean(f, v, p, "unserved"),
        }
        for f, v, p in sorted(group, key=str)
    }
    n["sens_corr_baseline"] = {
        "p0_late": mean("correlated", 0, "P0", "n_late"),
        "p2w_vs_p1_floors_pct": pct_reduction(
            total("correlated", 0, "P2w", "stair_floors"),
            total("correlated", 0, "P1", "stair_floors"),
        ),
        "p3_unserved_pct": unserved_pct("correlated", 0),
    }
    return n


def noise_numbers(noise: list[dict], causal: list[dict]) -> dict:
    def mean(rows, level, planner, field):
        return float(
            np.mean([r[field] for r in rows if r["noise"] == level and r["planner"] == planner])
        )

    numbers = {}
    if noise:
        for p in ("P0", "P1", "P2"):
            numbers[f"noise30_{p.lower()}_late"] = mean(noise, 30, p, "n_late")
            numbers[f"noise30_{p.lower()}_lateness"] = mean(noise, 30, p, "late")
        aware = ("P1", "P2")
        lates = [mean(noise, 60, p, "n_late") for p in aware]
        floors = [mean(noise, 60, p, "stair_floors") for p in aware]
        numbers["noise60_aware_late"] = f"{min(lates):.1f}–{max(lates):.1f}"
        numbers["noise60_floors"] = f"{min(floors):.0f}–{max(floors):.0f}"
    if causal:
        numbers["noise_causal"] = {
            f"{level}:{p}": {
                field: mean(causal, level, p, field)
                for field in ("n_late", "late", "stair_floors", "duration", "waits_for_power")
            }
            for level in design.NOISE_LEVELS_MIN
            for p in design.CAUSAL_NOISE_PLANNERS
        }
    return numbers


def revision_numbers(main: Main, revision: list[dict]) -> dict:
    if not revision:
        return {}
    look = {(r["n"], r["inst"], r["planner"]): r for r in revision}
    aware = ("P1", "P2", "P2w", "P3")
    rows = [
        (main.by[(n, "severe", k, p)], look[(n, k, p)]) for (n, k, p) in sorted(look) if p in aware
    ]
    floors_pct = pooled_pct(
        [a["stair_floors"] for a, _ in rows], [b["stair_floors"] for _, b in rows]
    )
    late = defaultdict(int)
    for n, k, p in look:
        if p in aware:
            late[(n, p)] += main.by[(n, "severe", k, p)]["n_late"]
    max_late = max(late.values())
    by_planner = {}
    for p in design.PLANNER_ORDER:
        sel = [
            (main.by[(n, "severe", k, p)], look[(n, k, p)]) for (n, k, q) in sorted(look) if q == p
        ]
        by_planner[p] = {
            "floors_pct": pooled_pct(
                [a["stair_floors"] for a, _ in sel], [b["stair_floors"] for _, b in sel]
            ),
            "duration_pct": pooled_pct(
                [a["duration"] for a, _ in sel], [b["duration"] for _, b in sel]
            ),
            "late_customers_morning_plans": int(sum(a["n_late"] for a, _ in sel)),
            "late_customers_lookahead": int(sum(b["n_late"] for _, b in sel)),
            "unserved_morning_plans": int(sum(a["unserved"] for a, _ in sel)),
            "unserved_lookahead": int(sum(b["unserved"] for _, b in sel)),
        }
    return {
        "revision_p1_floors_pct": by_planner["P1"]["floors_pct"],
        "revision_p2_floors_pct": by_planner["P2"]["floors_pct"],
        "revision_p2w_floors_pct": by_planner["P2w"]["floors_pct"],
        "revision_late_p1": by_planner["P1"]["late_customers_morning_plans"],
        "revision_late_p2w": by_planner["P2w"]["late_customers_morning_plans"],
        "revision_late_lookahead_aware": sum(
            by_planner[p]["late_customers_lookahead"] for p in ("P1", "P2", "P2w")
        ),
        "revision_effect": f"{floors_pct:+.1f}% floors climbed on stairs (ratio of totals) "
        f"and at most {max_late} late customers per five instances",
        "revision_details": {
            "planners": list(aware),
            "floors_pct": floors_pct,
            "max_late_per_five_instances": max_late,
            "late_per_size_planner": {f"{n}:{p}": v for (n, p), v in sorted(late.items())},
            "by_planner": by_planner,
        },
    }


def schedule_numbers() -> dict:
    stored = json.loads(paths.SCHEDULES.read_text())
    final = stored["final"]
    hours = {day: mean_outage_hours(s) for day, s in final.items()}
    numbers = {
        "outage_period_first": min(final),
        "outage_period_last": max(final),
        "outage_period_days": len(final),
        "outage_hours_min": min(hours.values()),
        "outage_hours_max": max(hours.values()),
        "outage_groups": len(final[design.DAYS["moderate"]]),
    }
    for name, day in design.DAYS.items():
        numbers[f"outage_hours_{name}"] = hours[day]
        morning = stored.get("morning", {}).get(day)
        if morning is None:
            continue
        pm, pf = power_matrix(morning), power_matrix(final[day])
        changed = pm != pf
        numbers[f"{name}_changed_halfhours_all_day"] = int(changed.sum())
        numbers[f"{name}_changed_halfhours_0830_2200"] = int(changed[:, SHIFT_SLOTS].sum())
        numbers[f"{name}_changed_halfhours"] = int(changed[:, DELIVERY_SLOTS].sum())
        numbers[f"{name}_changed_groups"] = int(changed.any(axis=1).sum())
    return numbers


def route_measures(main: Main, instances_dir) -> dict:
    """F_r per route, stair deliveries and consecutive same-building visits (P1, P2, P2w)."""
    from outage_vrptw.execution import visit_schedule
    from outage_vrptw.model import load_instance

    planners = ("P1", "P2", "P2w")
    route_f = []
    pairs = same = 0
    saved = total_f = 0.0
    stair_deliveries = 0
    for k in main.keys:
        name = instances_dir / instance_name(*k)
        final = load_instance(name, paths.SCHEDULES)
        planning = morning_version(final)
        for p in planners:
            plan = main.plans[(*k, p)]
            route_f += [r["stair_floors"] for r in plan["executed_route_metrics"]]
            for route in plan["routes"]:
                visits, _ = visit_schedule(
                    route, PLANNERS[p].plan_timing, planning, PLANNERS[p].weight
                )
                f = [planning.floors[v.customer] if v.stairs else 0.0 for v in visits]
                total_f += sum(f)
                stair_deliveries += sum(v.stairs for v in visits)
                for a, b, fa, fb in zip(route, route[1:], f, f[1:]):
                    pairs += 1
                    if planning.building[a] == planning.building[b]:
                        same += 1
                        saved += min(fa, fb)
    f = np.array(route_f)
    return {
        "route_F_median": float(np.median(f)),
        "route_F_p90": float(np.percentile(f, 90)),
        "route_F_max": float(f.max()),
        "route_measures": {
            "planners": list(planners),
            "routes": len(f),
            "route_F_mean": float(f.mean()),
            "stair_deliveries_planned": stair_deliveries,
            "consecutive_pairs": pairs,
            "same_building_pairs": same,
            "same_building_saved_floors_upper_bound": saved,
            "planned_floors_total": total_f,
        },
        "same_building_consecutive_pct": 100 * same / pairs,
        "same_building_floor_saving_pct": 100 * saved / total_f,
    }


def by_day_size(main: Main) -> None:
    fields = (
        "duration",
        "stair_floors",
        "n_late",
        "late",
        "unserved",
        "waits_for_power",
        "overtime_shift",
        "overtime_deadline",
    )
    with open(paths.RESULTS / "summary_by_day_size.csv", "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["day", "n", "planner", "instances", *(f"mean_{x}" for x in fields)])
        for day in design.DAY_ORDER:
            for n in sorted({k[0] for k in main.keys}):
                for p in design.MAIN_PLANNERS:
                    rows = [main.by[(*k, p)] for k in main.keys if k[:2] == (n, day)]
                    writer.writerow(
                        [day, n, p, len(rows)]
                        + [f"{np.mean([r[x] for r in rows]):.4f}" for x in fields]
                    )


def settings_numbers(settings: list[dict]) -> dict:
    """Check of w = 0.25 and of the search effort on new instances (decision F1)."""
    if not settings:
        return {}
    by = defaultdict(dict)
    for r in settings:
        by[(r["planner"], r["weight"], r["search"])][(r["day"], r["inst"])] = r
    keys = sorted(by[("P1", 0.0, "article")])

    def col(planner, weight, search, field):
        return [by[(planner, weight, search)][k][field] for k in keys]

    out = {
        "instances": len(keys),
        "seeds": f"{design.NEW_INSTANCE_SEED_BASE}-{design.NEW_INSTANCE_SEED_BASE + 4}",
        "p2w_vs_p1_floors_pct": pct_reduction(
            col("P2w", 0.25, "article", "stair_floors"), col("P1", 0.0, "article", "stair_floors")
        ),
        "p2w_vs_p2_floors_pct": pct_reduction(
            col("P2w", 0.25, "article", "stair_floors"), col("P2", 0.0, "article", "stair_floors")
        ),
        "p2w_vs_p1_dur_pct": pooled_pct(
            col("P2w", 0.25, "article", "duration"), col("P1", 0.0, "article", "duration")
        ),
        "p2w_vs_p2_dur_pct": pooled_pct(
            col("P2w", 0.25, "article", "duration"), col("P2", 0.0, "article", "duration")
        ),
        "weights": {
            str(w): {
                "floors_vs_p2_pct": pooled_pct(
                    col("P2w", w, "article", "stair_floors"),
                    col("P2", 0.0, "article", "stair_floors"),
                ),
                "duration_vs_p2_pct": pooled_pct(
                    col("P2w", w, "article", "duration"), col("P2", 0.0, "article", "duration")
                ),
            }
            for w in design.SETTINGS_CHECK_WEIGHTS
        },
        "search": {},
    }
    for p, w in (("P1", 0.0), ("P2", 0.0), ("P2w", 0.25)):
        base_obj = [
            a + w * b
            for a, b in zip(col(p, w, "article", "duration"), col(p, w, "article", "stair_floors"))
        ]
        for search in design.SETTINGS_CHECK_SEARCH:
            if search == "article":
                continue
            obj = [
                a + w * b
                for a, b in zip(col(p, w, search, "duration"), col(p, w, search, "stair_floors"))
            ]
            out["search"][f"{p}:{search}"] = {
                "objective_pct": pooled_pct(obj, base_obj),
                "floors_pct": pooled_pct(
                    col(p, w, search, "stair_floors"), col(p, w, "article", "stair_floors")
                ),
                "unserved_change": int(
                    sum(col(p, w, search, "unserved")) - sum(col(p, w, "article", "unserved"))
                ),
            }
    return {
        "settings_check": out,
        "new_seeds_p2w_vs_p1_floors_pct": out["p2w_vs_p1_floors_pct"],
        "new_seeds_p2w_vs_p1_dur_pct": out["p2w_vs_p1_dur_pct"],
    }


def timing_numbers() -> dict:
    path = paths.RESULTS / "timing_check.json"
    if not path.exists():
        return {}
    total = json.loads(path.read_text())["total"]
    return {
        "oracle_routes": total["n_routes"],
        "oracle_feasible_routes": total["n_feasible"],
        "es_worse_pct": 100 * total["n_es_worse"] / total["n_routes"],
        "es_worse_pct_of_feasible": 100 * total["n_es_worse"] / total["n_feasible"],
        "oracle_mismatches": total["n_mismatch"],
        "label_brute_force_checks": total["n_label_checks"],
        "label_brute_force_mismatches": total["n_dp_mismatch"],
    }


def max_labels(main: Main, sens_plans: list[dict]) -> int:
    plans = [r for r in main.plans.values() if r["planner"] == "P2w"] + [
        r for r in sens_plans if r["planner"] == "P2w"
    ]
    return max(m.get("max_labels", 0) for r in plans for m in r["route_metrics"])


def flat_numbers(numbers: dict) -> dict:
    """Top-level copies of nested values that the article prints."""
    out = {}
    if "bootstrap" in numbers["details"]:
        out["ci_n_blocks"] = numbers["details"]["bootstrap"]["n_blocks"]
    ci = numbers["details"].get("ci95_block_bootstrap", {})
    for key in (
        "p2w_vs_p1_floors_pct",
        "p2w_vs_p1_dur_pct",
        "p1w_vs_p1_floors_pct",
        "p1w_vs_p1_dur_pct",
        "p2w_vs_p1w_floors_pct",
        "p2w_vs_p1w_dur_pct",
    ):
        if key in ci:
            out[f"ci_lo_{key}"], out[f"ci_hi_{key}"] = ci[key]
    causal = numbers.get("noise_causal", {})
    for shift in (30, 60):
        for planner in design.PLANNER_ORDER:
            rec = causal.get(f"{shift}:{planner}")
            if rec is None:
                continue
            tag = f"causal{shift}_{planner.lower()}"
            out[f"{tag}_late"] = rec["n_late"]
            out[f"{tag}_lateness"] = rec["late"]
            out[f"{tag}_floors"] = rec["stair_floors"]
    sens = numbers.get("sens_details", {})
    for gamma in ("0.3", "0.5", "1.0"):
        rec = sens.get(f"gamma={gamma}:P3")
        if rec is not None:
            out[f"sens_g{gamma.replace('.', '')}_p3_dur_h"] = rec["duration_min"] / 60.0
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--instances", type=Path, default=paths.INSTANCES)
    args = parser.parse_args()
    scale = QUICK if args.quick else FULL
    table_size = scale.sensitivity_size
    main_runs = Main(read("main"), read("main", "plans"), read("main", "cpu"))
    numbers = table1(main_runs, table_size)
    write_table1(numbers)
    by_day_size(main_runs)
    numbers.update(p0_numbers(main_runs))
    numbers.update(baseline_numbers(main_runs))
    numbers.update(search_noise_numbers(main_runs))
    numbers.update(structural_numbers(main_runs, args.instances))
    numbers.update(search_quality_numbers())
    numbers.update(stairs_total_numbers(main_runs, args.instances, table_size))
    numbers.update(main_subset_numbers(main_runs, scale.settings_size))
    numbers.update(
        robustness_numbers(
            main_runs,
            {name: read(name) for name in ("emergency", "alerts")},
            scale.robustness_size,
        )
    )
    comparison, details = comparison_numbers(main_runs)
    numbers.update(comparison)
    numbers.update(cpu_numbers(main_runs))
    numbers.update(sensitivity_numbers(read("sens"), numbers, scale.sensitivity_size))
    numbers.update(noise_numbers(read("noise"), read("noise_causal")))
    numbers.update(revision_numbers(main_runs, read("revision")))
    numbers.update(schedule_numbers())
    numbers.update(settings_numbers(read("settings")))
    numbers.update(timing_numbers())
    numbers["max_labels"] = max_labels(main_runs, read("sens", "plans"))
    routes = route_measures(main_runs, args.instances)
    (paths.RESULTS / "route_measures.json").write_text(
        json.dumps(routes, indent=2, sort_keys=True) + "\n"
    )
    numbers.update({k: v for k, v in routes.items() if k != "route_measures"})
    numbers["details"] = details
    numbers.update(flat_numbers(numbers))
    (paths.RESULTS / "numbers.json").write_text(
        json.dumps(numbers, indent=2, sort_keys=True) + "\n"
    )
    print(f"wrote {len(numbers)} keys to {paths.RESULTS / 'numbers.json'}")


if __name__ == "__main__":
    main()
