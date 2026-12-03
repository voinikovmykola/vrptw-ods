# Vehicle routing with time windows and outage-dependent service times

Code, instances and results for the article on delivery routing in Kyiv
residential buildings under scheduled power outages (VRPTW with
outage-dependent service times), submitted to _Cybernetics and Computer
Technologies_.

During a scheduled outage the elevators of a building do not work, so the time
to serve a customer depends on the floor and on whether the building's outage
group has power when service starts. Service time is then a step function of
the start time, and starting later can finish earlier: the classical
earliest-start schedule of a route may be suboptimal. The package implements
exact route timing for this case (Proposition 1: two candidate starts per
customer; Proposition 2: a label procedure that also weighs the floors climbed
on stairs), a ruin-and-recreate local search, and five planners that differ
only in how they treat the outage schedule, with two further baselines in the
main experiment (P0s, P1w).

The experiments use the real published schedules of the 60 Kyiv outage groups
on three days and synthetic customers and buildings. Plans are made with the
schedule version published by 08:30, the depot departure, and executed under
the final version of the day.

[![CI](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)

## Repository structure

```text
reproduce.py                 single entry point: default (analysis), --quick, --full
src/outage_vrptw/            the method and shared tools, named after the article
  model.py                   instances: buildings, floors, groups, windows; export and loading
  schedules.py               outage schedules: slots, power-on epochs, buffer, shifts
  timing.py                  route timing, equations (1)-(3), Propositions 1 and 2 (Numba)
  search.py                  ruin-and-recreate local search (Numba)
  planners.py                P0-P3 and the evaluation of plans
  execution.py               visit-level schedules; causal execution under another schedule
  oracle.py                  enumeration oracles for the timing, independent of timing.py
  experiments.py             jobs of the experiments, quick and full design
  stats.py                   ratios of totals, block bootstrap, Wilcoxon test
  design.py, paths.py        days, sizes, seeds, factor levels; file locations
  checks.py                  penalty M and numerical tolerances, with reasons
  cct.mplstyle               figure style of the journal
scripts/
  fetch_schedules.py         downloads the schedules at pinned commits, checks SHA-256
  pin_schedule_commits.py    finds the commits recorded in data/provenance.json (run once)
  make_instances.py          writes or checks the 45 instances
  run_experiments.py         main, sens, noise, noise_causal, revision, settings,
                             emergency, alerts
  timing_check.py            Propositions 1 and 2 against enumeration
  search_quality.py          the search against exhaustive enumeration on small instances
  analyze.py                 Tables 2-3, numbers.json, route measures, day x size summary
  make_figures.py            Figs. 1-2
  check_article_values.py    compares the numbers printed in the article with numbers.json
tests/                       pytest suite (property-based tests with Hypothesis)
data/provenance.json         source, license, commits and SHA-256 of the outage schedules
instances/                   the 45 instances of the main experiment
results/                     archived results (see docs/data_dictionary.md)
figures/                     Figs. 1-2 (PDF and PNG)
docs/data_dictionary.md      fields, units and ranges of every data file
REPRODUCIBILITY.md           environment, run times, validation record of this release
```

## Experimental setup

- Outage schedules: the `fact` schedules of the 60 Kyiv outage groups
  (GPV1.1-GPV60.1) from outage-data-ua, 48 half-hour slots per day. Scenario
  days: mild 17 Oct 2026, moderate 24 Nov 2026, severe 7 Nov 2026 (mean outage
  per group 4.3, 9.6 and 19.0 h). Two versions per day: the last published at
  or before 08:30 (`morning`) and the last of the day (`final`); they coincide
  on the mild and moderate days and differ on the severe day.
- District 4 km × 4 km, depot at (0, 2) km; buildings in clusters (max(3, ⌊b/8⌋)
  centres, normal spread 0.35 km), two customers per building on average;
  heights 5, 9, 16, 25 floors with probabilities 0.20, 0.30, 0.35, 0.15; each
  building has a random outage group (independent of location) and, with
  probability 0.25, backup power for the elevator.
- Travel: Euclidean distance × circuity 1.3 at 25 km/h; 1 min between customers
  of one building.
- Service time (1): s⁰ ~ U[2, 5] min plus, with power, min(α + ε(f − 1), γ(f − 1))
  and, without power, γ(f − 1); α = 1 min, ε = 0.1 min/floor, γ = 0.5 min/floor
  (round trips). On floors 2 and 3 the stairs are faster than the elevator.
- Outage-affected customers: floor ≥ 2, an elevator in the building, no backup
  power, and α + ε(f − 1) < γ(f − 1) (floors ≥ 4 at γ = 0.5, ≥ 7 at γ = 0.3,
  ≥ 3 at γ = 1.0). Only their service time depends on power; F_r counts f − 1
  only for these customers served without power, and P3 forbids unpowered
  service only for them.
- Windows: two hours (09-11, ..., 19-21) with probability 0.5, otherwise
  09:00-21:00. Departure from 08:30 (fixed by policy: d_r = max(08:30,
  e_first − τ)), return by 22:00, route duration H ≤ 9 h, fleet ⌈n/25⌉,
  penalty M = 10 000 min per unserved customer.
- n = 50, 100, 150; five instances per size and day (generator seeds 100-104,
  the same customers on all days): 45 instances.
- Search: 40 ruin-and-recreate iterations removing 15% of customers (the
  nearest to a random customer, with a 0-5 min random perturbation of the
  distances), first-improvement relocation, 2-opt* and 2-opt; two restarts
  (search seeds 1, 2), the better plan is kept; the executed plans of both
  seeds are stored in the main experiment.
- Search quality: 21 single-vehicle instances with 8 customers (seeds
  300-306, three days), exact optimum by enumeration of every ordered subset of
  customers, w = 0 and w = 0.25.
- Sensitivity (moderate day, n = 100): γ ∈ {0.3, 0.5, 1.0}; backup share
  {0, 0.25, 0.5}; w ∈ {0, 0.1, 0.25, 0.5, 1}; 30-min buffer before outages;
  no elevator in buildings up to five floors; circuity 1.417; one outage group
  per building cluster.
- Shifts: each group's day pattern shifted by a uniform multiple of 30 min in
  [−30, 30] or [−60, 60] min, five realizations per instance.
- Execution robustness (all seven planners, n = 100, three days, five
  realizations per instance; plans of the main experiment executed causally on
  the final schedule): unannounced emergency outages, in which a share
  ρ ∈ {0.25, 0.5} of the groups loses power for L ∈ {2, 4} h from one start
  drawn uniformly from 09:00, 09:30, ..., 18:00; and air-raid alerts,
  Poisson(λ) per shift with λ ∈ {1, 2}, starts uniform in 08:30-22:00 and
  durations uniform in 30-120 min, during which vehicles halt (travel and
  service pause and resume at the end of the alert; no service starts during
  an alert).

### Identifiers in the code and in the article

| Article | Code (`planners.PLANNERS`) | Planning rule (`timing.py`) | Execution |
|---|---|---|---|
| P0 schedule-blind | `P0` | `BLIND` | `EXECUTE_EARLIEST_START` |
| P0s schedule-blind, pessimistic (no power all day) | `P0s` | `EARLIEST_START` on `Instance.without_power()` | `EXECUTE_EARLIEST_START` |
| P1 earliest-start | `P1` | `EARLIEST_START` | start on arrival |
| P1w earliest-start with stair weight (w = 0.25) | `P1w` | `EARLIEST_START`, cost D_r + w F_r | start on arrival |
| P2 earliest-completion | `P2` | `EARLIEST_COMPLETION` (Prop. 1) | planned waits, power observed |
| P2w effort-aware (w = 0.25) | `P2w` | `EFFORT_AWARE` (Prop. 2) | planned waits, power observed |
| P3 hard-window | `P3` | `HARD_WINDOW` | planned waits, power observed |

| Symbol | Code |
|---|---|
| τ, e_i, l_i, s⁰_i, f_i − 1, q_i | `Instance.travel`, `earliest`, `latest`, `base`, `floors`, `group` (−1 if not outage-affected) |
| P_q, Π_q | `powered_slots`, `power_on`, `n_power_on` |
| α, ε, γ, T₀, T_max, H | `ScenarioParameters.lift_wait`, `lift_per_floor`, `stair_per_floor`, `departure`, `return_deadline`, `max_duration` |
| D_r, F_r, w, M, U | `duration`, `stair_floors`, `weight`, `checks.UNSERVED_PENALTY`, `unserved` |
| O_H, O_T | `overtime_shift`, `overtime_deadline` |

## Requirements

Python 3.12. The results were produced with CPython 3.12.13 on macOS 26.6
(Apple M1); `requirements.txt` pins every package (NumPy 2.5.5, Numba 0.68.1,
SciPy 1.18.1, Matplotlib 3.11.2, pytest, Hypothesis, ruff).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing

```bash
python reproduce.py            # about 1 min: analysis and figures from the archived results
python reproduce.py --quick    # 1-3 min: the whole pipeline on a reduced design
python reproduce.py --full     # about 1-1.5 h with 6-7 workers: all experiments
python -m pytest               # about 10 s
```

Each command first downloads the outage schedules (`scripts/fetch_schedules.py`,
about 15 s; `--quick` only the three scenario days). The archived `results/`
and `figures/` are not modified; output goes to `reproduced/`, `quick/` or
`rerun/`. The default and `--full` runs compare the regenerated files with the
archived ones; runtimes (`cpu.jsonl`, `cpu_*` in `numbers.json`) are excluded.
The scripts can also be run one by one with `PYTHONPATH=src`.

## Data

The outage schedules are the published `fact` schedules of the Kyiv
distribution system operator, collected by
[outage-data-ua](https://github.com/uapowerguardkit/outage-data-ua) (formerly
github.com/Baskerville42/outage-data-ua; MIT, © 2025 Alexander Tartmin). They
are not redistributed. `data/provenance.json` records, for each day from 16
October to 27 November 2026, the commit of the
final version and, for the scenario days, of the 08:30 version, with the
SHA-256 of the downloaded file and of the derived day schedule.
`scripts/fetch_schedules.py` downloads them and stops if a checksum differs.

No OpenStreetMap or LaDe data are used or redistributed; building locations are
synthetic. Buildings, floors, customers and the building-to-group assignment
are synthetic (random); the group is an index 0-59 into the sorted Kyiv group
labels; no real address or location can be derived.

## Licenses

- Code (`*.py`, `src/`, `scripts/`, `tests/`): MIT, see `LICENSE`.
- Instances, results, figures and documentation: CC BY 4.0, see `LICENSE-DATA`.
- Outage schedules: not included; third-party terms in `NOTICE`.
- Dependencies: NumPy (BSD-3-Clause), Numba (BSD-2-Clause), SciPy
  (BSD-3-Clause), Matplotlib (BSD-compatible); not redistributed.

## Citation

Please cite this archive (metadata in `CITATION.cff`) and the article:

Voinikov, M. (2026). Vehicle routing with time windows and outage-dependent
service times: code and data (Version 1.0.0) [Computer software]. Zenodo.
https://doi.org/10.5281/zenodo.24800929

Source repository: https://github.com/voinikovmykola/vrptw-ods
