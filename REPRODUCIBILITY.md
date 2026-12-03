# Reproducibility record

Validation of release 1.0.0 (November 2026).

## Environment

|          | Experiments of this release |
| -------- | --------------------------- |
| OS / CPU | macOS 26.6.2, arm64 (Apple M1, 8 cores) |
| Python   | CPython 3.12.13 |
| Packages | as pinned in `requirements.txt` (NumPy 2.5.5, Numba 0.68.1, llvmlite 0.50.0, SciPy 1.18.1, Matplotlib 3.11.2, pytest 9.2.0, Hypothesis 6.170.17, ruff 0.17.6) |
| Workers  | 7 processes, one BLAS/OpenMP thread each |

Random numbers:

| Use | Generator and seed |
| --- | --- |
| instance generator | `numpy.random.default_rng(100 + k)`, k = 0..4 (main); 200 + k (settings check) |
| search | NumPy's legacy generator inside Numba, `np.random.seed(s)` at the start of `search.solve`, s = 1, 2 (1-4 in the restart check) |
| schedule shifts | `default_rng(1000 k + rep)`, rep = 0..4 |
| timing check | `default_rng(20261127)` |
| search quality | `default_rng(300 + k)`, k = 0..6, each scenario day; search seeds 1, 2 |
| emergency outages | `default_rng([20261201, day index, k, rep, level])`, rep = 0..4 |
| air-raid alerts | `default_rng([20261202, day index, k, rep, level])`, rep = 0..4 |
| bootstrap | `default_rng(20261127)`, 10 000 replicates |
| Hypothesis tests | `derandomize=True` |

The search keeps the legacy generator of the first version on purpose: Numba
holds its state per process, separately from NumPy, and seeds it on every call,
so runs are reproducible; switching to `numpy.random.Generator` would change
every plan and break the comparison below.

Compiled code: Numba caches a compiled function by the file that defines it
and does not notice changes of the functions it inlines from other modules, so
after an edit of `timing.py` a cached search could keep the old route timing.
During validation this once made the P1w search ignore the stair weight. The
kernels are therefore cached in a directory named after a hash of all package
sources (`outage_vrptw/__init__.py`), `reproduce.py` uses a new cache
directory for every run, and `plan()` stops if the objective reported by the
search differs from the objective of the returned plan recomputed with
`timing.py`. The archived results were computed with an empty cache.

## Commands and run times (Apple M1, 7 workers)

| Command | Time |
| --- | --- |
| `scripts/fetch_schedules.py` (46 files) | 15 s |
| `scripts/run_experiments.py`: main / sens / noise / noise_causal / revision / settings | 1133 / 956 / 70 / 143 / 290 / 1194 s (63 min in total) |
| `scripts/run_experiments.py`: emergency / alerts | 501 / 307 s |
| `scripts/timing_check.py`, `scripts/search_quality.py` | 15 s, 30 s |
| `scripts/analyze.py`, `scripts/make_figures.py` | 5 s, 3 s |
| `python reproduce.py` | 8 s |
| `python -m pytest` | 20 s (including Numba compilation) |

## Procedure and result

1. **Baseline.** The working code of the revised model (`code/` of the
   manuscript project: min(elevator, stairs) service time, label arrays sized by
   1 + the route's total floors) was run with 6 workers into `code/results_v2`
   (main, sens, noise). In that baseline every plan was made and evaluated on
   the final version of the day's schedule.
2. **Refactoring.** The code was reorganised into `src/outage_vrptw` and
   `scripts/` (renaming, one instance tuple for the kernels, named tolerances,
   explicit state mapping, sorted output). The arithmetic of the timing and the
   search, including the order of every floating-point operation and the
   random stream, is unchanged. The generator gives bit-identical arrays; the
   45 instances in `instances/` are exported without loss and load back bit for
   bit (`tests/test_instances.py`); `make_instances.py --check` regenerates
   them byte for byte on the reference platform. On Linux x86-64 (CI), NumPy
   may round uniform draws differently in the last bit (fused multiply-add on
   arm64), so regenerated base handover times can differ from the archived
   ones by about 1e-16 relative; the test compares them with a relative
   tolerance of 1e-12, and the plans made on the archived and the regenerated
   instance coincide. The main experiment and the revision check read the
   archived instances, so this does not affect them.
3. **Change of design.** As decided for the revision, the main experiment now
   plans on the 08:30 version of each day's schedule and executes on the final
   version. The two versions are identical on the mild and moderate days. On
   the severe day (7 November) they differ in 124 of the 60 × 48 cells
   (94 within 09:00-21:00, 104 within 08:30-22:00; all 60 groups changed).
4. **Comparison with `code/results_v2`** (every field of every v2 record except
   `cpu`; float values compared for exact equality):

   | v2 file | Records | Result |
   | --- | --- | --- |
   | `main.jsonl`, mild and moderate days | 150 | all identical |
   | `main.jsonl`, severe day | 75 | identical to `results/revision/runs.jsonl` (the same plans made on the final version); `results/main` differs by design (plans made on the 08:30 version): 20 records equal (P0 plans ignore the schedule; and 5 others), 55 differ |
   | `sens.jsonl` | 280 | all identical |
   | `noise.jsonl` | 150 | all identical |

   This comparison was made before the definition of outage-affected
   customers (step 5); the only field of v2 not reproduced then was
   `lemma_on_same_routes` in the 60 P1 records of `sens.jsonl`, which this
   release does not write. Numbers that pool the severe day change because of
   the new design, not because of the code.
5. **Outage-affected customers.** F_r and the hard windows of P3 were then
   restricted to outage-affected customers (floor ≥ 2, elevator, no backup
   power, α + ε(f − 1) < γ(f − 1)), and the baselines P0s and P1w were added.
   The service times do not change, so P0, P1 and P2 make the same plans as in
   step 4, with the same durations and lateness; F_r, P2w and P3 change. The
   instance files are unchanged (`make_instances.py --check`). The customers
   P3 leaves unserved are, in each of the 45 instances, exactly the
   outage-affected customers whose window contains no powered instant of the
   08:30 schedule (`p3_unserved_equals_structural`); P0s is never late.
6. **Determinism.** Result and plan files are sorted by the design factors and
   written with sorted keys; runtimes are in `cpu.jsonl`. Two runs with one and
   two workers give byte-identical files (`tests/test_determinism.py`), and
   `python reproduce.py` regenerates `numbers.json`, Tables 2-3, the summaries and
   the route measures identical to `results/`.
7. **Timing check** (`results/timing_check.json`): 12 000 random routes (6 000
   from the scenario instances, 6 000 synthetic with floors 1-3, fractional
   arrivals, window ends on slot boundaries and backup power), 5 084 feasible:
   Proposition 1 equals the oracle on every route (0 mismatches); the
   earliest-start rule is worse or infeasible on 58 routes (0.48% of all, 1.1%
   of the feasible ones); the label procedure with w = 0 equals Proposition 1
   on every route, and with w ∈ {0.1, 0.25, 0.5, 1} it equals complete
   enumeration in all 19 224 checks. Largest label set: 4 on the checked
   routes, 9 on 3 000 long routes (10-30 customers), 7 in all P2w plans of the
   main and sensitivity experiments.
8. **Search quality** (`results/search_quality.json`): on 21 single-vehicle
   instances with 8 customers the search finds the optimum of every ordered
   subset whenever it serves as many customers as the optimum (15 of 21, gap
   0, for w = 0 and w = 0.25); in the other 6 it serves one customer fewer (an
   optimum needs an early and a late window on one shift-limited route), and
   more iterations or restarts do not change this. In the main experiment
   P0-P2w serve every customer.
9. **Execution robustness** (`emergency/`, `alerts/`, `robustness.csv`).
   The plans of the main experiment (n = 100, all days, all seven planners)
   are made again with the same seeds and executed causally on the final
   schedule with emergency outages or air-raid alerts. Level 0 of both
   experiments reproduces the executed metrics of `main/runs.jsonl` on every
   record (`robustness_base_equals_main`). Adding these experiments left the
   result files of the other six experiments byte-identical (rerun with a
   fresh cache and compared) and every earlier key of `numbers.json`
   unchanged. Alert rule: vehicles halt during an alert (travel and service
   pause and resume at its end, no service starts during it, the power state
   is observed when service starts); waiting for windows or power is not
   affected.
10. **Tests and style.** `python -m pytest`: 46 tests pass (Hypothesis: 400
   examples for each timing property). `ruff check` and `ruff format --check`
   report no issues; `python reproduce.py` regenerates `results/` identically.
11. **Article check.** `check_article_values.py --template
    manuscript/paper.template.md` compares every number printed in the
    article with `numbers.json`.

## Execution policies

- **Main experiment.** P0, P0s, P1 and P1w start on arrival under the final schedule.
  P2, P2w and P3 keep their customer sequence and their planned decisions to
  wait for power (taken on the 08:30 version); on arrival the courier sees
  whether the elevator works; if it does not and the plan waits here, the
  courier waits until the planned power-on epoch (if it is not after the window
  end) and then takes the elevator if power has actually returned, or the
  stairs if not. Lateness and overtime are recorded. When the two versions
  coincide, this is exactly the plan (checked in `tests/test_timing.py`).
- **noise** (as in the first manuscript, kept for comparison): P0 and P1 start
  on arrival under the shifted schedule; P2 re-applies Proposition 1 with the
  shifted schedule, i.e. it knows the shifted power-on epochs in advance. This
  is not a causal policy.
- **noise_causal**: all five planners, with the main-experiment policy above
  under the shifted schedule.

## Statistics

Relative differences are ratios of totals over the stated instances; shares are
means of per-instance shares. The Wilcoxon signed-rank test is
`scipy.stats.wilcoxon(d, zero_method="wilcox", correction=False, method="auto")`,
two-sided, on the 45 paired differences (zeros dropped). Generator seed
100 + k gives the same customers on the three days and the same cluster centres
for the three sizes, so the 45 instances form 5 blocks of nine; 95% confidence
intervals resample these blocks (`numbers.json`, `details`). The p-values are
descriptive.

## Formula and parameter map

| Article | Value | Code |
| --- | --- | --- |
| (1) s⁰ | U[2, 5] min | `ScenarioParameters.base_service_min` |
| (1) α, ε, γ | 1 min, 0.1, 0.5 min/floor | `lift_wait`, `lift_per_floor`, `stair_per_floor` |
| (1) elevator time with power | min(α + ε(f − 1), γ(f − 1)) | `model.service_arrays` |
| backup power | probability 0.25 per building, group −1 | `backup_share` |
| (2) departure | d_r = max(T₀, e_first − τ₀,first) | `timing.departure_time` |
| T₀, T_max, H | 08:30, 22:00, 540 min | `departure`, `return_deadline`, `max_duration` |
| (3) M | 10 000 min | `checks.UNSERVED_PENALTY` |
| (3) w of P2w | 0.25 min/floor | `planners.PLANNERS["P2w"]` |
| Proposition 1 | two candidates | `timing.evaluate_route`, `EARLIEST_COMPLETION` |
| Proposition 2 | Pareto labels, capacity 1 + Σ(f − 1) over outage-affected customers | `timing.label_route` |
| outage-affected | f ≥ 2, elevator, no backup, α + ε(f − 1) < γ(f − 1) | `model.service_arrays` (group −1 otherwise) |
| fleet | ⌈n/25⌉ | `customers_per_vehicle` |
| windows | 2 h with probability 0.5, else 09:00-21:00 | `model.WINDOWS_H` |
| district, speed, circuity | 4 km, 25 km/h, 1.3 | `side_km`, `speed_kmh`, `circuity` |
| cluster centres, spread | max(3, ⌊b/8⌋), σ = 0.35 km | `buildings_per_cluster`, `cluster_sd_km` |
| customer jitter, depot | σ = 0.01 km, (0, 2) km | `entrance_sd_km`, `generate_instance` |
| same building | 1 min | `same_building_min` |
| search | 40 iterations, 15% removed, seeds 1, 2, 0-5 min removal noise | `design.ITERATIONS`, `RUIN_SHARE`, `SEARCH_SEEDS`, `search.REMOVAL_NOISE_MIN` |
| tolerances | 1e-6 moves, 1e-9 insertion, labels, lateness | `checks.py` |

## Changes with respect to the code of the first manuscript

- min(elevator, stairs) with power (floors 2-3), so that Propositions 1 and 2
  hold; the label arrays use the proven bound instead of 32 labels.
- F_r and the hard windows of P3 only for outage-affected customers; baselines
  P0s and P1w; executed plans of both search seeds; search quality against
  enumeration; block bootstrap over the 5 generator seeds.
- Main experiment: plan on the 08:30 version, execute on the final version.
- Instances exported at full precision and loaded by the main experiment
  (the first version rounded travel and service times to 0.01 min).
- Explicit state mapping of the schedules with an error on unknown states; the
  schedules are downloaded at pinned commits instead of being redistributed.
- New: causal noise, correlated groups, settings check on new instances,
  overtime split O_H/O_T, route-level measures, oracle tests.
