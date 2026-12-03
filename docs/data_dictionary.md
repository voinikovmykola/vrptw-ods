# Data dictionary

Times are minutes from 00:00 of the scenario day (Kyiv time) unless stated;
durations are minutes. Customers are numbered 1..n; node 0 is the depot.

## data/

### `provenance.json`

| Field | Meaning |
|---|---|
| `source` | repository (and its former address), file, raw URL template, license (MIT, © 2025 Alexander Tartmin), section `fact` |
| `conversion` | rule from hourly states to 48 half-hour slots (`yes`→1,1; `no`→0,0; `first`→0,1; `second`→1,0; `maybe`, `mfirst`, `msecond`→1,1; missing hour→powered), group order, definition of `schedule_sha256` |
| `versions` | meaning of `final` and `morning` |
| `snapshot` | commits after this moment are ignored; it is the moment of the extraction for the study (affects only 27 November, which was not over) |
| `scenario_days` | mild 2026-10-17, moderate 2026-11-24, severe 2026-11-07 |
| `days.<date>.final`, `days.<date>.morning` | `commit` (SHA-1 of outage-data-ua), `committed_at` (UTC), `raw_sha256` (SHA-256 of the downloaded `kyiv.json`), `schedule_sha256` (SHA-256 of the derived day schedule), `groups` (60) |

### `schedules.json` (local, not distributed)

`{"final": {date: {group label: [48 × 0/1]}}, "morning": {date: {...}}}`;
1 = powered in that half-hour slot. Written by `scripts/fetch_schedules.py`.

## instances/

`n<size>_<day>_<k>.json`, 45 files (size 50, 100, 150; day mild, moderate,
severe; k = 0..4, generator seed 100 + k). Buildings, floors, customers and the
building-to-group assignment are synthetic (random); the group is an index
0-59 into the numerically sorted Kyiv group labels (GPV1.1 ... GPV60.1); no
real address or location can be derived. No OpenStreetMap or LaDe data are used.

| Field | Unit / range | Meaning |
|---|---|---|
| `format` | | `outage-vrptw-instance/1` |
| `n`, `vehicles` | | customers; fleet m = ⌈n / 25⌉ |
| `day`, `schedule_version`, `schedule_sha256` | | schedule the instance was generated with (final version); the main experiment plans on the morning version of the same day (see README) |
| `generator_seed`, `parameters` | | seed and all settings of `model.ScenarioParameters` |
| `travel_time_min` | min, (n+1)×(n+1) | travel times τ, full double precision; 1 min between customers of one building |
| `customers[].window_min` | min, [540, 1260] | time window [e_i, l_i]: two hours with probability 0.5, otherwise 09:00-21:00 |
| `customers[].base_service_min` | min, [2, 5] | base handover time s⁰_i |
| `customers[].floor` | 1-25 | floor f_i |
| `customers[].building`, `building_floors` | | building index within the instance; its height (5, 9, 16 or 25) |
| `customers[].group` | 0-59 or null | outage group of the building; null if the building has backup power |
| `customers[].backup_power` | bool | backup power for the elevator |

Elevator and stair times follow from `floor` and `parameters` (`model.service_arrays`).
A customer is outage-affected if the floor is 2 or higher, the building has an
elevator and no backup power, and α + ε(f − 1) < γ(f − 1) (floors 4 and higher
at γ = 0.5); only these customers have an outage group in the model.

## results/

Each experiment directory holds `runs.jsonl` (one JSON object per line, sorted
by the design factors, keys sorted), `plans.jsonl` (where plans are stored) and
`cpu.jsonl` (runtimes, the only values that differ between runs).

### Metrics common to `runs.jsonl`

| Field | Unit | Meaning |
|---|---|---|
| `duration` | min | Σ_r D_r, as executed (D_r = return − departure d_r) |
| `stair_floors` | floors | Σ_r F_r, floors climbed on stairs by outage-affected customers served without power |
| `wait` | min | waiting for windows and for power |
| `late`, `n_late` | min, customers | total lateness Σ max(0, b_i − l_i) and number of late customers |
| `waits_for_power` | visits | visits started at a power-on epoch after the arrival |
| `overtime_shift`, `overtime_deadline`, `overtime` | min | Σ O_H = max(0, D_r − 540), Σ O_T = max(0, return − 22:00), Σ max(O_H, O_T) |
| `unserved` | customers | \|U\| |
| `routes`, `infeasible_routes` | | nonempty routes; routes rejected by the planning rule (always 0 in the results) |

### `main/`

Key: `n`, `day`, `inst` (k), `planner` (P0, P0s, P1, P1w, P2, P2w, P3). Plans
are made on the 08:30 version of the day's schedule and executed on the final
version. Extra fields: `by_seed` (executed `duration`, `stair_floors`,
`n_late`, `late`, `unserved` of the plan of each search seed, keyed by seed),
`m` (fleet), `planned_duration`, `planned_stair_floors` (as planned on the
08:30 version), `smart_late`, `smart_n_late` (P0 plans executed with the
earliest-completion rule), `lemma_on_same_routes` (P1 plans re-timed by
Proposition 1 on the planning schedule, min).
`plans.jsonl`: `routes` (customer sequences), `unserved`, `search_seed`,
`restart_objectives` (objective (3) of each search seed under the planning rule),
`route_metrics` (per route as planned: `duration`, `stair_floors`, `late`,
`n_late`, `overtime_shift`, `overtime_deadline`, `max_labels`),
`executed_route_metrics` (per route as executed).

### `sens/`

Key: `factor`, `value`, `inst`, `planner`; moderate day, n = 100.
Factors: `gamma` (γ, min/floor), `buffer` (half-hours before an outage without
elevator: 0 or 1 = 30 min), `nolift5` (1 = no elevator in buildings up to five
floors; these customers are not outage-affected), `circuity`,
`backup` (share of buildings with backup power), `weight` (w of P2w),
`correlated` (1 = one outage group per building cluster).

### `noise/`, `noise_causal/`

Key: `noise` (±30 or ±60 min), `inst`, `rep` (0-4, shift seed 1000 k + rep),
`planner`. `noise`: P2 re-applies Proposition 1 with the shifted schedule (not
causal). `noise_causal`: decisions planned on the published schedule, power
observed on arrival (`execution.execute_causal`).

### `revision/`

Key: `n`, `inst`, `planner`; severe day only. Plans made on the final
version (look-ahead) and evaluated as planned; `changed_slots` counts
(group, slot) cells that differ between the 08:30 and the final version.

### `settings/`

Key: `day`, `inst`, `planner`, `weight`, `search` (`article`: 40 iterations,
seeds 1-2; `longer`: 80 iterations; `more_restarts`: seeds 1-4); new
instances with seeds 200-204, n = 100, planned on the 08:30 version and
executed on the final version.

### `emergency/`, `alerts/`

Key: `share` and `hours` (emergency: share of groups hit, duration in hours)
or `rate` (alerts: Poisson mean per shift), `day`, `inst`, `rep` (0-4),
`planner`; n = 100. Level 0 (`share` 0 or `rate` 0, `rep` 0) is the undisturbed
causal execution of the same plan. Plans of the main experiment (08:30
version) are executed with `execution.execute_causal` on the final schedule,
with the emergency outage added (`start_slot`: its first half-hour) or with
the alerts (`alerts`: number after merging overlaps, `alert_min`: their total
minutes). Extra metrics: `stair_visits` (visits on stairs because of an
outage), `stairs_or_late` (visits on stairs or late). Random draws:
`default_rng([seed, day index, inst, rep, level index])`, seed 20261201
(emergency) or 20261202 (alerts); the same for every planner.

### Summary files

| File | Content |
|---|---|
| `numbers.json` | every number of the article under its manuscript key (manuscript/EDITLOG.md §4), plus `details` (Wilcoxon tests, block-bootstrap intervals, paired differences), `sens_details`, `noise_causal`, `revision_details`, `settings_check`, `seed_noise` (plans of search seed 2 against seed 1 per planner), `search_quality` |
| `table1.csv`, `table1.md` | Table 2 of the article (main results): n = 100, mean over five instances per day and planner (file name kept for compatibility) |
| `summary_by_day_size.csv` | means per day × size × planner (all nine cells) |
| `robustness.csv` | Table 3 of the article: means per level and planner of `emergency/` and `alerts/` (late customers, lateness, F, duration in hours, visits on stairs or late) |
| `route_measures.json` | F_r per route (median, p90, max), planned stair deliveries, consecutive same-building visits |
| `search_quality.json` | single-vehicle instances with 8 customers (seeds 300-306, three days): exact optimum by enumeration of every ordered subset, value found by the search, customers served by each, gaps; `summary` per stair weight (0, 0.25) |
| `timing_check.json` | oracle check of Propositions 1 and 2 (`n_routes`, `n_feasible`, `n_es_worse`, `n_mismatch`, `n_label_w0_mismatch`, `n_label_checks`, `n_dp_mismatch`, `max_labels`) |

## figures/

`fig1_schedules` (Fig. 1) and `fig2_tradeoffs` (Fig. 2) as PDF and PNG (600 dpi).
