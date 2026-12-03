# Changelog

All notable changes to this archive. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-03

First public release, accompanying the submission of the article.

### Added

- Package `outage_vrptw` (model, schedules, route timing, search, planners,
  execution, oracles, statistics) and one script per stage, run by `reproduce.py`
  (default, `--quick`, `--full`).
- Main experiment planned on the 08:30 version of the schedule and executed on
  the final version, with the five planners of the article and two baselines:
  P0s (schedule-blind, pessimistic: no power all day) and P1w (earliest start
  with the stair weight w = 0.25); severe-day look-ahead comparison
  (`revision`).
- Causal execution under shifted schedules for all five planners
  (`noise_causal`), sensitivity to one outage group per building cluster, and a
  check of the stair weight and search effort on new instances (`settings`).
- Execution robustness of the main plans (n = 100, all seven planners, five
  realizations per instance, causal execution): unannounced emergency outages
  of a share of the groups (`emergency`) and air-raid alerts that halt the
  vehicles (`alerts`); `robustness.csv` and `emerg_*`, `alerts_*` in
  `numbers.json`.
- Executed metrics of the plans of both search seeds (`by_seed`) and the
  objective of every restart (`restart_objectives`), for the noise level of the
  search.
- `scripts/search_quality.py`: the search against exhaustive enumeration on 21
  single-vehicle instances with 8 customers.
- Structural count of P3 (outage-affected customers whose window has no powered
  instant under the 08:30 schedule), compared instance by instance with the
  customers P3 leaves unserved.
- Enumeration oracles, `timing_check.py`, and a pytest suite with property-based
  tests and regression tests of the compiled search.
- `data/provenance.json` with pinned commits and SHA-256 of the schedules;
  `fetch_schedules.py` instead of a redistributed schedule file.
- Lossless instance export, `check_article_values.py`, CI on Ubuntu and macOS.
- Figures follow the article: `fig1_schedules` (Fig. 1) and `fig2_tradeoffs`
  (Fig. 2: paired per-instance changes in duration and outage-induced stair
  floors F relative to P1, and relative to w = 0 for the stair-weight sweep);
  the service-time breakpoint figure is no longer produced. Section, table and symbol references in code
  and documentation match the article (search Section 3.1, Tables 1-3, T_max).
- The schedule source is cited at its current address,
  github.com/uapowerguardkit/outage-data-ua (formerly
  github.com/Baskerville42/outage-data-ua); the pinned commits are unchanged.

### Changed with respect to the working code of the first manuscript

- Elevator time with power is min(elevator, stairs), so that Propositions 1 and
  2 hold on floors 2 and 3.
- Outage-affected customer: floor ≥ 2, an elevator in the building, no backup
  power, and the elevator strictly faster than the stairs,
  α + ε(f − 1) < γ(f − 1) (floors ≥ 4 at γ = 0.5). F_r counts f − 1 only for
  these customers served without power, and P3 forbids unpowered service only
  for them. The label arrays of Proposition 2 are sized by the proven bound,
  1 + the floors of the outage-affected customers of the route, instead of a
  fixed 32 labels.
- Block bootstrap over the 5 generator seeds (each seed fixes the cluster
  centres of all three sizes and the customers of all three days).
- The compiled Numba kernels are cached in a directory named after a hash of
  the package sources, and `reproduce.py` uses a new cache for every run: Numba
  does not notice changes of functions inlined from other modules, so a stale
  cache could otherwise run the search with outdated route timing. `plan()`
  checks the objective reported by the search against the plan recomputed with
  `timing.py`.
- Result records are sorted and written with sorted keys; runtimes are in
  separate `cpu.jsonl` files.
