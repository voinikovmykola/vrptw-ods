"""Experimental design: scenario days, instance sizes, seeds and factor levels.

Every experiment script takes its settings from here, so that the numbers of the
article (Section 4) appear in one place.
"""

from __future__ import annotations

# Period of the archived schedules used for the "mean outage per group" range.
PERIOD = ("2026-10-16", "2026-11-27")

# Scenario days: mean outage per group 4.3, 9.6 and 19.0 h (Fig. 1).
DAYS = {"mild": "2026-10-17", "moderate": "2026-11-24", "severe": "2026-11-07"}
DAY_ORDER = ("mild", "moderate", "severe")

PLANNER_ORDER = ("P0", "P1", "P2", "P2w", "P3")
# The main experiment adds two baselines: P0s, schedule-blind and pessimistic (no
# power all day), and P1w, earliest start with the stair weight of P2w.
MAIN_PLANNERS = ("P0", "P0s", "P1", "P1w", "P2", "P2w", "P3")

SIZES = (50, 100, 150)
INSTANCES = range(5)
# Instance k of a size uses generator seed 100 + k on every day, so the three days
# share the same customers and differ only in the outage schedule.
INSTANCE_SEED_BASE = 100
# Unused instance seeds for the check of the tuned settings (decision F1).
NEW_INSTANCE_SEED_BASE = 200

# Ruin-and-recreate search (Section 3, search procedure): iterations, share of customers removed,
# restarts with search seeds 1, 2; the best plan of the restarts is kept.
ITERATIONS = 40
RUIN_SHARE = 0.15
SEARCH_SEEDS = (1, 2)

# Sensitivity analysis on the moderate day, n = 100 (Section 4, sensitivity analysis).
SENSITIVITY_SIZE = 100
SENSITIVITY_DAY = "moderate"
SENSITIVITY = {
    # factor: (levels, planners)
    "gamma": ((0.3, 0.5, 1.0), PLANNER_ORDER),
    "buffer": ((0, 1), ("P0", "P1", "P2w", "P3")),
    "nolift5": ((0, 1), ("P0", "P1", "P2w", "P3")),
    "circuity": ((1.3, 1.417), ("P0", "P1", "P2w", "P3")),
    "backup": ((0.0, 0.25, 0.5), ("P0", "P1", "P2w", "P3")),
    "weight": ((0.0, 0.1, 0.25, 0.5, 1.0), ("P2w",)),
}
# Added for this release: one outage group per building cluster (decision D8).
CORRELATED_GROUPS = ((0, 1), PLANNER_ORDER)

# Deviation of the actual from the published schedule (Section 4, schedule revision and deviations).
NOISE_LEVELS_MIN = (30, 60)
NOISE_REPLICATES = 5
NOISE_PLANNERS = ("P0", "P1", "P2")
# The causal variant also includes P2w and P3.
CAUSAL_NOISE_PLANNERS = PLANNER_ORDER

# Execution robustness (Section 4, emergency outages and air-raid alerts, Table 3;
# main plans, n = 100, all days; causal
# execution on the final schedule): unannounced emergency outages and air-raid alerts, five
# realizations per instance. The random draws depend on the day, the instance,
# the realization and the level, not on the planner, so the planners face the
# same disruptions.
ROBUSTNESS_SIZE = 100
ROBUSTNESS_REPLICATES = 5
EMERGENCY_SEED = 20261201
EMERGENCY_SHARES = (0.25, 0.5)  # share of outage groups hit
EMERGENCY_HOURS = (2, 4)
EMERGENCY_START_SLOTS = (18, 36)  # start uniform on 09:00, 09:30, ..., 18:00
ALERT_SEED = 20261202
ALERT_RATES = (1, 2)  # Poisson mean of alerts per shift (08:30-22:00)
ALERT_DURATION_MIN = (30.0, 120.0)  # uniform

# Plan on the 08:30 version, execute on the final version of the same day.
REVISION_SIZES = SIZES

# Check of the settings on new instances (decision F1): stair weight and search effort.
SETTINGS_CHECK_SIZE = 100
SETTINGS_CHECK_WEIGHTS = (0.0, 0.1, 0.25, 0.5, 1.0)
SETTINGS_CHECK_SEARCH = {
    # label: (iterations, search seeds)
    "article": (ITERATIONS, SEARCH_SEEDS),
    "longer": (2 * ITERATIONS, SEARCH_SEEDS),
    "more_restarts": (ITERATIONS, (1, 2, 3, 4)),
}
SETTINGS_CHECK_PLANNERS = ("P1", "P2", "P2w")

# Search quality against exhaustive enumeration: single-vehicle instances with
# SEARCH_QUALITY_SIZE customers, generator seeds 300 + k on each scenario day.
SEARCH_QUALITY_SIZE = 8
SEARCH_QUALITY_INSTANCES = range(7)
SEARCH_QUALITY_SEED_BASE = 300
SEARCH_QUALITY_WEIGHTS = (0.0, 0.25)

BOOTSTRAP_SEED = 20261127
BOOTSTRAP_REPLICATES = 10000
