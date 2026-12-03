"""Constants of the objective and numerical tolerances, with the reason for each."""

from __future__ import annotations

# Penalty M per unserved customer in objective (3), in minutes. It exceeds any
# route duration (at most H = 540 min), so serving a customer always pays.
UNSERVED_PENALTY = 10000.0

# Cost of an infeasible route. Any value above every feasible cost would do.
INFEASIBLE = 1e9

# Penalty added in the comparison of restarts when a plan has an infeasible route;
# only a plan without infeasible routes can then be the best of the restarts.
INFEASIBLE_PLAN_PENALTY = 1e7

# A move is accepted when it lowers the cost by more than MOVE_TOL minutes, so that
# rounding differences of equal-cost alternatives cannot make the search cycle.
MOVE_TOL = 1e-6

# Best insertion keeps the first of several positions whose costs differ by less
# than INSERTION_TOL; the result then does not depend on the last bits of a sum.
INSERTION_TOL = 1e-9

# Floor totals of labels are integers, so any tolerance below 1 separates them.
DOMINANCE_TOL = 1e-9

# A customer is counted as late when its lateness exceeds LATE_TOL minutes.
LATE_TOL = 1e-9

# Comparison of route costs with an enumeration oracle in the tests and in
# scripts/timing_check.py. Both sides add the same minutes in a different order.
ORACLE_TOL = 1e-6


# Relative tolerance between the objective the search reports and the objective
# of the returned plan recomputed route by route (the sums run in another order).
OBJECTIVE_TOL = 1e-9


class CheckError(Exception):
    """A result or an input violates an invariant of the model."""
