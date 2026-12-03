"""Outage schedules of the Kyiv outage groups.

Source: the file ``data/kyiv.json`` of outage-data-ua, which republishes the
schedules of the distribution system operator. The ``fact`` section holds, for a
day and each outage group (``GPV1.1`` ... ``GPV60.1``), the state of every hour
1-24. Each hour is split into two half-hour slots, so a day schedule is a 0/1
vector of 48 slots, 1 = powered. ``P_q`` of the article is the set of powered
slots of group ``q``, and the power-on epochs ``Pi_q`` are the starts of slots
at which power returns.

The local file ``data/schedules.json`` (written by ``scripts/fetch_schedules.py``,
not redistributed) has two versions per day:

- ``final``: the last version published on the day;
- ``morning``: the last version published at or before 08:30 Kyiv time, the
  depot departure, i.e. the schedule a dispatcher had when the plan was made.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

KYIV = ZoneInfo("Europe/Kyiv")
SLOTS_PER_DAY = 48
SLOT_MIN = 30.0
VERSIONS = ("final", "morning")

# Power in the (first, second) half of an hour for each state of outage-data-ua.
# "maybe", "mfirst" and "msecond" mark a possible outage; the study treats them
# as powered, because only confirmed outages stop the elevator in the scenario.
STATE_TO_POWER = {
    "yes": (1, 1),
    "no": (0, 0),
    "first": (0, 1),
    "second": (1, 0),
    "maybe": (1, 1),
    "mfirst": (1, 1),
    "msecond": (1, 1),
}


def group_sort_key(label: str) -> tuple[int, ...]:
    """Numeric order of group labels: GPV1.1, GPV2.1, ..., GPV60.1."""
    return tuple(int(x) for x in label[3:].split("."))


def hours_to_slots(hours: dict[str, str]) -> list[int]:
    """48 half-hour slots of one group from the 24 hourly states of the source.

    A missing hour counts as powered, as in the extraction used for the article;
    an unknown state raises ``KeyError``.
    """
    slots = []
    for hour in range(1, 25):
        slots.extend(STATE_TO_POWER[hours.get(str(hour), "yes")])
    return slots


def day_schedule_from_source(source: dict, day: str) -> dict[str, list[int]]:
    """The ``fact`` schedule of ``day`` (YYYY-MM-DD) in a parsed ``kyiv.json``."""
    for timestamp, groups in source["fact"]["data"].items():
        if datetime.fromtimestamp(int(timestamp), KYIV).date().isoformat() == day:
            return {label: hours_to_slots(hours) for label, hours in groups.items()}
    raise ValueError(f"kyiv.json has no fact schedule for {day}")


def schedule_sha256(schedule: dict[str, list[int]]) -> str:
    """SHA-256 of a day schedule in canonical JSON (sorted keys, no spaces)."""
    text = json.dumps(schedule, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def load_day_schedule(path: Path, day: str, version: str = "final") -> dict[str, list[int]]:
    with open(path) as f:
        return json.load(f)[version][day]


def power_matrix(schedule: dict[str, list[int]]) -> np.ndarray:
    """``PW[q, k]`` = 1 if group ``q`` (in numeric label order) is powered in slot ``k``."""
    labels = sorted(schedule, key=group_sort_key)
    return np.array([schedule[label] for label in labels], dtype=np.int64)


def power_on_epochs(power: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Power-on epochs ``Pi_q`` in minutes from midnight.

    Returns ``ON[q, :NON[q]]``, the epochs of group ``q`` in increasing order, and
    ``NON``. Unused entries of ``ON`` are 1e9. Midnight is not an epoch: the day
    starts in the state of slot 0.
    """
    n_groups = power.shape[0]
    on = np.full((n_groups, SLOTS_PER_DAY), 1e9)
    n_on = np.zeros(n_groups, dtype=np.int64)
    for q in range(n_groups):
        for k in range(1, SLOTS_PER_DAY):
            if power[q, k] == 1 and power[q, k - 1] == 0:
                on[q, n_on[q]] = SLOT_MIN * k
                n_on[q] += 1
    return on, n_on


def with_pre_outage_buffer(power: np.ndarray, slots: int) -> np.ndarray:
    """Treat the ``slots`` half-hours before each outage as unpowered.

    Models couriers who stop using the elevator shortly before a scheduled outage.
    """
    out = power.copy()
    for q in range(power.shape[0]):
        for k in range(1, SLOTS_PER_DAY):
            if power[q, k] == 0 and power[q, k - 1] == 1:
                out[q, max(0, k - slots) : k] = 0
    return out


def shift_schedule(power: np.ndarray, max_shift_min: int, rng: np.random.Generator) -> np.ndarray:
    """Shift each group's whole day pattern by a random multiple of 30 min.

    The shift is uniform on {-max_shift_min, ..., +max_shift_min} in half-hour
    steps, independent across groups, and cyclic over the day (``np.roll``): a
    block moved past midnight reappears at the other end of the day. This is the
    "actual" schedule of the noise experiment.
    """
    out = power.copy()
    k_max = max_shift_min // 30
    for q in range(power.shape[0]):
        shift = rng.integers(-k_max, k_max + 1)
        if shift:
            out[q] = np.roll(power[q], shift)
    return out


def emergency_outage(
    power: np.ndarray,
    share: float,
    hours: float,
    first_start_slot: int,
    last_start_slot: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, int]:
    """An unannounced emergency outage on top of the schedule.

    ``round(share * groups)`` groups, drawn without replacement, lose power for
    ``hours`` from one start slot drawn uniformly from
    ``first_start_slot..last_start_slot`` (one grid event per realization); the
    outage is cut at midnight. Returns the new matrix, the groups hit and the
    start slot.
    """
    n_groups = power.shape[0]
    hit = np.sort(rng.choice(n_groups, size=round(share * n_groups), replace=False))
    start = int(rng.integers(first_start_slot, last_start_slot + 1))
    out = power.copy()
    out[np.ix_(hit, np.arange(start, min(start + round(2 * hours), power.shape[1])))] = 0
    return out, hit, start


def mean_outage_hours(schedule: dict[str, list[int]]) -> float:
    """Hours without power per group, averaged over the groups of a day."""
    return sum(SLOTS_PER_DAY - sum(v) for v in schedule.values()) / len(schedule) / 2
