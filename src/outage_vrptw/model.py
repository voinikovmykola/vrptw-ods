"""Semi-synthetic instances of the VRPTW with outage-dependent service times.

Real input: the outage schedule of the 60 Kyiv outage groups on a given day.
Synthetic (random, seeded): building locations in a square district, building
heights, the outage group and backup power of each building, customers, their
floors, time windows and base handover times. No real address or location can
be derived from an instance; the group is an index 0-59 into the numerically
sorted Kyiv group labels.

Service-time parameters of equation (1): alpha = ``lift_wait``, eps =
``lift_per_floor``, gamma = ``stair_per_floor``. With power the courier takes
the faster of elevator and stairs, ``lift_time = min(alpha + eps (f - 1), gamma (f - 1))``,
so the service time never rises at a power-on epoch.

A customer is outage-affected if the floor is 2 or higher, the building has an
elevator and no backup power, and the elevator is strictly faster than the
stairs, alpha + eps (f - 1) < gamma (f - 1) (floors 4 and higher with the base
parameters). Only for these customers does the service time depend on power;
the others get group -1, so their floors never count in F_r and the hard
windows of P3 do not apply to them.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from . import schedules
from .schedules import power_matrix, power_on_epochs, schedule_sha256, with_pre_outage_buffer

FORMAT = "outage-vrptw-instance/1"

# Twelve equally likely window choices: six two-hour windows and six copies of
# the whole delivery day, so a customer has a two-hour window with probability 0.5.
WINDOWS_H = ((9, 11), (11, 13), (13, 15), (15, 17), (17, 19), (19, 21)) + ((9, 21),) * 6


@dataclass(frozen=True)
class ScenarioParameters:
    """Generator settings; the defaults are the scenario of the article (Table 1)."""

    side_km: float = 4.0  # square district
    speed_kmh: float = 25.0  # urban van speed
    circuity: float = 1.3  # road distance / straight-line distance
    customers_per_building: float = 2.0
    buildings_per_cluster: int = 8  # number of cluster centres = max(3, buildings // 8)
    cluster_sd_km: float = 0.35  # spread of buildings around a centre
    entrance_sd_km: float = 0.01  # spread of customers of one building
    same_building_min: float = 1.0  # walk between entrances of one building
    floor_mix: tuple[tuple[int, float], ...] = ((5, 0.20), (9, 0.30), (16, 0.35), (25, 0.15))
    base_service_min: tuple[float, float] = (2.0, 5.0)  # s0, uniform
    lift_wait: float = 1.0  # alpha, min, round trip
    lift_per_floor: float = 0.10  # eps, min per floor, round trip
    stair_per_floor: float = 0.50  # gamma, min per floor, round trip
    backup_share: float = 0.25  # buildings with backup power for elevators
    departure: float = 8 * 60 + 30  # T0, 08:30
    return_deadline: float = 22 * 60  # T_max, 22:00
    max_duration: float = 540.0  # H, shift length
    windows_h: tuple[tuple[int, int], ...] = WINDOWS_H
    customers_per_vehicle: int = 25  # fleet m = ceil(n / 25)
    pre_outage_buffer_slots: int = 0  # half-hours before an outage without elevator
    no_lift_max_floors: int = 0  # buildings up to this height have no elevator
    group_per_cluster: bool = False  # all buildings of a cluster share one group


@dataclass(frozen=True, eq=False)
class Instance:
    """One instance; arrays are indexed by node, 0 = depot."""

    n: int
    vehicles: int
    travel: np.ndarray  # tau, min
    earliest: np.ndarray  # e_i, min from midnight
    latest: np.ndarray  # l_i
    base: np.ndarray  # s0_i
    lift_time: np.ndarray  # min(alpha + eps (f - 1), gamma (f - 1)); stairs if no elevator
    stair_time: np.ndarray  # gamma (f - 1)
    floors: np.ndarray  # f_i - 1, floors climbed on stairs
    group: np.ndarray  # outage group q_i; -1 if the customer is not outage-affected
    building_group: np.ndarray  # group of the building, -1 with backup power
    powered_slots: np.ndarray  # P_q as 0/1 per half-hour slot
    power_on: np.ndarray  # Pi_q
    n_power_on: np.ndarray
    building: np.ndarray  # building of node i (-1 for the depot)
    height: np.ndarray  # floors of the building of node i
    backup: np.ndarray  # whether the building of node i has backup power
    day: str
    version: str
    seed: int
    params: ScenarioParameters = field(default_factory=ScenarioParameters)

    def timing_data(self) -> tuple:
        """Arrays in the order expected by the kernels of ``timing.py``."""
        return (
            self.travel,
            self.earliest,
            self.latest,
            self.base,
            self.lift_time,
            self.stair_time,
            self.floors,
            self.group,
            self.powered_slots,
            self.power_on,
            self.n_power_on,
            float(self.params.departure),
            float(self.params.return_deadline),
            float(self.params.max_duration),
        )

    def with_power(self, powered_slots: np.ndarray) -> Instance:
        """The same customers under another schedule (a revised or shifted version)."""
        power_on, n_power_on = power_on_epochs(powered_slots)
        return replace(self, powered_slots=powered_slots, power_on=power_on, n_power_on=n_power_on)

    def without_power(self) -> Instance:
        """The same customers with every group unpowered all day."""
        return self.with_power(np.zeros_like(self.powered_slots))


def generate_instance(
    n: int,
    day_schedule: dict[str, list[int]],
    seed: int,
    params: ScenarioParameters | None = None,
    day: str = "",
    version: str = "final",
) -> Instance:
    """Random instance with ``n`` customers under the given day schedule."""
    p = params or ScenarioParameters()
    rng = np.random.default_rng(seed)
    powered = power_matrix(day_schedule)
    if p.pre_outage_buffer_slots:
        powered = with_pre_outage_buffer(powered, p.pre_outage_buffer_slots)
    power_on, n_power_on = power_on_epochs(powered)
    n_groups = powered.shape[0]

    n_buildings = max(1, int(round(n / p.customers_per_building)))
    centres = rng.uniform(0, p.side_km, size=(max(3, n_buildings // p.buildings_per_cluster), 2))
    cluster = rng.integers(0, len(centres), n_buildings)
    xy_building = centres[cluster] + rng.normal(0, p.cluster_sd_km, size=(n_buildings, 2))
    xy_building = np.clip(xy_building, 0, p.side_km)
    heights = np.array([f for f, _ in p.floor_mix])
    weights = np.array([w for _, w in p.floor_mix])
    building_floors = rng.choice(heights, size=n_buildings, p=weights / weights.sum())
    building_group = rng.integers(0, n_groups, n_buildings)
    backup = rng.random(n_buildings) < p.backup_share
    if p.group_per_cluster:
        # Each cluster takes the group of its first building; no extra random draws,
        # so everything else equals the instance with independent groups.
        first_building = {}
        for b in range(n_buildings):
            first_building.setdefault(cluster[b], b)
        building_group = np.array([building_group[first_building[c]] for c in cluster])

    building = rng.integers(0, n_buildings, n)
    floor = np.array([rng.integers(1, building_floors[b] + 1) for b in building])
    depot = np.array([[0.0, p.side_km / 2]])  # on the district edge
    xy = np.vstack([depot, xy_building[building] + rng.normal(0, p.entrance_sd_km, size=(n, 2))])
    km = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1)) * p.circuity
    travel = km / p.speed_kmh * 60.0
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            if i != j and building[i - 1] == building[j - 1]:
                travel[i, j] = p.same_building_min

    choice = rng.integers(0, len(p.windows_h), n)
    earliest = np.zeros(n + 1)
    latest = np.full(n + 1, 1e9)
    earliest[1:] = [p.windows_h[c][0] * 60 for c in choice]
    latest[1:] = [p.windows_h[c][1] * 60 for c in choice]
    base = np.zeros(n + 1)
    base[1:] = rng.uniform(*p.base_service_min, n)

    group_or_backup = np.where(backup[building], -1, building_group[building])
    floors, lift_time, stair_time, group = service_arrays(
        floor, building_floors[building], group_or_backup, p
    )
    return Instance(
        n=n,
        vehicles=int(np.ceil(n / p.customers_per_vehicle)),
        travel=travel,
        earliest=earliest,
        latest=latest,
        base=base,
        lift_time=lift_time,
        stair_time=stair_time,
        floors=floors,
        group=group,
        building_group=np.concatenate(([-1], group_or_backup)),
        powered_slots=powered,
        power_on=power_on,
        n_power_on=n_power_on,
        building=np.concatenate(([-1], building)),
        height=np.concatenate(([0], building_floors[building])),
        backup=np.concatenate(([False], backup[building])),
        day=day,
        version=version,
        seed=seed,
        params=p,
    )


def service_arrays(floor, height, group_or_backup, p: ScenarioParameters):
    """Per-node floors climbed, elevator and stair times and outage group (node 0 = depot).

    ``group_or_backup`` is the group of each customer's building, -1 with backup power.
    The returned group is -1 for every customer who is not outage-affected.
    """
    n = len(floor)
    floors = np.zeros(n + 1)
    floors[1:] = floor - 1
    stair_time = np.zeros(n + 1)
    stair_time[1:] = p.stair_per_floor * (floor - 1)
    lift_time = np.zeros(n + 1)
    lift_time[1:] = np.where(floor > 1, p.lift_wait + p.lift_per_floor * (floor - 1), 0.0)
    lift_time = np.minimum(lift_time, stair_time)
    if p.no_lift_max_floors:
        walk = np.zeros(n + 1, dtype=bool)
        walk[1:] = height <= p.no_lift_max_floors
        lift_time[walk] = stair_time[walk]
    group = np.full(n + 1, -1, dtype=np.int64)
    group[1:] = group_or_backup
    group[lift_time >= stair_time] = -1
    return floors, lift_time, stair_time, group


def export_instance(instance: Instance, path: Path, day_schedule: dict[str, list[int]]) -> None:
    """Write an instance as JSON without loss of precision; no coordinates are stored."""
    record = {
        "format": FORMAT,
        "n": instance.n,
        "vehicles": instance.vehicles,
        "day": instance.day,
        "schedule_version": instance.version,
        "schedule_sha256": schedule_sha256(day_schedule),
        "generator_seed": instance.seed,
        "parameters": asdict(instance.params),
        "travel_time_min": instance.travel.tolist(),
        "customers": [
            {
                "id": i,
                "window_min": [float(instance.earliest[i]), float(instance.latest[i])],
                "base_service_min": float(instance.base[i]),
                "floor": int(instance.floors[i]) + 1,
                "building": int(instance.building[i]),
                "building_floors": int(instance.height[i]),
                "group": None
                if instance.building_group[i] < 0
                else int(instance.building_group[i]),
                "backup_power": bool(instance.backup[i]),
            }
            for i in range(1, instance.n + 1)
        ],
    }
    Path(path).write_text(json.dumps(record, sort_keys=True) + "\n")


def load_instance(path: Path, schedules_path: Path) -> Instance:
    """Read an exported instance and attach its outage schedule.

    The schedule is taken from the local ``schedules.json``; its SHA-256 must match
    the one recorded in the instance.
    """
    record = json.loads(Path(path).read_text())
    if record["format"] != FORMAT:
        raise ValueError(f"{path}: unknown format {record['format']}")
    params = ScenarioParameters(
        **{
            key: tuple(tuple(x) if isinstance(x, list) else x for x in value)
            if isinstance(value, list)
            else value
            for key, value in record["parameters"].items()
        }
    )
    day_schedule = schedules.load_day_schedule(
        schedules_path, record["day"], record["schedule_version"]
    )
    if schedule_sha256(day_schedule) != record["schedule_sha256"]:
        raise ValueError(f"{path}: the schedule of {record['day']} differs from the instance")
    powered = power_matrix(day_schedule)
    if params.pre_outage_buffer_slots:
        powered = with_pre_outage_buffer(powered, params.pre_outage_buffer_slots)
    power_on, n_power_on = power_on_epochs(powered)

    customers = record["customers"]
    n = record["n"]
    earliest = np.zeros(n + 1)
    latest = np.full(n + 1, 1e9)
    base = np.zeros(n + 1)
    for c in customers:
        earliest[c["id"]], latest[c["id"]] = c["window_min"]
        base[c["id"]] = c["base_service_min"]
    floor = np.array([c["floor"] for c in customers])
    height = np.array([c["building_floors"] for c in customers])
    group_or_backup = np.array([-1 if c["group"] is None else c["group"] for c in customers])
    floors, lift_time, stair_time, group = service_arrays(floor, height, group_or_backup, params)
    return Instance(
        n=n,
        vehicles=record["vehicles"],
        travel=np.array(record["travel_time_min"]),
        earliest=earliest,
        latest=latest,
        base=base,
        lift_time=lift_time,
        stair_time=stair_time,
        floors=floors,
        group=group,
        building_group=np.concatenate(([-1], group_or_backup)),
        powered_slots=powered,
        power_on=power_on,
        n_power_on=n_power_on,
        building=np.array([-1] + [c["building"] for c in customers]),
        height=np.concatenate(([0], height)),
        backup=np.array([False] + [c["backup_power"] for c in customers]),
        day=record["day"],
        version=record["schedule_version"],
        seed=record["generator_seed"],
        params=params,
    )
