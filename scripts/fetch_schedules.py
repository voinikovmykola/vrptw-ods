"""Download the outage schedules and write data/schedules.json.

    python scripts/fetch_schedules.py [--scenario-days-only]

Downloads ``data/kyiv.json`` of outage-data-ua at the commits pinned in
data/provenance.json, checks the SHA-256 of every downloaded file and of every
derived day schedule, and writes data/schedules.json with the ``final`` version
of each day of the period and the ``morning`` (08:30) version of the scenario
days. The file is not redistributed with this archive (see NOTICE). Exits with
status 1 if a download fails or a checksum differs. An existing file whose
schedules all match the provenance is kept.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request

from outage_vrptw import design, paths
from outage_vrptw.schedules import day_schedule_from_source, schedule_sha256


def download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "outage-vrptw-archive"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def wanted(provenance: dict, scenario_only: bool) -> list[tuple[str, str, dict]]:
    days = provenance["days"]
    labels = sorted(design.DAYS.values()) if scenario_only else sorted(days)
    return [(day, version, days[day][version]) for day in labels for version in days[day]]


def existing_is_complete(items: list[tuple[str, str, dict]]) -> bool:
    if not paths.SCHEDULES.exists():
        return False
    stored = json.loads(paths.SCHEDULES.read_text())
    for day, version, entry in items:
        schedule = stored.get(version, {}).get(day)
        if schedule is None or schedule_sha256(schedule) != entry["schedule_sha256"]:
            return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenario-days-only", action="store_true")
    args = parser.parse_args()

    provenance = json.loads(paths.PROVENANCE.read_text())
    items = wanted(provenance, args.scenario_days_only)
    if existing_is_complete(items):
        print(f"{paths.SCHEDULES}: all {len(items)} schedules match data/provenance.json")
        return 0

    raw_url = provenance["source"]["raw_url"]
    schedules: dict[str, dict] = {version: {} for version in ("final", "morning")}
    failures = []
    for day, version, entry in items:
        raw = download(raw_url.format(commit=entry["commit"]))
        if hashlib.sha256(raw).hexdigest() != entry["raw_sha256"]:
            failures.append(f"{day} {version}: SHA-256 of kyiv.json differs")
            continue
        schedule = day_schedule_from_source(json.loads(raw), day)
        if schedule_sha256(schedule) != entry["schedule_sha256"]:
            failures.append(f"{day} {version}: SHA-256 of the day schedule differs")
            continue
        schedules[version][day] = schedule
        print(f"{day} {version:8s} {entry['commit'][:10]} ok", flush=True)

    if failures:
        print("\n".join(failures), file=sys.stderr)
        return 1
    paths.SCHEDULES.parent.mkdir(parents=True, exist_ok=True)
    paths.SCHEDULES.write_text(json.dumps(schedules, sort_keys=True, separators=(",", ":")))
    print(f"wrote {paths.SCHEDULES}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
