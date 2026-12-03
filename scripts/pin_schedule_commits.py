"""Find and pin the outage-data-ua commits behind data/provenance.json.

    python scripts/pin_schedule_commits.py [--first 2026-10-16] [--last 2026-11-27]

For every day of the period this records the last commit of ``data/kyiv.json``
made on that day (Kyiv time), but not after the moment of the extraction
for the study (``--snapshot``), and, for the three scenario days, the last commit
at or before 08:30. Each file is downloaded once to record its SHA-256 and the
SHA-256 of the derived day schedule. The GitHub API allows 60 requests per hour
without a token; set GITHUB_TOKEN for more.

This script was run once to write data/provenance.json. Reproducing the study
needs only scripts/fetch_schedules.py, which uses the pinned commits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import urllib.request
from datetime import date, datetime, time, timedelta

from outage_vrptw import design, paths
from outage_vrptw.schedules import KYIV, day_schedule_from_source, schedule_sha256

REPO = "uapowerguardkit/outage-data-ua"
FILE = "data/kyiv.json"
API = f"https://api.github.com/repos/{REPO}/commits"
# The schedules of the study were extracted shortly after this commit, so the last
# day of the period, 27 November, is the version published by then, not the
# final one of that day.
SNAPSHOT = "2026-11-26T22:33:05+00:00"
RAW = f"https://raw.githubusercontent.com/{REPO}/{{commit}}/{FILE}"


def get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "outage-vrptw-archive"})
    token = os.environ.get("GITHUB_TOKEN")
    if token and url.startswith("https://api.github.com"):
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def last_commit(day: date, until: time, snapshot: datetime) -> dict:
    """Last commit of the file between 00:00 and ``until`` Kyiv time of ``day``,
    not later than ``snapshot``."""
    since = datetime.combine(day, time(0, 0), KYIV)
    end = min(datetime.combine(day, until, KYIV), snapshot)
    query = (
        f"{API}?path={FILE}&per_page=1&since={since.isoformat()}&until={end.isoformat()}".replace(
            "+", "%2B"
        )
    )
    commits = json.loads(get(query))
    if not commits:
        raise SystemExit(f"no commit of {FILE} on {day} before {until}")
    return {"commit": commits[0]["sha"], "committed_at": commits[0]["commit"]["committer"]["date"]}


def describe(entry: dict, day: str) -> dict:
    raw = get(RAW.format(commit=entry["commit"]))
    schedule = day_schedule_from_source(json.loads(raw), day)
    return {
        **entry,
        "raw_sha256": hashlib.sha256(raw).hexdigest(),
        "schedule_sha256": schedule_sha256(schedule),
        "groups": len(schedule),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--first", default=design.PERIOD[0])
    parser.add_argument("--last", default=design.PERIOD[1])
    parser.add_argument(
        "--snapshot",
        default=SNAPSHOT,
        help="ignore commits after this moment (ISO 8601); default: the extraction for the study",
    )
    args = parser.parse_args()
    snapshot = datetime.fromisoformat(args.snapshot)

    days = {}
    day = date.fromisoformat(args.first)
    while day <= date.fromisoformat(args.last):
        label = day.isoformat()
        versions = {"final": describe(last_commit(day, time(23, 59, 59), snapshot), label)}
        if label in design.DAYS.values():
            versions["morning"] = describe(last_commit(day, time(8, 30), snapshot), label)
        days[label] = versions
        print(label, versions["final"]["commit"][:10], flush=True)
        day += timedelta(days=1)

    provenance = {
        "source": {
            "repository": f"https://github.com/{REPO}",
            "file": FILE,
            "raw_url": RAW,
            "license": "MIT",
            "copyright": "Copyright (c) 2025 Alexander Tartmin",
            "primary_source": "schedules of the Kyiv distribution system operator (DSO), "
            "republished by outage-data-ua",
            "section": "fact",
        },
        "conversion": {
            "slots": "hour h (1-24) gives slots 2h-2 and 2h-1 of 30 min; 1 = powered",
            "states": {
                "yes": [1, 1],
                "no": [0, 0],
                "first": [0, 1],
                "second": [1, 0],
                "maybe": [1, 1],
                "mfirst": [1, 1],
                "msecond": [1, 1],
            },
            "missing_hour": "powered",
            "group_order": "numeric order of the labels GPV1.1 ... GPV60.1",
            "schedule_sha256": "SHA-256 of the day schedule as JSON with sorted keys "
            "and separators (',', ':')",
        },
        "versions": {
            "final": "last commit of data/kyiv.json on the day, Kyiv time, not later "
            "than the snapshot",
            "morning": "last commit at or before 08:30 Kyiv time (depot departure); "
            "scenario days only",
        },
        "scenario_days": design.DAYS,
        "snapshot": args.snapshot,
        "days": days,
    }
    paths.PROVENANCE.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
    print(f"wrote {paths.PROVENANCE}")


if __name__ == "__main__":
    main()
