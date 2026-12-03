"""Generate the instances of the main experiment and export them.

    python scripts/make_instances.py [--output DIR] [--quick] [--check]

Writes ``n<size>_<day>_<k>.json`` for the sizes, days and instances of the design
(45 files; with ``--quick`` the reduced design). ``--check`` compares freshly
generated files with those in DIR byte for byte and exits with status 1 on any
difference, instead of writing.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from outage_vrptw import design, paths
from outage_vrptw.experiments import FULL, QUICK, instance_name, scenario_instance
from outage_vrptw.model import export_instance
from outage_vrptw.schedules import load_day_schedule


def write_all(output: Path, scale) -> list[str]:
    output.mkdir(parents=True, exist_ok=True)
    names = []
    for n in scale.sizes:
        for day in design.DAY_ORDER:
            schedule = load_day_schedule(paths.SCHEDULES, design.DAYS[day])
            for k in scale.instances:
                instance = scenario_instance(n, day, design.INSTANCE_SEED_BASE + k)
                name = instance_name(n, day, k)
                export_instance(instance, output / name, schedule)
                names.append(name)
    return names


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=paths.INSTANCES)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    scale = QUICK if args.quick else FULL
    if not args.check:
        names = write_all(args.output, scale)
        print(f"wrote {len(names)} instances to {args.output}")
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        names = write_all(Path(tmp), scale)
        differing = [
            name
            for name in names
            if (Path(tmp) / name).read_bytes() != (args.output / name).read_bytes()
        ]
    if differing:
        print(f"{len(differing)} instances differ: {', '.join(differing)}")
        return 1
    print(f"all {len(names)} instances in {args.output} equal the generator output")
    return 0


if __name__ == "__main__":
    sys.exit(main())
