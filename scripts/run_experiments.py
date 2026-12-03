"""Run the computational experiments.

    python scripts/run_experiments.py [EXPERIMENT ...] [--workers 6] [--quick]
                                      [--instances DIR]

EXPERIMENT is any of main, sens, noise, noise_causal, revision, settings,
emergency, alerts (default: all). For each experiment the script writes, into
``$OUTAGE_VRPTW_RESULTS/<experiment>/`` (default results/):

- ``runs.jsonl``: one record of metrics per run;
- ``plans.jsonl``: routes, unserved customers, chosen search seed, route metrics;
- ``cpu.jsonl``: runtime of each planning run, s.

Records are sorted by the design factors and written with sorted keys, so the
first two files are identical between runs; only ``cpu.jsonl`` differs.
``--quick`` runs a reduced design (n = 20, one instance, five iterations).
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

from outage_vrptw import paths
from outage_vrptw.experiments import EXPERIMENTS, FULL, JOBS, QUICK, jobs, sort_key


def write_jsonl(path: Path, records: list[dict]) -> None:
    with open(path, "w") as f:
        for record in sorted(records, key=sort_key):
            f.write(json.dumps(record, sort_keys=True) + "\n")


def run(experiment: str, scale, instances_dir: Path, workers: int) -> None:
    job_list = jobs(experiment, scale, instances_dir)
    runs, plans, cpu = [], [], []
    start = time.time()
    with Pool(workers) as pool:
        for k, (r, p, c) in enumerate(pool.imap_unordered(JOBS[experiment], job_list), 1):
            runs += r
            plans += p
            cpu += c
            if k % 25 == 0 or k == len(job_list):
                print(
                    f"{experiment}: {k}/{len(job_list)} jobs, {time.time() - start:.0f} s",
                    flush=True,
                )
    out = paths.RESULTS / experiment
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "runs.jsonl", runs)
    if plans:
        write_jsonl(out / "plans.jsonl", plans)
    write_jsonl(out / "cpu.jsonl", cpu)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiments", nargs="*", metavar="EXPERIMENT")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--instances", type=Path, default=paths.INSTANCES)
    args = parser.parse_args()
    unknown = set(args.experiments) - set(EXPERIMENTS)
    if unknown:
        parser.error(f"unknown experiments: {', '.join(sorted(unknown))}")
    scale = QUICK if args.quick else FULL
    for experiment in args.experiments or EXPERIMENTS:
        run(experiment, scale, args.instances.resolve(), args.workers)


if __name__ == "__main__":
    main()
