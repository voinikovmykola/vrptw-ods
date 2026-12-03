"""Reproduce the results of the article from this archive.

    python reproduce.py            recompute Tables 2-3, numbers.json and Figs. 1-2 from the
                                   archived results (about 1 min, no search)
    python reproduce.py --quick    whole pipeline on a reduced design (n = 20, one
                                   instance, five iterations; 1-3 min), a smoke test
    python reproduce.py --full     rerun all experiments of the article (about 1.5 h
                                   with 6 workers), then the analysis

The archived results/ and figures/ are never modified: the default run writes to
reproduced/, --quick to quick/, --full to rerun/. The outage schedules are
downloaded first (scripts/fetch_schedules.py) and checked against
data/provenance.json. The default and --full runs compare the regenerated
result files with the archived ones (runtimes excepted) and, if the manuscript
is next to the archive, check the numbers printed in it. Exits with a non-zero
status if a step fails or a file differs.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"
ARCHIVED = ROOT / "results"
# Files whose bytes are compared with the archive; numbers.json without runtimes.
COMPARED = [
    "main/runs.jsonl",
    "main/plans.jsonl",
    "sens/runs.jsonl",
    "sens/plans.jsonl",
    "noise/runs.jsonl",
    "noise_causal/runs.jsonl",
    "revision/runs.jsonl",
    "revision/plans.jsonl",
    "settings/runs.jsonl",
    "settings/plans.jsonl",
    "emergency/runs.jsonl",
    "alerts/runs.jsonl",
    "timing_check.json",
    "search_quality.json",
    "table1.csv",
    "summary_by_day_size.csv",
    "robustness.csv",
    "route_measures.json",
]


def run(script: str, env: dict, *args: str) -> int:
    print(f"\n== {script} {' '.join(args)}", flush=True)
    start = time.perf_counter()
    result = subprocess.run([sys.executable, str(SCRIPTS / script), *args], env=env, cwd=ROOT)
    print(f"== {script}: {time.perf_counter() - start:.0f} s", flush=True)
    return result.returncode


def without_runtimes(path: Path) -> dict:
    numbers = json.loads(path.read_text())
    return {k: v for k, v in numbers.items() if not k.startswith("cpu_")}


def compare_with_archive(output: Path, rerun: bool) -> list[str]:
    differing = []
    names = COMPARED if rerun else [n for n in COMPARED if not n.endswith(".jsonl")]
    if not rerun:
        names = names + ["numbers.json"]
    for name in names:
        new, old = output / name, ARCHIVED / name
        if not new.exists() or new.read_bytes() != old.read_bytes():
            differing.append(name)
    if rerun and without_runtimes(output / "numbers.json") != without_runtimes(
        ARCHIVED / "numbers.json"
    ):
        differing.append("numbers.json (runtimes excepted)")
    return differing


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true")
    mode.add_argument("--full", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    output = ROOT / ("quick" if args.quick else "rerun" if args.full else "reproduced")
    output.mkdir(exist_ok=True)
    # A fresh Numba cache for every run, so nothing compiled by earlier code is reused.
    numba_cache = output / ".numba_cache"
    shutil.rmtree(numba_cache, ignore_errors=True)
    env = dict(
        os.environ,
        PYTHONPATH=str(ROOT / "src"),
        OUTAGE_VRPTW_RESULTS=str(output),
        NUMBA_CACHE_DIR=str(numba_cache),
    )
    # One BLAS/OpenMP thread per worker process, as in the experiments.
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

    fetch = ["--scenario-days-only"] if args.quick else []
    if run("fetch_schedules.py", env, *fetch) != 0:
        sys.exit("the outage schedules are missing or differ from data/provenance.json")

    workers = ["--workers", str(args.workers)]
    if args.quick:
        instances = output / "instances"
        steps = [
            ("make_instances.py", "--quick", "--output", str(instances)),
            ("run_experiments.py", "--quick", "--instances", str(instances), *workers),
            ("timing_check.py", "--quick"),
            ("search_quality.py", "--quick"),
            ("analyze.py", "--quick", "--instances", str(instances)),
            ("make_figures.py",),
        ]
    elif args.full:
        steps = [
            ("make_instances.py", "--check"),
            ("run_experiments.py", *workers),
            ("timing_check.py",),
            ("search_quality.py",),
            ("analyze.py",),
            ("make_figures.py",),
        ]
    else:
        for name in COMPARED:
            if name.endswith(".jsonl"):
                target = output / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ARCHIVED / name, target)
        for name in ("main/cpu.jsonl", "timing_check.json", "search_quality.json"):
            shutil.copy2(ARCHIVED / name, output / name)
        steps = [("analyze.py",), ("make_figures.py",)]

    for script, *script_args in steps:
        if run(script, env, *script_args) != 0:
            sys.exit(f"{script} failed")

    failed = False
    if not args.quick:
        differing = compare_with_archive(output, rerun=args.full)
        print("\nCompared with results/:", "identical" if not differing else differing)
        failed = bool(differing)
        if (ROOT.parent / "manuscript" / "paper.md").exists():
            failed |= run("check_article_values.py", env) != 0
    print(f"\nOutput: {output}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
