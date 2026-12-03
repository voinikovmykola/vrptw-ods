"""Result files are identical between runs and worker counts; runtimes are kept apart."""

import os
import subprocess
import sys
from pathlib import Path

from conftest import needs_schedules

ROOT = Path(__file__).resolve().parents[1]


def run(output: Path, workers: int, instances: Path) -> None:
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), OUTAGE_VRPTW_RESULTS=str(output))
    script = ROOT / "scripts" / "run_experiments.py"
    args = ["main", "noise_causal", "--quick", "--instances", str(instances)]
    subprocess.run(
        [sys.executable, str(script), *args, "--workers", str(workers)], env=env, check=True
    )


@needs_schedules
def test_results_are_deterministic(tmp_path):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    instances = tmp_path / "instances"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "make_instances.py"),
            "--quick",
            "--output",
            str(instances),
        ],
        env=env,
        check=True,
    )
    run(tmp_path / "a", 1, instances)
    run(tmp_path / "b", 2, instances)
    for name in ("main/runs.jsonl", "main/plans.jsonl", "noise_causal/runs.jsonl"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
    assert "cpu" not in (tmp_path / "a" / "main" / "runs.jsonl").read_text()
