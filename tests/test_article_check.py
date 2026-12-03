import json
import os
import subprocess
import sys
from pathlib import Path

from check_article_values import compare

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "check_article_values.py"
ENV = dict(os.environ, PYTHONPATH=str(ROOT / "src"))


def test_printed_precision():
    assert compare("31.5", 31.46)[0]
    assert not compare("31.4", 31.46)[0]
    assert compare("< 0.001", 2e-9)[0]
    assert compare("3–17", "3.1–17.2")[0]
    assert compare("−2.4", -2.43)[0]
    assert compare("150 customers, severe", "150 customers, severe")[0]


def test_exit_status(tmp_path):
    (tmp_path / "numbers.json").write_text(json.dumps({"a": 12.34, "b": 5}))
    (tmp_path / "template.md").write_text("Floors fell by ⟦NUM:a⟧% in ⟦NUM:b⟧ cases.\n")
    run = [sys.executable, str(SCRIPT), "--numbers", str(tmp_path / "numbers.json")]
    run += ["--template", str(tmp_path / "template.md"), "--paper"]
    (tmp_path / "good.md").write_text("Floors fell by 12.3% in 5 cases.\n")
    (tmp_path / "bad.md").write_text("Floors fell by 12.4% in 5 cases.\n")
    assert subprocess.run([*run, str(tmp_path / "good.md")], env=ENV).returncode == 0
    assert subprocess.run([*run, str(tmp_path / "bad.md")], env=ENV).returncode == 1
