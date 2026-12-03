"""Locations of the inputs and results.

Without ``OUTAGE_VRPTW_RESULTS`` the scripts read and write the archived
``results/`` and ``figures/``. ``reproduce.py`` sets it to a working directory
(``reproduced/``, ``quick/`` or ``rerun/``), so the archived files are not
overwritten.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
PROVENANCE = DATA / "provenance.json"
SCHEDULES = Path(os.environ.get("OUTAGE_VRPTW_SCHEDULES", DATA / "schedules.json"))
INSTANCES = ROOT / "instances"
ARCHIVED_RESULTS = ROOT / "results"
RESULTS = Path(os.environ.get("OUTAGE_VRPTW_RESULTS", ARCHIVED_RESULTS)).resolve()
FIGURES = ROOT / "figures" if RESULTS == ARCHIVED_RESULTS else RESULTS / "figures"
MANUSCRIPT = Path(
    os.environ.get("OUTAGE_VRPTW_MANUSCRIPT", ROOT.parent / "manuscript" / "paper.md")
)
STYLE = Path(__file__).with_name("cct.mplstyle")
