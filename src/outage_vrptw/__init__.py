"""VRPTW with outage-dependent service times.

Numba caches a compiled function by the source file that defines it, and does
not notice changes of the functions it inlines from other modules: after an edit
of ``timing.py`` the cached search of ``search.py`` would keep the old route
timing. The compiled kernels are therefore cached in a directory named after a
hash of all sources of the package, under ``NUMBA_CACHE_DIR`` if it is set and
the system temporary directory otherwise, so any change of the code compiles
afresh.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

from numba.core import config


def _source_hash() -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


CACHE_DIR = (
    Path(os.environ.get("NUMBA_CACHE_DIR") or tempfile.gettempdir())
    / f"outage_vrptw-numba-{_source_hash()}"
)
config.CACHE_DIR = str(CACHE_DIR)
