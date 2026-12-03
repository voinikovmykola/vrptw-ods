import pytest

from outage_vrptw import paths

needs_schedules = pytest.mark.skipif(
    not paths.SCHEDULES.exists(), reason="run scripts/fetch_schedules.py first"
)
