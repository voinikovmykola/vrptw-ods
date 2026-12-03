import numpy as np
import pytest

from outage_vrptw.schedules import (
    hours_to_slots,
    power_on_epochs,
    schedule_sha256,
    shift_schedule,
    with_pre_outage_buffer,
)


def test_hourly_states_become_half_hour_slots():
    hours = {str(h): "yes" for h in range(1, 25)}
    hours.update({"9": "first", "10": "no", "11": "second", "12": "maybe"})
    slots = hours_to_slots(hours)
    assert len(slots) == 48
    assert slots[16:24] == [0, 1, 0, 0, 1, 0, 1, 1]


def test_unknown_state_is_an_error():
    with pytest.raises(KeyError):
        hours_to_slots({"1": "unknown"})


def test_power_on_epochs_and_buffer():
    power = np.ones((1, 48), dtype=np.int64)
    power[0, 20:24] = 0
    on, n_on = power_on_epochs(power)
    assert n_on[0] == 1 and on[0, 0] == 24 * 30.0
    buffered = with_pre_outage_buffer(power, 1)
    assert buffered[0, 19] == 0 and buffered[0, 18] == 1


def test_shift_is_reproducible_and_keeps_outage_hours():
    power = np.ones((5, 48), dtype=np.int64)
    power[:, 10:20] = 0
    a = shift_schedule(power, 60, np.random.default_rng(3))
    b = shift_schedule(power, 60, np.random.default_rng(3))
    assert np.array_equal(a, b)
    assert np.array_equal(a.sum(axis=1), power.sum(axis=1))


def test_schedule_hash_ignores_key_order():
    assert schedule_sha256({"a": [1], "b": [0]}) == schedule_sha256({"b": [0], "a": [1]})
