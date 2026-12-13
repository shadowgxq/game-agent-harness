from random import Random

import pytest

from game_agent_harness.button_timing import ButtonDefaults, ButtonTiming


def test_chord_inherits_tap_varies_independently_and_accounts_for_held_control():
    defaults = ButtonDefaults(pulse_jitter_ms=8, gap_jitter_ms=5, lead_max_ms=4)
    spec = ButtonTiming.from_action({"pulse": 90}, {"hold": "direction", "repeat": 2, "gap_ms": 75}, defaults)
    rng = Random(17)
    plans = [spec.sample(rng) for _ in range(400)]
    assert plans[0] == spec.sample(Random(17))
    assert {p.holds_ms[0] for p in plans} == set(range(82, 99))
    assert {p.gaps_ms[0] for p in plans} == set(range(70, 81))
    assert {p.lead_ms for p in plans} == set(range(5))
    assert any(p.holds_ms[0] != p.holds_ms[1] for p in plans)
    assert spec.max_duration_ms == 4 + 98 * 2 + 80
    for p in plans:
        assert p.duration_ms == sum(p.holds_ms) + p.gaps_ms[0] + p.lead_ms
        assert p.duration_ms <= spec.max_duration_ms


def test_half_millisecond_center_long_hold_and_gap_without_200ms_limit():
    spec = ButtonTiming(426.5, pulse_jitter_ms=5)
    rng = Random(2)
    assert {spec.sample(rng).duration_ms for _ in range(300)} == set(range(422, 432))
    assert spec.max_duration_ms == 431
    assert ButtonTiming(1200, repeat=2, gap=300).sample(rng).duration_ms == 2700
    assert (
        ButtonTiming.from_action({"pulse": 750, "pulse_jitter_ms": 0}, {}, ButtonDefaults(8))
        .sample(rng)
        .duration_ms
        == 750
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"pulse": True},
        {"pulse": float("inf")},
        {"pulse": float("nan")},
        {"pulse": 0},
        {"pulse": 5, "pulse_jitter_ms": 5},
        {"pulse": 3, "repeat": 2, "gap": 22, "gap_jitter_ms": 3},
        {"pulse": 1, "lead_max_ms": -2},
        {"pulse": 10, "pulse_jitter_ms": True},
        {"pulse": 100, "gap": 1},
        {"pulse": 2, "repeat": 0},
    ],
)
def test_invalid_timing_rejected_before_sampling(kwargs):
    with pytest.raises(ValueError):
        ButtonTiming(**kwargs)
