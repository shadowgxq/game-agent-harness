from random import Random

import pytest

from game_agent_harness.button_timing import ButtonDefaults, ButtonTiming, sample_hold_ms


def test_sample_does_not_extend_a_short_budget():
    rng = Random(7)
    for limit in (1, 4, 40, 5000):
        assert {sample_hold_ms(rng, limit, ceiling_ms=limit) for _ in range(10000)} == set(
            range(max(1, limit - 20), limit + 1)
        )


def test_weighted_taps_favor_the_center_and_reach_both_tails():
    rng = Random(19)
    offsets = [sample_hold_ms(rng, 90) - 90 for _ in range(20000)]
    assert min(offsets) == -20 and max(offsets) == 20
    assert 0.60 < sum(abs(x) <= 8 for x in offsets) / len(offsets) < 0.71
    assert abs(sum(offsets) / len(offsets)) < 0.3


def test_pairs_keep_empirical_frequencies_and_reserve_only_the_longest_complete_row():
    a, b = (97, 99, 131), (62, 102, 325)
    spec = ButtonTiming.from_action({"pulse": 90, "pair_samples_ms": [a, b, b]},
                                    {"repeat": 2, "gap_ms": 75, "hold": "left"}, ButtonDefaults(20, 0, 12))
    assert spec.max_duration_ms == sum(b) + 12
    assert spec.hold_bounds == (62, 325)
    rng = Random(8)
    plans = [spec.sample(rng) for _ in range(2000)]
    rows = [(p.holds_ms[0], p.gaps_ms[0], p.holds_ms[1]) for p in plans]
    assert set(rows) == {a, b}
    assert .63 < rows.count(b) / len(rows) < .70
    assert all(p.duration_ms <= spec.max_duration_ms for p in plans)


def test_repeated_attacks_draw_new_holds_and_keep_one_direction():
    from types import SimpleNamespace
    from unittest.mock import Mock

    from game_agent_harness.maple_queue import ActionBuffer

    rng = Mock()
    rng.choice.side_effect = (1100, 1757)
    rng.randint.return_value = 3
    spec = ButtonTiming.from_action({"pulse": 110}, {"hold": "move_left"},
                                    ButtonDefaults(8, 0, 4), hold_samples_ms=(1100, 1757))
    queue = ActionBuffer()
    ticket = SimpleNamespace(task="test", revision=1, generation=1)
    queue.origin = (None, SimpleNamespace(guard_epoch=1), ticket)
    queue.deadline = 2400
    queue.until = queue.repeat_until = 1200
    queue.steps.append(SimpleNamespace(option_id="attack_left"))
    session = SimpleNamespace(
        timing_rng=rng, now=lambda: 0, deadline=5000, control_hz=30, window_ms=200,
        profile=SimpleNamespace(timings={"attack_left": spec}),
        guard=SimpleNamespace(guard_epoch=1), manager=SimpleNamespace(permits=lambda *_: True),
    )
    plan = queue.attack_train(session, ticket, "attack_left", spec.sample(rng))
    assert plan.holds_ms == (1100, 1757)
    assert plan.gaps_ms == (33,) and plan.lead_ms == 3
    assert rng.choice.call_count == 2
    rng.randint.assert_called_once_with(0, 4)


def test_chord_inherits_tap_varies_independently_and_accounts_for_held_control():
    defaults = ButtonDefaults(pulse_jitter_ms=8, gap_jitter_ms=5, lead_max_ms=4)
    spec = ButtonTiming.from_action({"pulse": 90}, {"hold": "direction", "repeat": 2, "gap_ms": 75}, defaults)
    rng = Random(17)
    plans = [spec.sample(rng) for _ in range(3000)]
    assert plans[0] == spec.sample(Random(17))
    assert {p.holds_ms[0] for p in plans} == set(range(82, 99))
    assert {p.gaps_ms[0] for p in plans} == set(range(70, 81))
    assert {p.lead_ms for p in plans} == set(range(5))
    assert any(p.holds_ms[0] != p.holds_ms[1] for p in plans)
    assert spec.max_duration_ms == 4 + 98 * 2 + 80
    for p in plans:
        assert p.duration_ms == sum(p.holds_ms) + p.gaps_ms[0] + p.lead_ms
        assert p.duration_ms <= spec.max_duration_ms


def test_recorded_holds_preserve_both_groups_and_exclude_the_gap_between_them():
    samples = (1100, 1117, 1757, 1928)
    spec = ButtonTiming(110, hold_samples_ms=samples)
    rng = Random(7)
    plans = [spec.sample(rng) for _ in range(100)]
    assert {p.duration_ms for p in plans} == set(samples)
    assert all(p.holds_ms == (p.duration_ms,) and not p.gaps_ms for p in plans)
    assert spec.max_duration_ms == 1928


def test_half_millisecond_center_long_hold_and_gap_without_200ms_limit():
    spec = ButtonTiming(426.5, pulse_jitter_ms=5)
    rng = Random(2)
    assert {spec.sample(rng).duration_ms for _ in range(1000)} == set(range(422, 432))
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
        {"pulse": 110, "hold_samples_ms": (True,)},
        {"pulse": 110, "hold_samples_ms": (0,)},
        {"pulse": 110, "hold_samples_ms": (1117,), "pulse_jitter_ms": 1},
        {"pulse": 110, "hold_samples_ms": (1117,), "repeat": 2, "gap": 75},
        {"pulse": 90, "pair_samples_ms": ((90, 100, 200),)},
        {"pulse": 90, "repeat": 2, "gap": 75, "pair_samples_ms": ((90, 19, 200),)},
        {"pulse": 90, "repeat": 2, "gap": 75, "pair_samples_ms": ((90, 80, False),)},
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
