"""Training statistics use corroborated frames and never assign EXP to a key."""

import json

import pytest

from game_agent_harness.maple_progress import TrainingProgress
from tests.test_agent import Roles, agent_env as agent_env, manager
from tests.test_manager_training import TRAINING, observed, stage


def hud(total=100, x=90, level="93"):
    return dict(observed(), exp_total=total, exp_bp=1800, level_estimate=level, minimap_xy=[x, 40])


def attack(x=90, action="attack_right", **overrides):
    return dict(dict(action=action, before=hud(x=x), after=hud(x=x), frame="private",
                     accepted=True, confirmed=False, effect="unknown", unverified_reason="target_bar_unverified"),
                **overrides)


def test_capture_windows_exclude_old_frames_and_reset_on_level_change():
    p = TrainingProgress(3, 2)
    for ms in range(0, 70_001, 100):
        p.sample(hud(100 + ms // 1000), ms)
    report = p.metrics.report()
    assert report["last_15s"] == dict(exp_gain=15, observed_ms=15000, readable_fraction=1.0)
    assert report["last_60s"] == dict(exp_gain=60, observed_ms=60000, readable_fraction=1.0)
    assert len(p.metrics.frames) == 601
    p.sample(hud(170), 70_200)
    assert p.metrics.report()["no_gain_ms"] == 200
    p.sample(hud(3, level="94"), 70_300)
    p.record(attack())  # Late feedback from level 93 must not rewind the frame stream.
    assert p.baseline["level_estimate"] == "94" and p.best_gain is None and not p.recent
    assert p.metrics.report()["last_60s"]["exp_gain"] is None
    p.sample(hud(7, level="94"), 70_400)
    assert p.metrics.report()["last_15s"]["exp_gain"] == 4


def test_unreadable_or_rolled_back_hud_is_not_zero_gain():
    p = TrainingProgress(3, 2)
    p.sample(hud(), 10)
    p.sample(hud(None), 110)
    p.sample(hud(95), 210)
    report = p.summary(hud(None))
    assert report["diagnosis"] == "exp_unreadable" and report["no_gain_ms"] is None
    assert report["last_15s"]["exp_gain"] is None
    assert report["last_15s"]["readable_fraction"] == 0.333
    p.sample(hud(), 510)
    assert p.metrics.report()["no_gain_ms"] == 0
    p.sample(hud(120), 610)
    assert p.metrics.report()["last_15s"]["exp_gain"] == 20


@pytest.mark.parametrize("change", [
    {"action": "attack_left"}, {"x": 99}, {"after": hud(None)}, {"stop_reason": "target_lost"},
    {"stop_reason": "slot_changed"}, {"stop_reason": "position_changed"},
    {"unverified_reason": "incomplete_hit_evidence"}, {"effect": "visible_hit", "confirmed": True},
])
def test_recovery_needs_consistent_local_evidence(change):
    p = TrainingProgress(3, 2)
    p.record(attack())
    p.record(attack(**change))
    p.record(attack())
    assert not p.repeated_attack([90, 40])
    p.record(attack())
    p.record(attack())
    assert p.repeated_attack([90, 40]) == "attack_right"
    assert not p.repeated_attack([98, 40])
    p.observe(hud(120))
    assert not p.recent and not p.needs_review() and not p.hint([90, 40])


def test_idle_exp_is_visible_but_cannot_support_cloud_strategy(env):
    roles = Roles(stage())
    m = manager(env, roles)
    p = m.track_training(dict(no_progress_skills=3, max_failed_reviews=2))
    m.start("scene", hud(), TRAINING)
    m.pending[0].result(timeout=2)
    m.poll(hud())
    p.sample(hud(), 10)
    p.sample(hud(160), 110)
    assert p.metrics.report()["input_started"] is False
    p.begin_input()
    p.sample(hud(160), 210)
    m.record(attack(confirmed=True, effect="visible_hit", before=hud(160), after=hud(160)))
    assert p.actions_since_gain == 1
    assert p.metrics.report()["exp_before_first_input"] == 60
    m.close("stop", released=True)
    assert env[2].since(m.task, kind="summary")[0]["assessment"] == "uncertain"


def test_short_memory_distinguishes_returned_position_and_unverified_motion():
    p = TrainingProgress(3, 2)
    for i in range(10):
        p.record(attack(x=90 + 8 * (i % 2), action="move_right", confirmed=True,
                        effect="progress_right", motion={"stop_reason": "reached"}))
    assert p.diagnosis(hud(x=98)) == "revisited_position" and p.hint([98, 40])
    assert len(p.recent) == 6
    p.record(attack(action="move_left", duration_ms=700, motion={"stop_reason": "stalled"}))
    p.record(attack(action="jump", duration_ms=95))
    stats = p.metrics.report()
    assert stats["stalled_movement_ms"] == 700 and stats["unverified_movement_ms"] == 95


def test_existing_luna_request_receives_summary_without_new_calls_or_raw_trace(env):
    _, clock, _ = env
    roles = Roles(stage(), stage())
    m = manager(env, roles)
    p = m.track_training(dict(no_progress_skills=3, max_failed_reviews=2))
    try:
        m.start("scene", hud(), TRAINING)
        m.pending[0].result(timeout=2)
        clock.advance(600)
        m.poll(hud())
        p.sample(hud(), 10)
        for i in range(3):
            m.record(attack())
        m.discard("target_changed", wait_ms=450, anchor_tags="private")
        p.sample(hud(), 210)
        assert p.review_due()
        m.request_review("no_progress", "private", hud(), allow_recovery=True)
        m.pending[0].result(timeout=2)
        clock.advance(800)
        m.poll(hud())
        assert [role for role, _ in roles.calls] == ["sol", "luna"]
        data = roles.calls[-1][1]["training"]
        assert data["diagnosis"] == "repeated_unverified_attack"
        assert data["actions_since_gain"] == 3 and len(data["recent"]) == 3
        assert data["discard_fraction"] == .25 and data["discarded_wait_ms"] == 450
        assert "private" not in json.dumps(data)
        assert p.metrics.report()["manager_wait_ms"] == 1400
        assert not p.recent
    finally:
        m.close("stop", released=True)
