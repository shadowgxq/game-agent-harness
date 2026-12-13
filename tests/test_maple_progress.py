"""Replay training stalls without touching a game window."""

import time
from dataclasses import replace

import pytest

from game_agent_harness.input_service import FakeInputService
from game_agent_harness.maple_progress import TrainingProgress
from game_agent_harness.maple_task import TaskSession, task_config
from tests.test_agent import agent_env as agent_env  # noqa: PLC0414
from tests.test_maple_operations import pack, setup_operation


@pytest.mark.parametrize("side", ["left", "right"])
def test_recovery_spans_jump_combos_and_uses_current_permissions(side):
    p = TrainingProgress(3)
    state = {"exp_bar": 486, "level_signature": "93"}
    p.observe(state)
    attack, jump = "attack_" + side, "jump_" + side
    for action in [attack, jump, attack, "pickup", "primary_skill"]:
        p.record(action, state)
    assert p.reposition
    options = {a: a for a in [jump, attack, "primary_skill", "wings", "jump"]}
    assert set(p.candidates(options)) == {"wings", "jump"}
    p.record("wings", state)
    assert not p.reposition
    assert attack not in p.candidates(options)
    for action in ["primary_skill"] * 3:
        p.record(action, state)
    assert "wings" not in p.candidates(options)
    p.observe(dict(state, exp_bar=487))
    assert not p.reposition and p.candidates(options) == options


def test_level_up_and_delayed_exp_both_cancel_recovery():
    p = TrainingProgress(3)
    state = {"exp_bar": 486, "level_signature": "93"}
    p.observe(state)
    for action in ["attack_left", "attack_right", "primary_skill"]:
        p.record(action, state)
    p.observe(dict(state, level_signature="94"))
    assert not p.reposition and p.attacks == 0
    p.observe(state)
    for action in ["attack_right"] * 3:
        p.record(action, state)
    p.observe(dict(state, exp_bar=490))
    assert not p.reposition and p.avoid_side is None


def test_training_breaks_empty_attacks_and_reobserves_after_one_move(env):
    _, clock, store = env
    p, pixels, m = setup_operation(env)
    frame = pack(p, pixels, 0)
    backend = FakeInputService(clock)
    seen = []

    class Source:
        def next_frame(self):
            time.sleep(0.001)
            now = clock.advance(20)
            return replace(frame, frame_id=str(now), captured_mono_ms=now)

    class Worker:
        def observe(self, *args):
            return "上层" if "上层" in args[-1] else "93"

        def plan_steps(self, image, plan, state, choices, feedback):
            seen.append("batch")
            if len(seen) > 1:
                assert "attack_right" not in choices
                assert feedback["action"] == "wings"
                return "wait", {}
            return ["attack_right"] * 5, {}

        def choose(self, image, plan, state, choices, feedback):
            seen.append("recover")
            assert "经验条未变" in plan["objective"]
            assert "上层" in plan["objective"] and "drop_through" not in choices
            assert "attack_right" not in choices and "jump_right" not in choices
            assert "primary_skill" not in choices and not state.get("unconfirmed")
            assert "wings" in choices
            return "wings", {}

    def check(window):
        if len(seen) == 3:
            return "stop"

    result = TaskSession(
        task_config(True), clock, p, m, Worker(), Source(), backend, "s", 12, window_check=check
    ).run()
    assert result["reason"] == "stop" and result["released"] and not backend.held_controls
    assert seen == ["batch", "recover", "batch"]
    assert [op["action"] for op in result["operations"]] == ["attack_right"] * 3 + ["wings"]
    assert store.since(m.task, kind="reposition")[0]["side"] == "right"


def test_recovery_respects_visible_layer_and_current_skill_slots():
    p = TrainingProgress(3)
    state = {"exp_bar": 486, "level_signature": "93"}
    p.observe(state)
    for action in ["attack_right"] * 3 + ["jump_left"] + ["attack_left"] * 3:
        p.record(action, state)
    assert p.reposition
    options = {"wings": "高跳", "drop_through": "下跳", "jump_right": "右跳", "jump_left": "左跳"}
    assert set(p.candidates(options, "上层")) == {"wings", "jump_right"}
    assert set(p.candidates(options, "下层")) == {"drop_through", "jump_right"}
    assert set(p.candidates(options, "同层")) == {"jump_right"}
    assert set(p.candidates(options, "不清楚")) == {"jump_right", "wings", "drop_through"}
    assert p.candidates({"jump_right": "右跳"}) == {"jump_right": "右跳"}
