"""Direction and jump decisions from synthetic frames, with an isolated input ledger."""

from dataclasses import replace

import pytest
import yaml

from game_agent_harness.contracts import CandidateSnapshot
from game_agent_harness.decision import compile_options
from game_agent_harness.input_service import FakeInputService
from game_agent_harness.maple_intent import IntentTrail, decode_intent, intent_request
from game_agent_harness.maple_realtime import VisualHistory, domains, prompt_for
from game_agent_harness.maple_task import TaskSession, task_config
from tests.test_agent import agent_env as agent_env  # noqa: PLC0414
from tests.test_maple_operations import Observer, pack, setup_operation


@pytest.mark.parametrize(
    "dx,dy,expected",
    [
        (-270, -180, "jump_left"),
        (240, -220, "jump_right"),
        (420, 0, "jump_right"),
        (0, -115, "double_jump"),
        (0, -240, "wings"),
        (0, 210, "drop_through"),
        (80, 0, "attack_right"),
    ],
)
def test_jump_priority_in_both_prompts(env, dx, dy, expected):
    profile, pixels, manager = setup_operation(env)
    manager.close("stop", released=True)
    view = profile.scene.read(pack(profile, pixels, 1), "s")
    x, y = view.player
    view = replace(view, tags=((x + dx - 42, y + dy - 20),))
    available = profile.available(view)
    assert next(iter(available)) == expected
    state = VisualHistory().state(view, {}, [])
    if view.tag_layer != "same":
        assert state["target_offset_px"] == {"dx": dx, "dy": dy}
    snap = CandidateSnapshot(
        "set", "s", 1, "frame", 1, compile_options(available, view.xy), 32
    )
    fields = domains(snap, view.targets)
    plan = {"objective": "练级", "success": "经验", "interrupt": "中止"}
    normal = prompt_for(plan, state, snap, None, fields, view)
    assert expected in normal.split("优先核对：")[-1]
    fast, _, _ = intent_request(plan, state, None, fields, view)
    if expected in ("jump_left", "jump_right", "double_jump"):
        assert "优先核对 ready_" + expected in fast
    if expected in ("jump_left", "jump_right"):
        view.obs.player_state["lateral_landings"] = []
        assert expected not in profile.available(view)


@pytest.mark.parametrize("lost", [False, True])
def test_lateral_jump_rechecks_landings_during_inference(env, lost):
    profile, pixels, manager = setup_operation(env)
    manager.close("stop", released=True)
    view = profile.scene.read(pack(profile, pixels, 1), "s")
    view.obs.player_state["lateral_landings"] = ["right"]
    trail = IntentTrail()
    for ms in (31, 61, 91):
        state = dict(view.obs.player_state)
        if lost and ms == 61:
            state["lateral_landings"] = []
        current = replace(
            view,
            obs=replace(view.obs, captured_mono_ms=ms, player_state=state),
            play=view.play ^ 255,
        )
        trail.add(current)
    visual = {"risk": "clear", "footing": "standing", "landing_horizontal": "right"}
    assert not view.matches_scene(current)
    assert trail.matches(view, current, "jump_right", visual) == (not lost)
    assert not trail.matches(view, current, "jump_left", visual)


@pytest.mark.parametrize("direction", ["left", "right"])
def test_arrow_stays_held_through_two_distinct_space_taps(env, direction):
    original, clock, _ = env
    preset = original.paths[1]
    data = yaml.safe_load(preset.read_text())
    data["keybindings"].update(move_left="left", move_right="right")
    preset.write_text(yaml.safe_dump(data))
    profile, pixels, manager = setup_operation(env)
    backend = FakeInputService(clock)
    template = pack(profile, pixels, 0)

    class Source:
        def next_frame(self):
            now = clock.advance(20)
            return replace(template, captured_mono_ms=now, frame_id=str(now))

    class Worker(Observer):
        def decide(self, view, history, plan, state, snapshot, feedback):
            fields = domains(snapshot, view.targets)
            _, labels, _ = intent_request(plan, state, feedback, fields, view)
            skill, visual, _ = decode_intent(
                {"choice": "ready_jump_" + direction}, labels, fields, view
            )
            return skill, visual, {"decision_ms": 300}

    session = TaskSession(
        task_config(True),
        clock,
        profile,
        manager,
        Worker(),
        Source(),
        backend,
        "s",
        10,
        intent_control=True,
        window_check=lambda _: "stop" if manager.feedback else None,
    )
    report = session.run()
    assert report["released"] and not backend.held_controls
    assert [
        (e["key"], e["edge"]) for op in report["operations"] for e in op["events"]
    ] == [
        (direction, "down"),
        ("space", "down"),
        ("space", "up"),
        ("space", "down"),
        ("space", "up"),
        (direction, "up"),
    ]
