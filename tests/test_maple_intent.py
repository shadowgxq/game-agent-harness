"""Interactive offline exercise. The fake game's next frame depends on held keys."""

import json
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

from game_agent_harness.button_timing import ButtonTiming
from game_agent_harness.decision import VisualWorker
from game_agent_harness.input_service import FakeInputService
from game_agent_harness.maple_intent import IntentTrail, decode_intent, intent_request
from game_agent_harness.maple_realtime import domains
from game_agent_harness.maple_task import TaskSession, task_config
from game_agent_harness.worker import WorkerError
from tests.test_agent import agent_env as agent_env  # noqa: PLC0414
from tests.test_maple_operations import pack, setup_operation
from tests.test_maple_queue import make_sequence


def test_intent_schema_rejects_new_controls_and_passive_cannot_press():
    snap, view, _ = make_sequence()
    fields = domains(snap, view.targets)
    plan = {"objective": "练级", "success": "经验", "interrupt": "中止"}
    _, labels, _ = intent_request(plan, {}, None, fields)
    for bad in ("ready_attack_left", "ready_move_right_300", "ready_stop", 123):
        with pytest.raises(WorkerError):
            decode_intent({"choice": bad}, labels, fields, view)
    for state in ("warning", "obstructed", "unknown", "airborne"):
        name, visual, _ = decode_intent({"choice": state}, labels, fields, view)
        assert name == "wait" and visual["footing"] != "standing"
    for name in ("stop", "request_review", "wait"):
        assert decode_intent({"choice": name}, labels, fields, view)[0] == name


@pytest.mark.parametrize(
    "fault",
    ["none", "slot", "level", "gap", "platform", "target", "tracker", "side", "lost"],
)
def test_continuity_across_visual_changes(env, fault):
    profile, pixels, m = setup_operation(env)
    view = profile.scene.read(pack(profile, pixels, 1), "s")
    trail = IntentTrail()
    for i in range(1, 6):
        state = dict(view.obs.player_state)
        tags = ((519 + i * 17, 496),)
        if i == 3:
            if fault == "slot":
                state["visible_slots"] = []
            if fault == "level":
                state["level_signature"] = "other"
            if fault == "tracker":
                state["tracker"] = "other"
            if fault == "platform":
                state["minimap_xy"] = [100, 60]
            if fault == "target":
                tags = ((740, 496),)
            if fault == "side":
                tags = ((310, 496),)
            if fault == "lost":
                tags = ()
        ms = 1 + i * 30 + (120 if fault == "gap" and i >= 3 else 0)
        current = replace(
            view,
            obs=replace(view.obs, player_state=state, captured_mono_ms=ms),
            tags=tags,
        )
        trail.add(current)
    visual = {"risk": "clear", "footing": "standing", "target": "right"}
    assert trail.matches(view, current, "attack_right", visual) == (fault == "none")
    m.close("stop", released=True)


@pytest.mark.parametrize(
    "case", ["finish", "lost", "focus", "slot", "approach", "ledge", "warning"]
)
def test_interactive_controls(env, case):
    _, clock, _ = env
    profile, pixels, manager = setup_operation(env)
    profile.timings["attack_right"] = ButtonTiming(1000)
    backend = FakeInputService(clock)
    moving = case in ("approach", "ledge")
    pixels[496:504, 303:313] = 0
    template = pack(profile, pixels, 0)
    read = profile.scene.read
    calls = []

    class World:
        x = 0
        damage = 0

        def next_frame(self):
            now = clock.advance(25)
            if "b" in backend.held_controls:
                self.damage += 25
            if moving and "d" in backend.held_controls:
                self.x += 1
            return replace(template, captured_mono_ms=now, frame_id=str(now))

    world = World()

    def simulate(frame, sid):
        v = read(frame, sid)
        now = clock.now_mono_ms()
        v.obs.player_state["minimap_xy"] = [100 + world.x, 47]
        limit = 2 if case == "ledge" and world.x >= 3 else 24
        v.obs.player_state["walk_limits"] = {"move_left": 12, "move_right": limit}
        if case == "slot" and world.damage >= 350:
            v.obs.player_state["visible_slots"] = []
        # The monster walks during inference and dies only when actual attack
        # time on the fake keyboard reaches the required duration.
        threshold = 525 if case == "lost" else 1425
        seen = (
            world.damage < threshold
            if not moving
            else case == "approach" and world.x >= 4
        )
        pos = 519 + min(110, world.damage // 10)
        tags = ((pos, 496),) if seen else ()
        bars = ((pos + 50, 376, max(1, 35 - world.damage // 60)),) if seen else ()
        play = v.play.copy()
        if calls and now >= calls[0] + 125:
            play[:] = 200
        return replace(v, tags=tags, bars=bars, play=play)

    profile.scene.read = simulate

    def transport(url, headers, payload, timeout):
        assert payload["response_format"]["json_schema"]["name"] == "maple_intent_v1"
        start = clock.now_mono_ms()
        calls.append(start)
        while clock.now_mono_ms() < start + 300 and not manager.finished:
            time.sleep(0.001)
        choice = "ready_move_right_12" if moving else "ready_attack_right"
        if case == "warning":
            choice = "warning"
        if len(calls) > 1:
            choice = "wait"
        return {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": json.dumps({"choice": choice})},
                }
            ]
        }

    cap = SimpleNamespace(
        measure=lambda *_: {"window": 4096, "input": 300, "fits": True}
    )
    worker = VisualWorker(
        "http://127.0.0.1:1/v1/chat/completions",
        "fake",
        2400,
        transport=transport,
        capacity=cap,
    )
    worker.observe = lambda *_: "92"
    worker.survey = lambda *a, **k: {}

    def check(_):
        if case == "focus" and world.damage >= 400:
            return "focus_lost"
        if manager.feedback:
            return "stop"

    session = TaskSession(
        task_config(True),
        clock,
        profile,
        manager,
        worker,
        world,
        backend,
        "s",
        8,
        intent_control=True,
        window_check=check,
    )
    report = session.run()
    session.pool.shutdown(wait=True, cancel_futures=True)
    assert report["released"] and not backend.held_controls
    if case == "warning":
        assert report["reason"] == "visible_warning" and not report["operations"]
        return
    assert report["reason"] == ("focus_lost" if case == "focus" else "stop"), report
    (op,) = report["operations"]
    assert op["revalidated"]
    if moving:
        assert op["distance_px"] == 5 and world.x == 4
        assert op["original_distance_px"] == 12
        assert report["pipeline"]["walk_adjustments"] == 1
    else:
        assert report["pipeline"]["local_continuations"] == int(case == "finish")
        if case in ("lost", "finish"):
            assert op["stop_reason"] == "target_lost"
            assert threshold_for(case) <= world.damage < threshold_for(case) + 280
        if case == "slot":
            assert op["stop_reason"] == "slot_changed"
        assert [e.control_id for e in backend.events if e.event_type == "keydown"] == (
            ["d", "b", "b"] if case == "finish" else ["d", "b"]
        )


def threshold_for(case):
    return 525 if case == "lost" else 1425


def test_white_level_glyph_and_fixed_primary_survive_icon_change(env):
    import argparse

    import yaml

    from game_agent_harness.maple_profile import Profile
    from game_agent_harness.maple_task import add_task_arguments
    from tests.test_agent import WINDOW

    profile, pixels, m = setup_operation(env)
    m.close("stop", released=True)
    preset, calibration = profile.paths[1:3]
    params = yaml.safe_load(calibration.read_text())
    params["fixed_primary_key"] = "b"
    calibration.write_text(yaml.safe_dump(params))
    parser = argparse.ArgumentParser()
    add_task_arguments(parser)
    args = parser.parse_args(
        [
            "--instruction",
            "test",
            "--scope",
            "training",
            "--key-preset",
            str(preset),
            "--live-input",
        ]
    )
    profile = Profile(args, WINDOW)
    pixels[701:721, 901:921] = 0
    tag = pixels[496:504, 519:529]
    tag[tag[:, :, 2] == 255] = 255
    view = profile.scene.read(pack(profile, pixels, 1), "s")
    assert {"left", "right"} == set(view.targets)
    assert "primary_skill" not in view.obs.player_state["visible_slots"]
    assert "attack_right" in profile.available(view)
    assert profile.bindings["primary_skill"] == "b"
    params["fixed_primary_key"] = "a"
    calibration.write_text(yaml.safe_dump(params))
    guarded = Profile(args, WINDOW)
    assert "attack_right" not in guarded.available(view)
