"""Distance calls from local vision, with synthetic minimaps and a fake input ledger."""

from __future__ import annotations

import json
import time
from dataclasses import replace

import cv2
import numpy as np
import pytest

from game_agent_harness.decision import VisualWorker, valid_steps
from game_agent_harness.input_service import FakeInputService
from game_agent_harness.maple_movement import Walk, action_schema, valid_action
from game_agent_harness.maple_task import TaskSession, task_config
from tests.test_agent import agent_env as agent_env  # noqa: PLC0414 - registers the env fixture
from tests.test_maple_operations import pack, setup_operation


def walk(distance, action="move_right"):
    return {"action": action, "distance_px": distance}


@pytest.mark.parametrize(
    "bad",
    [
        "move_left",
        "move_right_near",
        walk(0),
        walk(173),
        walk(False),
        walk(3.5),
        walk(3, "jump"),
        walk(3, "move_left"),
        dict(walk(3), ms=80),
        {},
        None,
        ["jump"],
    ],
)
def test_require_distance_and_current_permission(bad):
    assert not valid_action(bad, ["move_right", "jump"])
    assert not valid_steps(["jump", bad, "jump"], ["move_right", "jump"])


@pytest.mark.parametrize("sequence", [True, False])
def test_worker_distance_choice_and_schema(sequence):
    value = [walk(12), "jump", "jump"] if sequence else walk(12)
    field = "steps" if sequence else "choice"

    class Capacity:
        def measure(self, prompt, *args, **kwargs):
            assert "distance_px" in prompt and "小地图" in prompt
            return {"fits": True, "output": 500}

    def transport(url, headers, payload, timeout):
        schema = payload["response_format"]["json_schema"]["schema"]["properties"][field]
        if sequence:
            schema = schema["anyOf"][0]["items"]
        strings, left, right = schema["anyOf"]
        assert "move_left" not in strings["enum"]
        assert left["properties"]["distance_px"]["maximum"] == 81
        assert right["properties"]["distance_px"]["maximum"] == 91
        return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({field: value})}}]}

    worker = VisualWorker(
        "http://127.0.0.1:1/v1/chat/completions", "test", 2000, capacity=Capacity(), transport=transport
    )
    image = cv2.imencode(".png", np.zeros((40, 40, 3), np.uint8))[1].tobytes()
    plan = {"objective": "向右走", "success": "到达", "constraint": "", "interrupt": "", "state_fields": []}
    actions = {"move_left": "左", "move_right": "右", "jump": "跳"}
    decide = worker.plan_steps if sequence else worker.choose
    assert decide(image, plan, {"walk_origin": (100, 60)}, actions, None)[0] == value
    assert action_schema(["move_left"], 100)["type"] == "object"


@pytest.mark.parametrize(
    "xy,reason",
    [
        (None, "marker_lost"),
        ((110, 63), "platform_changed"),
        ((97, 60), "reversed"),
        ((112, 60), "marker_jump"),
    ],
)
def test_discontinuity_does_not_complete_walk(xy, reason):
    assert Walk((100, 60), 1, 6, 0).update(xy, 40, 700) == reason


def place_dot(image, x):
    if x is None:
        return
    dot = image[44:50, x - 3 : x + 3]
    dot[:] = (34, 238, 255)
    dot[0, :2] = dot[0, -2:] = dot[-1, :2] = dot[-1, -2:] = 0
    dot[1, 0] = dot[1, -1] = dot[-2, 0] = dot[-2, -1] = 0


def test_marker_required_and_unambiguous(env):
    p, pixels, m = setup_operation(env)
    assert "move_left" not in p.timings and "move_right" not in p.timings

    def view():
        return p.scene.read(pack(p, pixels, 1), "s")

    assert "move_left" not in p.available(view()) and "jump" in p.available(view())
    place_dot(pixels, 110)
    assert view().xy == (110, 47)
    assert "move_left" in p.available(view())
    place_dot(pixels, 90)
    assert view().xy is None
    m.close("stop", released=True)


def test_stalled_direction_depends_on_position_not_plan_revision(env):
    p, pixels, m = setup_operation(env)
    _, clock, _ = env
    session = TaskSession(task_config(True), clock, p, m, None, None, FakeInputService(clock), "s", 10)
    plan = {"actions": ["move_left", "move_right", "jump"]}

    def choices(x):
        image = pixels.copy()
        place_dot(image, x)
        view = p.scene.read(pack(p, image, 1), "s")
        return set(session._choices(view, dict(plan)))

    try:
        session.blocked_walk = ("move_right", (122, 47), True)
        assert choices(122) == {"jump"}
        assert choices(None) == {"jump"}
        assert choices(123) == {"jump"}
        session.blocked_walk = ("move_right", (122, 47), False)
        assert choices(122) == {"jump", "move_left"}
        assert choices(118) == set(plan["actions"])
        assert choices(122) == set(plan["actions"])
    finally:
        session.pool.shutdown()
        m.close("stop", released=True)


@pytest.mark.parametrize(
    "direction,distance,frames_per_pixel,scenario",
    [
        ("move_left", 3, 1, "reached"),
        ("move_right", 13, 1, "reached"),
        ("move_right", 13, 3, "reached"),
        ("move_left", 4, 1, "marker_lost"),
        ("move_right", 8, 1, "stalled"),
        ("move_right", 8, 1, "focus_lost"),
        ("move_right", 8, 1, "overshot"),
        ("move_right", 100, 1, "outside_minimap"),
        ("move_right", 8, 1, "walk_timeout"),
    ],
)
def test_single_hold_ends_on_observation(env, direction, distance, frames_per_pixel, scenario):
    _, clock, store = env
    p, pixels, m = setup_operation(env)
    if scenario == "walk_timeout":
        p.walk_timeout_ms = 90
    backend = FakeInputService(clock)
    sign = 1 if direction == "move_right" else -1
    calls = []
    frames = {}
    decisions = []

    class Source:
        x = 100

        def next_frame(self):
            time.sleep(0.001)
            now = clock.advance(20)
            if backend.held_controls:
                hold = next(iter(backend.held_controls.values()))
                n = (now - hold.acquired_mono_ms) // 20
                if scenario == "marker_lost":
                    self.x = None
                elif scenario not in ("stalled", "focus_lost"):
                    self.x = 100 + sign * (n // frames_per_pixel)
            elif scenario == "overshot" and self.x != 100:
                self.x = 100 + sign * (distance + 4)
            if self.x not in frames:
                raw = pixels.copy()
                place_dot(raw, self.x)
                frames[self.x] = pack(p, raw, 0)
            return replace(frames[self.x], frame_id=str(now), captured_mono_ms=now)

    class Worker:
        def observe(self, *args):
            return "92"

        def plan_steps(self, image, plan, state, choices, feedback):
            calls.append(feedback)
            decisions.append((state, choices))
            if len(calls) > 1:
                return "wait", {}
            assert state["walk_origin"] == (100, 47)
            command = walk(distance, direction)
            return [command, command if scenario == "reached" else "jump", "jump"], {}

    def check(window):
        if scenario == "focus_lost" and any(
            clock.now_mono_ms() - c.acquired_mono_ms >= 300 for c in backend.held_controls.values()
        ):
            return "focus_lost"
        if len(calls) > 1:
            return "stop"

    result = TaskSession(
        task_config(True), clock, p, m, Worker(), Source(), backend, "s", 10, window_check=check
    ).run()
    assert result["released"] and not backend.held_controls
    if scenario == "outside_minimap":
        assert not result["operations"]
        assert store.since(m.task, kind="discard")[0]["cause"] == "outside_minimap"
        return
    (op,) = result["operations"]
    assert op["distance_px"] == distance
    assert op["target_x"] == 100 + sign * distance
    if scenario == "focus_lost":
        assert result["reason"] == "focus_lost"
        assert any(e.event_type == "safety_release" for e in backend.events)
        return
    assert [e["edge"] for e in op["events"]] == ["down", "up"]
    assert op["confirmed"] == (scenario == "reached")
    assert op["stop_reason"] == ("reached" if scenario == "overshot" else scenario)
    assert calls[-1]["motion"]["distance_px"] == distance
    if scenario == "stalled":
        state, choices = decisions[-1]
        assert state["blocked_walk"] == direction
        assert "jump" in choices and "move_left" not in choices and "move_right" not in choices
    if scenario == "reached":
        assert op["settled_dx"] == distance * sign
        assert op["events"][1]["ms"] == 20 * frames_per_pixel * distance
        assert store.since(m.task, kind="discard")[0]["cause"] == "reobserve_after_walk"
