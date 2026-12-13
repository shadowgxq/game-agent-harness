"""Distance calls from local vision, with synthetic minimaps and a fake input ledger."""

from __future__ import annotations

import json
import time
from dataclasses import replace

import cv2
import numpy as np
import pytest

from game_agent_harness.decision import VisualWorker, compile_options
from game_agent_harness.input_service import FakeInputService
from game_agent_harness.maple_movement import Walk
from game_agent_harness.maple_task import TaskSession, task_config
from tests.test_agent import agent_env as agent_env  # noqa: PLC0414 - registers the env fixture
from tests.test_maple_operations import Observer, pack, setup_operation


@pytest.mark.parametrize("value", ["move_left_4", "wait", "stop", "request_review",
                                   ["jump"] * 3, "move_left", "move_right_12", {"distance_px": 3}, None])
def test_worker_distance_choice_and_schema(value):
    from game_agent_harness.contracts import CandidateSnapshot
    from game_agent_harness.worker import WorkerError
    snapshot = CandidateSnapshot("cs", "s", 1, "f", 100, compile_options(
        {"move_left": "左", "move_right": "右", "jump": "跳"}, (190, 60)))
    assert "move_right_4" not in snapshot.option_ids()
    assert snapshot.resolve("move_left_4").args == {"distance_px": 4}

    class Capacity:
        def measure(self, prompt, *args, **kwargs):
            assert "distance_px" in prompt and "CandidateSet: cs" in prompt
            return {"fits": True, "output": 100}

    def transport(url, headers, payload, timeout):
        spec = payload["response_format"]["json_schema"]
        assert spec["name"] == "skill_choice_v1"
        assert spec["schema"]["properties"]["choice"]["enum"] == list(snapshot.option_ids())
        raw = json.dumps({"choice": value}) if value is not None else '{"steps":["jump","jump","jump"]}'
        return {"choices": [{"finish_reason": "stop", "message": {"content": raw}}]}

    worker = VisualWorker("http://127.0.0.1:1/v1/chat/completions", "test", 2000,
                          capacity=Capacity(), transport=transport)
    image = cv2.imencode(".png", np.zeros((40, 40, 3), np.uint8))[1].tobytes()
    plan = {"objective": "向左走", "success": "到达", "constraint": "", "interrupt": "", "state_fields": []}
    args = image, plan, {"scene_id": "test"}, snapshot, None
    if value in snapshot.option_ids():
        assert worker.choose(*args)[0] == value
    else:
        with pytest.raises(WorkerError):
            worker.choose(*args)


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


def place_dot(image, x, y=47):
    if x is None:
        return
    dot = image[y - 3 : y + 3, x - 3 : x + 3]
    dot[:] = (34, 238, 255)
    dot[0, :2] = dot[0, -2:] = dot[-1, :2] = dot[-1, -2:] = 0
    dot[1, 0] = dot[1, -1] = dot[-2, 0] = dot[-2, -1] = 0


def test_marker_required_and_unambiguous(env):
    p, pixels, m = setup_operation(env)
    pixels[44:50, 97:103] = 0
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


@pytest.mark.parametrize("x", [19, 20, 21, 190, 191])
def test_minimap_edge_preserves_whole_dot_and_walk_boundary(env, x):
    p, pixels, m = setup_operation(env)
    pixels[44:50, 97:103] = 0
    place_dot(pixels, x)
    view = p.scene.read(pack(p, pixels, 1), "s")
    assert view.xy == (x, 47)
    outward = "move_left" if x < 100 else "move_right"
    assert outward not in p.available(view)
    place_dot(pixels, 90)
    assert p.scene.read(pack(p, pixels, 2), "s").xy is None
    m.close("stop", released=True)


def test_stalled_direction_depends_on_position_not_plan_revision(env):
    p, pixels, m = setup_operation(env)
    pixels[44:50, 97:103] = 0
    _, clock, _ = env
    session = TaskSession(task_config(True), clock, p, m, None, None, FakeInputService(clock), "s", 10)
    plan = {"actions": ["move_left", "move_right", "jump"]}

    def choices(x):
        image = pixels.copy()
        place_dot(image, x)
        view = p.scene.read(pack(p, image, 1), "s")
        return set(session._choices(view, dict(plan)))

    try:
        session.blocked_walk = ("move_right", (122, 47))
        assert choices(122) == {"jump", "move_left"}
        assert choices(None) == {"jump"}
        assert choices(123) == {"jump", "move_left"}
        assert choices(118) == set(plan["actions"])
        assert choices(122) == set(plan["actions"])
    finally:
        session.pool.shutdown()
        m.close("stop", released=True)


@pytest.mark.parametrize(
    "direction,distance,frames_per_pixel,scenario",
    [
        ("move_left", 4, 1, "reached"),
        ("move_right", 12, 1, "reached"),
        ("move_right", 12, 3, "reached"),
        ("move_left", 4, 1, "marker_lost"),
        ("move_right", 12, 1, "stalled"),
        ("move_right", 12, 1, "reversed"),
        ("move_right", 12, 1, "platform_changed"),
        ("move_right", 12, 1, "focus_lost"),
        ("move_right", 12, 1, "overshot"),
        ("move_right", 100, 1, "outside_minimap"),
        ("move_right", 12, 1, "walk_timeout"),
    ],
)
def test_single_hold_ends_on_observation(env, direction, distance, frames_per_pixel, scenario):
    _, clock, store = env
    p, pixels, m = setup_operation(env)
    pixels[44:50, 97:103] = 0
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
                elif scenario == "reversed":
                    self.x = 100 - sign * n
                elif scenario not in ("stalled", "focus_lost"):
                    self.x = 100 + sign * (n // frames_per_pixel)
            elif scenario == "overshot" and self.x != 100:
                self.x = 100 + sign * (distance + 4)
            if self.x not in frames:
                raw = pixels.copy()
                y = 51 if scenario == "platform_changed" and self.x != 100 else 47
                place_dot(raw, self.x, y)
                frames[self.x] = pack(p, raw, 0)
            return replace(frames[self.x], frame_id=str(now), captured_mono_ms=now)

    class Worker(Observer):
        def choose(self, image, plan, state, snapshot, feedback):
            calls.append(feedback)
            decisions.append((state, {o.skill for o in snapshot.options}))
            if len(calls) > 1:
                return "wait", {}
            assert state["walk_origin"] == (100, 47)
            return f"{direction}_{distance}", {}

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
        assert result["reason"] == "invalid_choice"
        return
    (op,) = result["operations"]
    budget = op["events"][0]["planned_hold_ms"]
    assert p.walk_timeout_ms - 20 <= budget <= p.walk_timeout_ms
    assert op["timing"]["duration_ms"] == budget
    assert op["distance_px"] == distance
    assert op["target_x"] == 100 + sign * distance
    if scenario == "focus_lost":
        assert result["reason"] == "focus_lost"
        assert any(e.event_type == "safety_release" for e in backend.events)
        return
    assert [e["edge"] for e in op["events"]] == ["down", "up"]
    assert op["confirmed"] == (scenario == "reached")
    assert op["stop_reason"] == ("reached" if scenario == "overshot" else scenario)
    if scenario == "marker_lost":
        assert len(calls) == 1 and result["reason"] == "manager_required_offline"
        return
    assert calls[-1]["motion"]["distance_px"] == distance
    if scenario == "reversed":
        assert result["results"][0]["status"] == "failed"
        assert op["settled_dx"] == -2
    if scenario == "platform_changed":
        assert calls[-1]["motion"]["minimap_dy"] == 4
    if scenario == "stalled":
        state, choices = decisions[-1]
        assert state["blocked_walk"] == direction
        assert "jump" in choices and "move_left" in choices and "move_right" not in choices
    if scenario == "reached":
        assert op["settled_dx"] == distance * sign
        assert op["events"][1]["ms"] == 20 * frames_per_pixel * distance
        assert len(calls) == 2
