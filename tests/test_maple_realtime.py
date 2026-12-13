"""Offline visual decisions and speculative scheduling with no desktop input."""

import json
from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from game_agent_harness.contracts import CandidateSnapshot
from game_agent_harness.decision import NeedsReview, VisualWorker, compile_options
from game_agent_harness.input_service import FakeInputService
from game_agent_harness.maple_realtime import VisualHistory, panels, proposal_actions
from game_agent_harness.maple_task import TaskSession, task_config
from game_agent_harness.worker import WorkerError
from tests.test_agent import agent_env as agent_env  # noqa: PLC0414
from tests.test_maple_operations import Observer, pack, setup_operation


def test_history_samples_only_past_frames_and_expires_at_24_seconds():
    history = VisualHistory()
    for ms in range(0, 26001, 50):
        history.add(SimpleNamespace(obs=SimpleNamespace(captured_mono_ms=ms), image=ms, xy=(ms, 0)))
    assert len(history.frames) == 120
    assert history.frames[0][0] == 2200
    assert [row[0] for row in history.recent(26000)] == [23600, 25200, 25800]
    assert not history.recent(29000)
    assert not history.recent(1000)


def test_panel_order():
    def image(value):
        return cv2.imencode(".png", np.full((32, 48, 3), value, np.uint8))[1].tobytes()

    data, shape = panels(image(222), [(i, image(i), None) for i in [30, 90, 150]])
    decoded = cv2.imdecode(np.frombuffer(data, np.uint8), 1)
    assert decoded.shape[:2] == shape == (432, 768)
    assert decoded[72::144, 80, 0].tolist() == [30, 90, 150]
    assert decoded[230, 400, 0] == 222


def test_fused_request_binds_evidence_and_rejects_invalid_output(env):
    p, pixels, manager = setup_operation(env)
    view = p.scene.read(pack(p, pixels, 1000), "s")
    view = replace(view, tags=((519, 496),))
    options = proposal_actions(view, p.available(view))
    assert "attack_left" not in options and "attack_right" in options
    assert not proposal_actions(replace(view, player=None), options)
    from game_agent_harness.maple_actions import bind_windows

    bound = bind_windows(compile_options(options, view.xy), p, 200)
    assert all("timing" not in option.args for option in bound)
    snap = CandidateSnapshot("set", "s", 1, "frame", 1000, bound, 20)
    calls = []
    response = {"risk": "clear", "footing": "standing", "chunk": "near_right:attack_right@200"}

    class Capacity:
        window = 4096

        def measure(self, prompt, shape, options):
            return {"window": self.window, "input": 200, "fits": True, "output": 64}

    def transport(url, headers, payload, timeout):
        calls.append(payload)
        return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(response)}}]}

    capacity = Capacity()
    worker = VisualWorker(
        "http://127.0.0.1:1/v1/chat/completions", "fake", 2000, capacity=capacity, transport=transport
    )
    plan = {"objective": "练级", "success": "经验增加", "interrupt": "画面变化"}
    args = (view, (), plan, {}, snap, None)
    choice, visual, metrics = worker.decide(*args)
    assert len(calls) == 1 and metrics["history_frames"] == 0
    assert choice == "attack_right" and choice in p.available(view, visual=visual)
    assert visual["target"] == "right"
    response["chunk"] = "near_right:attack_right@201"
    with pytest.raises(WorkerError, match="invalid_visual_decision"):
        worker.decide(*args)
    response["chunk"] = "near_left:attack_right@200"
    with pytest.raises(WorkerError, match="invalid_visual_decision"):
        worker.decide(*args)
    response.update(chunk="wait", key="B")
    with pytest.raises(WorkerError, match="invalid_visual_decision"):
        worker.decide(*args)
    capacity.window = 210
    with pytest.raises(NeedsReview):
        worker.decide(*args)
    assert len(calls) == 4
    manager.close("stop", released=True)


@pytest.mark.parametrize(
    "mode",
    [
        "stable",
        "occluded",
        "pending_warning",
        "revised",
        "slot_changed",
        "warning",
        "unknown",
        "lost_focus",
        "disabled",
        "hold_changed",
        "moving",
        "attack",
    ],
)
def test_realtime_session_revalidates_predictions(env, mode):
    _, clock, _ = env
    profile, pixels, manager = setup_operation(env)
    backend = FakeInputService(clock)
    original = pack(profile, pixels, 0)
    covered = pixels.copy()
    covered[521:526, 420:514] = 0
    no_plate = pack(profile, covered, 0)
    shifted = pixels.copy()
    shifted[44:50, 107:113] = pixels[44:50, 97:103]
    shifted[44:50, 97:103] = 0
    moved = pack(profile, shifted, 0)
    pixels[701:721, 901:921] = 0
    missing = pack(profile, pixels, 0)
    calls = []
    cfg = task_config(True)
    if mode == "disabled":
        cfg.runtime["prefetch_enabled"] = False

    class Source:
        def next_frame(self):
            now = clock.advance(40)
            if mode == "hold_changed" and backend.held_controls:
                manager.generation += 1
            template = missing if mode == "slot_changed" and manager.feedback else original
            if mode == "occluded" and now < 4500:
                template = no_plate
            if mode == "moving" and min(len(calls), 6) % 2:
                template = moved
            return replace(template, frame_id=str(now), captured_mono_ms=now)

    class Worker(Observer):
        def survey(self, *args, **kwargs):
            raise AssertionError("no independent scene survey expected")

        def decide(self, view, history, plan, state, snapshot, feedback):
            assert history and (
                not backend.held_controls or (mode == "attack" and feedback["effect"] == "pending")
            )
            pending = bool(feedback and feedback["effect"] == "pending")
            calls.append((pending, view.obs.observation_id))
            visual = Observer().survey(None)
            if mode == "occluded":
                assert view.player and view.obs.captured_mono_ms >= 4500
            if mode == "pending_warning" and pending:
                visual["risk"] = "warning"
            if mode in ("warning", "unknown"):
                visual["risk"] = mode
            if mode == "hold_changed":
                return "wings", visual, {"decision_ms": 300}
            if mode == "attack":
                return "attack_right", visual, {"decision_ms": 300}
            if pending and mode in ("slot_changed", "revised"):
                return "attack_right", visual, {"decision_ms": 300}
            return "jump", visual, {"decision_ms": 300}

    def check(window):
        if mode == "lost_focus" and session.pending:
            return "focus_lost"
        if mode == "unknown" and session.unavailable:
            return "stop"
        if manager.feedback and mode == "revised" and manager.generation == initial:
            manager.generation += 1
        if len(session.results) >= 2:
            return "stop"

    initial = manager.generation
    session = TaskSession(
        cfg, clock, profile, manager, Worker(), Source(), backend, "s", 12, window_check=check
    )
    report = session.run()
    assert report["released"] and not backend.held_controls
    pipeline = report["pipeline"]
    assert pipeline["realtime"]
    assert pipeline["submitted"] == pipeline["reused"] + pipeline["discarded"]
    downs = [e.control_id for e in backend.events if e.event_type == "keydown"]
    if mode in ("warning", "unknown"):
        assert not downs and report["reason"] == ("visible_warning" if mode == "warning" else "stop"), report
    elif mode == "hold_changed":
        assert downs == ["w"] and report["reason"] == "gesture_interrupted", report
        assert not pipeline["submitted"]
    elif mode == "attack":
        assert downs == ["d", "b", "d", "b"] and report["reason"] == "stop", report
        assert pipeline["reused"] == 1 and pipeline["active_submissions"] >= 1
        assert all(not op["confirmed"] for op in report["operations"])
        for op in report["operations"]:
            hold, = op["timing"]["holds_ms"]
            assert hold in profile.timings["attack_right"].hold_samples_ms
            total = hold + op["timing"]["lead_ms"]
            assert op["chunks"][-1]["end_ms"] == total
            assert total <= op["events"][-1]["ms"] < total + 40
    elif mode == "pending_warning":
        assert downs == ["space"] and report["reason"] == "visible_warning", report
    elif mode == "lost_focus":
        assert downs == ["space"] and report["reason"] == "focus_lost", report
    else:
        assert report["reason"] == "stop" and downs == ["space", "space"], report
        if mode in ("stable", "occluded"):
            assert pipeline["reused"] == 1 and pipeline["overlap_ms"] > 0
            assert len([p for p, _ in calls if not p]) == 1
        elif mode == "moving":
            # Six stale aims while the player is moving must not trigger an offline manager review.
            assert len(calls) >= 8
        elif mode == "disabled":
            assert not pipeline["submitted"]
        else:
            assert not pipeline["reused"] and pipeline["discarded"] >= 1
            assert len([p for p, _ in calls if not p]) == 2


@pytest.mark.parametrize("change", [
    "target_lost", "flicker", "slot_changed", "position_changed", "platform_changed", "turn"
])
def test_attack_hold_rechecks_during_input(env, change):
    _, clock, _ = env
    profile, pixels, manager = setup_operation(env)
    backend = FakeInputService(clock)
    original = pack(profile, pixels, 0)
    if change == "slot_changed":
        pixels[701:721, 901:921] = 0
    elif change in ("position_changed", "platform_changed", "turn"):
        dx, dy = {"position_changed": (5, 0), "platform_changed": (0, 2), "turn": (4, 0)}[change]
        dot = pixels[44:50, 97:103].copy()
        pixels[44:50, 97:103] = 0
        pixels[44+dy:50+dy, 97+dx:103+dx] = dot
    else:
        pixels[496:504, 519:529] = 0  # Keep the enemy on the other side.
    changed = pack(profile, pixels, 0)

    class Source:
        def next_frame(self):
            now = clock.advance(40)
            key = backend.held_controls.get("b")
            elapsed = now - key.acquired_mono_ms if key else 0
            hide = 320 <= elapsed < 520 if change == "flicker" else elapsed >= 320
            return replace(changed if hide else original, frame_id=str(now), captured_mono_ms=now)

    class Worker(Observer):
        def decide(self, *args):
            return "attack_right", self.survey(None), {}

    session = TaskSession(
        task_config(True), clock, profile, manager, Worker(), Source(), backend, "s", 10,
        window_check=lambda _: "stop" if manager.feedback else None,
    )
    report = session.run()
    op, = report["operations"]
    assert report["released"] and op["released"] and not backend.held_controls
    assert [(e["key"], e["edge"]) for e in op["events"]] == [
        ("d", "down"), ("b", "down"), ("b", "up"), ("d", "up")
    ]
    if change in ("flicker", "turn"):
        assert "stop_reason" not in op
        assert op["events"][-1]["ms"] >= op["timing"]["duration_ms"]
    else:
        assert op["stop_reason"] == ("position_changed" if change == "platform_changed" else change)
        assert op["events"][-1]["ms"] - op["events"][1]["ms"] == (520 if change == "target_lost" else 320)
        assert not op["confirmed"]


def test_windows_use_exact_edges_and_do_not_repeat_keys():
    from game_agent_harness.button_timing import ButtonPlan
    from game_agent_harness.maple_actions import action_chunks

    plan = ButtonPlan((90, 90), (75,), 0)
    chunks = list(action_chunks("jump_left", {"hold": "move_left", "tap": "jump"}, plan, 200, 30))
    assert [(c.start_ms, c.end_ms) for c in chunks] == [(0, 200), (200, 255)]
    edges = []
    prior = ()
    for chunk in chunks:
        for part in chunk.slices:
            assert 0 < part.end_ms - part.start_ms <= 34
            if prior != part.buttons:
                edges.append((part.start_ms, part.buttons))
                prior = part.buttons
    assert edges == [(0, ("move_left", "jump")), (90, ("move_left",)), (165, ("move_left", "jump"))]
    chunks = list(action_chunks("wings", {}, ButtonPlan((427,), (), 0), 200, 30))
    assert [len(c.slices) for c in chunks] == [6, 6, 1]
    assert all(t.buttons == ("wings",) for c in chunks for t in c.slices)


@pytest.mark.parametrize(
    "name,interrupt,downs",
    [
        ("wings", False, ["w"]),
        ("wings", True, ["w"]),
        ("jump_left", False, ["a", "space", "space"]),
        ("move_right_12", False, ["d"]),
    ],
)
def test_session_keeps_one_key_token_across_windows(env, name, interrupt, downs):
    _, clock, _ = env
    profile, pixels, m = setup_operation(env)
    backend = FakeInputService(clock)
    frames = []
    for dx in (0, 4, 8, 12):
        shifted = pixels.copy()
        shifted[44:50, 97:103] = 0
        shifted[44:50, 97 + dx : 103 + dx] = pixels[44:50, 97:103]
        frames.append(pack(profile, shifted, 0))

    class Source:
        def next_frame(self):
            # The 20 ms capture period misses the 165-167 ms sub-slice boundary.
            now = clock.advance(20)
            k = 0
            if name == "move_right_12" and session.operations:
                k = min(3, (now - session.started) // 220)
            return replace(frames[k], frame_id=str(now), captured_mono_ms=now)

    class Worker(Observer):
        def decide(self, view, history, plan, state, snapshot, feedback):
            assert snapshot.resolve(name).args["chunk_ms"] == 200
            return name, Observer().survey(None), {"decision_ms": 300}

    def check(window):
        if interrupt and backend.held_controls and clock.now_mono_ms() - session.started >= 240:
            return "focus_lost"
        if m.feedback:
            return "stop"

    session = TaskSession(
        task_config(True), clock, profile, m, Worker(), Source(), backend, "s", 10, window_check=check
    )
    report = session.run()
    assert report["released"] and not backend.held_controls
    assert report["reason"] == ("focus_lost" if interrupt else "stop"), report
    assert [e.control_id for e in backend.events if e.event_type == "keydown"] == downs
    (op,) = report["operations"]
    assert len(op["chunks"]) >= 2
    if name == "wings" and not interrupt:
        assert op["events"][-1]["ms"] >= op["timing"]["duration_ms"]
    if name == "move_right_12":
        assert op["stop_reason"] == "reached" and op["settled_dx"] == 12


def test_camera_compensation_requires_stationary_pose_and_matching_scene(env):
    p, pixels, m = setup_operation(env)
    view = p.scene.read(pack(p, pixels, 0), "s")
    m.close("stop", released=True)
    pattern = np.random.default_rng(42).integers(0, 256, (270, 480), dtype=np.uint8)
    view = replace(view, play=pattern)
    moved = replace(view, play=np.roll(pattern, 24, axis=1), player=(view.player[0] + 32, view.player[1]))
    assert not view.matches_scene(moved)
    assert view.scroll_offset(moved) == (32, 0)
    assert view.scroll_offset(replace(moved, player=view.player)) is None
    assert view.scroll_offset(replace(moved, obs=replace(view.obs, scene_id="other"))) is None
    assert view.scroll_offset(replace(moved, play=np.zeros_like(pattern))) is None
    assert view.scroll_offset(replace(moved, play=255 - moved.play)) is None


def test_training_only_calls_manager_for_relevant_changes(env):
    from tests.test_agent import Roles, feedback, manager, plan, ready

    _, clock, _ = env
    first, updated = plan(), plan(objective="updated")
    del first["actions"], updated["actions"]
    roles = Roles(first, updated)
    m = manager(env, roles)
    m.start("scene", {}, {"operation_planning": "qwen"})
    ready(m)
    feedback(m)
    clock.advance(30000)
    assert m.poll({}) and not m.pending
    assert len(roles.calls) == 1
    m.request_review("no_progress", "frame", {})
    assert ready(m)["objective"] == "updated"
    assert [r for r, _ in roles.calls] == ["sol", "luna"]
    m.close("stop", released=True)


def test_local_review_target_crossing_keeps_only_corroborated_terrain(env):
    p, pixels, m = setup_operation(env)
    _, clock, _ = env
    session = TaskSession(task_config(True), clock, p, m, None, None, FakeInputService(clock), "s", 10)
    try:
        v = p.scene.read(pack(p, pixels, 0), "s")
        m.start("scene", {}, p.facts())
        visual = Observer().survey(None)
        assert not session._review_actions(v, replace(v, tags=()), visual)
        v.obs.player_state.update(walk_limits=dict(move_left=8, move_right=0),
                                  lateral_landings=["right"], upper_landing=False)
        current = replace(v, tags=v.tags[:1])
        assert set(session._review_actions(v, current, visual)) == {"move_left", "jump_right"}
        assert not session._review_actions(v, replace(current, player=None), visual)
        assert not session._review_actions(v, current, dict(visual, risk="warning"))
        state = dict(current.obs.player_state, minimap_xy=[120, 47])
        moved = replace(current, obs=replace(current.obs, player_state=state))
        assert not session._review_actions(v, moved, visual)
    finally:
        session.pool.shutdown()
        m.close("stop", released=True)


def test_training_without_a_time_limit_still_checks_focus(env):
    from game_agent_harness.maple_scene import TaskStop

    _, clock, _ = env
    profile, _, manager = setup_operation(env)
    focused = True
    session = TaskSession(task_config(True), clock, profile, manager, Observer(), None,
                          FakeInputService(clock), "s", 0,
                          window_check=lambda _: None if focused else "focus_lost")
    try:
        clock.advance(3_601_000)
        session._safety()
        focused = False
        with pytest.raises(TaskStop, match="focus_lost"):
            session._safety()
    finally:
        session.pool.shutdown()
        manager.close("stop", released=True)
