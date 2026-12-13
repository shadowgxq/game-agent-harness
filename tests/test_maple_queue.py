"""Offline queue contract tests with synthetic frames and an in-memory key ledger."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from game_agent_harness.button_timing import ButtonTiming
from game_agent_harness.contracts import CandidateSnapshot
from game_agent_harness.decision import compile_options
from game_agent_harness.input_service import FakeInputService
from game_agent_harness.maple_queue import (
    ActionBuffer,
    decode_sequence,
    sequence_schema,
)
from game_agent_harness.maple_realtime import domains
from game_agent_harness.maple_task import TaskSession, task_config
from game_agent_harness.worker import WorkerError
from tests.test_agent import agent_env as agent_env  # noqa: PLC0414
from tests.test_maple_operations import Observer, pack, setup_operation


def make_sequence():
    snapshot = CandidateSnapshot(
        "set",
        "s",
        1,
        "frame",
        1000,
        compile_options({"attack_right": "攻击", "move_right": "移动"}, (80, 60)),
        20,
    )
    view = SimpleNamespace(
        targets={"right": [(500, 420)]}, player=(450, 450), tag_layer="same"
    )
    values = {
        "risk": "clear",
        "footing": "standing",
        "steps": ["attack_right", "attack_right", "move_right_4", "end"],
    }
    return snapshot, view, values


@pytest.mark.parametrize(
    "tail",
    [
        [],
        ["repeat"],
        ["repeat"] * 5,
        ["move_left_12", "repeat"],
        ["attack_left", "end"],
        ["repeat", {"key": "x"}],
        ["end", "move_right_99"],
        "repeat",
        [False, "end"],
    ],
)
def test_tail_rejects_unknown_actions_and_actuator_parameters(tail):
    snap, view, values = make_sequence()
    with pytest.raises(WorkerError):
        decode_sequence(
            dict(values, steps=["attack_right", *tail]),
            domains(snap, view.targets),
            view,
        )


def test_passive_and_partial_invalidation():
    snap, view, values = make_sequence()
    fields = domains(snap, view.targets)
    assert "attack_left" not in sequence_schema(fields)["steps"]["items"]["enum"]
    for passive in ("wait", "request_review", "stop"):
        assert decode_sequence(
            dict(values, steps=[passive, "end", "end"]), fields, view
        )[2] == [passive]
    first, visual, codes = decode_sequence(values, fields, view)
    assert codes == [
        "near_right:attack_right",
        "near_right:attack_right",
        "path_right:move_right_4",
    ]
    ticket = SimpleNamespace(task="s", revision=1, generation=2)
    buffer = ActionBuffer()
    buffer.load((view, snap, ticket), first, visual, codes, 1500, 2400)
    assert buffer.valid(2399, ticket, 1)
    assert not buffer.valid(2400, ticket, 1)
    assert not buffer.valid(1600, ticket, 2)
    assert not buffer.valid(
        1600, SimpleNamespace(task="s", revision=1, generation=3), 1
    )
    assert buffer.prune("target_changed", first, visual) == 1
    assert [step.option_id for step in buffer.steps] == ["move_right_4"]
    assert buffer.prune("plan_changed", first, visual) == 1
    assert not buffer.steps


@pytest.mark.parametrize(
    "mode",
    [
        "attack",
        "long",
        "lost_late",
        "long_expired",
        "crossing",
        "focus_lost",
        "walk",
        "ledge",
    ],
)
def test_direction_continuity_and_new_frame_validation(env, mode):
    _, clock, _ = env
    profile, pixels, manager = setup_operation(env)
    backend = FakeInputService(clock)
    walking = mode in ("walk", "ledge")
    if not walking:
        profile.timings["attack_right"] = ButtonTiming(
            1500 if mode in ("long", "lost_late", "long_expired") else 110
        )
    frames = []
    for dx in range(10):
        shifted = pixels.copy()
        shifted[44:50, 97:103] = 0
        shifted[44:50, 97 + dx : 103 + dx] = pixels[44:50, 97:103]
        frames.append(pack(profile, shifted, 0))
    pixels[496:504, 519:529] = 0
    missing = pack(profile, pixels, 0)
    original_read = profile.scene.read

    def read(frame, sid):
        view = original_read(frame, sid)
        if walking:
            limit = 0 if mode == "ledge" and view.xy[0] >= 103 else 16
            view.obs.player_state["walk_limits"] = {"move_left": 0, "move_right": limit}
        return view

    profile.scene.read = read

    class Source:
        def next_frame(self):
            now = clock.advance(20)
            elapsed = now - session.started if session.operations else 0
            dx = min(8 if mode == "walk" else 4, elapsed // 50) if walking else 0
            absent = (mode == "crossing" and elapsed >= 110) or (
                mode == "lost_late" and elapsed >= 1450
            )
            template = missing if absent else frames[dx]
            return replace(template, frame_id=str(now), captured_mono_ms=now)

    class Worker(Observer):
        def decide(self, view, history, plan, state, snapshot, feedback, *, sequence):
            assert sequence
            fields = domains(snapshot, view.targets)
            name = "move_right_4" if walking else "attack_right"
            values = {
                "risk": "clear",
                "footing": "standing",
                "steps": [name, name, "end"],
            }
            choice, visual, codes = decode_sequence(values, fields, view)
            return (
                choice,
                visual,
                {"decision_ms": 10, "sequence": codes, "chunk": codes[0]},
            )

    def check(window):
        if (
            mode == "focus_lost"
            and backend.held_controls
            and clock.now_mono_ms() - session.started >= 130
        ):
            return "focus_lost"
        if manager.feedback:
            return "stop"

    cfg = task_config(True)
    if mode == "long_expired":
        cfg.worker["deadline_ms"] = 1400
    cfg.runtime["prefetch_enabled"] = False
    session = TaskSession(
        cfg,
        clock,
        profile,
        manager,
        Worker(),
        Source(),
        backend,
        "s",
        8,
        window_check=check,
        queue_enabled=True,
    )
    report = session.run()
    assert report["reason"] == ("focus_lost" if mode == "focus_lost" else "stop"), (
        report
    )
    assert report["released"] and not backend.held_controls
    downs = [e.control_id for e in backend.events if e.event_type == "keydown"]
    assert downs == (
        ["d"]
        if walking
        else ["d", "b", "b"]
        if mode in ("attack", "long")
        else ["d", "b"]
    )
    assert report["pipeline"]["direction_kept"] == int(
        mode in ("attack", "long", "walk")
    )
    assert report["pipeline"]["long_continuations"] == int(mode == "long")
    (op,) = report["operations"]
    if walking:
        assert op["distance_px"] == (8 if mode == "walk" else 4)
    elif mode == "long":
        assert op["timing"]["holds_ms"] == (1500, 1500)
    elif mode == "attack":
        assert op["events"][-1]["ms"] < 320


def test_offline_queue_requires_fake_input(env):
    _, clock, _ = env
    profile, _, manager = setup_operation(env)
    with pytest.raises(ValueError, match="fake input"):
        TaskSession(
            task_config(True),
            clock,
            profile,
            manager,
            SimpleNamespace(decide=lambda: None),
            None,
            object(),
            "s",
            1,
            queue_enabled=True,
        )
    manager.close("stop", released=True)


def test_single_schema_call_resolves_visual_evidence_for_each_step(env):
    import json

    from game_agent_harness.decision import VisualWorker

    profile, pixels, manager = setup_operation(env)
    snap, _, _ = make_sequence()
    view = profile.scene.read(pack(profile, pixels, 1), "s")
    calls = []

    def transport(url, headers, payload, timeout):
        calls.append(payload)
        result = {
            "risk": "clear",
            "footing": "standing",
            "steps": ["attack_right", "move_right_4", "end"],
        }
        return {
            "choices": [
                {"finish_reason": "stop", "message": {"content": json.dumps(result)}}
            ]
        }

    capacity = SimpleNamespace(
        measure=lambda *_: {"window": 4096, "input": 250, "fits": True}
    )
    worker = VisualWorker(
        "http://127.0.0.1:1/v1/chat/completions",
        "fake",
        2400,
        transport=transport,
        capacity=capacity,
    )
    plan = {"objective": "练级", "success": "经验增加", "interrupt": "出现风险"}
    selected, visual, metrics = worker.decide(
        view, (), plan, {}, snap, None, sequence=True
    )
    assert selected == "attack_right" and visual["target"] == "right"
    assert len(calls) == 1 and metrics["sequence"] == [
        "near_right:attack_right",
        "path_right:move_right_4",
    ]
    schema = calls[0]["response_format"]["json_schema"]["schema"]
    assert set(schema["properties"]) == {"steps", "risk", "footing"}
    manager.close("stop", released=True)


def test_ready_feedback_is_consumed_without_blocking_or_relabeling(env):
    from concurrent.futures import Future

    _, clock, store = env
    profile, pixels, manager = setup_operation(env)
    view = profile.scene.read(pack(profile, pixels, 1), "s")
    manager.start("scene", {}, profile.facts())
    session = TaskSession(
        task_config(True),
        clock,
        profile,
        manager,
        SimpleNamespace(decide=lambda: None),
        None,
        FakeInputService(clock),
        "s",
        1,
        queue_enabled=True,
    )
    try:
        future = Future()
        session.feedback_job = (future, "c", "attack_right", "appeared")
        session._observe_feedback(view)
        assert session.feedback_job
        future.set_result(
            {"damage": "yes", "attack_contact": "yes", "target_reaction": "yes"}
        )
        session._observe_feedback(view)
        assert not session.feedback_job
        assert (
            store.since(manager.task, kind="effect_review")[-1]["effect"]
            == "visible_hit"
        )
        assert not manager.last_action
    finally:
        session.pool.shutdown()
        manager.close("stop", released=True)


def test_adaptive_forecast_requires_unbroken_stable_history():
    view = SimpleNamespace(
        obs=SimpleNamespace(captured_mono_ms=1100), xy=(80, 60), player=(420, 385)
    )
    recent = [
        (400, b"", (79, 60)),
        (600, b"", (80, 60)),
        (800, b"", (80, 61)),
        (1000, b"", (80, 60)),
    ]
    assert ActionBuffer.stable_origin(view, recent)
    assert not ActionBuffer.stable_origin(view, recent[1:])
    for invalid in [None, (78, 60), (80, 65)]:
        assert not ActionBuffer.stable_origin(
            view, [*recent[:2], (800, b"", invalid), recent[-1]]
        )
