"""Semantic action tests. Use only synthetic frames and a fake input ledger."""

import argparse
import hashlib
import time

import cv2
import numpy as np
import pytest
import yaml

from game_agent_harness.capture import CapturedFrame
from game_agent_harness.input_service import FakeInputService
from game_agent_harness.maple_task import Profile, TaskSession, add_task_arguments, task_config
from tests.test_agent import WINDOW, agent_env as agent_env, manager


def setup_operation(env):
    previous, clock, store = env
    preset = previous.paths[1]
    keys = yaml.safe_load(preset.read_text())
    keys["shortcuts"]["platform_down"] = "down"
    keys["shortcuts"]["wings"] = "w"
    keys["keybindings"]["primary_skill"] = "b"
    preset.write_text(yaml.safe_dump(keys))
    image = np.zeros((768, 1024, 3), np.uint8)
    image[717, 440:604, 2] = 240
    image[734, 440:604, 0] = 240
    image[695:703, 441:470] = (0, 200, 255)
    image[701:721, 901:921] = (50, 100, 155)
    image[701:721, 930:950] = (80, 30, 123)
    image[640:675, 505:595] = (255, 255, 255)
    image[604:742, :420] = (255, 255, 255)
    slot = dict(roi=[901, 701, 20, 20], key="b",
                digest=hashlib.sha256(image[701:721, 901:921].tobytes()).hexdigest())
    wing = dict(roi=[930, 701, 20, 20], key="w",
                digest=hashlib.sha256(image[701:721, 930:950].tobytes()).hexdigest())
    preset.with_suffix(".vision.yaml").write_text(yaml.safe_dump(dict(
        game_id="maplestory_n", preset_id="local", character_id="local_main",
        client_size=[1024,768], slots={"primary_skill":slot, "wings": wing})))
    parser = argparse.ArgumentParser()
    add_task_arguments(parser)
    args = parser.parse_args(["--instruction", "test", "--scope", "training",
                              "--key-preset", str(preset), "--live-input"])
    profile = Profile(args, WINDOW)
    return profile, image, manager((profile, clock, store), None)


def pack(profile, pixels, now):
    packed = profile.scene.pack(pixels)
    raw = cv2.imencode(".png", packed)[1].tobytes()
    return CapturedFrame(str(now), "fixture", now, packed.shape[1], packed.shape[0], "screen", raw_bytes=raw)


def test_level_signature_ignores_translucent_edges_but_tracks_strokes(env):
    p, pixels, m = setup_operation(env)
    def signature():
        return p.scene.resources_state(p.scene.pack(pixels)[:, 768:])["level_signature"]

    pixels[704, 475] = (0, 170, 202)
    first = signature()
    pixels[704, 475] = (0, 170, 198)
    assert signature() == first
    pixels[696:702, 465:468] = 0
    assert signature() != first
    m.close("stop", released=True)


def test_bottom_platform_visible_and_gestures_follow_slot(env):
    p, pixels, m = setup_operation(env)
    v = p.scene.read(pack(p, pixels, 0), "s")
    picture = cv2.imdecode(np.frombuffer(v.image, np.uint8), 1)
    assert picture.shape == (576, 768, 3)
    assert picture[490, 400].min() > 240 and picture[490, 100].max() < 15
    skills = {"primary_skill", "attack_left", "attack_right"}
    assert skills <= p.available(v).keys()
    assert "platform_down" not in p.available(v)
    pixels[701:721, 901:921] = 0
    covered = p.scene.read(pack(p, pixels, 1), "s")
    assert not skills.intersection(p.available(covered))
    assert {"double_jump", "drop_through"} <= p.available(covered).keys()
    assert not env[0].gestures
    m.close("stop", released=True)


@pytest.mark.parametrize("action,keys,interrupt", [
    ("double_jump", ["space", "space"], False),
    ("drop_through", ["down", "space"], False),
    ("jump_left", ["a", "space", "space"], False),
    ("jump_right", ["d", "space", "space"], False),
    ("attack_left", ["a", "b"], False),
    ("attack_right", ["d", "b"], False),
    ("wings", ["w"], False),
    ("primary_skill", ["b"], False),
    ("jump_right", ["d", "space"], True),
    ("wings", ["w"], True),
])
def test_one_visual_choice_one_bounded_gesture(env, action, keys, interrupt):
    _, clock, _ = env
    p, pixels, m = setup_operation(env)
    backend = FakeInputService(clock)
    template = pack(p, pixels, 0)

    class Source:
        def next_frame(self):
            from dataclasses import replace
            time.sleep(.001)
            now = clock.advance(20)
            return replace(template, frame_id=str(now), captured_mono_ms=now)

    class Worker:
        def observe(self, *args):
            return "92"

        def plan_steps(self, image, plan, state, choices, feedback):
            assert action in choices
            return [action, "jump", "jump"], {}

    def check(window):
        if interrupt and any(clock.now_mono_ms() - key.acquired_mono_ms >= 300
                             for key in backend.held_controls.values()):
            return "focus_lost"
        if interrupt and any(e.event_type == "keyup" for e in backend.events):
            return "focus_lost"
        if m.feedback:
            return "stop"

    report = TaskSession(task_config(True), clock, p, m, Worker(), Source(), backend,
                         "session", 10, window_check=check).run()
    assert report["released"] and not backend.held_controls
    downs = [e.control_id for e in backend.events if e.event_type == "keydown"]
    assert downs == keys, report
    op, = report["operations"]
    timing = op["timing"]
    assert timing["duration_ms"] == sum(timing["holds_ms"]) + sum(timing["gaps_ms"]) + timing["lead_ms"]
    assert timing["duration_ms"] <= p.timings[action].max_duration_ms
    if interrupt:
        assert report["reason"] == "focus_lost" and not m.feedback
        assert any(e.event_type == "safety_release" and e.control_id == keys[0] for e in backend.events)
    else:
        assert report["reason"] == "stop" and op["released"]
        assert op["events"][-1]["ms"] == m.feedback["duration_ms"]
        if keys.count("space") == 2:
            jumps = [e for e in op["events"] if e["key"] == "space"]
            assert [e["edge"] for e in jumps] == ["down", "up"] * 2
            assert 70 <= timing["gaps_ms"][0] <= 80
            assert jumps[2]["ms"] - jumps[1]["ms"] >= timing["gaps_ms"][0]
        if p.gestures.get(action, {}).get("hold"):
            assert op["events"][0]["key"] == op["events"][-1]["key"] == keys[0]
            assert op["events"][1]["ms"] >= timing["lead_ms"]
        if action == "wings":
            assert 422 <= timing["duration_ms"] <= 431
            assert [e["edge"] for e in op["events"]] == ["down", "up"]
            assert op["events"][1]["ms"] - op["events"][0]["ms"] >= timing["duration_ms"]


@pytest.mark.parametrize("action", ["jump_right", "wings", "attack_left"])
def test_permission_reserves_entire_longest_action(env, action):
    from tests.test_agent import ready

    _, clock, _ = env
    p, pixels, m = setup_operation(env)
    m.start("scene", {}, p.facts())
    plan = ready(m)
    current = p.scene.read(pack(p, pixels, 0), "s")
    backend = FakeInputService(clock)
    session = TaskSession(task_config(True), clock, p, m, None, None, backend, "s", 10)
    try:
        session.deadline = session.now() + p.timings[action].max_duration_ms
        assert not session._permitted(m.ticket(), plan, action, current, current)
        session.deadline += 1
        assert session._permitted(m.ticket(), plan, action, current, current)
        assert not backend.held_controls
    finally:
        session.pool.shutdown()
        backend.close()
        m.close("stop", released=True)


@pytest.mark.parametrize("pair_fits", [False, True])
def test_qwen_comparison_is_local_and_fits_actual_capacity(pair_fits):
    from game_agent_harness.decision import VisualWorker

    class Capacity:
        def measure(self, prompt, shape, options, *, sequence=False):
            assert ("左图" in prompt) == (shape == (60, 160))
            return dict(fits=pair_fits or shape == (60, 80), output=20)

    class Worker(VisualWorker):
        def _request(self, image, options, prompt, measured, compact, *, sequence=False):
            data = cv2.imdecode(np.frombuffer(image, np.uint8), 1)
            assert data.shape[1] == (160 if pair_fits else 80)
            assert data[30, -20].min() > 245
            if pair_fits:
                assert data[30, 20].max() < 10
            return "jump", {}

    worker = Worker("http://127.0.0.1:1/v1/chat/completions", "test", 1000, capacity=Capacity())
    img = np.zeros((60, 80, 3), np.uint8)
    previous = cv2.imencode(".jpg", img)[1].tobytes()
    current = cv2.imencode(".jpg", img + 255)[1].tobytes()
    plan = dict(objective="目标", success="结果", interrupt="求助", constraint="", state_fields=[])
    feedback = dict(action="jump", effect="unknown", before={}, after={}, previous_image=previous)
    _, metrics = worker.choose(current, plan, {}, {"jump": "跳"}, feedback)
    assert metrics["compared"] is pair_fits


def test_manager_receives_action_transitions_without_key_trace():
    from game_agent_harness.agent_context import aggregate

    rows = [dict(kind="feedback", action=a, accepted=True, confirmed=False, before={}, after={},
                 duration_ms=110, events=[{"key": "private"}], previous_image=b"private")
            for a in ["jump_left", "attack_right", "attack_right", "wait", "jump_left", "attack_right"]]
    report = aggregate(rows)
    assert report["transitions"] == [["jump_left", "attack_right", 2], ["attack_right", "jump_left", 1]]
    assert report["evidence"][0]["duration_ms"] == 110 and "private" not in str(report)


@pytest.mark.parametrize("case", ["three", "five", "slot_lost", "revision", "invalid", "read_only"])
def test_training_one_inference_per_sequence(env, case):
    from dataclasses import replace
    _, clock, store = env
    p, pixels, m = setup_operation(env)
    backend = FakeInputService(clock)
    clear = pack(p, pixels, 0)
    pixels[701:721, 901:921] = 0
    covered = pack(p, pixels, 0)
    sequence = ["jump_right", "primary_skill", "jump"]
    if case == "five":
        sequence += ["double_jump", "attack_right"]
    if case == "invalid":
        sequence[-1] = "unknown"
    calls = []

    class Source:
        def next_frame(self):
            time.sleep(.001)
            now = clock.advance(20)
            frame = covered if case == "slot_lost" and m.feedback else clear
            return replace(frame, frame_id=str(now), captured_mono_ms=now)

    class Worker:
        def observe(self, *args):
            return "92"

        def plan_steps(self, image, plan, state, choices, feedback):
            calls.append(feedback)
            return sequence, {}

    poll = m.poll

    def checked_poll(state):
        plan = poll(state)
        if case == "revision" and m.feedback and m.revision == 1:
            m.revision += 1
        return plan

    m.poll = checked_poll

    def check(window):
        if m.feedback and m.feedback["step"] == len(sequence):
            return "stop"
        if len(calls) > 1:
            return "stop"

    result = TaskSession(task_config(case != "read_only"), clock, p, m, Worker(), Source(), backend,
                         "test", 10, window_check=check).run()
    assert result["released"] and not backend.held_controls
    operations = result["operations"]
    if case in ("invalid", "read_only"):
        assert not operations and result["reason"] == ("invalid_steps" if case == "invalid" else "observed")
        return
    if case in ("slot_lost", "revision"):
        reason = "action_unavailable" if case == "slot_lost" else "plan_changed"
        assert store.since(m.task, kind="discard")[0]["cause"] == reason
        assert len(operations) == 1 and operations[0]["action"] == "jump_right"
        assert calls[-1]["executed"] == ("jump_right",)
        return
    assert calls == [None] and result["reason"] == "stop", result
    choice, = store.since(m.task, kind="choice")
    assert [o["action"] for o in operations] == sequence == choice["choice"]
    assert [o["step"] for o in operations] == list(range(1, len(sequence) + 1))
    assert all(o["batch"] == choice["frame"] and o["released"] for o in operations)
    assert len({o["frame"] for o in operations}) == len(sequence)
    assert len(store.since(m.task, kind="feedback")) == len(sequence)


@pytest.mark.parametrize("value", ["wait", "request_review", ["jump"] * 3, ["jump"] * 5,
                                  ["jump"] * 2, ["jump"] * 6, ["jump", "wait", "jump"],
                                  ["jump", "unknown", "jump"], "jump", None])
def test_training_output_schema_and_validation(value):
    import json
    from game_agent_harness.decision import VisualWorker
    from game_agent_harness.worker import WorkerError

    class Capacity:
        def measure(self, prompt, shape, options, *, sequence):
            assert sequence and "3–5" in prompt
            return dict(output=100, fits=True)

    def transport(url, headers, payload, timeout):
        schema = payload["response_format"]["json_schema"]["schema"]
        actions, controls = schema["properties"]["steps"]["anyOf"]
        assert actions["minItems"] == 3 and actions["maxItems"] == 5
        assert actions["items"]["enum"] == ["jump"]
        assert controls["enum"] == ["wait", "request_review"]
        raw = json.dumps({"steps": value}) if value is not None else '{"choice":"jump"}'
        return {"choices": [{"message": {"content": raw}, "finish_reason": "stop"}]}

    w = VisualWorker("http://127.0.0.1:1/v1/chat/completions", "test", 1000, capacity=Capacity(),
                     transport=transport)
    img = cv2.imencode(".jpg", np.zeros((60, 80, 3), np.uint8))[1].tobytes()
    stage = dict(objective="目标", success="结果", interrupt="求助", constraint="", state_fields=[])
    args = img, stage, {}, {"jump": "跳"}, None
    if value in ("wait", "request_review", ["jump"] * 3, ["jump"] * 5):
        assert w.plan_steps(*args)[0] == value
    else:
        with pytest.raises(WorkerError):
            w.plan_steps(*args)


def test_training_manager_keeps_full_local_catalog_across_revisions(env):
    from tests.test_agent import Roles, plan, ready
    p, pixels, m = setup_operation(env)
    m.close("stop", released=True)
    _, clock, store = env
    proposal = plan()
    del proposal["actions"]
    roles = Roles(proposal, dict(proposal, objective="next", reason="前方受阻，调整策略"))
    m = manager((p, clock, store), roles, task="sequence")
    m.start("scene", {}, p.facts())
    initial = ready(m)
    assert set(initial["actions"]) == set(p.descriptions)
    m.request_review("worker_review", "frame", {})
    revised = ready(m)
    assert revised["objective"] == "next"
    assert revised["strategy"] == "前方受阻，调整策略"
    from game_agent_harness.decision import compose
    for compact in (True, False):
        prompt = compose(revised, {}, p.descriptions, None, sequence=True, compact=compact)
        assert revised["strategy"] in prompt and "格式示例" not in prompt
    assert set(revised["actions"]) == set(p.descriptions)
    assert all(req["operation_planning"] == "qwen" for _, req in roles.calls)
    assert "actions" not in roles.calls[-1][1]["stage"]
    m.close("stop", released=True)
