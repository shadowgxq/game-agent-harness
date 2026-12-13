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
    keys["primary_skill_evidence"] = dict(
        key="b", display_name="Blunderbuster", mp_cost=32, range_note="near", source="fixture"
    )
    preset.write_text(yaml.safe_dump(keys))
    image = np.zeros((768, 1024, 3), np.uint8)
    dot = image[44:50, 97:103]
    dot[:] = (34, 238, 255)
    dot[0, :2] = dot[0, -2:] = dot[-1, :2] = dot[-1, -2:] = 0
    dot[1, 0] = dot[1, -1] = dot[-2, 0] = dot[-2, -1] = 0
    # Gold nameplate and two nearby orange Lv. labels in original pixels.
    image[521, 420:514] = (102, 255, 255)
    image[525, 420:514] = (0, 85, 170)
    for x in (303, 519):
        for y, bits in enumerate((512, 512, 546, 546, 532, 532, 969, 1)):
            for i in range(10):
                if bits & (512 >> i):
                    image[496+y, x+i] = (0, 153, 255)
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


class Observer:
    def observe(self, *args):
        return "92" if "92" in args[-1] else "normal"

    def survey(self, image, **kwargs):
        return dict(player="center", footing="standing", risk="clear", target="both", layer="same",
                    distance="near", path="both", drop_visible="yes",
                    landing_horizontal="both", landing_vertical="both")


def pack(profile, pixels, now):
    packed = profile.scene.pack(pixels)
    raw = cv2.imencode(".png", packed)[1].tobytes()
    return CapturedFrame(str(now), "fixture", now, packed.shape[1], packed.shape[0], "screen", raw_bytes=raw)


def test_recorded_holds_only_apply_to_the_calibrated_skill(env):
    profile, _, m = setup_operation(env)
    attacks = ("primary_skill", "attack_left", "attack_right")
    for name in attacks:
        timing = profile.timings[name]
        assert timing.hold_bounds == (939, 1975)
        assert timing.hold_samples_ms == profile.timings["primary_skill"].hold_samples_ms
    assert not profile.timings["jump_left"].hold_samples_ms
    for field, value in (("mp_cost", 30), ("display_name", "Other")):
        original = profile.skills["primary_skill"]
        profile.skills["primary_skill"] = dict(original, **{field: value})
        profile._configure_timing(profile.catalog)
        assert all(profile.timings[name].hold_bounds == (90, 130) for name in attacks)
        profile.skills["primary_skill"] = original
    m.close("stop", released=True)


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
    ("attack_left", ["a", "b"], True),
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

    class Worker(Observer):
        def choose(self, image, plan, state, snapshot, feedback):
            assert action in snapshot.option_ids()
            return action, {}

    def check(window):
        if interrupt and any(clock.now_mono_ms() - key.acquired_mono_ms >= 200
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
    planned = [e["planned_hold_ms"] for e in op["events"] if e["edge"] == "down"]
    expected = list(timing["holds_ms"])
    if p.gestures.get(action, {}).get("hold"):
        expected.insert(0, timing["duration_ms"])
    assert planned == expected[:len(keys)]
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
            first, second = timing["holds_ms"]
            assert (first, timing["gaps_ms"][0], second) in p.timings[action].pair_samples_ms
            assert first < second
            assert jumps[2]["ms"] - jumps[1]["ms"] >= timing["gaps_ms"][0]
        if p.gestures.get(action, {}).get("hold"):
            assert op["events"][0]["key"] == op["events"][-1]["key"] == keys[0]
            assert op["events"][1]["ms"] >= timing["lead_ms"]
        if "b" in keys:
            assert timing["holds_ms"][0] in p.timings[action].hold_samples_ms
            assert op["events"][-1]["ms"] >= timing["duration_ms"]
        if action == "wings":
            assert timing["duration_ms"] in p.timings[action].hold_samples_ms
            assert 251 <= timing["duration_ms"] <= 650
            assert [e["edge"] for e in op["events"]] == ["down", "up"]
            assert op["events"][1]["ms"] - op["events"][0]["ms"] >= timing["duration_ms"]


@pytest.mark.parametrize("action", ["jump_right", "wings", "attack_left"])
def test_permission_reserves_entire_longest_action(env, action):
    from tests.test_agent import ready

    _, clock, _ = env
    p, pixels, m = setup_operation(env)
    m.start("scene", {}, p.facts())
    ready(m)
    current = p.scene.read(pack(p, pixels, 0), "s")
    backend = FakeInputService(clock)
    session = TaskSession(task_config(True), clock, p, m, None, None, backend, "s", 10)
    try:
        session.deadline = session.now() + p.timings[action].max_duration_ms
        assert not session._permitted(m.ticket(), action, current, current)
        session.deadline += 1
        assert session._permitted(m.ticket(), action, current, current)
        assert not backend.held_controls
    finally:
        session.pool.shutdown()
        backend.close()
        m.close("stop", released=True)


def test_manager_receives_action_transitions_without_key_trace():
    from game_agent_harness.agent_context import aggregate

    rows = [dict(kind="feedback", action=a, accepted=True, confirmed=False, before={}, after={},
                 duration_ms=110, events=[{"key": "private"}], previous_image=b"private")
            for a in ["jump_left", "attack_right", "attack_right", "wait", "jump_left", "attack_right"]]
    report = aggregate(rows)
    assert report["transitions"] == [["jump_left", "attack_right", 2], ["attack_right", "jump_left", 1]]
    assert report["evidence"][0]["duration_ms"] == 110 and "private" not in str(report)


@pytest.mark.parametrize("case", ["normal", "slot_lost", "revision", "invalid", "read_only", "stop", "unstable"])
def test_training_one_fresh_snapshot_per_action(env, case):
    from dataclasses import replace

    _, clock, store = env
    p, pixels, m = setup_operation(env)
    backend = FakeInputService(clock)
    clear = pack(p, pixels, 0)
    pixels[701:721, 901:921] = 0
    covered = pack(p, pixels, 0)
    calls = []

    class Source:
        def next_frame(self):
            time.sleep(.001)
            now = clock.advance(20)
            frame = covered if case == "slot_lost" and calls else clear
            return replace(frame, frame_id=str(now), captured_mono_ms=now)

    class Worker(Observer):
        def choose(self, image, plan, state, snapshot, feedback):
            calls.append(snapshot)
            if case == "revision" and len(calls) == 1:
                m.revision += 1
            if case == "invalid":
                return ["primary_skill"] * 3, {}
            if case == "stop":
                return "stop", {}
            if case == "slot_lost" and len(calls) > 1:
                assert "primary_skill" not in snapshot.option_ids()
                return "wait", {}
            return "primary_skill", {}

    def check(window):
        if len(calls) > 1 and case in ("slot_lost", "revision"):
            return "stop"
        if len(store.since(m.task, kind="feedback")) >= 2:
            return "stop"

    session = TaskSession(task_config(case != "read_only"), clock, p, m, Worker(), Source(), backend,
                          "test", 10, window_check=check)
    if case == "unstable":
        session._permitted = lambda *args: False
    report = session.run()
    assert report["released"] and not backend.held_controls
    if case == "unstable":
        assert len(calls) == 6 and session.progress.unresolved == 0
        rejected = store.since(m.task, kind="discard")
        assert len(rejected) == 6 and all(d["stage"] == "before_input" for d in rejected)
        assert all(d["decision_age_ms"] >= 0 and d["action"] == "primary_skill" for d in rejected)
        assert not report["operations"] and report["released"]
        assert store.since(m.task, kind="help")[0]["reason"] == "unstable_decisions"
        return
    if case == "normal":
        assert len(report["operations"]) == len(calls) == len(report["results"]) == 2
        assert calls[0].observation_id != calls[1].observation_id
        assert calls[0].candidate_set_id != calls[1].candidate_set_id
        for op, result, snap in zip(report["operations"], report["results"], calls):
            assert result["candidate_set_id"] == op["candidate_set_id"] == snap.candidate_set_id
            assert result["status"] == "unknown"
    else:
        assert not report["operations"]
        assert report["reason"] == {"invalid": "invalid_choice", "read_only": "observed",
                                    "stop": "worker_stop"}.get(case, "stop")
        if case in ("slot_lost", "revision"):
            cause = "action_unavailable" if case == "slot_lost" else "plan_changed"
            assert store.since(m.task, kind="discard")[0]["cause"] == cause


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
    from game_agent_harness.decision import decision_fields
    prompt, _ = decision_fields(revised, {}, None)
    assert revised["strategy"] in prompt and "格式示例" not in prompt
    assert set(revised["actions"]) == set(p.descriptions)
    assert all(req["operation_planning"] == "qwen" for _, req in roles.calls)
    assert "actions" not in roles.calls[-1][1]["stage"]
    m.close("stop", released=True)
