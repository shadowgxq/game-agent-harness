"""Agent tests use only private temporary files, fake clocks, fake input and injected transports."""

import argparse
import json
import threading
import time

import cv2
import numpy as np
import pytest
import yaml

from game_agent_harness.agent_store import AgentStore
from game_agent_harness.capture import CapturedFrame
from game_agent_harness.clock import FakeClock
from game_agent_harness.coordinator import Coordinator, Halt
from game_agent_harness.decision import NeedsReview, VisualWorker
from game_agent_harness.input_service import FakeInputService
from game_agent_harness.manager import RESEARCH_FIELDS, ManagerError, RoleClient
from game_agent_harness.maple_profile import Profile
from game_agent_harness.maple_task import TaskSession, add_task_arguments, task_config
from game_agent_harness.window_locator import WindowInfo

WINDOW = WindowInfo(1, "MapleStory N", (0, 0, 1024, 768))
SUMMARY = dict(facts="verified", strategy="test", assessment="support", exceptions="", unknown="")
NOTE = dict(
    status="verified",
    claim="rule",
    conditions="known",
    evidence="evidence",
    exceptions="",
    sources=["https://docs.maplestoryn.io/page"],
)


def plan(**kwargs):
    return (
        dict(
            decision="revise",
            objective="new",
            reason="test",
            success="success",
            interrupt="interrupt",
            constraint="constraint",
            actions=["move_left"],
            state_fields=[],
            topic="none",
            blocking=False,
        )
        | kwargs
    )


class Roles:
    web = True
    models = dict(sol="sun", luna="moon", research="query")

    def __init__(self, *proposals):
        self.calls, self.proposals = [], iter(proposals)
        self.search = NOTE.copy()

    def plan(self, role, request):
        self.calls.append((role, request))
        return next(self.proposals)

    def call(self, role, request, fields, **kwargs):
        self.calls.append((role, request))
        return SUMMARY if role == "summary" else self.search


def profile(root, *extra):
    preset = root / "keys.yaml"
    preset.write_text(
        yaml.safe_dump(
            dict(
                game_id="maplestory_n",
                preset_id="local",
                keybindings=dict(
                    move_left="a", move_right="d", jump="space", primary_skill=None, basic_attack="ctrl"
                ),
                shortcuts=dict(quests="j", inventory="i"),
            )
        )
    )
    parser = argparse.ArgumentParser()
    add_task_arguments(parser)
    args = parser.parse_args(
        [
            "--key-preset",
            str(preset),
            "--instruction",
            "private-goal",
            "--scope",
            "navigation",
            "--live-input",
            *extra,
        ]
    )
    return Profile(args, WINDOW)


@pytest.fixture(name="env")
def agent_env(tmp_path):
    p = profile(tmp_path)
    p.public["build"] = "test"
    clock = FakeClock()
    store = AgentStore(
        tmp_path / "db", tmp_path / "docs", p.knowledge, p.public, now=lambda: clock.now_mono_ms() / 1000
    )
    yield p, clock, store
    store.close()


def manager(env, client, *, task="task", resume=False):
    p, clock, store = env
    return Coordinator(
        store,
        task_config(True).manager,
        clock,
        client,
        task,
        "private-goal",
        p.identity,
        p.descriptions,
        resume=resume,
    )


def ready(m):
    for _ in range(1000):
        result = m.poll({})
        if result and not m.pending:
            return result
        time.sleep(0.001)
    pytest.fail("Agent did not publish a plan")


def feedback(m):
    m.record(
        dict(
            action="move_left",
            accepted=True,
            confirmed=True,
            before={},
            after={"mp": 0.5},
            effect="progress_left",
            frame="after",
        )
    )


def test_latest_pause_only_matches_same_configuration_and_unexpired_plan(env):
    p, clock, store = env
    assert store.latest_paused(p.identity) is None
    for task in ("old", "recent"):
        m = manager(env, None, task=task)
        m.start("scene", {}, {})
        assert m.close("pause", released=True, pause=True) == "paused"
        clock.advance(100)
    assert store.latest_paused("other") is None
    assert store.latest_paused(p.identity) == "recent"
    m = manager(env, None, task="recent", resume=True)
    m.start("scene", {}, {})
    m.close("stop", released=True)
    assert store.latest_paused(p.identity) == "old"
    clock.advance(3600000)
    assert store.latest_paused(p.identity) is None


def test_first_review_resume_delta_and_summary_once(env):
    _, clock, store = env
    c = Roles(plan(), plan(decision="keep"), plan(decision="keep"))
    m = manager(env, c)
    m.start("scene", {}, {})
    ready(m)
    clock.advance(30001)
    assert m.poll({}) and not m.pending
    feedback(m)
    clock.advance(30001)
    ready(m)
    assert c.calls[1][1]["delta"]["actions"]["move_left"]["confirmed"] == 1
    assert m.close("pause", released=True, pause=True) == "paused"
    with pytest.raises(ValueError):
        store.acquire("task", "other", True)
    m = manager(env, c, resume=True)
    m.start("scene", {}, {})
    ready(m)
    assert not c.calls[-1][1]["delta"]["actions"]
    m.close("stop", released=True)
    m.close("stop", released=True)
    assert [role for role, _ in c.calls] == ["sol", "luna", "luna", "summary"]
    assert store.experience(m.scope)[0]["status"] == "hypothesis"
    store.remember("second", m.scope, SUMMARY)
    assert store.experience(m.scope)[0]["status"] == "supported"
    store.remember("third", m.scope, SUMMARY | {"assessment": "counterexample"})
    assert store.experience(m.scope)[0]["status"] == "withdrawn"
    with pytest.raises(ValueError):
        manager(env, c, resume=True)


def test_immediate_request_and_single_escalation(env):
    c = Roles(plan(), plan(decision="escalate"), plan(objective="reviewed"))
    m = manager(env, c)
    m.start("scene", {}, {})
    ready(m)
    old = m.ticket()
    m.request_review("unknown", "frame", {"signals": ["curse"]})
    m.request_review("unknown", "frame", {})
    assert m.blocked and not m.valid(old)
    assert ready(m)["objective"] == "reviewed"
    assert [role for role, _ in c.calls] == ["sol", "luna", "sol"]
    assert c.calls[1][1]["help"]["input_state"] == "released"
    m.close("stop", released=False)
    assert len(c.calls) == 3


def test_slow_periodic_reply_cannot_overwrite_help(env):
    _, clock, _ = env
    started, go = threading.Event(), threading.Event()

    class Delayed(Roles):
        def plan(self, role, request):
            if request["phase"] == "periodic":
                started.set()
                go.wait(2)
                return plan(objective="stale")
            return super().plan(role, request)

    c = Delayed(plan(), plan(objective="current"))
    m = manager(env, c)
    m.start("scene", {}, {})
    ready(m)
    feedback(m)
    clock.advance(30000)
    assert m.poll({}) and started.wait(1)
    m.request_review("unknown", "f", {})
    assert ready(m)["objective"] == "current"
    go.set()
    m.close("stop", released=True)
    assert not m.valid(m.ticket())


@pytest.mark.parametrize("kind", ["expired", "offline", "timeout", "unauthorized"])
def test_blocked_never_executes(env, kind):
    _, clock, _ = env
    c = Roles(plan(actions=["unsafe"])) if kind in ("timeout", "unauthorized") else None
    m = manager(env, c)
    m.start("scene", {}, {})
    with pytest.raises(Halt):
        if kind == "offline":
            m.request_review("unknown", "f", {})
        elif kind == "unauthorized":
            ready(m)
        else:
            clock.advance(130000)
            m.poll({})
    m.close("stop", released=False)


def test_research_dedup_persist_reuse_expiry_conflict_and_cooldown(env):
    _, clock, store = env
    c = Roles(plan(topic="runes", blocking=True), plan())
    m = manager(env, c)
    m.start("scene", {}, {})
    ready(m)
    assert [role for role, _ in c.calls] == ["sol", "research", "luna"]
    assert "private-goal" not in json.dumps(c.calls[1])
    assert c.calls[-1][1]["cached"]["runes"] == {"claim": "rule", "conditions": "known", "exceptions": ""}
    assert m.research.submit("runes", 1, False) == "cached"
    assert store.lookup("rule")[0]["id"] == "runes"
    assert store.reserve_search(m.task, "runes", m.settings) == "cooldown"
    assert store.reserve_search(m.task, "skills", m.settings) == "reserved"
    assert store.reserve_search(m.task, "hunting", m.settings) == "exhausted"
    store.reindex()
    assert store.cached("runes")
    store.publish("runes", NOTE | {"claim": "different"})
    assert not store.cached("runes") and not store.lookup("rule")
    store.publish("skills", NOTE)
    clock.advance(31 * 86400000)
    assert not store.cached("skills") and not store.lookup("rule")
    m.close("stop", released=True)


def test_research_failure_no_repeat(env):
    c = Roles(plan(topic="skills", blocking=True), plan(objective="independent"))
    c.search = NOTE | {"status": "unknown"}
    m = manager(env, c)
    m.start("scene", {}, {})
    assert ready(m)["objective"] == "independent"
    assert c.calls[-1][0] == "luna"
    assert c.calls[-1][1]["phase"] == "research_unresolved"
    assert "skills" in c.calls[-1][1]["conflict"]["reason"]
    assert sum(role == "research" for role, _ in c.calls) == 1
    assert m.research.submit("skills", 0, True) == "cooldown"
    m.close("stop", released=True)


def test_roles_isolated_and_web_consent(monkeypatch, tmp_path):
    for role in ("SOL", "LUNA", "RESEARCH"):
        monkeypatch.setenv(role + "_MODEL", role)
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.com/v1/responses")
    calls = []

    def transport(url, headers, payload, timeout):
        calls.append(payload)
        search = "tools" in payload
        value = {k: NOTE[k] for k in RESEARCH_FIELDS} if search else plan()
        if not search and "actions" not in payload["text"]["format"]["schema"]["properties"]:
            del value["actions"]
        out = [
            dict(type="message", role="assistant", content=[dict(type="output_text", text=json.dumps(value))])
        ]
        if search:
            out.append(
                dict(
                    type="web_search_call",
                    status="completed",
                    action=dict(type="search", queries=["question"], sources=[{"url": NOTE["sources"][0]}]),
                )
            )
        return dict(status="completed", output=out, usage=dict(input_tokens=2, output_tokens=2))

    cfg = task_config(False)
    with pytest.raises(PermissionError):
        RoleClient(cfg, FakeClock(), allow_cloud=False)
    client = RoleClient(cfg, FakeClock(), allow_cloud=True, transport=transport)
    request = dict(capabilities=["move_left"], topics=[])
    client.plan("sol", request)
    client.plan("luna", request)
    assert [x["model"] for x in calls] == ["SOL", "LUNA"]
    assert calls[0]["text"]["format"]["schema"]["properties"]["actions"]["items"]["enum"] == ["move_left"]
    assert not any("tools" in x or x["store"] for x in calls)
    for role in ("sol", "luna"):
        result = client.plan(role, dict(request, operation_planning="qwen"))
        assert "actions" not in result
        assert "actions" not in calls[-1]["text"]["format"]["schema"]["properties"]
    with pytest.raises(PermissionError):
        client.call("research", {}, RESEARCH_FIELDS, domains=["docs.maplestoryn.io"])
    client = RoleClient(cfg, FakeClock(), allow_cloud=True, allow_web=True, transport=transport)
    assert client.call("research", {}, RESEARCH_FIELDS, domains=["docs.maplestoryn.io"]) == NOTE
    assert calls[-1]["max_tool_calls"] == 1
    with pytest.raises(ManagerError):
        client.call("research", {}, RESEARCH_FIELDS, domains=["example.org"])
    with pytest.raises(ManagerError):
        client.plan("luna", dict(capabilities=[], topics=[]))
    assert calls[-1]["text"]["format"]["schema"]["properties"]["actions"]["maxItems"] == 0


def test_visual_context_no_text_limit_and_no_silent_truncation():
    calls = []

    class Capacity:
        fits = True

        def measure(self, prompt, shape, options, *, sequence=False):
            calls.append(prompt)
            assert "request_review" in options and "wait" in options
            return dict(output=14, fits=self.fits)

    def transport(url, headers, payload, timeout):
        assert payload["max_tokens"] == 14
        return {"choices": [{"message": {"content": '{"choice":"request_review"}'}, "finish_reason": "stop"}]}

    cap = Capacity()
    w = VisualWorker(
        "http://127.0.0.1:1/v1/chat/completions", "test", 1000, capacity=cap, transport=transport
    )
    img = cv2.imencode(".jpg", np.zeros((270, 710, 3), np.uint8))[1].tobytes()
    objective = "测试长冲突" * 300
    from game_agent_harness.contracts import CandidateSnapshot
    from game_agent_harness.decision import compile_options
    snapshot = CandidateSnapshot("cs", "s", 1, "frame", 1, compile_options({}, None))
    args = img, plan(constraint=objective), dict(scene_id="scene", minimap_xy=[1, 2]), snapshot, None
    assert w.choose(*args)[0] == "request_review"
    assert "minimap_xy" not in calls[-1] and objective in calls[-1]
    cap.fits = False
    with pytest.raises(NeedsReview):
        w.choose(*args)
    assert all(objective in text and "interrupt" in text for text in calls)


@pytest.mark.parametrize(
    "mode", ["live", "lost", "stale", "map", "tracker", "changed", "unknown", "release", "inspect",
             "slow_store", "slow_recheck", "held_stall", "duplicates", "no_choices", "idle_gap"]
)
def test_session_rechecks_before_actuation(env, mode):
    p, clock, store = env
    cfg = task_config(True)
    client = Roles(plan(actions=["move_left", "expand_tracker"]), plan(objective="revised"))
    if mode == "inspect":
        client = Roles(plan(decision="observe", objective="is it safe?"), plan(objective="verified"))
    if mode == "no_choices":
        client = Roles(plan(actions=["expand_tracker"]), plan(objective="move"))
    m = manager(env, client)
    backend = FakeInputService(clock)
    calls = []
    delays = []
    if mode == "slow_store":
        event = store.event

        def slow_event(task, kind, data):
            if kind in ("plan", "feedback"):
                assert backend.active_lease is None
                delays.append(kind)
                clock.advance(160)
            return event(task, kind, data)

        store.event = slow_event
    if mode == "slow_recheck":
        poll = m.poll

        def slow_poll(state):
            result = poll(state)
            if calls and not delays:
                delays.append("poll")
                clock.advance(150)
            return result

        m.poll = slow_poll
    raw = np.zeros((340, 940, 3), np.uint8)
    raw[:, :, 2] = 150
    raw[5:10, 25:80] = 255
    raw[86:92, 120:126] = (34, 238, 255)
    raw[86:89, 120:122] = raw[89:92, 124:126] = 0
    raw[10, 204:209] = 255
    raw[8:13, 206] = 255
    if mode == "no_choices":
        raw[8:13, 206] = 0
    image = cv2.imencode(".png", raw)[1].tobytes()

    class Source:
        def next_frame(self):
            time.sleep(0.001)
            stall = (mode == "stale" and calls) or (mode == "held_stall" and backend.held_controls)
            now = clock.advance(110 if stall else 22)
            if mode == "idle_gap" and calls and not delays:
                now = clock.advance(79)
                delays.append(now)
            return CapturedFrame(str(now), "fixture", now, 940, 340, "screen", raw_bytes=image,
                                 is_duplicate_frame=bool(mode == "duplicates" and calls))

    class Worker:
        def observe(self, *args):
            return "unknown"

        def choose(self, image, stage, state, options, feedback):
            calls.append(stage["objective"])
            if mode == "changed":
                p.paths[1].write_text("changed")
            if mode == "live" and len(calls) == 1:
                return "request_review", {}
            if mode == "unknown":
                return "unavailable", {}
            return ("expand_tracker" if mode == "tracker" else "move_left_4"), {}

    def check(window):
        if mode == "lost" and backend.held_controls:
            return "focus_lost"
        if m.feedback and (mode != "slow_store" or delays.count("feedback") == 2):
            return "stop"

    if mode == "map":
        read = p.scene.read
        from dataclasses import replace

        def change(*args):
            v = read(*args)
            return replace(v, obs=replace(v.obs, scene_id="new")) if calls else v

        p.scene.read = change
    if mode == "release":
        backend.close = lambda: None
    session = TaskSession(cfg, clock, p, m, Worker(), Source(), backend, "session", 10, window_check=check)
    result = session.run()
    keys = [e.control_id for e in backend.events if e.event_type in ("keydown", "mousedown")]
    assert not backend.held_controls
    if mode == "idle_gap":
        assert result["reason"] == "stop" and keys == ["a"]
        assert result["freshness"]["idle_retries"] == 1
        assert int(result["operations"][0]["frame"]) > delays[0]
    elif mode == "slow_store":
        assert result["reason"] == "stop" and keys == ["a", "a"], result
        assert result["freshness"]["idle_refreshes"] >= 2
        assert sum(e.event_type == "lease_finish" for e in backend.events) == 2
    elif mode == "slow_recheck":
        assert len(calls) == 2 and keys == ["a"] and result["reason"] == "stop", result
        assert store.since(m.task, kind="discard")[0]["cause"] == "stale_before_input"
    elif mode == "held_stall":
        assert result["reason"] == "stale_observation" and keys == ["a"] and result["released"]
        assert result["freshness"]["stale_stage"] == "active_input"
    elif mode == "duplicates":
        assert result["reason"] == "stale_observation" and not keys and result["released"]
        assert result["freshness"]["stale_stage"] == "waiting_for_frame"
    elif mode == "live":
        assert calls == ["new", "revised"] and keys == ["a"], result
        assert [r for r, _ in client.calls] == ["sol", "luna", "summary"]
    elif mode == "inspect":
        assert keys == ["a"] and calls == ["verified"], result
        assert client.calls[1][1]["help"]["observed"]["inspection"]["answer"] == "unknown"
    elif mode == "no_choices":
        assert keys == ["a"] and calls == ["move"], result
        help_event = client.calls[1][1]["help"]
        assert help_event["reason"] == "no_available_actions"
        assert "move_left" in help_event["observed"]["available_actions"]
        assert "expand_tracker" not in help_event["observed"]["available_actions"]
    elif mode == "tracker":
        assert keys == ["mouse_left"], result
    elif mode == "lost":
        assert result["reason"] == "focus_lost" and keys == ["a"], result
        assert result["status"] == "paused" and result["released"]
    elif mode == "release":
        assert not result["released"] and "summary" not in [r for r, _ in client.calls]
    else:
        assert not keys, result
        assert (
            result["reason"]
            == {
                "unknown": "invalid_choice",
                "stale": "stale_observation",
                "changed": "preset_or_profile_changed",
                "map": "map_changed",
            }[mode]
        ), result


def test_slot_fill_requires_matching_visible_evidence_and_same_character(tmp_path):
    import hashlib

    pixels = np.zeros((768, 1024, 3), np.uint8)
    pixels[:600, :, 2] = 155
    pixels[717, 440:604, 2] = 240
    pixels[734, 440:604, 0] = 240
    pixels[695:703, 441:470] = (0, 200, 255)
    pixels[700:720, 900:920] = (50, 100, 155)
    slot = dict(
        roi=[900, 700, 20, 20], key="b", digest=hashlib.sha256(pixels[700:720, 900:920].tobytes()).hexdigest()
    )
    evidence = dict(
        game_id="maplestory_n",
        preset_id="local",
        character_id="local_main",
        operation_note="local demonstration",
        client_size=[1024, 768],
        slots={"primary_skill": slot},
    )
    (tmp_path / "keys.vision.yaml").write_text(yaml.safe_dump(evidence))
    p = profile(tmp_path, "--scope", "training")
    assert p.bindings["primary_skill"] == "b" and p.unbound == {"primary_skill"}
    assert p.operation_note == "local demonstration"
    assert "local demonstration" not in str(p.facts())
    assert not profile(tmp_path, "--scope", "training", "--character", "other").operation_note
    assert not profile(tmp_path, "--scope", "navigation").operation_note

    def options():
        packed = p.scene.pack(pixels)
        raw = cv2.imencode(".png", packed)[1].tobytes()
        frame = CapturedFrame("id", "fixture", 1, 940, 540, "screen", raw_bytes=raw)
        v = p.scene.read(frame, "test")
        return p.available(v, plan(actions=["primary_skill"]))

    assert "primary_skill" in options()
    pixels[700:720, 900:920] = 0
    assert not options()
    assert yaml.safe_load(p.paths[1].read_text())["keybindings"]["primary_skill"] is None
    assert not profile(tmp_path, "--scope", "training", "--character", "other").slots
    slot.update(key="a")
    (tmp_path / "keys.vision.yaml").write_text(yaml.safe_dump(evidence))
    assert "primary_skill" not in profile(tmp_path, "--scope", "training").descriptions


def test_offline_observation_reports_facts_without_asking_for_actions(env):
    p, clock, store = env
    parser = argparse.ArgumentParser()
    add_task_arguments(parser)
    args = parser.parse_args(["--key-preset", str(p.paths[1]), "--instruction", "在当前地图练级"])
    p = Profile(args, WINDOW)
    assert p.scope == "observation" and not p.descriptions
    m = manager((p, clock, store), None)
    backend = FakeInputService(clock)
    raw = np.full((340, 940, 3), (30, 110, 160), np.uint8)
    image = cv2.imencode(".png", raw)[1].tobytes()

    class Source:
        def next_frame(self):
            time.sleep(.001)
            now = clock.advance(22)
            return CapturedFrame(str(now), "fixture", now, 940, 340, "screen", raw_bytes=image)

    class Worker:
        def observe(self, image, prompt, options):
            return "normal" if "normal" in options else "unknown"

        def choose(self, *args):
            pytest.fail("observation has no actions")

    session = TaskSession(task_config(False), clock, p, m, Worker(), Source(), backend,
                          "session", 10, window_check=lambda window: None)
    result = session.run()
    assert result["scope"] == "observation" and result["reason"] == "observed"
    assert result["released"] and not result["live_input"]
    events = store.since(m.task)
    assert not {"help", "choice", "dispatch"} & {e["kind"] for e in events}
    observed = next(e for e in events if e["kind"] == "observation")
    assert observed["observed"]["signals"] == ["signals=normal", "targets=unknown"]
    assert not any(e.event_type in ("keydown", "mousedown", "mouse_move") for e in backend.events)


@pytest.mark.parametrize("choice", ["move_left_4", "wait", "request_review"])
def test_read_only_never_dispatches_a_key(env, choice):
    p, clock, store = env
    m = manager(env, None)
    backend = FakeInputService(clock)
    raw = np.zeros((340, 940, 3), np.uint8)
    raw[:, :, 2] = 150
    raw[86:92, 120:126] = (34, 238, 255)
    raw[86:89, 120:122] = raw[89:92, 124:126] = 0

    # A long platform on gray scenery must reach the worker in the script.
    raw[:270, 460:] = 145
    raw[170:175, 580:820] = 10
    image = cv2.imencode(".png", raw)[1].tobytes()

    class Source:
        def next_frame(self):
            now = clock.advance(22)
            return CapturedFrame(str(now), "fixture", now, 940, 340, "screen", raw_bytes=image)

    class Worker:
        def choose(self, *args):
            return choice, {}

    session = TaskSession(
        task_config(False),
        clock,
        p,
        m,
        Worker(),
        Source(),
        backend,
        "session",
        10,
        window_check=lambda window: None,
    )
    result = session.run()
    assert result["reason"] == "observed" and result["released"]
    assert store.since(m.task, kind="choice")[0]["choice"] == choice
    assert not store.since(m.task, kind="help")
    assert not any(e.event_type in ("keydown", "mousedown", "mouse_move") for e in backend.events)


def test_real_router_stubbed_transport_end_to_end(env, monkeypatch):
    p, clock, store = env
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.org/v1/responses")
    calls = []

    def transport(url, headers, payload, timeout):
        calls.append(payload)
        value = SUMMARY if payload["text"]["format"]["name"] == "summary" else plan()
        out = [
            dict(type="message", role="assistant", content=[dict(type="output_text", text=json.dumps(value))])
        ]
        return dict(status="completed", output=out)

    client = RoleClient(task_config(True), clock, allow_cloud=True, transport=transport)
    m = manager(env, client)
    m.start("maplestory_n_generic", {}, p.facts())
    ready(m)
    feedback(m)
    m.request_review("unknown", "stamp", {})
    ready(m)
    m.close("stop", released=True)
    assert [call["text"]["format"]["name"] for call in calls] == ["sol", "luna", "summary"]
    assert store.since("task")[-1]["calls"] == 3
    assert store.previous(m.scope)["facts"] == "verified"
    assert "image_url" not in json.dumps(calls)


def test_closed_research_and_cache_unknown_build(env):
    _, clock, store = env
    store.public["build"] = None
    note = store.publish("runes", NOTE)
    assert note["status"] == "needs_version_check"
    assert not store.cached("runes")


def test_search_late_answer_cannot_unblock(env):
    _, clock, store = env
    go = threading.Event()

    class Delayed(Roles):
        def call(self, *args, **kwargs):
            go.wait(2)
            return super().call(*args, **kwargs)

    c = Delayed(plan(topic="runes", blocking=True), plan(decision="pause"))
    m = manager(env, c)
    m.start("scene", {}, {})
    m.pending[0].result(timeout=1)
    assert not m.poll({})
    assert m.research.submit("runes", m.revision, True) == "pending"
    clock.advance(9000)
    assert m.poll({}) is None and m.blocked
    go.set()
    with pytest.raises(Halt, match="manager_pause"):
        ready(m)
    m.close("stop", released=True)
    assert not store.cached("runes")
    assert sum(role == "research" for role, _ in c.calls) == 1


def test_discard_changed_slot_before_publish(env):
    c = Roles(plan(objective="stale"), plan(objective="fresh"))
    m = manager(env, c)
    m.start("scene", {"visible_slots": ["slot"]}, {})
    m.pending[0].result(timeout=1)
    assert m.poll({"visible_slots": []}) is None
    m.pending[0].result(timeout=1)
    assert m.poll({"visible_slots": []})["objective"] == "fresh"
    assert m.revision == 1
    m.close("stop", released=True)


def test_nonblocking_research_never_delays_authorized_stage(env):
    gate = threading.Event()

    class Delayed(Roles):
        def call(self, role, *args, **kwargs):
            if role == "research":
                gate.wait(2)
            return super().call(role, *args, **kwargs)

    c = Delayed(plan(topic="runes", blocking=False), plan(objective="independent"))
    m = manager(env, c)
    m.start("scene", {}, {})
    assert ready(m)["objective"] == "new"
    m.request_review("unknown", "frame", {})
    assert ready(m)["objective"] == "independent"
    gate.set()
    m.research.jobs["runes"][1].result(timeout=1)
    assert ready(m)["objective"] == "independent"
    assert m.store.cached("runes")
    m.close("stop", released=True)


@pytest.mark.parametrize("answer,reason", [("unknown", "completion_unverified"), ("yes", "completed")])
def test_completion_needs_visible_evidence(env, answer, reason):
    c = Roles(plan(decision="observe", objective="private-goal"), plan(decision="complete"), plan(decision="complete"))
    m = manager(env, c)
    m.start("scene", {}, {})
    ready(m)
    m.request_review("inspection", "frame", {"inspection": {"question": "private-goal", "answer": answer}})
    with pytest.raises(Halt, match=reason):
        ready(m)
    assert len(c.calls) == (3 if answer == "unknown" else 2)
    m.close(reason, released=True)


@pytest.mark.parametrize("bad,cause", [
    (plan(decision="complete"), "completion_unverified"),
    (plan(actions=[]), "empty_plan"),
    (plan(decision="keep"), "unresolved_review"),
    (plan(decision="observe", objective="target?"), "repeated_inspection"),
])
def test_manager_replans_without_ending_task(env, bad, cause):
    c = Roles(plan(decision="observe", objective="target?"), bad, plan(objective="another step"))
    m = manager(env, c)
    m.start("scene", {}, {})
    ready(m)
    old = m.ticket()
    m.request_review("inspection", "frame", {"inspection": {"question": "target?", "answer": "unknown"}})
    assert ready(m)["objective"] == "another step"
    assert not m.valid(old) and m.revision == 2 and not m.help
    role, request = c.calls[-1]
    assert role == "sol" and request["phase"] == cause
    assert request["help"]["observed"]["inspection"]["answer"] == "unknown"
    assert not m.store.since(m.task, kind="complete")
    m.close("stop", released=False)


def test_same_worker_issue_goes_to_sol_once_after_luna_keeps_plan(env):
    c = Roles(plan(), plan(decision="keep"), plan())
    m = manager(env, c)
    m.start("scene", {}, {})
    stage = ready(m)
    for i in range(2):
        m.request_review("worker_review", str(i), {})
        assert m.blocked and ready(m) == stage
    assert [role for role, _ in c.calls] == ["sol", "luna", "sol"]
    assert c.calls[-1][1]["phase"] == "repeated_review"
    with pytest.raises(Halt, match="unresolved_review"):
        m.request_review("worker_review", "next", {})
    m.close("stop", released=False)


def test_capacity_reserves_multiline_output_and_recalibrates():
    from game_agent_harness.decision import Capacity

    class Reply(dict):
        def raise_for_status(self):
            return self

        def json(self):
            return self

    class Tokenizer:
        size = 4096
        calls = 0

        def get(self, path):
            return Reply(default_generation_settings={"n_ctx": self.size})

        def post(self, path, json):
            if path == "/tokenize":
                return Reply(tokens=list(json["content"]))
            if path == "/apply-template":
                return Reply(prompt=json["messages"][0]["content"][1]["text"])
            self.calls += 1
            return Reply(usage={"prompt_tokens": 100})

    client = Tokenizer()
    cap = Capacity("http://127.0.0.1:8000", "model", client=client)
    for shape in [(270, 710), (450, 768), (270, 710)]:
        result = cap.measure("x" * 350, shape, ["unknown", "left"])
        assert result["fits"] and result["input"] == 449
        assert result["output"] > len(json.dumps({"choice": "unknown"}, indent=4))
    assert client.calls == 2
    client.size = 460
    assert not cap.measure("x" * 350, (270, 710), ["unknown"])["fits"]
    assert client.calls == 3
