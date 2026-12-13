"""Gameplay capture with synthetic window, key states, images and clock only."""
import json
from pathlib import Path

import pytest
import yaml

from game_agent_harness.capture import CapturedFrame
from game_agent_harness.clock import FakeClock
from game_agent_harness.dataset import load_samples_jsonl, to_vision_sft_record
from game_agent_harness.demonstration import Demonstration, collect
from game_agent_harness.ingest import import_annotations_csv
from game_agent_harness.knowledge import load_game_knowledge
from scripts import maple_demonstration as host
from tests.test_dataset_and_evals import _write_tiny_png
from tests.test_ingest_pipeline import _read_csv, _write_csv


@pytest.fixture
def demo(tmp_path):
    preset = tmp_path / "keys.yaml"
    keys = dict(game_id="maplestory_n", preset_id="fixture",
                keybindings=dict(move_left="left", move_right="right", basic_attack="ctrl",
                                 primary_skill="b", jump="space"),
                primary_skill_evidence=dict(key="b", display_name="TestSkill", mp_cost=5,
                                            range_note="range", source="fixture"),
                shortcuts=dict(siege_bomber="q", inventory="i", restore_hp="1", unconfigured=None))
    preset.write_text(yaml.safe_dump(keys), encoding="utf-8")
    knowledge = load_game_knowledge("games/maplestory_n/profile.yaml", key_preset=preset)
    return Demonstration(tmp_path / "work", knowledge, "练级")


def frame(demo, t):
    png = demo.root / "fixture.png"
    _write_tiny_png(png, t % 256, 45, 23)
    return CapturedFrame(str(t), "fixture", t, 1, 1, "screen", raw_bytes=png.read_bytes())


def test_remapping_prior_frame_and_import_without_future_input(demo):
    assert demo.candidates["primary_skill"].args == {"key": "b"}
    assert "TestSkill" in demo.candidates["primary_skill"].description
    assert demo.candidates["siege_bomber"].description == "定点召唤"
    assert {"restore_hp", "inventory", "mouse_left", "mouse_x2"} <= demo.candidates.keys()
    assert "unconfigured" not in demo.candidates
    demo.sample(100, set(), frame(demo, 95))
    demo.sample(110, {"primary_skill"}, frame(demo, 109))
    demo.sample(125, {"primary_skill"}, frame(demo, 120))
    demo.sample(170, set(), frame(demo, 165))
    result = demo.finish("time_limit")
    assert result["actions"] == result["frames"] == 1
    assert demo.presses[0]["duration_ms"] == 60
    assert (demo.root / demo.presses[0]["frame_ref"]).read_bytes() == frame(demo, 95).raw_bytes
    header, event = map(json.loads, demo.events.read_text(encoding="utf-8").splitlines())
    assert header["preset"] == "fixture" and event["action"] == "primary_skill"
    rows = _read_csv(demo.csv)
    row, = rows
    assert row["captured_mono_ms"] == "95" and row["decision_mono_ms"] == "110"
    assert row["review_status"] == row["candidate_review_status"] == "pending"
    assert row["choice"] == "primary_skill" and "duration_ms" in row["notes"]
    assert import_annotations_csv([demo.csv], demo.root / "pending.jsonl")["imported_samples"] == 0
    row.update(review_status="approved", candidate_review_status="approved", is_risk_or_sensitive="false")
    _write_csv(demo.csv, rows)
    path = demo.root / "approved.jsonl"
    assert import_annotations_csv([demo.csv], path)["imported_samples"] == 1
    sample, = load_samples_jsonl(path)
    assert sample.choice == "primary_skill" and sample.goal == "练级"
    sft = to_vision_sft_record(sample, root_dir=demo.root)
    assert "duration_ms" not in json.dumps(sft) and "TestSkill" in json.dumps(sft)


def test_overlaps_lost_release_and_startup_hold(demo):
    demo.sample(10, {"jump"}, frame(demo, 10))
    demo.sample(20, set(), frame(demo, 20))
    assert not demo.presses
    demo.sample(30, {"jump", "move_right"}, frame(demo, 30))
    demo.sample(40, {"move_right"}, frame(demo, 40))
    demo.sample(50, {"move_right", "primary_skill"}, frame(demo, 50))
    demo.sample(60, set(), frame(demo, 60))
    demo.sample(75, {"siege_bomber"}, frame(demo, 75))
    result = demo.finish("focus_lost")
    assert result["actions"] == 4 and result["frames"] == 3
    assert demo.presses[2]["held"] == ["move_right"]
    assert demo.presses[3]["up_ms"] is None and demo.presses[3]["duration_ms"] is None
    assert not any(row["choice"] for row in _read_csv(demo.csv))


def test_no_usable_frame_keeps_audit_without_labels(demo):
    demo.sample(10, set(), frame(demo, 10))
    demo.sample(200, {"jump"}, frame(demo, 200))
    demo.sample(230, set(), None)
    result = demo.finish("stop")
    assert result["unpaired"] == 1 and not result["csv"] and not demo.csv.exists()
    assert demo.presses[0]["frame_ref"] is None and demo.events.is_file()


def test_focus_change_during_sample_discards_action_and_frame(demo):
    class Source:
        def next_frame(self):
            return frame(demo, clock.now_mono_ms())

    clock = FakeClock()
    keys = iter([set(), {"jump"}])
    checks = iter([None, None, None, "focus_lost"])
    reason = collect(demo, Source(), clock, 1, lambda: next(checks), lambda: next(keys),
                     sleep=lambda _: clock.advance(10))
    assert reason == "focus_lost" and not demo.presses and not demo.frames
    assert collect(demo, Source(), clock, 1, lambda: "text_input", lambda: pytest.fail()) == "text_input"


def test_config_must_enable_demos(tmp_path):
    cfg = yaml.safe_load(Path("configs/dataset_500.yaml").read_text(encoding="utf-8"))
    cfg["sources"]["record_input_events"] = False
    path = tmp_path / "settings.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="未启用"):
        host.run(host.parse_args(["--record-gameplay", "--dataset-config", str(path)]))


@pytest.mark.parametrize("source,denied,allow", [
    ("poll", False, True), ("poll", True, False), ("events", True, False), ("events", True, True),
])
def test_host_runs_with_window_scoped_fake_inputs(demo, monkeypatch, capsys, source, denied, allow):
    from contextlib import contextmanager
    from types import SimpleNamespace
    from game_agent_harness.window_locator import WindowInfo

    target = WindowInfo(15, "MapleStory N", (0, 0, 1024, 768), 41)
    clock = FakeClock()
    seen = []
    def read_key(vk):
        seen.append(vk)
        return 0x8000 if vk == ord("B") and 20 <= clock.now_mono_ms() < 40 else 0

    class Camera:
        def __init__(self, session_clock, region, target_fps):
            assert session_clock is clock and region == target.region
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def next_frame(self):
            return frame(demo, clock.advance(10))

    def check(window, gameplay_only):
        assert gameplay_only and window == target
        return "manual_takeover" if clock.now_mono_ms() >= 60 else None

    monkeypatch.setattr(host, "enable_per_monitor_dpi_awareness", lambda: None)
    monkeypatch.setattr(host, "list_visible_windows", lambda: [target])
    foreground_calls = []
    def focus(timeout, stop, hwnd, pid):
        foreground_calls.append((hwnd, pid))
        return target

    @contextmanager
    def request(window, keys, seconds, stop):
        assert allow and denied and window == target
        assert keys["primary_skill"] == ord("A")
        yield SimpleNamespace(stop_reason=None, sample=lambda: {"primary_skill"} if 20 <= clock.now_mono_ms() < 40 else set())

    monkeypatch.setattr(host, "foreground", focus)
    monkeypatch.setattr(host, "request_controls", request)
    monkeypatch.setattr(host, "GameplayEvents", lambda *args: pytest.fail("unexpected event receiver"))
    monkeypatch.setattr(host, "check_window", check)
    monkeypatch.setattr(host, "SystemClock", lambda: clock)
    monkeypatch.setattr(host, "WindowsDesktopCaptureSource", Camera)
    api = SimpleNamespace(GetAsyncKeyState=read_key)
    monkeypatch.setattr(host, "ctypes", SimpleNamespace(
        WinDLL=lambda name, use_last_error: api, set_last_error=lambda value: None,
        get_last_error=lambda: 5 if denied else 0))
    path = demo.root.parent / "keys.yaml"
    if denied:
        settings = yaml.safe_load(path.read_text())
        settings["keybindings"]["primary_skill"] = settings["primary_skill_evidence"]["key"] = "a"
        path.write_text(yaml.safe_dump(settings))
    args = host.parse_args(["--record-gameplay", f"--input-source={source}", "--key-preset", str(path),
                            "--output-dir", str(demo.root), "--window-hwnd=15", "--window-pid=41"]
                           + (["--allow-admin-controls"] if allow else []))
    result = host.run(args)
    assert foreground_calls == [(15, 41)] * (2 if denied and allow else 1)
    if denied and not allow:
        assert seen == [0x7B]
        assert result == 1 and "input_access_denied" in capsys.readouterr().out
        assert not list(demo.root.glob("*.csv"))
        return
    assert result == 0
    if denied:
        assert seen == [0x7B]
    else:
        assert ord("B") in seen and ord("A") not in seen and ord("I") in seen
        assert {1, 2, 4, 5, 6} <= set(seen)
    report = next(json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{"))
    assert report["reason"] == "manual_takeover"
    row, = _read_csv(Path(report["csv"]))
    assert row["choice"] == "primary_skill" and report["counts"] == {"primary_skill": 1}
    if denied:
        header = json.loads(Path(report["events"]).read_text(encoding="utf-8").splitlines()[0])
        assert header["input_source"] == "foreground_controls"
        assert any(opt["id"] == "primary_skill" and opt["args"]["key"] == "a" for opt in header["candidates"])


def test_event_receiver_filters_repeat_and_unmapped_keys_and_preserves_chords():
    from game_agent_harness.gameplay_events import GameplayEvents

    receiver = GameplayEvents(None, {"jump": 32, "move_left": 37})
    assert receiver.transition(65, False) is None
    assert receiver.transition(37, True) is None
    assert receiver.transition(37, False) == {"move_left"}
    assert receiver.transition(37, False) is None
    assert receiver.transition(32, False) == {"move_left", "jump"}
    assert receiver.transition(37, True) == {"jump"}
    assert receiver.transition(32, True) == set()
    assert receiver.transition(0x0D, False) is None and receiver.stop_reason == "text_input"


def test_short_tap_between_frame_polls_is_paired_with_previous_image(demo):
    clock = FakeClock(100)
    class Source:
        def next_frame(self):
            return frame(demo, clock.now_mono_ms())

    class Events:
        stop_reason = None
        def drain(self, now):
            return [(102, {"jump"}), (106, set())] if now == 110 else []

    def check():
        return "stop" if clock.now_mono_ms() >= 120 else None

    assert collect(demo, Source(), clock, 1, check, lambda: pytest.fail("unexpected state polling"),
                   events=Events(), sleep=lambda _: clock.advance(10)) == "stop"
    result = demo.finish("stop")
    assert result["screen_frames"] == 2 and result["actions"] == 1 and result["frames"] == 1
    assert demo.presses[0]["duration_ms"] == 4
    assert demo.frames[0]["captured_mono_ms"] == 100
    assert demo.frames[0]["decision_mono_ms"] == 102


@pytest.mark.parametrize("focus,pressed,expected", [
    ([False], set(), "LOST"),
    ([True], {0x0D}, "TEXT"),
    ([True], {0x7B}, "STOP"),
    ([True, False], {0x11}, "LOST"),
    ([True, True], {0x11}, 16),
])
def test_authorized_game_controls_stop_and_filter(monkeypatch, focus, pressed, expected):
    from scripts import maple_controls as module

    checks = iter(focus)
    seen = []

    class Api:
        def GetGUIThreadInfo(self, thread, ref):
            ref._obj.active = ref._obj.focus = 12
            return True

        def GetAsyncKeyState(self, vk):
            seen.append(vk)
            return 0x8000 if vk in pressed else 0

    monkeypatch.setattr(module, "_foreground", lambda *args: next(checks))
    monkeypatch.setattr(module.c, "set_last_error", lambda code: None, raising=False)
    monkeypatch.setattr(module.c, "get_last_error", lambda: 0, raising=False)
    result = module._game_controls(Api(), module.w.HWND(12), 55, 16)
    assert result == (getattr(module, expected) if isinstance(expected, str) else expected)
    assert set(seen) <= {0x0D, 0x7B, 0x11}
    if not focus[0]:
        assert not seen
    if expected in ("TEXT", "STOP"):
        assert 0x11 not in seen


def test_admin_control_request_filters_preset_and_cleans_up_on_cancel(monkeypatch):
    from contextlib import nullcontext
    from game_agent_harness.window_locator import WindowInfo
    from scripts import maple_controls as module

    target = WindowInfo(12, "MapleStory N", (0, 0, 1024, 768), 55)
    channel = bytearray(module.CHANNEL_SIZE)
    calls = []

    def cancel(program, verb, args, directory):
        calls.append(verb)
        assert program.endswith("pythonw.exe") and "maple_controls.py" in args
        assert memoryview(channel).cast("Q")[module.ENABLED] == 1 | module.BUTTON_BITS[ord("A")]
        error = OSError()
        error.winerror = 1223
        raise error

    monkeypatch.setattr(module.os, "startfile", cancel, raising=False)
    monkeypatch.setattr(module.mmap, "mmap", lambda *args, **kwargs: nullcontext(channel))
    keys = {"primary_skill": ord("A")}
    with pytest.raises(ValueError, match="未开始录制"):
        with module.request_controls(target, dict(keys, jump=0x7B), 10, lambda: None):
            pytest.fail()
    with pytest.raises(PermissionError, match="取消"):
        with module.request_controls(target, dict(keys, move_left=0x25), 10, lambda: None):
            pytest.fail()
    assert calls == ["runas"] and memoryview(channel).cast("Q")[module.ENABLED] == 0


@pytest.fixture
def control_lease(monkeypatch):
    from contextlib import nullcontext

    from game_agent_harness.window_locator import WindowInfo
    from scripts import maple_controls as module

    maps = {}

    def mapping(_, size, tagname):
        return nullcontext(maps.setdefault(tagname, bytearray(size)))

    monkeypatch.setattr(module.mmap, "mmap", mapping)
    lease = module.WorkbenchControls()
    target = WindowInfo(12, module.TITLE, (0, 0, 1024, 768), 55)
    monkeypatch.setenv(module.LEASE_ENV, lease.begin(99, target)[module.LEASE_ENV])
    try:
        yield module, lease, target
    finally:
        lease.close()


def test_control_lease_revoked_on_cancel_or_new_target(control_lease, monkeypatch):
    from dataclasses import replace

    m, lease, target = control_lease
    calls = []

    def cancel(*args):
        calls.append(args)
        raise PermissionError("取消")

    monkeypatch.setattr(m, "_launch", cancel)
    keys = {"jump": 32}
    other = replace(target, pid=56)
    with pytest.raises(PermissionError, match="窗口已改变"), m.request_controls(other, keys, 10, lambda: None):
        pytest.fail()
    with pytest.raises(PermissionError, match="取消"), m.request_controls(target, keys, 10, lambda: None):
        pytest.fail()
    assert len(calls) == 1 and not lease.mailbox[m.HELPER] and not lease.mailbox[m.ACTIVE]
    lease.finish()
    with pytest.raises(PermissionError, match="已结束"), m.request_controls(target, keys, 10, lambda: None):
        pytest.fail()
    lease.select(replace(target, region=(10, 10, 1034, 778)))
    assert lease.mailbox is not None
    with m._channel(lease.tag) as box:
        box[m.HELPER] = 1
        lease.select(other)
        assert lease.mailbox is None and not box[m.HELPER]


@pytest.mark.parametrize("exit_reason", ["close", "owner_gone", "game_gone"])
def test_idle_helper_never_samples_and_exits_with_owner_or_game(control_lease, monkeypatch, exit_reason):
    from types import SimpleNamespace

    m, lease, target = control_lease
    windows = {99: m.os.getpid(), target.hwnd: target.pid}
    api = SimpleNamespace(GetForegroundWindow=SimpleNamespace())
    monkeypatch.setattr(m.c, "WinDLL", lambda *a, **kw: api, raising=False)
    monkeypatch.setattr(m, "_owns_window", lambda api, hwnd, pid: windows.get(hwnd.value) == pid)
    monkeypatch.setattr(m, "_game_controls", lambda *a: pytest.fail("idle input access"))
    lease.mailbox[m.HELPER] = 123
    lease.finish()
    sleeps = []

    def idle(_):
        assert not sleeps
        sleeps.append(True)
        if exit_reason == "close":
            lease.close()
        else:
            del windows[99 if exit_reason == "owner_gone" else target.hwnd]

    monkeypatch.setattr(m, "time", SimpleNamespace(sleep=idle))
    with m._channel(lease.tag) as box:
        assert m._serve(lease.tag, target.hwnd, target.pid, 123) == 0
        assert sleeps and not box[m.HELPER]


def test_full_preset_authorized_button_roundtrip(monkeypatch):
    """All whitelisted buttons, high-bit chords and the chat stop signal use the real channel layout."""
    from scripts import maple_controls as module
    from game_agent_harness.demonstration import DEMO_KEYS, MOUSE_BUTTONS

    catalog = yaml.safe_load(Path("games/maplestory_n/agent.yaml").read_text(encoding="utf-8"))
    assert set(module.CONTROLS) == (set(catalog["scopes"]["training"])
                                    | set(catalog["demonstration_actions"]) | set(MOUSE_BUTTONS))
    assert set(module.CONTROLS.values()) <= set(DEMO_KEYS.values())
    assert len(module.BUTTON_BITS) == len(module.CONTROLS) < 63
    bits = module.control_bits(module.CONTROLS)
    assert module.CONTROLS["primary_skill"] == ord("A")
    assert module.control_bits({"primary_skill": ord("Q")}) == {"primary_skill": bits["siege_bomber"]}

    pressed = set()

    class Api:
        def GetGUIThreadInfo(self, thread, ref):
            ref._obj.active = ref._obj.focus = 12
            return True

        def GetAsyncKeyState(self, vk):
            return 0x8000 if vk in pressed else 0

    monkeypatch.setattr(module, "_foreground", lambda *args: True)
    monkeypatch.setattr(module.c, "set_last_error", lambda code: None, raising=False)
    monkeypatch.setattr(module.c, "get_last_error", lambda: 0, raising=False)
    with memoryview(bytearray(module.CHANNEL_SIZE)).cast("Q") as channel:
        session = module.ControlSession(channel, bits)
        channel[module.ENABLED] = session.enabled

        def reply(_):
            channel[module.VALUE] = module._game_controls(Api(), module.w.HWND(12), 55, session.enabled)
            channel[module.REPLY] = channel[module.REQUEST]

        monkeypatch.setattr(module.time, "sleep", reply)
        for action, vk in module.CONTROLS.items():
            if action == "chat_open":
                continue
            pressed.add(vk)
            assert session.sample() == {action}
            pressed.clear()
            assert session.sample() == set()
        chord = {"move_left", "jump", "primary_skill", "mouse_x2", "shortcut_end"}
        pressed.update(module.CONTROLS[action] for action in chord)
        assert session.sample() == chord
        assert not session.stop_reason
        pressed.add(module.CONTROLS["chat_open"])
        assert session.sample() == set() and session.stop_reason == "chat_open"


@pytest.mark.parametrize("event_mode", [True, False])
def test_mouse_click_with_skill_uses_client_coordinates_and_rejects_drag_in(demo, event_mode):
    clock = FakeClock()

    class Source:
        def next_frame(self):
            return frame(demo, clock.advance(10))

    class Events:
        stop_reason = None
        def drain(self, now):
            return {20: [(19, {"primary_skill"})], 50: [(49, set())]}.get(now, [])

    def pressed():
        t = clock.now_mono_ms()
        result = {"primary_skill"} if not event_mode and 20 <= t < 50 else set()
        if 30 <= t < 50 or 60 <= t < 90:
            result.add("mouse_left")
        return result

    points = iter([[122, 234], None])
    reason = collect(demo, Source(), clock, 1,
                     lambda: "stop" if clock.now_mono_ms() >= 100 else None, pressed,
                     events=Events() if event_mode else None, sleep=lambda _: None, cursor=lambda: next(points))
    demo.finish(reason)
    attack, click = demo.presses
    assert attack["action"] == "primary_skill" and attack["duration_ms"] == 30
    assert click["action"] == "mouse_left" and click["held"] == ["primary_skill"]
    assert click["client_xy"] == [122, 234] and click["duration_ms"] == 20
    assert "client_xy" not in attack


def test_chat_key_ends_demo_before_other_actions(demo):
    from game_agent_harness.gameplay_events import GameplayEvents
    events = GameplayEvents(None, {"chat_open": 0xDE, "primary_skill": ord("A")})
    assert events.transition(0xDE, False) is None and events.stop_reason == "chat_open"
    clock = FakeClock()
    class Source:
        def next_frame(self):
            return frame(demo, clock.advance(10))
    reason = collect(demo, Source(), clock, 1, lambda: None, lambda: {"chat_open", "primary_skill"})
    assert reason == "chat_open" and not demo.presses
