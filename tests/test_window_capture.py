"""Synthetic windows and pixels only. No desktop input, capture or network."""
import argparse
import json
from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace

import pytest
from PIL import Image

from game_agent_harness import cli, maple_task, window_locator
from game_agent_harness.capture import CapturedFrame, CaptureError
from game_agent_harness.window_capture import WindowCapture
from game_agent_harness.window_locator import WindowInfo, maple_window, resolve_window

GAME = WindowInfo(40, "MapleStory N", (10, 20, 330, 220), 99)


def test_native_request_checks_identity_before_restore_and_activation(monkeypatch):
    calls = []

    def owner(hwnd, pid):
        pid._obj.value = GAME.pid
        return 1

    def title(hwnd, buffer, size):
        buffer.value = GAME.title
        return len(buffer.value)

    api = SimpleNamespace(
        IsWindowVisible=lambda hwnd: True, GetWindowThreadProcessId=owner, GetWindowTextW=title,
        IsIconic=lambda hwnd: True, GetAsyncKeyState=lambda key: 0,
        ShowWindowAsync=lambda hwnd, mode: calls.append(("restore", hwnd.value, mode)),
        SetForegroundWindow=lambda hwnd: calls.append(("activate", hwnd.value)),
    )
    monkeypatch.setattr(window_locator.ctypes, "windll", SimpleNamespace(user32=api), raising=False)
    monkeypatch.setattr(window_locator, "foreground_window", lambda: 0)
    for invalid in (replace(GAME, pid=0), replace(GAME, pid=456), replace(GAME, title="other")):
        with pytest.raises(ValueError):
            window_locator.request_maple_foreground(invalid)
    api.GetAsyncKeyState = lambda key: 0x8000
    with pytest.raises(ValueError, match="manual_takeover"):
        window_locator.request_maple_foreground(GAME)
    assert not calls
    api.GetAsyncKeyState = lambda key: 0
    window_locator.request_maple_foreground(GAME)
    assert calls == [("restore", GAME.hwnd, 9), ("activate", GAME.hwnd)]
    calls.clear()
    api.IsIconic = lambda hwnd: False
    monkeypatch.setattr(window_locator, "foreground_window", lambda: GAME.hwnd)
    window_locator.request_maple_foreground(GAME)
    assert not calls


def focus_args(*options):
    parser = argparse.ArgumentParser()
    maple_task.add_task_arguments(parser)
    return parser.parse_args(["--instruction=test", *options])


@pytest.mark.parametrize("options", [[], ["--resume", "--task-id=paused"], ["--no-auto-focus"]])
def test_task_entry_checks_restored_geometry_and_waits_without_retry(monkeypatch, capsys, options):
    minimized = replace(GAME, region=(0, 0, 0, 0), minimized=True)
    windows = iter([[minimized], [minimized], [GAME], [GAME]])
    faults = iter(["focus_lost", "keyboard_focus_lost", None])
    calls = []
    monkeypatch.setattr(maple_task, "list_visible_windows", lambda: next(windows))
    monkeypatch.setattr(maple_task, "request_maple_foreground", calls.append)
    monkeypatch.setattr(maple_task, "check_window", lambda target: next(faults))
    monkeypatch.setattr(maple_task.time, "sleep", lambda _: None)
    args = focus_args("--control-stdin", *options)
    assert maple_task.task_foreground(args, lambda: None) == GAME
    assert calls == ([] if args.no_auto_focus else [minimized])
    assert json.loads(capsys.readouterr().out)["kind"] == "waiting_focus"


def test_task_focus_fails_closed_on_cancel_timeout_or_window_replacement(monkeypatch):
    windows = [GAME]
    calls = []
    monkeypatch.setattr(maple_task, "list_visible_windows", lambda: windows)
    monkeypatch.setattr(maple_task, "request_maple_foreground", calls.append)
    monkeypatch.setattr(maple_task, "check_window", lambda target: "focus_lost")
    args = focus_args("--focus-timeout=0")
    with pytest.raises(ValueError, match="stop"):
        maple_task.task_foreground(args, lambda: "stop")
    assert not calls
    with pytest.raises(ValueError, match="focus_lost"):
        maple_task.task_foreground(args, lambda: None)
    assert calls == [GAME]
    monkeypatch.setattr(maple_task, "request_maple_foreground",
                        lambda target: windows.__setitem__(0, replace(target, pid=700)))
    with pytest.raises(ValueError, match="重新选择"):
        maple_task.task_foreground(args, lambda: None)
    with pytest.raises(ValueError, match="focus_lost"):
        maple_task.foreground(0, lambda: None)


def test_match_respects_process_handle_title_and_ambiguity(monkeypatch):
    new = replace(GAME, hwnd=41)
    other = replace(GAME, hwnd=42)
    assert resolve_window([new], GAME) is None
    assert resolve_window([new], GAME, reconnect=True) == new
    for windows in ([new, other], [replace(new, pid=2)], [replace(GAME, title="changed")],
                    [new, replace(GAME, pid=2)]):
        assert resolve_window(windows, GAME, reconnect=True) is None
    with pytest.raises(ValueError):
        maple_window([GAME, other])
    monkeypatch.setattr(maple_task, "list_visible_windows", lambda: [GAME, other])
    monkeypatch.setattr(maple_task, "check_window", lambda _: None)
    assert maple_task.foreground(0, lambda: None, 42, 99) == other
    with pytest.raises(ValueError):
        maple_task.foreground(0, lambda: None, 41, 99)


class Camera:
    def __init__(self, clock, *, region, target_fps):
        self.clock, self.region, self.closed = clock, region, False

    def next_frame(self):
        assert not self.closed
        left, top, right, bottom = self.region
        size = right - left, bottom - top
        out = BytesIO()
        Image.new("RGB", size, "blue").save(out, format="PNG")
        now = self.clock.now_mono_ms()
        return CapturedFrame(str(now), "fixture", now, *size, "fixture", raw_bytes=out.getvalue())

    def close(self):
        self.closed = True


def test_window_stream_reopens_after_move_focus_minimize_and_recreation():
    windows = [GAME]
    focus = 0
    stream = WindowCapture(GAME, cli.SystemClock(), 5, windows=lambda: windows,
                           focus=lambda: focus, factory=Camera)
    assert stream.poll() is None and stream.state == "waiting_focus" and not stream.source
    focus = GAME.hwnd
    assert stream.poll().width == 320
    camera = stream.source
    windows[0] = replace(GAME, region=(55, 10, 555, 210))
    assert stream.poll().width == 500 and camera.closed
    camera = stream.source
    windows[0] = replace(GAME, minimized=True)
    assert stream.poll() is None and stream.state == "minimized" and camera.closed
    windows.clear()
    assert stream.poll() is None and stream.state == "window_missing"
    windows.append(replace(GAME, hwnd=51))
    focus = 51
    assert stream.poll().width == 320 and stream.generation == 3
    focus = 1
    assert stream.poll() is None and stream.source is None


def test_discard_racing_frame_and_retry_dxgi_error():
    windows = [GAME]
    now = 0
    attempts = []

    def factory(*a, **kw):
        attempts.append(1)
        if len(attempts) == 1:
            raise CaptureError("test dxgi error")
        return Camera(*a, **kw)

    stream = WindowCapture(GAME, cli.SystemClock(), 5, windows=lambda: windows, focus=lambda: 40,
                           factory=factory, now=lambda: now)
    assert stream.poll() is None and stream.state == "capture_error"
    assert stream.poll() is None and len(attempts) == 1
    now += 2
    assert stream.poll()
    window_sequence = iter([[GAME], [replace(GAME, region=(22, 20, 342, 220))]])
    stream.windows = lambda: next(window_sequence)
    assert stream.poll() is None and stream.state == "window_changed" and stream.source is None


@pytest.mark.parametrize("focused", [False, True])
def test_cli_preview_and_zero_frame_report(monkeypatch, capsys, focused):
    monkeypatch.setattr(cli, "enable_per_monitor_dpi_awareness", lambda: None)
    monkeypatch.setattr(cli, "list_visible_windows", lambda: [GAME])
    monkeypatch.setattr(cli, "LocalObserverModel", lambda: pytest.fail("preview must not start Qwen"))
    monkeypatch.setattr(cli, "WindowCapture", lambda *args: WindowCapture(
        *args, windows=lambda: [GAME], focus=lambda: 40 if focused else 0, factory=Camera))
    code = cli.main(["live-observe", "--game-overlay", "configs/maplestory_window_observe.yaml",
                     "--window-hwnd=40", "--window-pid=99", "--exact-title=MapleStory N",
                     "--focus-timeout=0.05", "--preview-only", "--preview-frames", "--progress",
                     "--ticks=2", "--interval-ms=40"])
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    result = rows[-1]
    assert not result["os_input_sent"] and result["worker_model"] is None
    if focused:
        assert code == 0 and result["frames_processed"] == 2
        assert [row["type"] for row in rows[:-1]] == ["window", "preview", "preview"]
    else:
        assert code != 0 and result["status"] == "failed" and result["frames_processed"] == 0
        assert result["stop_event"] == "waiting_focus_timeout"


def test_cli_live_restarts_plan_after_move(monkeypatch, capsys):
    monkeypatch.setattr(cli, "enable_per_monitor_dpi_awareness", lambda: None)
    monkeypatch.setattr(cli, "list_visible_windows", lambda: [GAME])
    windows = [GAME]
    stream = WindowCapture(GAME, cli.SystemClock(), 5, windows=lambda: windows, focus=lambda: 40, factory=Camera)
    poll = stream.poll

    def move():
        frame = poll()
        windows[0] = replace(GAME, region=(30, 30, 350, 230))
        return frame

    stream.poll = move
    monkeypatch.setattr(cli, "WindowCapture", lambda *a: stream)
    code = cli.main(["live-observe", "--game-overlay", "configs/maplestory_window_observe.yaml",
                     "--scene-config", "configs/scenes/maplestory_n_generic.yaml", "--ticks=2",
                     "--worker-url", "http://127.0.0.1:1/v1/chat/completions", "--progress"])
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert code == 0 and sum(r.get("type") == "armed" for r in rows) == 2
    assert stream.source is None and rows[-1]["frames_processed"] == 2


def test_prepared_foreground_wait_never_reactivates_or_retargets(monkeypatch):
    requests = []
    faults = iter(["focus_lost", None, None])
    monkeypatch.setattr(maple_task, "request_maple_foreground", requests.append)
    monkeypatch.setattr(maple_task, "list_visible_windows", lambda: [GAME])
    monkeypatch.setattr(maple_task, "check_window", lambda _: next(faults))
    monkeypatch.setattr(maple_task.time, "sleep", lambda _: None)
    args = focus_args()
    assert maple_task.task_foreground(args, lambda: None, prepared=GAME) == GAME
    moved = replace(GAME, region=(1, 2, 321, 222))
    monkeypatch.setattr(maple_task, "list_visible_windows", lambda: [moved])
    with pytest.raises(ValueError, match="window_changed"):
        maple_task.task_foreground(args, lambda: None, prepared=GAME)
    assert not requests


@pytest.mark.parametrize("auto_focus", [True, False])
def test_resident_reacquires_once_and_requires_stable_foreground(monkeypatch, auto_focus):
    now = [0.0]
    calls = []
    monkeypatch.setattr(maple_task.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(maple_task.time, "sleep", lambda delta: now.__setitem__(0, now[0] + delta))
    monkeypatch.setattr(maple_task, "request_maple_foreground", calls.append)
    monkeypatch.setattr(maple_task, "list_visible_windows", lambda: [GAME])

    def check(target, *, gameplay_only):
        assert target == GAME and gameplay_only
        assert now[0] < 4
        if now[0] < 1.5 or 1.8 <= now[0] < 2:
            return "focus_lost"

    monkeypatch.setattr(maple_task, "check_window", check)
    assert maple_task.wait_for_game_return(GAME, lambda: None, auto_focus=auto_focus) == GAME
    assert now[0] >= 2.5
    assert calls == ([GAME] if auto_focus else [])


@pytest.mark.parametrize("reason", ["manual_takeover", "window_changed", "stop", "pause"])
def test_resident_honors_exit_without_requesting_focus(monkeypatch, reason):
    monkeypatch.setattr(maple_task, "request_maple_foreground", lambda _: pytest.fail("unexpected request"))
    monkeypatch.setattr(maple_task, "check_window", lambda *a, **kw: reason)
    monkeypatch.setattr(maple_task, "list_visible_windows", lambda: [GAME])
    command = reason if reason in ("stop", "pause") else None
    assert maple_task.wait_for_game_return(GAME, lambda: command, auto_focus=True) == reason


@pytest.mark.parametrize("reason", sorted(maple_task.RESIDENT_RECHECK))
def test_resident_needs_verified_release_before_rechecking(reason):
    report = {"reason": reason, "released": True}
    assert maple_task.resident_action(report) == "recheck"
    assert maple_task.resident_action(dict(report, released=False)) == "hold"


def test_resident_preserves_hard_stop_without_rearming(monkeypatch):
    assert maple_task.resident_action({"reason": "manual_takeover", "released": True}) == "end"
    for reason in ("map_changed", "release_unconfirmed", "worker_stop"):
        assert maple_task.resident_action({"reason": reason, "released": True}) == "hold"
    faults = iter(["window_changed", None, "manual_takeover"])
    monkeypatch.setattr(maple_task, "check_window", lambda *a, **kw: next(faults))
    monkeypatch.setattr(maple_task.time, "sleep", lambda _: None)
    assert maple_task.hold_for_operator(GAME, lambda: None, "map_changed") == "manual_takeover"


def test_resident_recaptures_only_a_moved_original_window(monkeypatch):
    from game_agent_harness.maple_scene import MapleScene

    initial = replace(GAME, region=(0, 0, 1024, 768))
    moved = replace(initial, region=(100, 50, 1124, 818))
    scene = MapleScene(initial, resources=True)
    windows = [moved]
    monkeypatch.setattr(maple_task, "list_visible_windows", lambda: windows)
    monkeypatch.setattr(maple_task, "check_window", lambda target, **kw: None)
    monkeypatch.setattr(maple_task.time, "sleep", lambda _: None)
    ready = maple_task.wait_for_game_return(initial, lambda: None, auto_focus=True, settle=0)
    scene.relocate(ready)
    assert scene.window == moved and scene.region == moved.region and scene.click == (309, 63)
    for changed in (replace(moved, hwnd=999), replace(moved, pid=123), replace(moved, region=(0, 0, 800, 600))):
        windows[:] = [changed]
        assert maple_task.wait_for_game_return(moved, lambda: None, auto_focus=True, settle=0) == "window_changed"
