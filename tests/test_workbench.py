"""Integration tests using local synthetic inputs and child processes only."""
from __future__ import annotations

import argparse
import json
import sys
import time
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from game_agent_harness import workbench_tasks as tasks
from game_agent_harness.capture import CapturedFrame
from game_agent_harness.cli import _preview_png, build_parser
from game_agent_harness.window_locator import WindowInfo
from game_agent_harness.workbench_job import Job
from tests.test_dataset_and_evals import _build_fixture_samples


def test_catalogue_matches_cli(tmp_path):
    parser = build_parser()
    example = tmp_path / "人工 审核.csv"
    example.touch()
    for key, task in tasks.TASKS.items():
        if key in tasks.HOSTS or key == "smoke":
            continue
        values = {field.name: str(example) for field in task.fields if field.required and not field.default}
        argv = tasks.build_command(task, values, validate=False)
        args = parser.parse_args(argv[argv.index("game_agent_harness") + 1:])
        assert callable(args.func)
        assert "--live-input" not in argv
        assert "--allow-cloud-manager" not in argv


def test_paths_numbers_and_flags(tmp_path):
    files = [tmp_path / name for name in ("带 空格.csv", "a & b.csv")]
    for path in files:
        path.touch()
    argv = tasks.build_command(tasks.TASKS["dataset import-csv"], {"csv": " | ".join(map(str, files))})
    args = build_parser().parse_args(argv[argv.index("game_agent_harness") + 1:])
    assert args.csv == list(map(str, files))
    with pytest.raises(ValueError, match="请填写"):
        tasks.build_command(tasks.TASKS["eval image"], {})
    with pytest.raises(ValueError, match="数值"):
        tasks.build_command(tasks.TASKS["run"], {"ticks": "1 --live-input"})
    argv = tasks.build_command(tasks.TASKS["run"], {"goal": "--live-input"})
    assert "--live-input" not in argv and "--goal=--live-input" in argv
    for key in ("input", "music"):
        argv = tasks.build_command(tasks.TASKS[key], {}, validate=False)
        assert "--live-input" not in argv
        assert "--preflight" in argv
        live = tasks.build_command(tasks.TASKS[key], {"live-input": "1", "scope": "training"}, validate=False)
        assert "--live-input" in live and "--preflight" not in live
    maple = tasks.TASKS["maple"]
    argv = tasks.build_command(maple, {}, validate=False)
    assert {"--scope=training", "--instruction=在当前地图练级", "--live-input", "--cloud",
            "--resume", "--pause-on-limit"} <= set(argv)
    assert "--stay-resident" in argv
    for options in ({"scope": "observation"}, {"scope": "navigation"}, {"live-input": ""}, {"stay-resident": ""}):
        assert "--stay-resident" not in tasks.build_command(maple, options, validate=False)
    assert "--web" not in argv
    assert "--web" in tasks.build_command(maple, {"web": "1"}, validate=False)
    assert "--live-input" not in tasks.build_command(maple, {"scope": "observation"}, validate=False)
    with pytest.raises(ValueError, match="云端规划"):
        tasks.build_command(maple, {"cloud": "", "web": "1"})


def test_training_interpreter_selection(monkeypatch, tmp_path):
    trainer = tmp_path / "trainer"
    monkeypatch.setattr(tasks, "TRAINER", trainer)
    assert tasks.interpreter("train check") != trainer
    assert tasks.interpreter("train smoke") == tasks.interpreter("train run") == trainer
    trainer.touch()
    assert tasks.interpreter("train check") == tasks.interpreter("train plan") == trainer
    assert tasks.interpreter("doctor") != trainer


@pytest.mark.parametrize("observe", [True, False])
def test_stop_owned_process_and_drain_stdout(observe):
    code = "print('就绪',flush=True);" + ("print(input())" if observe else "import time;time.sleep(20)")
    job = Job([sys.executable, "-X", "utf8", "-c", code], "synthetic", observe=observe)
    try:
        assert job.events.get(timeout=10) == "就绪\n"
        job.stop()
        if observe:
            assert job.events.get(timeout=10) == "stop\n"
        result = job.events.get(timeout=12)
        assert isinstance(result, int)
        assert (result == 0) == observe
    finally:
        if job.process.poll() is None:
            job.process.kill()
            job.process.wait()


@pytest.fixture
def desktop(monkeypatch):
    import tkinter as tk

    from game_agent_harness.workbench import Workbench

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(str(exc))
    root.withdraw()
    monkeypatch.setattr(tasks, "RUNTIME", Path(sys.executable))
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1/responses")
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    monkeypatch.setenv("SOL_MODEL", "gpt-6.1-terra")
    app = Workbench(root)
    try:
        yield app
    finally:
        app.close()


def test_observe_controls_and_pixels_not_in_log(desktop, monkeypatch):
    sent = []
    monkeypatch.setattr(desktop, "launch", lambda args, *a, **kw: sent.append(args))
    desktop.start_live(WindowInfo(17, "fixture", (0, 0, 200, 100)))
    argv = sent[0]
    args = build_parser().parse_args(argv[argv.index("game_agent_harness") + 1:])
    assert args.window_hwnd == 17 and args.preview_frames and args.progress and args.control_stdin
    assert not hasattr(args, "allow_cloud_manager")
    image = BytesIO()
    Image.new("RGB", (1200, 600), "blue").save(image, format="PNG")
    preview = _preview_png(CapturedFrame("f", "test", 0, 1200, 600, "fixture", raw_bytes=image.getvalue()))
    line = desktop.observation.live_event(json.dumps({"type": "tick", "tick": 1, "preview_png_base64": preview}))
    assert desktop.observation.photo.width() <= 585
    assert preview not in line and "preview_png" not in line


def test_cancel_input_never_starts_or_persists(desktop, monkeypatch):
    monkeypatch.setattr("game_agent_harness.workbench.messagebox.askokcancel", lambda *a, **kw: False)
    monkeypatch.setattr(desktop, "launch", lambda *a: pytest.fail("no process should start"))
    desktop.select("窗口任务")
    desktop.show(tasks.TASKS["input"])
    desktop.variables["input", "live-input"].set("1")
    desktop.run()
    assert "--preflight" in desktop.command()


def test_desktop_freeze_to_plan(desktop, tmp_path, monkeypatch):
    monkeypatch.setattr(tasks, "TRAINER", tmp_path / "absent")
    raw, bundle = tmp_path / "原始 images", tmp_path / "冻结集"
    samples = _build_fixture_samples(raw)
    source = tmp_path / "raw.jsonl"
    source.write_text("".join(json.dumps(s.to_dict()) + "\n" for s in samples), encoding="utf-8")

    def execute():
        desktop.run()
        assert desktop.job is not None
        deadline = time.monotonic() + 20
        while desktop.job and time.monotonic() < deadline:
            desktop.root.update()
            time.sleep(.01)
        assert desktop.job is None
        assert "已完成" in desktop.status["text"], desktop.log.get("1.0", "end")

    for group, entries in tasks.GROUPS.items():
        desktop.select(group)
        for entry in entries:
            desktop.show(entry)
            assert desktop.preview.get("1.0", "end").strip()
    desktop.select("数据处理")
    desktop.show(tasks.TASKS["dataset freeze"])
    for name, path in (("samples", source), ("root", raw), ("output", bundle)):
        desktop.variables["dataset freeze", name].set(str(path))
    execute()
    assert (bundle / "manifest.json").is_file()
    assert len(desktop.variables["eval run-worker", "manifest-sha256"].get()) == 64
    desktop.select("模型训练")
    desktop.show(tasks.TASKS["train plan"])
    assert desktop.values()["curated-dir"] == str(bundle)
    execute()
    assert '"train_split_count":' in desktop.log.get("1.0", "end")


def test_home_presets_set_scope_and_preserve_explicit_override(desktop):
    from game_agent_harness.workbench import PRESETS

    for title, scope in (("移动", "navigation"), ("观察当前画面", "observation"), ("训练", "training")):
        desktop.home.chips[PRESETS[title][1]].invoke()
        assert desktop.home.scope.get() == scope
    desktop.home.configure_task()
    assert {"--scope=training", "--live-input"} <= set(desktop.command(False))
    desktop.variables["maple", "scope"].set("observation")
    assert "--live-input" not in desktop.command(False)
    assert "不会移动或练级" in desktop.task_hint["text"]


def test_home_starts_training_with_all_options(desktop, monkeypatch, tmp_path):
    from game_agent_harness.maple_task import add_task_arguments

    game = WindowInfo(30, "MapleStory N", (0, 0, 1024, 768), 41)
    desktop.observation.window_provider = lambda: [game]
    desktop.observation.bind_window([game], game)
    desktop.preferences = tmp_path / "prefs.json"
    preset = tmp_path / "keys.yaml"
    preset.touch()
    desktop.save_preferences({"character": "hero", "key-preset": str(preset)})
    sent, confirmations = [], []
    monkeypatch.setattr(desktop, "launch", lambda args, *a: sent.append(args))
    monkeypatch.setattr("game_agent_harness.workbench.messagebox.askokcancel",
                        lambda title, *a, **kw: confirmations.append(title) or True)
    desktop.home.start.invoke()
    assert confirmations == ["允许本次云端调用", "冒险岛 N 任务"]
    argv, = sent
    parser = argparse.ArgumentParser(allow_abbrev=False)
    add_task_arguments(parser)
    args = parser.parse_args(argv[argv.index("scripts/maple_host.py") + 1:])
    assert args.instruction == "在当前地图练级" and args.scope == "training"
    assert args.live_input and args.cloud and not args.web and args.resume and args.pause_on_limit
    assert args.character == "hero" and args.key_preset == preset
    assert args.window_hwnd == 30 and args.window_pid == 41
    assert args.control_stdin and args.seconds == 0 and args.focus_timeout == 30


def test_home_selects_scope_and_requires_confirmation(desktop, monkeypatch, tmp_path):
    desktop.home.fill("向右观察下一层")
    desktop.home.scope.set("navigation")
    desktop.home.configure_task()
    preset = tmp_path / "keys.yaml"
    preset.touch()
    desktop.variables["maple", "key-preset"].set(str(preset))
    game = WindowInfo(30, "MapleStory N", (0, 0, 1024, 768), 41)
    desktop.observation.window_provider = lambda: [game]
    desktop.observation.bind_window([game], game)
    assert "--scope=navigation" in desktop.command()
    assert "--instruction=向右观察下一层" in desktop.command()
    assert "--control-stdin" in desktop.command()
    confirmations = []
    monkeypatch.setattr("game_agent_harness.workbench.messagebox.askokcancel",
                        lambda title, *a, **kw: confirmations.append(title) or False)
    monkeypatch.setattr(desktop, "launch", lambda *a: pytest.fail("no process should start"))
    desktop.run()
    assert confirmations == ["允许本次云端调用"]
    desktop.variables["maple", "cloud"].set("")
    assert not set(desktop.command()) & {"--web", "--cloud"}
    desktop.run()
    assert confirmations[-1] == "冒险岛 N 任务"
    desktop.go_home()
    desktop.home.configure_task()
    assert {"--resume", "--pause-on-limit", "--live-input", "--cloud"} <= set(desktop.command(False))
    assert "--web" not in desktop.command(False)


def test_shared_window_refresh_and_no_stale_capture(desktop, monkeypatch):
    from dataclasses import replace

    game = WindowInfo(3, "MapleStory N", (10, 10, 1034, 778), 33)
    targets = [game]
    obs = desktop.observation
    obs.target = obs.last_target = None
    obs.window_provider = lambda: targets
    assert desktop.recapture() == game
    assert desktop.home.windows.selector.current() == 0
    targets[0] = replace(game, region=(50, 60, 1074, 828))
    obs.refresh_windows()
    assert [int(e.get()) for e in obs.fields[:4]] == [50, 60, 1074, 828]
    desktop.home.fill("只观察")
    desktop.home.configure_task()
    assert desktop.task_windows.selector.current() == 0
    assert {"--window-hwnd=3", "--window-pid=33"} <= set(desktop.command(False))
    targets[0] = replace(game, pid=999)
    desktop.recapture()
    assert obs.window_selector.current() == -1
    assert all(e.get() == "" for e in obs.fields[:4])
    assert obs.capture_button.instate(["disabled"])
    monkeypatch.setattr(desktop, "launch", lambda *a: pytest.fail("wrong window"))
    desktop.run()
    obs.manual_region()
    assert obs.capture_button.instate(["!disabled"])
    assert obs.fields[2].get() == "640"


def test_window_capture_rechecks_after_delay_and_focus(desktop, monkeypatch):
    from game_agent_harness.capture import CaptureError
    obs = desktop.observation
    game = WindowInfo(3, "MapleStory N", (10, 10, 1034, 778), 33)
    moved = WindowInfo(3, "MapleStory N", (20, 20, 1044, 788), 33)
    windows = [game]
    obs.window_provider = lambda: windows
    obs.focus_provider = lambda: 3
    seen = []

    def wait(delay):
        assert delay == 3
        windows[0] = moved

    monkeypatch.setattr(obs.observer.cancelled, "wait", wait)
    monkeypatch.setattr(obs.observer, "take_frame", lambda *args: seen.append(args))
    assert obs.capture_window(game, 3)[1] == moved and seen == [(moved.region, 0)]
    obs.focus_provider = lambda: 4
    with pytest.raises(CaptureError):
        obs.capture_window(game, 3)
    assert len(seen) == 1


def test_pause_transport():
    job = Job([sys.executable, "-c", "print(input())", "--control-stdin"], "test")
    job.stop(pause=True)
    assert job.events.get(timeout=10) == "pause\n"
    assert job.events.get(timeout=10) == 0


@pytest.mark.parametrize("action", ["f12", "close", "unconfirmed"])
def test_workbench_stops_live_host_even_outside_game_loop(desktop, monkeypatch, action):
    monkeypatch.setattr("game_agent_harness.workbench._f12_down", lambda: action == "f12")
    monkeypatch.setattr("game_agent_harness.workbench.messagebox.showinfo",
                        lambda *a, **kw: pytest.fail("must send stop instead of blocking on a dialog"))
    closed = []
    close = desktop.observation.close

    def close_window():
        closed.append(True)
        close()

    monkeypatch.setattr(desktop.observation, "close", close_window)
    desktop.root.after_cancel(desktop.timer)
    job = desktop.job = Job([sys.executable, "-c", "assert input() == 'stop'", "--control-stdin", "--live-input"],
                            "synthetic")
    try:
        if action == "f12":
            desktop.poll()
            desktop.root.after_cancel(desktop.timer)
        else:
            desktop.close()
            desktop.close()
        assert job.stopping and not closed
        assert job.process.wait(timeout=5) == 0
        if action == "unconfirmed":
            job.outcome = {"reason": "release_unconfirmed", "released": False}
        deadline = time.monotonic() + 5
        while desktop.job and time.monotonic() < deadline:
            desktop.poll()
            if desktop.job:
                desktop.root.after_cancel(desktop.timer)
                time.sleep(.01)
        assert desktop.job is None
        assert bool(closed) == desktop.closing == (action == "close")
    finally:
        if job.process.poll() is None:
            job.process.stdin.close()
            job.process.wait(timeout=5)


@pytest.mark.parametrize("command", ["pause", "stop", "eof"])
def test_idle_control_pipe_allows_worker_startup(command):
    # Match the workbench's redirected stdin and CREATE_NO_WINDOW. A blocking
    # reader used to stall Windows spawn until the UI sent a stop command.
    code = """
import multiprocessing, os, threading, time
from game_agent_harness.maple_task import controls

cancelled = threading.Event()
request = controls(True, cancelled)
time.sleep(0.1)
worker = multiprocessing.get_context("spawn").Process(target=os.getpid)
worker.start()
worker.join(5)
assert worker.exitcode == 0 and request() is None
print("ready", flush=True)
assert cancelled.wait(5)
print(request(), flush=True)
"""
    job = Job([sys.executable, "-B", "-c", code, "--control-stdin"], "test")
    try:
        assert job.events.get(timeout=12) == "ready\n"
        if command == "eof":
            job.process.stdin.close()
        else:
            job.stop(pause=command == "pause")
        assert job.events.get(timeout=8) == ("pause\n" if command == "pause" else "stop\n")
        assert job.events.get(timeout=8) == 0
    finally:
        if job.process.poll() is None:
            job.process.stdin.close()
            job.process.wait(timeout=10)


def test_resume_requires_confirmed_release_and_new_input_consent(desktop, monkeypatch):
    desktop.home.fill("移动")
    desktop.home.scope.set("navigation")
    desktop.home.configure_task()
    desktop.launched = ("maple", dict(desktop.values(), **{"live-input": "1"}))
    job = SimpleNamespace(pausing=True, outcome={"task": "abc", "status": "paused", "released": False})
    assert not desktop.remember_outcome(job, 0) and not desktop.paused
    job.outcome["released"] = True
    assert desktop.remember_outcome(job, 0)
    monkeypatch.setattr(desktop, "launch", lambda *a: pytest.fail("must renew consent"))
    desktop.resume()
    argv = desktop.command(False)
    assert "--task-id=abc" in argv and "--resume" in argv and "--live-input" in argv


def test_startup_only_requests_unique_game_once(desktop, monkeypatch):
    from dataclasses import replace

    game = WindowInfo(30, "MapleStory N", (0, 0, 0, 0), 41, minimized=True)
    obs = desktop.observation
    windows = [game]
    obs.window_provider = lambda: windows
    obs.bind_window(windows, game)
    requests, callbacks = [], []
    monkeypatch.setattr("game_agent_harness.workbench.request_maple_foreground", requests.append)
    monkeypatch.setattr(desktop.root, "after", lambda delay, fn: callbacks.append(fn))
    windows.append(replace(game, hwnd=45))
    desktop.focus_at_startup()
    assert not requests
    windows.pop()
    desktop.focus_at_startup()
    windows[0] = replace(game, region=(10, 20, 1034, 788), minimized=False)
    obs.focus_provider = lambda: game.hwnd
    callbacks.pop()()
    assert obs.target == windows[0] and "已在前台" in desktop.home.connection["text"]
    desktop.recapture()
    assert requests == [game] and not callbacks and desktop.job is None


@pytest.mark.parametrize("resume", [False, True])
def test_maple_requests_focus_once_after_consent_even_if_minimized(desktop, monkeypatch, tmp_path, resume):
    game = WindowInfo(30, "MapleStory N", (0, 0, 0, 0), 41, minimized=True)
    desktop.observation.window_provider = lambda: [game]
    desktop.observation.bind_window([game], game)
    desktop.home.configure_task()
    preset = tmp_path / "keys.yaml"
    preset.touch()
    desktop.variables["maple", "key-preset"].set(str(preset))
    desktop.variables["maple", "cloud"].set("")
    calls = []

    def intercept(argv, *args, **kwargs):
        calls.append(argv)
        raise OSError("test")

    monkeypatch.setattr("game_agent_harness.workbench.request_maple_foreground", calls.append)
    monkeypatch.setattr("game_agent_harness.workbench.Job", intercept)
    consent = iter([False, True])
    monkeypatch.setattr("game_agent_harness.workbench.messagebox.askokcancel", lambda *a, **kw: next(consent))
    if resume:
        desktop.launched = ("maple", desktop.values())
        outcome = {"task": "abc", "status": "paused", "reason": "focus_lost", "released": True}
        assert desktop.remember_outcome(SimpleNamespace(outcome=outcome), 0)
        desktop.resume()
    desktop.run()
    assert not calls
    desktop.run()
    target, argv = calls
    assert target == game
    assert {"--focus-requested", "--window-hwnd=30", "--window-pid=41"} <= set(argv)
    assert "--no-auto-focus" not in argv
    assert ("--task-id=abc" in argv) == resume


def test_home_preview_only_and_preferences(desktop, monkeypatch, tmp_path):
    game = WindowInfo(3, "MapleStory N", (10, 10, 1034, 778), 33)
    desktop.observation.target = desktop.observation.last_target = None
    desktop.observation.window_provider = lambda: [game]
    sent = []
    monkeypatch.setattr(desktop, "launch", lambda args, *a, **kw: sent.append(args))
    desktop.home.watch.invoke()
    assert "--preview-only" in sent[0] and "--live-input" not in sent[0]
    desktop.preferences = tmp_path / "prefs.json"
    desktop.save_preferences({"character": "x", "key-preset": "keys.yaml", "live-input": "1", "cloud": "1"})
    assert set(json.loads(desktop.preferences.read_text())) == {"character", "key-preset"}
    desktop.home.fill("查看画面", "observation")
    desktop.home.configure_task()
    assert desktop.values()["character"] == "x"
    assert desktop.values()["cloud"] == desktop.values()["live-input"] == "1"
    assert "--live-input" not in desktop.command(False)


@pytest.mark.parametrize("read_only", [True, False])
def test_preview_to_task_uses_selected_window(desktop, monkeypatch, tmp_path, read_only):
    obs = desktop.observation
    game = WindowInfo(30, "MapleStory N", (10, 10, 1034, 778), 41)
    obs.window_provider = lambda: [game]
    obs.bind_window([game], game)
    sent = []
    desktop.preferences = tmp_path / "prefs.json"
    preset = tmp_path / "keys.yaml"
    preset.touch()
    desktop.save_preferences({"character": "hero", "key-preset": str(preset)})
    monkeypatch.setattr(desktop, "launch", lambda args, *a, **kw: sent.append(args))
    monkeypatch.setattr("game_agent_harness.workbench.messagebox.askokcancel", lambda *a, **kw: not read_only)
    desktop.job = Job([sys.executable, "-c", "print(input())"], "preview", observe=True)
    desktop.refresh()
    desktop.home.fill("在当前地图练级")
    (desktop.home.quick if read_only else desktop.home.start).invoke()
    assert desktop.job.stopping and not sent
    assert desktop.job.events.get(timeout=10) == "stop\n"
    desktop.finish(desktop.job.events.get(timeout=10))
    assert len(sent) == 1
    assert {"--window-hwnd=30", "--window-pid=41", "--instruction=在当前地图练级", "--scope=training"} <= set(sent[0])
    permissions = {"--live-input", "--cloud", "--web"}
    assert permissions & set(sent[0]) == (set() if read_only else permissions - {"--web"})


def test_switches_follow_defaults_scope_and_reset(desktop):
    from game_agent_harness.workbench import Switch

    desktop.select("窗口任务")
    desktop.show(tasks.TASKS["maple"])
    box = desktop.form.body.winfo_children()[0]
    switches = [w for w in box.winfo_children() if isinstance(w, Switch)]
    assert len(switches) == 6
    assert "--scope=training" in desktop.command(False)
    flags = ("resume", "pause-on-limit", "stay-resident", "live-input", "cloud")
    assert "--web" not in desktop.command(False)
    for name in flags:
        variable = desktop.variables["maple", name]
        switch = next(w for w in switches if w.variable is variable)
        assert variable.get() == "1" and switch.state_label["text"] == "已开"
        assert "--" + name in desktop.command(False)
        switch.toggle()
        assert variable.get() == "" and switch.state_label["text"] == "已关"
        assert "--" + name not in desktop.command(False)
    desktop.variables["maple", "web"].set("1")
    assert {"--web", "--cloud"} <= set(desktop.command(False))
    desktop.variables["maple", "cloud"].set("")
    desktop.variables["maple", "scope"].set("observation")
    desktop.reset()
    assert all(desktop.values()[name] == "1" for name in flags)
    assert not desktop.values()["web"]
    assert {"--scope=training", "--live-input"} <= set(desktop.command(False))


def test_preview_event_is_not_logged_and_disconnect_removes_image(desktop):
    obs = desktop.observation
    game = WindowInfo(50, "fixture", (0, 0, 200, 100), 35)
    obs.bind_window([game], game)
    img = BytesIO()
    Image.new("RGB", (200, 100), "green").save(img, format="PNG")
    preview = _preview_png(CapturedFrame("t", "test", 0, 200, 100, "fixture", raw_bytes=img.getvalue()))
    event = json.dumps({"type": "preview", "tick": 1, "preview_png_base64": preview})
    assert obs.live_event(event) == ""
    assert desktop.home.photo and obs.photo
    assert preview[:30] not in obs.live_event(event[:-4])
    obs.live_event(json.dumps({"type": "window", "state": "waiting_focus"}))
    assert desktop.home.photo is None and obs.photo is None
    obs.live_event(json.dumps({"type": "window", "state": "connected", "region": [0, 0, 220, 110], "hwnd": 52}))
    assert obs.target.hwnd == 52 and obs.target.width == 220


@pytest.mark.skipif(sys.platform != "win32", reason="Windows named mappings and Tk window ownership")
def test_demo_reuses_one_helper_across_recorder_processes(desktop):
    """Real workbench/recorder/helper IPC, no UAC, game or input access."""
    import os

    from scripts import maple_controls as controls

    hwnd = desktop.root.winfo_id()
    target = WindowInfo(hwnd, controls.TITLE, (0, 0, 100, 100), os.getpid())
    desktop.observation.bind_window([target], target)
    desktop.home.demo.invoke()
    helper = """
import sys
from scripts import maple_controls as c
c._game_controls = lambda *args: c.LOST
sys.exit(c._serve(sys.argv[1], *map(int, sys.argv[2:])))
"""
    recorder = """
import subprocess, sys
from types import SimpleNamespace
from scripts import maple_controls as c
target = SimpleNamespace(hwnd=int(sys.argv[1]), pid=int(sys.argv[2]), title=c.TITLE)
def launch(target, tag, helper):
    assert sys.argv[3] == 'first', 'unexpected second elevation'
    subprocess.Popen([sys.executable, '-c', sys.argv[4], tag, str(target.hwnd), str(target.pid), str(helper)],
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
c._launch = launch
with c.request_controls(target, {'jump': 32}, 10, lambda: None) as session:
    assert not session.sample() and session.stop_reason == 'focus_lost'
"""
    for run in ("first", "second"):
        desktop.launch([sys.executable, "-X", "utf8", "-c", recorder, str(hwnd), str(target.pid), run,
                        helper, "--record-gameplay", "--allow-admin-controls"], "demo")
        output = []
        while True:
            event = desktop.job.events.get(timeout=20)
            if isinstance(event, int):
                desktop.finish(event)
                assert event == 0, "".join(output)
                break
            output.append(event)
        box = desktop.demo_controls.mailbox
        assert box[controls.HELPER] and not box[controls.RUN] and not box[controls.ACTIVE]
    assert "已复用" in "".join(output)
    assert controls.LEASE_ENV not in desktop.log.get("1.0", "end")
    desktop.variables["demo", "allow-admin-controls"].set("")
    assert desktop.demo_controls.mailbox is None


def test_demo_button_uses_preferred_preset_and_forwards_review(desktop, monkeypatch, tmp_path):
    from scripts.maple_demonstration import parse_args

    game = WindowInfo(12, "MapleStory N", (0, 0, 1024, 768), 55)
    desktop.observation.window_provider = lambda: [game]
    desktop.observation.bind_window([game], game)
    desktop.preferences = tmp_path / "settings.json"
    preset = tmp_path / "我的 键位.yaml"
    preset.touch()
    desktop.save_preferences({"character": "player", "key-preset": str(preset)})
    desktop.home.fill("演示主攻")
    desktop.home.demo.invoke()
    assert desktop.task.command == "demo" and desktop.task_windows is not None
    assert desktop.values()["key-preset"] == str(preset)
    desktop.variables["demo", "output-dir"].set(str(tmp_path))
    sent = []
    confirmations = iter([False, True])
    monkeypatch.setattr(desktop, "launch", lambda args, *a: sent.append(args))
    monkeypatch.setattr("game_agent_harness.workbench.messagebox.askokcancel", lambda *a, **kw: next(confirmations))
    desktop.run_button.invoke()
    assert not sent
    desktop.run_button.invoke()
    argv, = sent
    assert not {"--live-input", "--cloud", "--web"} & set(argv)
    args = parse_args(argv[argv.index("scripts/maple_demonstration.py")+1:])
    assert args.window_hwnd == 12 and args.window_pid == 55
    assert args.control_stdin and args.record_gameplay and args.allow_admin_controls
    assert args.goal == "演示主攻" and args.key_preset == preset
    csv_path = tmp_path / "demo.csv"
    desktop.forward("demo", dict(desktop.values(), csv=str(csv_path)))
    assert desktop.variables["dataset import-csv", "csv"].get() == str(csv_path)
    assert desktop.variables["dataset freeze", "root"].get() == str(tmp_path)
