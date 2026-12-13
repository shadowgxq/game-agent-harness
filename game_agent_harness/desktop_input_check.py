"""Explicit, foreground-only Win32 diagnostic. Never targets an existing app."""
from __future__ import annotations

import ctypes
from dataclasses import asdict
import json
from pathlib import Path
import time
from uuid import uuid4

from .capture import WindowsDesktopCaptureSource
from .clock import SystemClock
from .contracts import Observation, ReleaseStatus
from .input_integrity import controller_rid, require_input_level
from .risk_guard import RiskGuard
from .runtime import FixtureManager
from .task_input import TaskInput, check_window
from .window_locator import enable_per_monitor_dpi_awareness, list_visible_windows

STEPS = ("right_down", "right_up", "left_down", "left_up", "move", "button_down", "button_up")
POINT = (390, 144)


def diagnose(root, session, report):
    import tkinter as tk
    import cv2
    import numpy as np

    clock = SystemClock()
    title = "Game Agent  ·  键鼠自检  " + session[-6:]
    root.title(title)
    root.geometry("520x240+120+120")
    root.resizable(False, False)
    panel = tk.Canvas(root, highlightthickness=0, bg="#152238")
    panel.pack(fill="both", expand=True)
    panel.create_text(24, 30, anchor="w", text="键鼠控制自检", fill="white", font=("Microsoft YaHei", 15, "bold"))
    panel.create_text(24, 68, anchor="w", text="仅操作本窗口    ·    F12 或切出窗口停止", fill="#b4c9dc")
    panel.create_rectangle(304, 102, 476, 186, fill="#205acb", outline="")
    panel.create_text(*POINT, text="点击测试", fill="white", font=("Microsoft YaHei", 13))
    lamps = [panel.create_rectangle(24+i*36, 128, 50+i*36, 154, fill="#344968", outline="")
             for i in range(len(STEPS))]
    status = panel.create_text(24, 205, anchor="w", fill="white", text="准备中…")
    received = report["received"]
    cancelled = False
    local_point = POINT

    def cancel():
        nonlocal cancelled
        cancelled = True

    def on_event(name, event):
        if name != report["step"]:
            return
        if name == "move":
            report["motion_delta"] = [event.x - local_point[0], event.y - local_point[1]]
            report["pointer_event"] = event.type.name
        if name in ("move", "button_down", "button_up") and (event.x, event.y) != local_point:
            return
        if len(received) < len(STEPS) and name == STEPS[len(received)]:
            received.append(name)
            panel.itemconfig(lamps[len(received)-1], fill="#38de91")
            panel.itemconfig(status, text=f"窗口收到  {name}     {len(received)} / {len(STEPS)}")

    root.protocol("WM_DELETE_WINDOW", cancel)
    root.bind("<F12>", lambda e: cancel())
    for name, sequence in zip(STEPS, ("<KeyPress-Right>", "<KeyRelease-Right>", "<KeyPress-Left>",
                                      "<KeyRelease-Left>", "<Motion>", "<ButtonPress-1>", "<ButtonRelease-1>")):
        panel.bind(sequence, lambda e, name=name: on_event(name, e))
    # When the pointer crosses from the title bar into the canvas Tk can
    # deliver Enter without a second Motion for the same screen position.
    panel.bind("<Enter>", lambda e: on_event("move", e))
    root.update()
    api = ctypes.windll.user32
    api.GetAncestor.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    api.GetAncestor.restype = ctypes.c_void_p
    own_hwnd = api.GetAncestor(panel.winfo_id(), 2)  # GA_ROOT
    targets = [w for w in list_visible_windows() if w.hwnd == own_hwnd and w.title == title]
    if len(targets) != 1:
        raise RuntimeError("test_window_not_found")
    target = targets[0]
    if (target.width, target.height) != (520, 240):
        raise RuntimeError("unexpected_geometry")

    def pump():
        root.update()
        fault = check_window(target)
        if cancelled or fault:
            raise RuntimeError(fault or "manual_takeover")

    root.lift()
    report["activation_request_accepted"] = bool(api.SetForegroundWindow(ctypes.c_void_p(own_hwnd)))
    panel.focus_set()
    panel.itemconfig(status, text="请点击此窗口空白区域以激活自检")
    root.update()
    report["foreground_wait_needed"] = check_window(target) == "focus_lost"
    deadline = time.monotonic() + 45
    while check_window(target) == "focus_lost" and not cancelled and time.monotonic() < deadline:
        root.update()
        time.sleep(.02)
    if check_window(target) == "focus_lost" and not cancelled:
        raise RuntimeError("activation_timeout")
    pump()
    panel.itemconfig(status, text="已激活，请松开键鼠并保持不动")
    quiet_since = time.monotonic()
    last_pointer = panel.winfo_pointerxy()
    while time.monotonic() - quiet_since < .6:
        pump()
        pointer = panel.winfo_pointerxy()
        if pointer != last_pointer or any(api.GetAsyncKeyState(k) & 0x8000 for k in (1, 2, 37, 39)):
            quiet_since = time.monotonic()
        last_pointer = pointer
        if time.monotonic() >= deadline:
            raise RuntimeError("mouse_busy")
        time.sleep(.01)
    panel.itemconfig(status, text="正在验证键鼠…")
    point = (target.region[0] + POINT[0], target.region[1] + POINT[1])
    if panel.winfo_pointerxy() == point:
        # A second run must also require a real change of cursor position.
        local_point = (POINT[0] + 40, POINT[1])
        point = (point[0] + 40, point[1])
    backend = TaskInput(target, 150, environment_kind="sandbox", live_input=True,
                        keys=frozenset({"left", "right"}), points=frozenset({point}))
    report["input_worker"] = backend.identity
    guard = RiskGuard(clock, backend)
    try:
        with WindowsDesktopCaptureSource(clock, region=target.region, target_fps=60) as source:
            def observe(count):
                deadline = time.monotonic() + 2
                while time.monotonic() < deadline:
                    pump()
                    frame = source.next_frame()
                    if frame is not None and not frame.is_duplicate_frame and frame.backend_healthy:
                        img = cv2.imdecode(np.frombuffer(frame.raw_bytes, np.uint8), cv2.IMREAD_COLOR)
                        lit = [int(img[140, 36+i*36, 1]) > 170 for i in range(len(STEPS))]
                        if (lit == [i < count for i in range(len(STEPS))]
                                and 0 <= clock.now_mono_ms() - frame.captured_mono_ms < 65):
                            report["visual_steps"] = count
                            return Observation(frame.frame_id, session, frame.captured_mono_ms, frame.frame_ref)
                    time.sleep(.002)
                raise RuntimeError("screen_feedback_timeout")

            try:
                obs = observe(0)
                epoch = guard.arm(obs, environment_kind="sandbox", live_input=True, window_focused=True)
                plan = FixtureManager().create_plan(session_id=session, plan_generation=1, guard_epoch=epoch,
                                                    observation=obs, goal_hint="键鼠自检", now_mono_ms=clock.now_mono_ms())
                guard.start_running(plan)
                permit = dict(session_id=session, guard_epoch=epoch)
                for index, name in enumerate(STEPS):
                    pump()
                    if guard.evaluate_tick(obs, window_focused=True):
                        raise RuntimeError(guard.events[-1].kind)
                    backend.grant_or_renew_lease(**permit, observation=obs, max_observation_age_ms=100)
                    report["step"] = name
                    expires = clock.now_mono_ms() + 100
                    if name == "move":
                        if panel.winfo_pointerxy() == point:
                            raise RuntimeError("pointer_already_at_target")
                        report["pointer_started_in_canvas"] = (
                            panel.winfo_containing(*panel.winfo_pointerxy()) == panel)
                        backend.move_cursor(*point, **permit, expires_mono_ms=expires)
                        actual = panel.winfo_pointerxy()
                        report["cursor_delta"] = [actual[0] - point[0], actual[1] - point[1]]
                        if actual != point:
                            raise RuntimeError("cursor_position_mismatch")
                    else:
                        control, action = name.split("_")
                        key = "mouse_left" if control == "button" else control
                        if action == "down":
                            kind = "mouse_button" if control == "button" else "key"
                            backend.press(key, kind=kind, press_id=key, **permit, expires_mono_ms=expires)
                        else:
                            backend.release(key, press_id=key, **permit)
                    deadline = time.monotonic() + .25
                    while len(received) <= index:
                        pump()
                        if name == "move" and panel.winfo_pointerxy() != point:
                            raise RuntimeError("pointer_moved_after_delivery")
                        if time.monotonic() >= deadline:
                            raise RuntimeError("window_event_missing")
                        time.sleep(.002)
                    obs = observe(index+1)
                if guard.evaluate_tick(obs, window_focused=True):
                    raise RuntimeError(guard.events[-1].kind)
                report["step"] = "finished"
            finally:
                stop = guard.trigger_stop("input_check_end", force_stop_session=True)
                report["release"] = stop.release_status.value
                report["held"] = list(backend.held_controls)
                report["events"] = [asdict(e) for e in backend.events if e.event_type != "lease_grant"]
                report["guard_stop"] = guard.events[0].kind
    finally:
        closed = backend.close()
        report["worker_close"] = asdict(closed) if closed else None
    if not closed or closed.remaining_ledger_controls or closed.status != ReleaseStatus.API_ACCEPTED:
        raise RuntimeError("worker_close_unconfirmed")
    if report["release"] != ReleaseStatus.API_ACCEPTED or report["held"]:
        raise RuntimeError("release_unconfirmed")
    report["passed"] = True
    panel.itemconfig(status, text="本窗口通过    ·    未验证其他应用")
    root.update()
    root.after(800, root.quit)
    root.mainloop()


def run_check(args):
    if not args.live_input:
        raise ValueError("Pass --live-input to operate the dedicated keyboard and mouse test window")
    enable_per_monitor_dpi_awareness()
    import tkinter as tk
    session = "desktop_input_" + uuid4().hex[:12]
    report = dict(passed=False, step="startup", received=[], visual_steps=0, release="unknown", held=None)
    report["scope"] = "dedicated_window_only"
    report["controller_integrity_rid"] = controller_rid()
    try:
        require_input_level(report["controller_integrity_rid"], "sandbox")
    except PermissionError as exc:
        raise ValueError(f"{exc} 可从 start.cmd 的「窗口任务 → 独立键鼠自检」运行预检。") from exc
    root = tk.Tk()
    try:
        diagnose(root, session, report)
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        root.destroy()
    path = Path("reports") / (session + ".json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({**report, "report": str(path)}, ensure_ascii=False))
    return 0 if report["passed"] else 1
