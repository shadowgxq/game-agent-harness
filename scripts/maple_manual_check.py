"""One user-operated right-arrow sample. Never sends input or writes screenshots."""
from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path
import sys
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path[:0] = [str(ROOT), str(ROOT / "bin/input-py313")]

from game_agent_harness.capture import WindowsDesktopCaptureSource
from game_agent_harness.clock import SystemClock
from game_agent_harness.maple_scene import MapleScene, TaskStop
from game_agent_harness.task_input import check_window
from game_agent_harness.window_locator import enable_per_monitor_dpi_awareness, list_visible_windows, maple_window


def assess(samples, down, up):
    # Sample timestamps are original DXGI frame times, compared to observed transitions.
    before = [(x, y) for t, x, y in samples if down - 250 <= t < down]
    after = [(t, x, y) for t, x, y in samples if t >= up + 150]
    if len(before) < 3 or len(set(before)) != 1:
        raise TaskStop("unstable_baseline")
    if len(after) < 3 or after[-1][0] - after[0][0] < 300:
        raise TaskStop("insufficient_feedback")
    x0, y0 = before[-1]
    if any(abs(y - y0) > 2 for t, x, y in samples if t >= down):
        raise TaskStop("platform_changed")
    shifted = [t for t, x, y in samples if t >= down and x > x0]
    return dict(start=before[-1], end=after[-1][1:], dx=after[-1][1] - x0,
                right_visible=all(x > x0 for t, x, y in after),
                first_visible_ms=shifted[0] - down if shifted else None,
                sampled_hold_ms=up-down, feedback_frames=len(after))


def read_sample(window, report):
    clock = SystemClock()
    scene = MapleScene(window)
    scene_id = None
    down = up = None
    samples = []
    with WindowsDesktopCaptureSource(clock, region=scene.region, target_fps=45,
                                     frame_transform=scene.pack) as source:
        start = clock.now_mono_ms()
        last = start
        while clock.now_mono_ms() - start < 90000:
            fault = check_window(window)
            if fault:
                raise TaskStop(fault)
            now = clock.now_mono_ms()
            if now-last > 400:
                raise TaskStop("stale_frame")
            frame = source.next_frame()
            if frame is None or frame.is_duplicate_frame:
                time.sleep(.004)
                continue
            view = scene.read(frame, report["session_id"])
            t = frame.captured_mono_ms
            if clock.now_mono_ms() - t > 100 or view.tracker != "collapsed":
                raise TaskStop("scene_changed_or_stale")
            if not samples:
                scene_id = view.obs.scene_id
            if not view.xy or scene_id != view.obs.scene_id:
                raise TaskStop("marker_missing_or_scene_changed")
            fault = check_window(window)
            if fault:
                raise TaskStop(fault)
            # A key state alone cannot prove hardware origin.
            pressed = bool(ctypes.windll.user32.GetAsyncKeyState(0x27) & 0x8000)
            when = clock.now_mono_ms()
            fault = check_window(window)
            if fault:
                raise TaskStop(fault)
            if not samples or t > last:
                samples.append((t, *view.xy))
                last = t
            if down is None and pressed:
                if len(samples)<3 or t - samples[0][0]<180:
                    raise TaskStop("key_already_down_or_too_early")
                down = when
                report["right_down_seen"] = True
            elif down is not None and up is None:
                if not pressed:
                    up = when
                    report["right_up_seen"] = True
                elif when - down > 1500:
                    raise TaskStop("hold_too_long")
            elif up is not None and pressed:
                raise TaskStop("more_than_one_press")
            if len(samples) == 12:
                print("ready", view.xy, flush=True)
            if up is not None and t-up >= 650:
                report.update(assess(samples, down, up))
                return
    raise TaskStop("no_complete_sample")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--observe-right-once", action="store_true", required=True)
    parser.add_argument("--window-hwnd", type=int)
    parser.add_argument("--window-pid", type=int)
    args = parser.parse_args()
    enable_per_monitor_dpi_awareness()
    report = dict(session_id="manual_right_"+uuid4().hex[:10], input_sent=False,
                  right_down_seen=False, right_up_seen=False, hardware_origin_verified=False)
    try:
        deadline = time.monotonic()+65
        while True:
            try:
                target = maple_window(list_visible_windows(), args.window_hwnd, args.window_pid)
            except ValueError as exc:
                raise TaskStop(str(exc)) from exc
            args.window_hwnd, args.window_pid = target.hwnd, target.pid
            fault = check_window(target)
            if not fault:
                break
            if fault != "focus_lost" or time.monotonic() >= deadline:
                raise TaskStop(fault)
            time.sleep(.1)
        read_sample(target, report)
        report["status"] = "observed"
    except TaskStop as exc:
        report.update(status="stopped",reason=str(exc))
    out = ROOT / "reports" / (report["session_id"] + ".json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__ == "__main__":
    main()
