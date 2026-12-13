"""Record an explicitly started foreground MapleStory N player demonstration."""
from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
from contextlib import ExitStack
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path[:0] = [str(ROOT), str(ROOT / "bin/input-py313")]

from game_agent_harness.capture import WindowsDesktopCaptureSource
from game_agent_harness.clock import SystemClock
from game_agent_harness.config import load_dataset_config
from game_agent_harness.demonstration import DEMO_KEYS, MOUSE_BUTTONS, Demonstration, collect
from game_agent_harness.gameplay_events import GameplayEvents
from game_agent_harness.knowledge import load_game_knowledge
from game_agent_harness.maple_task import controls, foreground
from game_agent_harness.task_input import check_window
from game_agent_harness.window_locator import enable_per_monitor_dpi_awareness, list_visible_windows, maple_window
from scripts.maple_controls import request_controls


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--record-gameplay", action="store_true", required=True)
    parser.add_argument("--allow-admin-controls", action="store_true",
                        help="仅当前台访问被拒时，申请本次游戏快捷键和鼠标按钮检测授权")
    parser.add_argument("--input-source", choices=("events", "poll"), default="events")
    parser.add_argument("--window-hwnd", type=int)
    parser.add_argument("--window-pid", type=int)
    parser.add_argument("--control-stdin", action="store_true")
    parser.add_argument("--seconds", type=int, default=180)
    parser.add_argument("--focus-timeout", type=int, default=30)
    parser.add_argument("--game-profile", type=Path, default=ROOT / "games/maplestory_n/profile.yaml")
    parser.add_argument("--key-preset", type=Path, default=ROOT / "data/keybindings/current.yaml")
    parser.add_argument("--dataset-config", type=Path, default=ROOT / "configs/dataset_500.yaml")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/raw/work")
    parser.add_argument("--goal", default="在当前地图练级")
    args = parser.parse_args(argv)
    if not 1 <= args.seconds <= 3600 or not 0 <= args.focus_timeout <= 120 or not args.goal.strip():
        parser.error("请检查目标、时限（1–3600 秒）和前台等待时间（0–120 秒）")
    return args


def run(args):
    sources = load_dataset_config(args.dataset_config).raw["sources"]
    if not sources["record_input_events"] or "authorized_demonstration" not in sources["allowed_kinds"]:
        raise ValueError("数据配置未启用玩家示范采集")
    knowledge = load_game_knowledge(args.game_profile, expected_game_id="maplestory_n",
                                    key_preset=args.key_preset)
    enable_per_monitor_dpi_awareness()
    selected = maple_window(list_visible_windows(), args.window_hwnd, args.window_pid)
    recorder = Demonstration(args.output_dir, knowledge, args.goal)
    keys = {action: DEMO_KEYS[item.args["key"]] for action, item in recorder.candidates.items()}
    keyboard = {name: vk for name, vk in keys.items() if name not in MOUSE_BUTTONS}
    mouse = {name: vk for name, vk in keys.items() if name in MOUSE_BUTTONS}
    stop = controls(args.control_stdin)
    print("采集范围  " + "  ".join(f"{opt.args['key'].upper()}={opt.description}"
                                for opt in recorder.candidates.values()), flush=True)
    print("请切回游戏开始示范。仅记录游戏动作、点击位置与操作前画面。请勿输入文字。按 F12、回车、聊天键或切出窗口结束。", flush=True)
    target = foreground(args.focus_timeout, stop, selected.hwnd, selected.pid)
    session = None

    def check():
        return stop() or (session and session.stop_reason) or check_window(target, gameplay_only=True)

    api = ctypes.WinDLL("user32", use_last_error=True)
    down = api.GetAsyncKeyState

    def cursor():
        point = wintypes.POINT()
        if api.GetCursorPos(ctypes.byref(point)):
            x, y = point.x - target.region[0], point.y - target.region[1]
            if 0 <= x < target.width and 0 <= y < target.height:
                return [x, y]
        return None

    def check_access(vk):
        ctypes.set_last_error(0)
        state = down(vk)
        if not state and ctypes.get_last_error() == 5:
            raise PermissionError(
                "Windows 拒绝读取键盘状态（错误 5）。请检查游戏是否以管理员身份运行。"
                "如游戏支持，请以普通用户启动游戏及工作台。"
            )
        return state

    def pressed_actions():
        polling = mouse if args.input_source == "events" else keys
        return {action for action, vk in polling.items() if check_access(vk) & 0x8000}

    def progress(actions, frames):
        recent = recorder.presses[-1] if actions else None
        print(json.dumps(dict(kind="demo_progress", actions=actions, frames=frames,
                              counts=recorder.counts,
                              screen_frames=recorder.screen_frames,
                              recent=recent["description"] if recent else ""), ensure_ascii=False), flush=True)

    clock = SystemClock()
    reason = "capture_error"
    recorder.metadata["input_source"] = args.input_source
    try:
        with ExitStack() as stack:
            try:
                if check_access(0x7B) & 0x8000:
                    raise KeyboardInterrupt
            except PermissionError:
                if not args.allow_admin_controls or check():
                    raise
                session = stack.enter_context(request_controls(target, keys, args.seconds, stop))
                print("前台动作检测已就绪，请在原游戏窗口继续示范。", flush=True)
                target = foreground(args.focus_timeout, stop, selected.hwnd, selected.pid)
                recorder.metadata["input_source"] = "foreground_controls"
            fault = check()
            if fault:
                reason = fault
            else:
                source = stack.enter_context(WindowsDesktopCaptureSource(clock, region=target.region, target_fps=30))
                events = None
                if session is None and args.input_source == "events":
                    events = stack.enter_context(GameplayEvents(target, keyboard))
                reason = collect(recorder, source, clock, args.seconds, check,
                                 session.sample if session else pressed_actions, progress=progress, events=events,
                                 cursor=cursor)
                if events:
                    recorder.metadata["received_events"] = events.received
    except PermissionError as exc:
        reason = "input_access_denied"
        print(str(exc), flush=True)
    except KeyboardInterrupt:
        reason = "stop"
    finally:
        result = recorder.finish(reason)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    if reason == "input_access_denied":
        return 1
    if not result["actions"]:
        print(f"收到 {result['screen_frames']} 帧，未检测到已映射的游戏按键。")
        return 1
    if not result["frames"]:
        print("未取得可对齐的操作前画面，未生成审核表。请检查按键预设和窗口采集。")
        return 1
    print(f"待审核表  {result['csv']}  请核对动作、候选和隐私状态后再合并。")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(run(parse_args()))
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"示范采集停止，{exc}", file=sys.stderr)
        sys.exit(1)
