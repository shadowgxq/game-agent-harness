"""Foreground MapleStory N controls for the CLI or one workbench window.

The ordinary recorder owns the images, dataset, preset and timestamps. This process
only answers a live foreground check for the approved subset of game buttons.
There is no system input hook, text input, file output, or input injection.
"""
from __future__ import annotations

import ctypes as c
import mmap
import os
import re
import secrets
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from ctypes import wintypes as w
from pathlib import Path

TITLE = "MapleStory N"
# Physical buttons supported by the isolated helper. The recorder translates
# these back to the selected preset's actions. Never accept arbitrary VKs.
CONTROLS = {
    "move_left": 0x25, "move_right": 0x27, "platform_down": 0x28, "jump": 0x20, "basic_attack": 0x11,
    "primary_skill": ord("A"), "wings": ord("W"), "rapid_blast": ord("S"), "recoil_shot": ord("D"),
    "siege_bomber": ord("Q"), "roll_of_the_dice": ord("E"), "scurvy_summons": ord("R"),
    "restore_hp": ord("1"), "pickup": ord("Z"), "sit": ord("X"), "interact": ord("F"),
    "character_info": ord("C"), "equipment": ord("U"), "inventory": ord("I"), "quests": ord("J"),
    "skills": ord("K"), "world_map": ord("N"), "minimap": ord("M"), "party": ord("P"),
    "friends": 0xBE, "settings": 0x1B, "guide": 0x70, "menu": 0x79, "system_settings": 0x7A,
    "platform_up": 0x26, "shortcut_2": ord("2"), "shortcut_3": ord("3"), "shortcut_4": ord("4"),
    "events": 0x71, "collection": 0x72, "boss": 0x73, "shortcut_f5": 0x74, "maple_legion": 0x75,
    "shortcut_f7": 0x76, "shortcut_f8": 0x77, "battle_analysis": 0x78, "screenshot": 0x91,
    "quick_move": 0x09, "key_settings": 0xDD, "family": ord("G"), "tips": ord("L"),
    "shortcut_semicolon": 0xBA, "chat_open": 0xDE, "channel": 0xBC, "shortcut_insert": 0x2D,
    "shortcut_home": 0x24, "shortcut_pageup": 0x21, "shortcut_delete": 0x2E, "shortcut_end": 0x23,
    "mouse_left": 1, "mouse_right": 2, "mouse_middle": 4, "mouse_x1": 5, "mouse_x2": 6,
}
BUTTON_BITS = {vk: 1 << i for i, vk in enumerate(CONTROLS.values())}
# A private, per-run Windows mapping created by our own recorder. No game handles.
REQUEST, REPLY, VALUE, ENABLED, SECONDS = range(5)
# The workbench owns a separate mailbox. Each confirmed recording gets a
# fresh data mapping, so stale requests and button states cannot cross runs.
OWNER_HWND, OWNER_PID, GAME_HWND, GAME_PID, RUN, ACTIVE, HELPER = range(7)
LEASE_ENV = "MAPLE_DEMO_CONTROL_LEASE"
# Keep every button bit separate from the protocol statuses, including chords.
CHANNEL_SIZE = 7 * 8
READY, LOST, STOP, TEXT, DENIED, CHAT = range(1 << 63, (1 << 63) + 6)
STOP_REASONS = {LOST: "focus_lost", STOP: "manual_takeover", TEXT: "text_input", CHAT: "chat_open"}
TAG = "Local\\MapleDemoControlsV3_"


@contextmanager
def _channel(tag):
    with mmap.mmap(-1, CHANNEL_SIZE, tagname=TAG + tag) as raw, memoryview(raw).cast("Q") as words:
        yield words


class WorkbenchControls:
    """One workbench, one target. Only the confirmed recorder gets the run ID."""

    def __init__(self):
        self.stack = ExitStack()
        self.mailbox = self.target = None

    def select(self, target):
        if not target or self.target != (target.hwnd, target.pid, target.title):
            self.close()

    def begin(self, owner_hwnd, target):
        self.select(target)
        if not target or target.title != TITLE or not target.hwnd or not target.pid:
            raise ValueError("需要指定冒险岛 N 窗口")
        if self.mailbox is None:
            self.tag = secrets.token_hex(16)
            self.mailbox = self.stack.enter_context(_channel(self.tag))
            self.mailbox[OWNER_HWND] = owner_hwnd
            self.mailbox[OWNER_PID] = os.getpid()
            self.mailbox[GAME_HWND] = target.hwnd
            self.mailbox[GAME_PID] = target.pid
            self.target = (target.hwnd, target.pid, target.title)
        self.finish()
        run = secrets.randbits(64) or 1
        self.mailbox[RUN] = run
        return {LEASE_ENV: f"{self.tag}.{run:016x}"}

    def finish(self):
        if self.mailbox is not None:
            self.mailbox[RUN] = self.mailbox[ACTIVE] = 0

    def close(self):
        if self.mailbox is not None:
            self.finish()
            self.mailbox[HELPER] = 0
            self.stack.close()
            self.mailbox = self.target = None


def control_bits(keys):
    """Refuse partial recording, including unsupported custom bindings."""
    bits = {}
    for name, vk in keys.items():
        if (name not in CONTROLS or vk not in BUTTON_BITS
                or (vk < 8 or name.startswith("mouse_")) and CONTROLS[name] != vk
                or (name == "chat_open") != (vk == CONTROLS["chat_open"])):
            raise ValueError(f"本次前台授权不支持预设动作 {name} 的键位，未开始录制")
        bits[name] = BUTTON_BITS[vk]
    if not bits or len(set(bits.values())) != len(bits):
        raise ValueError("示范动作为空或键位重复")
    return bits


class _Focus(c.Structure):
    _fields_ = [("size", w.DWORD), ("flags", w.DWORD), ("active", w.HWND),
                ("focus", w.HWND), ("capture", w.HWND), ("menu", w.HWND),
                ("move", w.HWND), ("caret", w.HWND), ("rect", w.RECT)]


def _owns_window(api, hwnd, pid):
    owner = w.DWORD()
    api.GetWindowThreadProcessId(hwnd, c.byref(owner))
    return pid > 0 and owner.value == pid


def _foreground(api, hwnd, pid):
    if api.GetForegroundWindow() != hwnd.value or not _owns_window(api, hwnd, pid):
        return False
    title = c.create_unicode_buffer(len(TITLE) + 2)
    api.GetWindowTextW(hwnd, title, len(title))
    return title.value == TITLE and not api.IsIconic(hwnd)


def _game_controls(api, hwnd, pid, enabled):
    if not _foreground(api, hwnd, pid):
        return LOST
    info = _Focus()
    info.size = c.sizeof(info)
    if not api.GetGUIThreadInfo(0, c.byref(info)) or info.flags & 0x1E or info.active != hwnd.value:
        return LOST
    if info.focus != hwnd.value or info.caret or api.GetAsyncKeyState(0x0D) & 0x8000:
        return TEXT
    c.set_last_error(0)
    emergency = api.GetAsyncKeyState(0x7B)
    if not emergency and c.get_last_error() == 5:
        return DENIED
    if emergency & 0x8000:
        return STOP
    chat = CONTROLS["chat_open"]
    if enabled & BUTTON_BITS[chat] and api.GetAsyncKeyState(chat) & 0x8000:
        return CHAT
    state = 0
    for vk, bit in BUTTON_BITS.items():
        if not enabled & bit:
            continue
        c.set_last_error(0)
        result = api.GetAsyncKeyState(vk)
        if not result and c.get_last_error() == 5:
            return DENIED
        if result & 0x8000:
            if vk == chat:
                return CHAT
            state |= bit
    return state if _foreground(api, hwnd, pid) else LOST


def _record(api, hwnd, pid, tag, active):
    with _channel(tag) as channel:
        enabled, seconds = channel[ENABLED], channel[SECONDS]
        if not 0 < enabled < 1 << len(CONTROLS) or not 1 <= seconds <= 3600:
            return 2
        channel[VALUE] = READY
        deadline = None
        idle = time.monotonic() + 125
        while channel[ENABLED] == enabled and time.monotonic() < idle and active():
            ticket = channel[REQUEST]
            if ticket == channel[REPLY]:
                time.sleep(0.002)
                continue
            now = time.monotonic()
            if deadline is None:
                deadline = now + seconds + 1
            idle = min(now + 2, deadline)
            state = _game_controls(api, hwnd, pid, enabled)
            channel[VALUE] = state
            channel[REPLY] = ticket
            if state >= READY:
                break
        return 0


def _serve(tag, window, pid, helper=0):
    if not re.fullmatch(r"[a-f0-9]{32}", tag) or window <= 0 or pid <= 0:
        return 2
    api = c.WinDLL("user32", use_last_error=True)
    api.GetForegroundWindow.restype = w.HWND
    hwnd = w.HWND(window)
    if not helper:
        return _record(api, hwnd, pid, tag, lambda: True)

    with _channel(tag) as box:
        if (box[GAME_HWND], box[GAME_PID]) != (window, pid):
            return 2
        owner, owner_pid = w.HWND(box[OWNER_HWND]), box[OWNER_PID]

        def alive():
            return box[HELPER] == helper and _owns_window(api, owner, owner_pid) and _owns_window(api, hwnd, pid)

        try:
            last = 0
            while alive():
                run = box[RUN]
                if not run or run == last or box[ACTIVE] != run:
                    # No keyboard or mouse calls between recordings.
                    time.sleep(0.1)
                    continue
                last = run
                _record(api, hwnd, pid, f"{tag}_{run:016x}",
                        lambda run=run: box[ACTIVE] == run and box[RUN] == run and alive())
        finally:
            if box[HELPER] == helper:
                box[HELPER] = 0
    return 0


class ControlSession:
    def __init__(self, channel, bits):
        self.channel, self.bits = channel, bits
        self.enabled = sum(bits.values())
        self.stop_reason = None

    def sample(self):
        ticket = (self.channel[REQUEST] + 1) % 256
        self.channel[REQUEST] = ticket
        deadline = time.monotonic() + 0.5
        while self.channel[REPLY] != ticket:
            if time.monotonic() >= deadline:
                raise RuntimeError("前台动作检测已退出或超时")
            time.sleep(0.001)
        state = self.channel[VALUE]
        if state in STOP_REASONS:
            self.stop_reason = STOP_REASONS[state]
            return set()
        if state & ~self.enabled:
            raise PermissionError("前台动作检测不可用，已停止。")
        return {name for name, bit in self.bits.items() if state & bit}


def _launch(target, tag, helper):
    program = Path(sys.executable).with_name("pythonw.exe")
    script = Path(__file__).resolve()
    arguments = subprocess.list2cmdline(["-I", "-S", "-B", str(script), tag, str(target.hwnd),
                                         str(target.pid), str(helper)])
    try:
        os.startfile(str(program), "runas", arguments, str(program.parent))
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1223:
            raise PermissionError("已取消本次管理员授权，未开始采集。") from None
        raise


@contextmanager
def request_controls(target, keys, seconds, stop):
    if target.title != TITLE or not target.pid or not target.hwnd:
        raise ValueError("需要指定冒险岛 N 窗口")
    bits = control_bits(keys)
    lease = os.environ.get(LEASE_ENV)
    with ExitStack() as stack:
        box = None
        run = 0
        if lease:
            if not re.fullmatch(r"[a-f0-9]{32}\.[a-f0-9]{16}", lease):
                raise ValueError("工作台授权会话无效")
            tag, suffix = lease.split(".")
            run = int(suffix, 16)
            box = stack.enter_context(_channel(tag))
            if not run or box[RUN] != run or box[ACTIVE]:
                raise PermissionError("工作台授权会话已结束")
            if (box[GAME_HWND], box[GAME_PID]) != (target.hwnd, target.pid):
                raise PermissionError("工作台授权窗口已改变")
            channel = stack.enter_context(_channel(f"{tag}_{suffix}"))
        else:
            tag = secrets.token_hex(16)
            channel = stack.enter_context(_channel(tag))

        def check_run():
            if stop() or (box is not None and box[RUN] != run):
                raise RuntimeError("已取消前台动作检测")

        def wait_ready(timeout):
            deadline = time.monotonic() + timeout
            while True:
                check_run()
                if channel[VALUE] == READY:
                    return True
                if time.monotonic() >= deadline:
                    return False
                time.sleep(0.02)

        channel[SECONDS] = seconds
        channel[ENABLED] = sum(bits.values())
        try:
            if box is not None:
                box[ACTIVE] = run
            if box is not None and box[HELPER] and wait_ready(2):
                print("已复用当前游戏窗口的管理员授权。", flush=True)
            else:
                check_run()
                print("Windows 拒绝访问。请确认管理员授权，仅检测上述游戏快捷键和鼠标按钮。", flush=True)
                helper = 0
                if box is not None:
                    helper = secrets.randbits(64) or 1
                    box[HELPER] = helper
                try:
                    _launch(target, tag, helper)
                    if not wait_ready(10):
                        raise RuntimeError("前台动作检测未启动")
                except BaseException:
                    if box is not None and box[HELPER] == helper:
                        box[HELPER] = 0
                    raise
            yield ControlSession(channel, bits)
        finally:
            channel[ENABLED] = 0
            if box is not None and box[ACTIVE] == run:
                box[RUN] = 0
                box[ACTIVE] = 0


if __name__ == "__main__":
    sys.exit(_serve(sys.argv[1], *map(int, sys.argv[2:])))
