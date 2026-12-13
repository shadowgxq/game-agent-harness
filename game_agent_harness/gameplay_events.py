"""Window-scoped game action events during an explicit player demonstration."""
from __future__ import annotations

import ctypes as c
from ctypes import wintypes as w

from .task_input import check_window
from .window_locator import MAPLE_TITLE

WM_INPUT = 0x00FF
RID_INPUT = 0x10000003
RIDEV_INPUTSINK = 0x100
RIDEV_REMOVE = 1


class _Device(c.Structure):
    _fields_ = [("page", w.WORD), ("usage", w.WORD), ("flags", w.DWORD), ("target", w.HWND)]


class _Header(c.Structure):
    _fields_ = [("kind", w.DWORD), ("size", w.DWORD), ("device", w.HANDLE), ("param", w.WPARAM)]


class _Keyboard(c.Structure):
    _fields_ = [("header", _Header), ("scan", w.WORD), ("flags", w.WORD), ("reserved", w.WORD),
                ("vk", w.WORD), ("message", w.UINT), ("extra", w.ULONG)]


class GameplayEvents:
    """Use a message-only receiver while the selected game owns keyboard focus."""

    def __init__(self, target, keys):
        self.target = target
        self.actions = {vk: action for action, vk in keys.items()}
        self.held = set()
        self.stop_reason = None
        self.hwnd = None
        self.registered = False
        self.received = 0

    def __enter__(self):
        if self.target.title != MAPLE_TITLE or not self.target.pid or check_window(self.target, gameplay_only=True):
            raise RuntimeError("游戏窗口未就绪，未启动按键采集")
        api = self.api = c.WinDLL("user32", use_last_error=True)
        api.CreateWindowExW.restype = w.HWND
        api.CreateWindowExW.argtypes = [w.DWORD, w.LPCWSTR, w.LPCWSTR, w.DWORD, c.c_int, c.c_int, c.c_int,
                                        c.c_int, w.HWND, w.HMENU, w.HINSTANCE, w.LPVOID]
        api.GetRawInputData.restype = w.UINT
        api.GetRawInputData.argtypes = [w.HANDLE, w.UINT, w.LPVOID, c.POINTER(w.UINT), w.UINT]
        self.ticks = c.windll.kernel32.GetTickCount
        self.ticks.restype = w.DWORD
        # HWND_MESSAGE has no surface, no taskbar entry and cannot take focus.
        hwnd = api.CreateWindowExW(0, "STATIC", "", 0, 0, 0, 0, 0, w.HWND(-3), None, None, None)
        if not hwnd:
            raise c.WinError(c.get_last_error())
        self.hwnd = w.HWND(hwnd)
        try:
            device = _Device(1, 6, RIDEV_INPUTSINK, hwnd)
            if not api.RegisterRawInputDevices(c.byref(device), 1, c.sizeof(device)):
                raise c.WinError(c.get_last_error())
            self.registered = True
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *_):
        if self.registered:
            device = _Device(1, 6, RIDEV_REMOVE, None)
            self.api.RegisterRawInputDevices(c.byref(device), 1, c.sizeof(device))
            self.registered = False
        if self.hwnd:
            self.api.DestroyWindow(self.hwnd)
            self.hwnd = None

    def transition(self, vk, released):
        if not released and vk in (0x7B, 0x0D):
            self.stop_reason = "manual_takeover" if vk == 0x7B else "text_input"
            return None
        action = self.actions.get(vk)
        if action == "chat_open" and not released:
            self.stop_reason = "chat_open"
            return None
        if not action or (action in self.held) != released:
            return None  # Ignore unmapped keys, auto-repeat and an initial release.
        if released:
            self.held.remove(action)
        else:
            self.held.add(action)
        return frozenset(self.held)

    def drain(self, now):
        msg = w.MSG()
        updates = []
        while self.api.PeekMessageW(c.byref(msg), self.hwnd, 0, 0, 1):
            if msg.message != WM_INPUT:
                self.api.DispatchMessageW(c.byref(msg))
                continue
            self.stop_reason = check_window(self.target, gameplay_only=True)
            if self.stop_reason:
                break
            key = _Keyboard()
            size = w.UINT(c.sizeof(key))
            count = self.api.GetRawInputData(msg.lParam, RID_INPUT, c.byref(key), c.byref(size), c.sizeof(_Header))
            if count == 0xFFFFFFFF:
                raise c.WinError(c.get_last_error())
            if count < c.sizeof(key) or key.header.kind != 1:
                continue
            self.received += 1
            state = self.transition(key.vk, bool(key.flags & 1))
            if self.stop_reason:
                break
            if state is not None:
                age = (self.ticks() - msg.time) & 0xFFFFFFFF
                updates.append((now - age, state))
        return updates
