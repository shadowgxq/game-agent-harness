"""Explicitly authorized Win32 input with an in-process lease watchdog.

Tests must inject Win32ApiShim; importing this module never opens user32 or sends
input. A watchdog thread covers controller/model stalls, NOT process death,
interpreter-wide stalls, or a blocked user32 call. Those need a separate process
and real-machine validation before any stronger guarantee can be made.
"""

from __future__ import annotations

import ctypes
import sys
from typing import Optional, Protocol, runtime_checkable

from game_agent_harness.clock import Clock, FakeClock
from game_agent_harness.contracts import ReleaseStatus
from game_agent_harness.input_service import (
    HeldControl,
    InputRejectedError,
    InputSafetyLimits,
    _LeasedInputService,
)

# This is a local input allowlist, not permission to use an online game.
WIN32_VK_MAP: dict[str, int] = {
    "left": 0x25,
    "up": 0x26,
    "right": 0x27,
    "down": 0x28,
    "space": 0x20,
    "shift": 0x10,
    "ctrl": 0x11,
    "alt": 0x12,
    "enter": 0x0D,
    "esc": 0x1B,
    **{chr(c): c for c in range(ord("A"), ord("Z") + 1)},
    **{chr(c).lower(): c for c in range(ord("A"), ord("Z") + 1)},
    **{str(d): ord(str(d)) for d in range(10)},
}


@runtime_checkable
class Win32ApiShim(Protocol):
    """OS boundary, replaced in every automated test."""

    def get_foreground_window(self) -> int: ...

    def send_key_event(self, vk_code: int, *, is_key_up: bool) -> int: ...

    def send_mouse_move(self, x: float, y: float) -> int: ...


# INPUT's union must include MOUSEINPUT even when sending only keyboard events.
# Otherwise sizeof(INPUT) is too small and SendInput rejects cbSize. Fixed-width
# Windows types also let layout tests run on non-Windows hosts without user32.
class _MouseInput(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_int32), ("dy", ctypes.c_int32),
        ("mouseData", ctypes.c_uint32), ("dwFlags", ctypes.c_uint32),
        ("time", ctypes.c_uint32), ("dwExtraInfo", ctypes.c_size_t),
    ]


class _KeyboardInput(ctypes.Structure):
    _fields_ = [
        ("wVk", ctypes.c_uint16), ("wScan", ctypes.c_uint16),
        ("dwFlags", ctypes.c_uint32), ("time", ctypes.c_uint32),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _HardwareInput(ctypes.Structure):
    _fields_ = [("uMsg", ctypes.c_uint32), ("wParamL", ctypes.c_uint16), ("wParamH", ctypes.c_uint16)]


class _InputUnion(ctypes.Union):
    _fields_ = [("mi", _MouseInput), ("ki", _KeyboardInput), ("hi", _HardwareInput)]


class _Win32Input(ctypes.Structure):
    _fields_ = [("type", ctypes.c_uint32), ("union", _InputUnion)]


class _RealWin32Api:
    """user32 bridge, instantiated only after explicit live-input checks."""

    INPUT_KEYBOARD = 1
    KEYEVENTF_EXTENDEDKEY = 0x0001
    KEYEVENTF_KEYUP = 0x0002

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise RuntimeError("Real Win32 SendInput is only available on Windows (win32)")
        self._user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        self._user32.GetForegroundWindow.argtypes = []
        self._user32.GetForegroundWindow.restype = ctypes.c_void_p
        self._user32.SendInput.argtypes = [ctypes.c_uint32, ctypes.POINTER(_Win32Input), ctypes.c_int]
        self._user32.SendInput.restype = ctypes.c_uint32
        self._user32.SetCursorPos.argtypes = [ctypes.c_int32, ctypes.c_int32]
        self._user32.SetCursorPos.restype = ctypes.c_int

    def get_foreground_window(self) -> int:
        return int(self._user32.GetForegroundWindow() or 0)

    def send_key_event(self, vk_code: int, *, is_key_up: bool) -> int:
        flags = self.KEYEVENTF_KEYUP if is_key_up else 0
        if vk_code in (0x25, 0x26, 0x27, 0x28):
            flags |= self.KEYEVENTF_EXTENDEDKEY
        event = _Win32Input(
            type=self.INPUT_KEYBOARD,
            union=_InputUnion(ki=_KeyboardInput(
                wVk=vk_code, wScan=0, dwFlags=flags, time=0, dwExtraInfo=0,
            )),
        )
        return int(self._user32.SendInput(1, ctypes.byref(event), ctypes.sizeof(_Win32Input)))

    def send_mouse_move(self, x: float, y: float) -> int:
        return int(self._user32.SetCursorPos(int(round(x)), int(round(y))))


class Win32SendInputService(_LeasedInputService):
    """Keyboard/cursor backend with explicit local-environment authorization.

    Real input ALWAYS starts the thread watchdog and requires a real clock.
    Injected shims may disable the thread for deterministic tests; FakeClock
    shims default to manual polling, just like FakeInputService. This class is
    deliberately NOT a FakeInputService subtype (simulation must never send OS
    input). API acceptance never implies game-side confirmation.
    """

    def __init__(
        self, clock: Clock, *, target_hwnd: int, environment_kind: str,
        live_input: bool, lease_duration_ms: int = 150,
        safety_limits: Optional[InputSafetyLimits] = None,
        api_shim: Optional[Win32ApiShim] = None,
        start_watchdog: Optional[bool] = None, watchdog_poll_s: float = 0.01,
    ) -> None:
        if live_input is not True:
            raise PermissionError("Win32SendInputService requires explicit live_input=True")
        if environment_kind not in ("single_player", "sandbox"):
            raise PermissionError(f"Win32SendInputService refused for environment_kind={environment_kind!r}")
        if type(target_hwnd) is not int or not 0 < target_hwnd < 2 ** (8 * ctypes.sizeof(ctypes.c_void_p)):
            raise ValueError("target_hwnd must be a positive, pointer-sized window handle")
        if api_shim is None:
            if start_watchdog is False:
                raise PermissionError("The watchdog cannot be disabled for real Win32 input")
            if isinstance(clock, FakeClock):
                raise PermissionError("Real Win32 input requires a real monotonic clock, not FakeClock")
            start_watchdog = True
        self._target_hwnd = target_hwnd
        self._api: Win32ApiShim = api_shim if api_shim is not None else _RealWin32Api()
        super().__init__(clock, lease_duration_ms=lease_duration_ms, safety_limits=safety_limits,
                         start_watchdog=start_watchdog, watchdog_poll_s=watchdog_poll_s)

    def _is_target_focused(self) -> bool:
        return self._api.get_foreground_window() == self._target_hwnd

    def _normalize_control_id(self, control_id: str) -> str:
        # A/a are one physical key. Canonicalize before ownership/rate checks.
        return super()._normalize_control_id(control_id).lower()

    def _validate_control(self, control_id: str, kind: str) -> None:
        if kind != "key":
            raise InputRejectedError("Win32SendInputService supports keyboard keys only")
        if control_id not in WIN32_VK_MAP:
            raise InputRejectedError(f"Control {control_id!r} not in allowed WIN32_VK_MAP")

    def _send_press(self, held: HeldControl) -> bool:
        return self._api.send_key_event(WIN32_VK_MAP[held.control_id], is_key_up=False) == 1

    def _send_release(self, held: HeldControl) -> ReleaseStatus:
        inserted = self._api.send_key_event(WIN32_VK_MAP[held.control_id], is_key_up=True)
        return ReleaseStatus.API_ACCEPTED if inserted == 1 else ReleaseStatus.FAILED

    def _send_move(self, x: float, y: float) -> bool:
        if not (-2**31 <= round(x) < 2**31 and -2**31 <= round(y) < 2**31):
            raise InputRejectedError("Cursor coordinates exceed Win32 signed 32-bit range")
        return self._api.send_mouse_move(x, y) != 0
