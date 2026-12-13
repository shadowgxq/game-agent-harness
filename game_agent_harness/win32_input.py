"""Simulate Keyboard and Mouse SDKs with a lease watchdog.

Tests must inject Win32ApiShim; importing this module never opens user32 or sends
input. A watchdog thread covers controller/model stalls, NOT process death,
interpreter-wide stalls, or a blocked input call. Those need a separate process
and real-machine validation before any stronger guarantee can be made.
"""

from __future__ import annotations

from contextlib import ExitStack
import ctypes
from ctypes import wintypes
import sys
import time
from typing import Callable, Optional, Protocol, runtime_checkable

from game_agent_harness.clock import Clock, FakeClock
from game_agent_harness.contracts import ReleaseStatus
from game_agent_harness.input_integrity import controller_rid, require_input_level
from game_agent_harness.input_service import (
    HeldControl,
    InputRejectedError,
    InputSafetyLimits,
    ReleaseReport,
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
# Keep virtual keys at the existing shim boundary. The SDK takes names, not VKs.
_KEY_NAMES = {vk: name.lower() for name, vk in WIN32_VK_MAP.items()}


@runtime_checkable
class Win32ApiShim(Protocol):
    """OS boundary, replaced in every automated test."""

    def get_foreground_window(self) -> int: ...

    def send_key_event(self, vk_code: int, *, is_key_up: bool) -> int: ...

    def send_mouse_move(self, x: float, y: float) -> int: ...

    def cursor_at_target(self, hwnd: int, x: int, y: int) -> bool: ...

    def send_left_button(self, *, is_up: bool) -> int: ...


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


def _check_pixel(value: int, origin: int, extent: int) -> None:
    offset = value - origin
    if not 0 <= offset < extent or extent > 65536:
        raise InputRejectedError("cursor_outside_virtual_desktop")


class _RealWin32Api:
    """Own both SDK sessions. Use user32 for window and cursor checks."""

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise RuntimeError("Real input requires Windows Python")
        self._user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._user32.GetForegroundWindow.argtypes = []
        self._user32.GetForegroundWindow.restype = ctypes.c_void_p
        self._user32.WindowFromPoint.argtypes = [wintypes.POINT]
        self._user32.WindowFromPoint.restype = ctypes.c_void_p
        self._user32.IsChild.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self._user32.ScreenToClient.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.POINT)]
        self._user32.GetClientRect.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.RECT)]
        import simulate_keyboard
        import simulate_mouse

        self._send_errors = (simulate_keyboard.SendFailedError, simulate_mouse.SendFailedError)
        with ExitStack() as devices:
            try:
                self._keyboard = devices.enter_context(simulate_keyboard.Keyboard())
                self._mouse = devices.enter_context(simulate_mouse.Mouse())
            except (simulate_keyboard.SimulateKeyboardError, simulate_mouse.SimulateMouseError,
                    OSError, AttributeError) as exc:
                raise InputRejectedError(f"Input SDK initialization failed: {exc}") from exc
            self._devices = devices.pop_all()
        self._closed = False

    def close(self) -> None:
        self._closed = True
        self._devices.close()

    def get_foreground_window(self) -> int:
        return int(self._user32.GetForegroundWindow() or 0)

    def _send_control(self, device, name: str, is_up: bool) -> int:
        try:
            if self._closed:
                # Only unconfirmed releases in the ledger may be retried after close.
                if not is_up:
                    raise InputRejectedError("input_devices_closed")
                with type(device)() as retry:
                    retry.up(name)
            elif is_up:
                device.up(name)
            else:
                device.down(name)
        except self._send_errors:
            return 0
        return 1

    def send_key_event(self, vk_code: int, *, is_key_up: bool) -> int:
        return self._send_control(self._keyboard, _KEY_NAMES[vk_code], is_key_up)

    def send_left_button(self, *, is_up: bool) -> int:
        return self._send_control(self._mouse, "left", is_up)

    def send_mouse_move(self, x: float, y: float) -> int:
        # Reject out-of-bounds coordinates before the SDK can clamp them.
        metric = self._user32.GetSystemMetrics
        px, py = round(x), round(y)
        _check_pixel(px, metric(76), metric(78))
        _check_pixel(py, metric(77), metric(79))
        try:
            self._mouse.move_absolute(px, py, virtual_desktop=True)
        except self._send_errors:
            return 0
        # Driver delivery can lag the send. Wait briefly without resending,
        # then still require the full window hit test before arming a click.
        deadline = time.monotonic() + 0.020
        point = wintypes.POINT()
        while self._user32.GetCursorPos(ctypes.byref(point)):
            if (point.x, point.y) == (px, py) or time.monotonic() >= deadline:
                break
            time.sleep(0.001)
        return 1

    def cursor_at_target(self, hwnd: int, x: int, y: int) -> bool:
        point, rect = wintypes.POINT(), wintypes.RECT()
        api = self._user32
        if not api.GetCursorPos(ctypes.byref(point)) or (point.x, point.y) != (x, y):
            return False
        hit = api.WindowFromPoint(point)
        return bool(
            hit and (hit == hwnd or api.IsChild(hwnd, hit))
            and api.ScreenToClient(hwnd, ctypes.byref(point))
            and api.GetClientRect(hwnd, ctypes.byref(rect))
            and rect.left <= point.x < rect.right and rect.top <= point.y < rect.bottom
        )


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
        api_shim: Optional[Win32ApiShim] = None, allow_high: bool = False,
        window_check: Optional[Callable[[], bool]] = None,
        start_watchdog: Optional[bool] = None, watchdog_poll_s: float = 0.01,
    ) -> None:
        if live_input is not True:
            raise PermissionError("Win32SendInputService requires explicit live_input=True")
        if environment_kind == "maplestory_n_window":
            if window_check is None:
                raise PermissionError("MapleStory N requires a bound window check")
        elif environment_kind not in ("single_player", "sandbox"):
            raise PermissionError(f"Win32SendInputService refused for environment_kind={environment_kind!r}")
        if type(target_hwnd) is not int or not 0 < target_hwnd < 2 ** (8 * ctypes.sizeof(ctypes.c_void_p)):
            raise ValueError("target_hwnd must be a positive, pointer-sized window handle")
        self._owned_api = None
        if api_shim is None:
            if start_watchdog is False:
                raise PermissionError("The watchdog cannot be disabled for real Win32 input")
            if isinstance(clock, FakeClock):
                raise PermissionError("Real Win32 input requires a real monotonic clock, not FakeClock")
            require_input_level(controller_rid(), environment_kind, allow_high=allow_high)
            start_watchdog = True
            self._owned_api = api_shim = _RealWin32Api()
        self._target_hwnd = target_hwnd
        self._window_check = window_check
        self._cursor_target: Optional[tuple[int, int, int]] = None
        self._api: Win32ApiShim = api_shim
        try:
            super().__init__(clock, lease_duration_ms=lease_duration_ms, safety_limits=safety_limits,
                             start_watchdog=start_watchdog, watchdog_poll_s=watchdog_poll_s)
        except BaseException:
            if self._owned_api is not None:
                self._owned_api.close()
            raise

    def close(self) -> ReleaseReport:
        report = super().close()
        with self._lock:
            if self._owned_api is not None:
                self._owned_api.close()
        return report

    def _is_target_focused(self) -> bool:
        return (self._api.get_foreground_window() == self._target_hwnd
                and (self._window_check is None or self._window_check()))

    def _normalize_control_id(self, control_id: str) -> str:
        # A/a are one physical key. Canonicalize before ownership/rate checks.
        return super()._normalize_control_id(control_id).lower()

    def _validate_control(self, control_id: str, kind: str) -> None:
        if kind == "mouse_button" and control_id == "mouse_left":
            return
        if kind != "key":
            raise InputRejectedError("Unsupported mouse control or input kind")
        if control_id not in WIN32_VK_MAP:
            raise InputRejectedError(f"Control {control_id!r} not in allowed WIN32_VK_MAP")

    def _send_press(self, held: HeldControl) -> bool:
        if held.kind == "mouse_button":
            target, self._cursor_target = self._cursor_target, None
            if target is None or target[2] != held.guard_epoch:
                return False
            if not self._api.cursor_at_target(self._target_hwnd, target[0], target[1]):
                return False
            return self._is_target_focused() and self._api.send_left_button(is_up=False) == 1
        return self._api.send_key_event(WIN32_VK_MAP[held.control_id], is_key_up=False) == 1

    def _send_release(self, held: HeldControl) -> ReleaseStatus:
        if held.kind == "mouse_button":
            return ReleaseStatus.API_ACCEPTED if self._api.send_left_button(is_up=True) == 1 else ReleaseStatus.FAILED
        inserted = self._api.send_key_event(WIN32_VK_MAP[held.control_id], is_key_up=True)
        return ReleaseStatus.API_ACCEPTED if inserted == 1 else ReleaseStatus.FAILED

    def _send_move(self, x: float, y: float) -> bool:
        if not (-2**31 <= round(x) < 2**31 and -2**31 <= round(y) < 2**31):
            raise InputRejectedError("Cursor coordinates exceed Win32 signed 32-bit range")
        self._cursor_target = None
        if not self._api.send_mouse_move(x, y):
            return False
        if not self._api.cursor_at_target(self._target_hwnd, round(x), round(y)):
            raise InputRejectedError("cursor_position_or_window_mismatch")
        assert self._active_lease is not None
        self._cursor_target = (round(x), round(y), self._active_lease.guard_epoch)
        return True
