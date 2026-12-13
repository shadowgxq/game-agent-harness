"""
Simulate Mouse SDK — Interception mouse injection for Windows game testing.

Sibling of ``simulate_keyboard.py``. Same driver / DLL.

Requires:
  1. Interception driver installed (reboot after install)
  2. Python 3.9+ on Windows (not WSL)
  3. vendor/interception.dll next to this file

Quick start::

    from simulate_mouse import Mouse

    with Mouse() as m:
        m.move_relative(50, 0)
        m.click("left")
        m.scroll(-1)   # one notch toward user
"""

from __future__ import annotations

import ctypes
import sys
import time
from enum import Enum
from pathlib import Path
from typing import Literal

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "ErrorCode",
    "SimulateMouseError",
    "DriverNotReadyError",
    "DllNotFoundError",
    "UnsupportedPlatformError",
    "UnknownButtonError",
    "SendFailedError",
    "ButtonName",
    "Mouse",
    "create",
    "is_ready",
]


# ---------------------------------------------------------------------------
# Public errors
# ---------------------------------------------------------------------------


class ErrorCode(str, Enum):
    UNSUPPORTED_PLATFORM = "UNSUPPORTED_PLATFORM"
    DLL_NOT_FOUND = "DLL_NOT_FOUND"
    DRIVER_NOT_READY = "DRIVER_NOT_READY"
    UNKNOWN_BUTTON = "UNKNOWN_BUTTON"
    SEND_FAILED = "SEND_FAILED"


class SimulateMouseError(Exception):
    def __init__(self, message: str, code: ErrorCode):
        super().__init__(message)
        self.code = code
        self.message = message

    def __str__(self) -> str:
        return f"[{self.code.value}] {self.message}"


class UnsupportedPlatformError(SimulateMouseError):
    def __init__(self, message: str = "Run with Windows Python, not WSL."):
        super().__init__(message, ErrorCode.UNSUPPORTED_PLATFORM)


class DllNotFoundError(SimulateMouseError):
    def __init__(self, message: str):
        super().__init__(message, ErrorCode.DLL_NOT_FOUND)


class DriverNotReadyError(SimulateMouseError):
    def __init__(self, message: str):
        super().__init__(message, ErrorCode.DRIVER_NOT_READY)


class UnknownButtonError(SimulateMouseError):
    def __init__(self, button: object):
        super().__init__(
            f"Unknown button {button!r}. Use left/right/middle/x1/x2.",
            ErrorCode.UNKNOWN_BUTTON,
        )
        self.button = button


class SendFailedError(SimulateMouseError):
    def __init__(self, message: str):
        super().__init__(message, ErrorCode.SEND_FAILED)


# ---------------------------------------------------------------------------
# Interception mouse constants / structs
# ---------------------------------------------------------------------------

INTERCEPTION_MAX_KEYBOARD = 10

MOUSE_LEFT_DOWN = 0x001
MOUSE_LEFT_UP = 0x002
MOUSE_RIGHT_DOWN = 0x004
MOUSE_RIGHT_UP = 0x008
MOUSE_MIDDLE_DOWN = 0x010
MOUSE_MIDDLE_UP = 0x020
MOUSE_BUTTON_4_DOWN = 0x040
MOUSE_BUTTON_4_UP = 0x080
MOUSE_BUTTON_5_DOWN = 0x100
MOUSE_BUTTON_5_UP = 0x200
MOUSE_WHEEL = 0x400
MOUSE_HWHEEL = 0x800

MOUSE_MOVE_RELATIVE = 0x000
MOUSE_MOVE_ABSOLUTE = 0x001
MOUSE_VIRTUAL_DESKTOP = 0x002


def _interception_mouse(index: int) -> int:
    return INTERCEPTION_MAX_KEYBOARD + index + 1


class _InterceptionMouseStroke(ctypes.Structure):
    _fields_ = [
        ("state", ctypes.c_ushort),
        ("flags", ctypes.c_ushort),
        ("rolling", ctypes.c_short),
        ("x", ctypes.c_int),
        ("y", ctypes.c_int),
        ("information", ctypes.c_uint),
    ]


_InterceptionStroke = ctypes.c_char * ctypes.sizeof(_InterceptionMouseStroke)

ButtonName = Literal["left", "right", "middle", "x1", "x2"]

_BUTTON_DOWN: dict[str, int] = {
    "left": MOUSE_LEFT_DOWN,
    "right": MOUSE_RIGHT_DOWN,
    "middle": MOUSE_MIDDLE_DOWN,
    "x1": MOUSE_BUTTON_4_DOWN,
    "x2": MOUSE_BUTTON_5_DOWN,
}
_BUTTON_UP: dict[str, int] = {
    "left": MOUSE_LEFT_UP,
    "right": MOUSE_RIGHT_UP,
    "middle": MOUSE_MIDDLE_UP,
    "x1": MOUSE_BUTTON_4_UP,
    "x2": MOUSE_BUTTON_5_UP,
}


def _normalize_button(button: str) -> str:
    name = str(button).strip().lower()
    aliases = {
        "l": "left",
        "lmb": "left",
        "r": "right",
        "rmb": "right",
        "m": "middle",
        "mmb": "middle",
        "button4": "x1",
        "button5": "x2",
    }
    name = aliases.get(name, name)
    if name not in _BUTTON_DOWN:
        raise UnknownButtonError(button)
    return name


def _load_dll() -> ctypes.CDLL:
    if sys.platform != "win32":
        raise UnsupportedPlatformError()

    here = Path(__file__).resolve().parent
    candidates = [
        here / "vendor" / "interception.dll",
        here / "interception.dll",
        Path("interception.dll"),
    ]
    dll_path = next((p for p in candidates if p.is_file()), None)
    if dll_path is None:
        raise DllNotFoundError(
            "interception.dll not found. Expected at vendor/interception.dll "
            f"next to {here / 'simulate_mouse.py'}"
        )
    return ctypes.WinDLL(str(dll_path))


def _bind(dll: ctypes.CDLL) -> None:
    dll.interception_create_context.restype = ctypes.c_void_p
    dll.interception_create_context.argtypes = []

    dll.interception_destroy_context.restype = None
    dll.interception_destroy_context.argtypes = [ctypes.c_void_p]

    dll.interception_send.restype = ctypes.c_int
    dll.interception_send.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_uint,
    ]


def _screen_size() -> tuple[int, int]:
    user32 = ctypes.windll.user32
    return int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))


def _to_absolute(x: int, y: int, *, virtual_desktop: bool = False) -> tuple[int, int]:
    """
    Map pixel coords to Interception absolute range 0..65535.

    Absolute mode uses normalized desktop coordinates (same idea as SendInput).
    """
    if virtual_desktop:
        user32 = ctypes.windll.user32
        # SM_CXVIRTUALSCREEN / SM_CYVIRTUALSCREEN / SM_XVIRTUALSCREEN / SM_YVIRTUALSCREEN
        left = int(user32.GetSystemMetrics(76))
        top = int(user32.GetSystemMetrics(77))
        width = max(int(user32.GetSystemMetrics(78)), 1)
        height = max(int(user32.GetSystemMetrics(79)), 1)
        # Aim at pixel centers. Rounding down at the interval boundary can
        # otherwise land on the previous pixel near the top or left edge.
        nx = (2 * (x - left) + 1) * 32768 // width
        ny = (2 * (y - top) + 1) * 32768 // height
    else:
        width, height = _screen_size()
        width = max(width, 1)
        height = max(height, 1)
        nx = int(x * 65535 / (width - 1)) if width > 1 else 0
        ny = int(y * 65535 / (height - 1)) if height > 1 else 0
    return max(0, min(65535, nx)), max(0, min(65535, ny))


# ---------------------------------------------------------------------------
# Factories / preflight
# ---------------------------------------------------------------------------


def create(device_index: int = 0, click_delay_s: float = 0.04) -> "Mouse":
    return Mouse(device_index=device_index, click_delay_s=click_delay_s)


def is_ready() -> bool:
    """True if a mouse context can be opened (does not move the cursor)."""
    try:
        with Mouse():
            return True
    except SimulateMouseError:
        return False


# ---------------------------------------------------------------------------
# Public Mouse API
# ---------------------------------------------------------------------------


class Mouse:
    """
    Interception mouse injector.

    Prefer relative moves for FPS / camera look; absolute for UI clicking.
    """

    def __init__(self, device_index: int = 0, click_delay_s: float = 0.04):
        self._dll = _load_dll()
        _bind(self._dll)
        self._ctx = self._dll.interception_create_context()
        if not self._ctx:
            raise DriverNotReadyError(
                "interception_create_context() failed. "
                "Install the Interception driver and reboot."
            )
        self.device = _interception_mouse(device_index)
        self.click_delay_s = click_delay_s
        self._held: set[str] = set()

    def close(self) -> None:
        for btn in list(self._held):
            try:
                self.up(btn)
            except SendFailedError:
                pass
        self._held.clear()
        if self._ctx:
            self._dll.interception_destroy_context(self._ctx)
            self._ctx = None

    def __enter__(self) -> "Mouse":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def _send_stroke(
        self,
        *,
        state: int = 0,
        flags: int = 0,
        rolling: int = 0,
        x: int = 0,
        y: int = 0,
    ) -> None:
        if not self._ctx:
            raise DriverNotReadyError("Mouse session is closed.")
        stroke = _InterceptionMouseStroke(
            state=state,
            flags=flags,
            rolling=rolling,
            x=x,
            y=y,
            information=0,
        )
        buf = _InterceptionStroke()
        ctypes.memmove(buf, ctypes.byref(stroke), ctypes.sizeof(stroke))
        n = self._dll.interception_send(self._ctx, self.device, buf, 1)
        if n != 1:
            raise SendFailedError(
                f"interception_send returned {n}. "
                "Try another device_index (0..9), or confirm driver is loaded."
            )

    # -- movement -----------------------------------------------------------

    def move_relative(self, dx: int, dy: int) -> None:
        """Move cursor by ``(dx, dy)`` pixels (game-friendly / Raw Input style)."""
        self._send_stroke(flags=MOUSE_MOVE_RELATIVE, x=int(dx), y=int(dy))

    def move_absolute(
        self,
        x: int,
        y: int,
        *,
        virtual_desktop: bool = False,
    ) -> None:
        """
        Move cursor to screen pixel ``(x, y)``.

        Internally converts to 0..65535 absolute coordinates.
        """
        ax, ay = _to_absolute(int(x), int(y), virtual_desktop=virtual_desktop)
        flags = MOUSE_MOVE_ABSOLUTE
        if virtual_desktop:
            flags |= MOUSE_VIRTUAL_DESKTOP
        self._send_stroke(flags=flags, x=ax, y=ay)

    # -- buttons ------------------------------------------------------------

    def down(self, button: str = "left") -> None:
        btn = _normalize_button(button)
        self._send_stroke(state=_BUTTON_DOWN[btn])
        self._held.add(btn)

    def up(self, button: str = "left") -> None:
        btn = _normalize_button(button)
        self._send_stroke(state=_BUTTON_UP[btn])
        self._held.discard(btn)

    def click(self, button: str = "left", hold_s: float | None = None) -> None:
        delay = self.click_delay_s if hold_s is None else hold_s
        self.down(button)
        time.sleep(delay)
        self.up(button)

    def double_click(
        self,
        button: str = "left",
        hold_s: float | None = None,
        gap_s: float = 0.08,
    ) -> None:
        self.click(button, hold_s=hold_s)
        time.sleep(gap_s)
        self.click(button, hold_s=hold_s)

    def drag_relative(
        self,
        dx: int,
        dy: int,
        *,
        button: str = "left",
        steps: int = 1,
        step_delay_s: float = 0.01,
    ) -> None:
        """Press button, move relatively (optionally in steps), release."""
        steps = max(int(steps), 1)
        self.down(button)
        time.sleep(self.click_delay_s)
        for i in range(steps):
            # distribute remainder on last step
            if i == steps - 1:
                sx = dx - (dx // steps) * (steps - 1)
                sy = dy - (dy // steps) * (steps - 1)
            else:
                sx = dx // steps
                sy = dy // steps
            self.move_relative(sx, sy)
            time.sleep(step_delay_s)
        self.up(button)

    def drag_absolute(
        self,
        x: int,
        y: int,
        *,
        button: str = "left",
        virtual_desktop: bool = False,
    ) -> None:
        """Press button, move to absolute pixel, release."""
        self.down(button)
        time.sleep(self.click_delay_s)
        self.move_absolute(x, y, virtual_desktop=virtual_desktop)
        time.sleep(self.click_delay_s)
        self.up(button)

    # -- wheel --------------------------------------------------------------

    def scroll(self, notches: int) -> None:
        """
        Vertical wheel. Positive = away from user (typically scroll up);
        negative = toward user (scroll down). One notch ≈ 120 units.
        """
        if notches == 0:
            return
        self._send_stroke(state=MOUSE_WHEEL, rolling=int(notches) * 120)

    def scroll_horizontal(self, notches: int) -> None:
        """Horizontal wheel (tilt). Positive = right."""
        if notches == 0:
            return
        self._send_stroke(state=MOUSE_HWHEEL, rolling=int(notches) * 120)

    @property
    def held_buttons(self) -> frozenset[str]:
        return frozenset(self._held)
