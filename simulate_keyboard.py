"""
Simulate Keyboard SDK — Interception scancode injection for Windows game testing.

Thin SDK for other game test scripts / harness adapters.

Requires:
  1. Interception driver installed (reboot after install)
  2. Python 3.9+ on Windows (not WSL)
  3. vendor/interception.dll next to this file (or on PATH)

Quick start::

    from simulate_keyboard import Keyboard, SimulateKeyboardError

    with Keyboard() as kb:
        kb.tap("w")
        kb.hold("space", 0.2)
        kb.chord("shift", "w")
"""

from __future__ import annotations

import ctypes
import sys
import time
from enum import Enum
from pathlib import Path
from random import Random
from typing import Iterable, Union

from game_agent_harness.button_timing import sample_hold_ms

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "ErrorCode",
    "SimulateKeyboardError",
    "DriverNotReadyError",
    "DllNotFoundError",
    "UnsupportedPlatformError",
    "UnknownKeyError",
    "SendFailedError",
    "KeySpec",
    "Keyboard",
    "create",
    "available_keys",
    "resolve_key",
    "countdown",
    "is_ready",
]


# ---------------------------------------------------------------------------
# Public errors (SDK surface)
# ---------------------------------------------------------------------------


class ErrorCode(str, Enum):
    UNSUPPORTED_PLATFORM = "UNSUPPORTED_PLATFORM"
    DLL_NOT_FOUND = "DLL_NOT_FOUND"
    DRIVER_NOT_READY = "DRIVER_NOT_READY"
    UNKNOWN_KEY = "UNKNOWN_KEY"
    SEND_FAILED = "SEND_FAILED"


class SimulateKeyboardError(Exception):
    """Base error for the simulate-keyboard SDK."""

    def __init__(self, message: str, code: ErrorCode):
        super().__init__(message)
        self.code = code
        self.message = message

    def __str__(self) -> str:
        return f"[{self.code.value}] {self.message}"


class UnsupportedPlatformError(SimulateKeyboardError):
    def __init__(self, message: str = "Run with Windows Python, not WSL."):
        super().__init__(message, ErrorCode.UNSUPPORTED_PLATFORM)


class DllNotFoundError(SimulateKeyboardError):
    def __init__(self, message: str):
        super().__init__(message, ErrorCode.DLL_NOT_FOUND)


class DriverNotReadyError(SimulateKeyboardError):
    def __init__(self, message: str):
        super().__init__(message, ErrorCode.DRIVER_NOT_READY)


class UnknownKeyError(SimulateKeyboardError):
    def __init__(self, key: object):
        super().__init__(
            f"Unknown key {key!r}. Use available_keys() or pass a scancode int.",
            ErrorCode.UNKNOWN_KEY,
        )
        self.key = key


class SendFailedError(SimulateKeyboardError):
    def __init__(self, message: str):
        super().__init__(message, ErrorCode.SEND_FAILED)


# ---------------------------------------------------------------------------
# Interception C API (ctypes) — internal
# ---------------------------------------------------------------------------

INTERCEPTION_KEY_DOWN = 0x00
INTERCEPTION_KEY_UP = 0x01
INTERCEPTION_KEY_E0 = 0x02


def _interception_keyboard(index: int) -> int:
    return index + 1


class _InterceptionKeyStroke(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_ushort),
        ("state", ctypes.c_ushort),
        ("information", ctypes.c_uint),
    ]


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
            f"next to {here / 'simulate_keyboard.py'}"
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

    dll.interception_is_keyboard.restype = ctypes.c_int
    dll.interception_is_keyboard.argtypes = [ctypes.c_int]

    dll.interception_is_invalid.restype = ctypes.c_int
    dll.interception_is_invalid.argtypes = [ctypes.c_int]


# ---------------------------------------------------------------------------
# Scancode table (Set 1): name -> (scancode, needs_e0)
# ---------------------------------------------------------------------------

_SCANCODES: dict[str, tuple[int, bool]] = {
    "a": (0x1E, False),
    "b": (0x30, False),
    "c": (0x2E, False),
    "d": (0x20, False),
    "e": (0x12, False),
    "f": (0x21, False),
    "g": (0x22, False),
    "h": (0x23, False),
    "i": (0x17, False),
    "j": (0x24, False),
    "k": (0x25, False),
    "l": (0x26, False),
    "m": (0x32, False),
    "n": (0x31, False),
    "o": (0x18, False),
    "p": (0x19, False),
    "q": (0x10, False),
    "r": (0x13, False),
    "s": (0x1F, False),
    "t": (0x14, False),
    "u": (0x16, False),
    "v": (0x2F, False),
    "w": (0x11, False),
    "x": (0x2D, False),
    "y": (0x15, False),
    "z": (0x2C, False),
    "0": (0x0B, False),
    "1": (0x02, False),
    "2": (0x03, False),
    "3": (0x04, False),
    "4": (0x05, False),
    "5": (0x06, False),
    "6": (0x07, False),
    "7": (0x08, False),
    "8": (0x09, False),
    "9": (0x0A, False),
    "f1": (0x3B, False),
    "f2": (0x3C, False),
    "f3": (0x3D, False),
    "f4": (0x3E, False),
    "f5": (0x3F, False),
    "f6": (0x40, False),
    "f7": (0x41, False),
    "f8": (0x42, False),
    "f9": (0x43, False),
    "f10": (0x44, False),
    "f11": (0x57, False),
    "f12": (0x58, False),
    "esc": (0x01, False),
    "escape": (0x01, False),
    "tab": (0x0F, False),
    "space": (0x39, False),
    "enter": (0x1C, False),
    "return": (0x1C, False),
    "backspace": (0x0E, False),
    "caps": (0x3A, False),
    "capslock": (0x3A, False),
    "lshift": (0x2A, False),
    "shift": (0x2A, False),
    "rshift": (0x36, False),
    "lctrl": (0x1D, False),
    "ctrl": (0x1D, False),
    "rctrl": (0x1D, True),
    "lalt": (0x38, False),
    "alt": (0x38, False),
    "ralt": (0x38, True),
    "lwin": (0x5B, True),
    "rwin": (0x5C, True),
    "menu": (0x5D, True),
    "apps": (0x5D, True),
    "`": (0x29, False),
    "-": (0x0C, False),
    "=": (0x0D, False),
    "[": (0x1A, False),
    "]": (0x1B, False),
    "\\": (0x2B, False),
    ";": (0x27, False),
    "'": (0x28, False),
    ",": (0x33, False),
    ".": (0x34, False),
    "/": (0x35, False),
    "insert": (0x52, True),
    "delete": (0x53, True),
    "home": (0x47, True),
    "end": (0x4F, True),
    "pageup": (0x49, True),
    "pagedown": (0x51, True),
    "up": (0x48, True),
    "down": (0x50, True),
    "left": (0x4B, True),
    "right": (0x4D, True),
    "num0": (0x52, False),
    "num1": (0x4F, False),
    "num2": (0x50, False),
    "num3": (0x51, False),
    "num4": (0x4B, False),
    "num5": (0x4C, False),
    "num6": (0x4D, False),
    "num7": (0x47, False),
    "num8": (0x48, False),
    "num9": (0x49, False),
    "numlock": (0x45, False),
    "numdiv": (0x35, True),
    "nummul": (0x37, False),
    "numsub": (0x4A, False),
    "numadd": (0x4E, False),
    "numenter": (0x1C, True),
    "numdot": (0x53, False),
}


KeyName = str
KeySpec = Union[KeyName, int, tuple[int, bool]]


def available_keys() -> list[str]:
    """Sorted list of named keys supported by :meth:`Keyboard.tap` etc."""
    return sorted(_SCANCODES.keys())


def resolve_key(key: KeySpec) -> tuple[int, bool]:
    """Resolve a key name / scancode to ``(scancode, needs_e0)``."""
    if isinstance(key, tuple) and len(key) == 2:
        return int(key[0]), bool(key[1])
    if isinstance(key, int):
        return key, False
    name = str(key).strip().lower()
    if name not in _SCANCODES:
        raise UnknownKeyError(key)
    return _SCANCODES[name]


def is_ready() -> bool:
    """
    Return True if the SDK can open a keyboard context on this machine.

    Does not send keys. Safe to call from harness preflight checks.
    """
    try:
        with Keyboard():
            return True
    except SimulateKeyboardError:
        return False


def create(device_index: int = 0, press_delay_s: float = 0.04) -> "Keyboard":
    """Factory: open a keyboard session (same as ``Keyboard(...)``)."""
    return Keyboard(device_index=device_index, press_delay_s=press_delay_s)


# ---------------------------------------------------------------------------
# Public Keyboard API
# ---------------------------------------------------------------------------


class Keyboard:
    """
    Scancode-level keyboard injector (Interception).

    Use as a context manager so held keys are released on exit::

        with Keyboard() as kb:
            kb.tap("w")
    """

    def __init__(self, device_index: int = 0, press_delay_s: float = 0.04, *, timing_rng=None):
        self._timing_rng = Random() if timing_rng is None else timing_rng
        self._dll = _load_dll()
        _bind(self._dll)
        self._ctx = self._dll.interception_create_context()
        if not self._ctx:
            raise DriverNotReadyError(
                "interception_create_context() failed. "
                "Install the Interception driver and reboot, "
                "or try running as Administrator."
            )
        self.device = _interception_keyboard(device_index)
        self.press_delay_s = press_delay_s
        self._held: set[tuple[int, bool]] = set()

    def close(self) -> None:
        """Release any held keys and destroy the driver context."""
        for code, e0 in list(self._held):
            try:
                self._send(code, e0, up=True)
            except SendFailedError:
                pass
        self._held.clear()
        if self._ctx:
            self._dll.interception_destroy_context(self._ctx)
            self._ctx = None

    def __enter__(self) -> "Keyboard":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    # -- low-level send -----------------------------------------------------

    def _stroke_bytes(self, code: int, e0: bool, up: bool) -> bytes:
        state = INTERCEPTION_KEY_UP if up else INTERCEPTION_KEY_DOWN
        if e0:
            state |= INTERCEPTION_KEY_E0
        stroke = _InterceptionKeyStroke(code=code, state=state, information=0)
        buf = _InterceptionStroke()
        ctypes.memmove(buf, ctypes.byref(stroke), ctypes.sizeof(stroke))
        return bytes(buf)

    def _send(self, code: int, e0: bool, up: bool) -> None:
        if not self._ctx:
            raise DriverNotReadyError("Keyboard session is closed.")
        raw = self._stroke_bytes(code, e0, up)
        buf = (ctypes.c_char * len(raw)).from_buffer_copy(raw)
        n = self._dll.interception_send(self._ctx, self.device, buf, 1)
        if n != 1:
            raise SendFailedError(
                f"interception_send returned {n}. "
                "Driver may be unloaded, or try another device_index (0..9)."
            )

    # -- SDK methods other games should call --------------------------------

    def down(self, key: KeySpec) -> None:
        """Press and hold ``key`` until :meth:`up`."""
        code, e0 = resolve_key(key)
        self._send(code, e0, up=False)
        self._held.add((code, e0))

    def up(self, key: KeySpec) -> None:
        """Release ``key``."""
        code, e0 = resolve_key(key)
        self._send(code, e0, up=True)
        self._held.discard((code, e0))

    def tap(self, key: KeySpec, hold_s: float | None = None) -> None:
        """Tap around the requested duration (default center = press_delay_s)."""
        self.hold(key, self.press_delay_s if hold_s is None else hold_s)

    def hold(self, key: KeySpec, duration_s: float) -> None:
        """Sample once here. Raw down/up pairs are already timed by their caller."""
        delay = sample_hold_ms(self._timing_rng, duration_s * 1000)
        self.down(key)
        try:
            time.sleep(delay / 1000)
        finally:
            self.up(key)

    def chord(self, *keys: KeySpec, hold_s: float | None = None) -> None:
        """Press keys in order, then release in reverse (e.g. Ctrl+C)."""
        if not keys:
            return
        delay = self.press_delay_s if hold_s is None else hold_s
        # Each outer key adds its own lead, keeping the whole inner chord covered.
        leads = [sample_hold_ms(self._timing_rng, 10, jitter_ms=9) for _ in keys[:-1]]
        pulse = sample_hold_ms(self._timing_rng, delay * 1000)
        pressed = []
        try:
            for k, lead in zip(keys, [*leads, 10 + pulse]):
                self.down(k)
                pressed.append(k)
                time.sleep(lead / 1000)
        finally:
            for k in reversed(pressed):
                self.up(k)
                time.sleep(0.01)

    def sequence(self, keys: Iterable[KeySpec], gap_s: float = 0.05) -> None:
        """Tap each key in order with ``gap_s`` between taps."""
        for k in keys:
            self.tap(k)
            time.sleep(gap_s)

    def type_text(self, text: str, interval_s: float = 0.05) -> None:
        """
        Type simple ASCII (US layout). Prefer :meth:`tap` / :meth:`chord`
        for game controls.
        """
        shift_map = {
            **{c: c.lower() for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"},
            "!": "1",
            "@": "2",
            "#": "3",
            "$": "4",
            "%": "5",
            "^": "6",
            "&": "7",
            "*": "8",
            "(": "9",
            ")": "0",
            "_": "-",
            "+": "=",
            "{": "[",
            "}": "]",
            "|": "\\",
            ":": ";",
            '"': "'",
            "<": ",",
            ">": ".",
            "?": "/",
            "~": "`",
        }
        for ch in text:
            if ch == "\n":
                self.tap("enter")
            elif ch == "\t":
                self.tap("tab")
            elif ch == " ":
                self.tap("space")
            elif ch in shift_map:
                self.chord("shift", shift_map[ch])
            else:
                self.tap(ch.lower() if ch.isalpha() else ch)
            time.sleep(interval_s)

    @property
    def held_keys(self) -> frozenset[tuple[int, bool]]:
        """Currently held ``(scancode, e0)`` pairs (for debugging)."""
        return frozenset(self._held)


def countdown(seconds: int = 3) -> None:
    """Print a simple countdown (handy before focusing a game window)."""
    for i in range(seconds, 0, -1):
        print(f"  {i}...")
        time.sleep(1)
