"""Locate Windows desktop windows and request foreground for a selected game."""
from __future__ import annotations

import ctypes
import ctypes.wintypes
import sys
from dataclasses import dataclass
from typing import Protocol

MAPLE_TITLE = "MapleStory N"


@dataclass(frozen=True)
class WindowInfo:
    hwnd: int
    title: str
    region: tuple[int, int, int, int]
    pid: int = 0
    minimized: bool = False

    @property
    def width(self) -> int:
        return self.region[2] - self.region[0]

    @property
    def height(self) -> int:
        return self.region[3] - self.region[1]

    def __str__(self) -> str:
        size = "已最小化" if self.minimized else f"{self.width}×{self.height}"
        return f"{self.title} · {size} · #{self.hwnd}"


def resolve_window(windows: list[WindowInfo], target: WindowInfo, *, reconnect=False) -> WindowInfo | None:
    """Only read-only capture may follow a unique replacement in the original process."""
    matches = [w for w in windows if w.title == target.title and w.pid == target.pid]
    for window in matches:
        if window.hwnd == target.hwnd:
            return window
    if reconnect and target.pid and len(matches) == 1 and not any(w.hwnd == target.hwnd for w in windows):
        return matches[0]
    return None


def maple_window(windows, hwnd=None, pid=None):
    matches = [w for w in windows if w.title == MAPLE_TITLE
               and (hwnd is None or w.hwnd == hwnd) and (pid is None or w.pid == pid)]
    if len(matches) != 1:
        raise ValueError("未找到指定的 MapleStory N 窗口，或存在多个同名窗口。请重新选择。")
    return matches[0]


class WindowApi(Protocol):
    def visible_windows(self) -> list[WindowInfo]: ...


class _NativeWindowApi:
    def __init__(self) -> None:
        if sys.platform != "win32":
            raise OSError("窗口枚举仅支持 Windows")
        self.user32 = ctypes.windll.user32  # type: ignore[attr-defined]

    def visible_windows(self) -> list[WindowInfo]:
        user32 = self.user32
        callback_type = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
        user32.IsWindowVisible.argtypes = [ctypes.c_void_p]
        user32.IsWindowVisible.restype = ctypes.c_bool
        user32.GetWindowTextLengthW.argtypes = [ctypes.c_void_p]
        user32.GetWindowTextLengthW.restype = ctypes.c_int
        user32.GetWindowTextW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int]
        user32.GetWindowTextW.restype = ctypes.c_int
        user32.GetClientRect.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        user32.GetClientRect.restype = ctypes.c_bool
        user32.ClientToScreen.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        user32.ClientToScreen.restype = ctypes.c_bool
        user32.EnumWindows.argtypes = [callback_type, ctypes.c_void_p]
        user32.EnumWindows.restype = ctypes.c_bool
        windows: list[WindowInfo] = []

        class Rect(ctypes.Structure):
            _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long),
                        ("right", ctypes.c_long), ("bottom", ctypes.c_long)]

        def visit(hwnd: int, _parameter: int) -> bool:
            if not user32.IsWindowVisible(hwnd):
                return True
            length = user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True
            title = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, title, len(title))
            rect = Rect()
            if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
                return True
            origin = ctypes.wintypes.POINT()
            origin.x, origin.y = 0, 0
            if not user32.ClientToScreen(hwnd, ctypes.byref(origin)):
                return True
            left, top = origin.x, origin.y
            right, bottom = left + rect.right - rect.left, top + rect.bottom - rect.top
            minimized = bool(user32.IsIconic(ctypes.c_void_p(hwnd)))
            if minimized or (right > left and bottom > top):
                pid = ctypes.wintypes.DWORD()
                user32.GetWindowThreadProcessId(ctypes.c_void_p(hwnd), ctypes.byref(pid))
                windows.append(WindowInfo(int(hwnd), title.value, (left, top, right, bottom), pid.value, minimized))
            return True

        user32.EnumWindows(callback_type(visit), 0)
        return sorted(windows, key=lambda window: window.title.casefold())


def list_visible_windows(api: WindowApi | None = None) -> list[WindowInfo]:
    """List titled, visible top-level windows with client-area screen coordinates."""
    return (api or _NativeWindowApi()).visible_windows()


def foreground_window() -> int:
    """Return the foreground HWND for focus checks without reading game state."""
    if sys.platform != "win32":
        raise OSError("前台窗口检查仅支持 Windows")
    get_foreground = ctypes.windll.user32.GetForegroundWindow  # type: ignore[attr-defined]
    get_foreground.restype = ctypes.c_void_p
    return int(get_foreground() or 0)


def request_maple_foreground(target: WindowInfo) -> None:
    """One best-effort request. The task must independently verify focus before capture or input."""
    api = ctypes.windll.user32
    hwnd = ctypes.wintypes.HWND(target.hwnd)
    pid = ctypes.wintypes.DWORD()
    title = ctypes.create_unicode_buffer(len(MAPLE_TITLE) + 2)
    if (not target.hwnd or not target.pid or target.title != MAPLE_TITLE
            or not api.IsWindowVisible(hwnd)
            or not api.GetWindowThreadProcessId(hwnd, ctypes.byref(pid)) or pid.value != target.pid
            or not api.GetWindowTextW(hwnd, title, len(title)) or title.value != MAPLE_TITLE):
        raise ValueError("游戏窗口已变化，请重新选择。")
    if api.GetAsyncKeyState(0x7B) & 0x8000:
        raise ValueError("manual_takeover")
    if api.IsIconic(hwnd):
        api.ShowWindowAsync(hwnd, 9)  # SW_RESTORE
    if foreground_window() != target.hwnd:
        api.SetForegroundWindow(hwnd)


def enable_per_monitor_dpi_awareness() -> None:
    """Request physical-pixel window coordinates before capture initialization."""
    if sys.platform != "win32":
        raise OSError("DPI awareness setup only supports Windows")
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    set_awareness = user32.SetProcessDpiAwarenessContext
    set_awareness.argtypes = [ctypes.c_void_p]
    set_awareness.restype = ctypes.c_bool
    # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 is the pseudo-handle -4.
    if not set_awareness(ctypes.c_void_p(-4)):
        error = ctypes.get_last_error()
        # ERROR_ACCESS_DENIED means another library already selected a process DPI mode.
        if error != 5:
            raise OSError(error, "Could not enable per-monitor DPI awareness")
