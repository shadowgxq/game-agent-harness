"""One bounded Windows input session. Only the child owns real controls."""
from __future__ import annotations

import ctypes
import os
import sys
import threading
from ctypes import wintypes
from dataclasses import replace
from multiprocessing import get_context

from .clock import SystemClock
from .input_integrity import controller_rid, require_input_level
from .input_service import InputRejectedError
from .win32_input import Win32SendInputService
from .window_locator import (
    WindowInfo,
    enable_per_monitor_dpi_awareness,
    foreground_window,
)


class _GuiThreadInfo(ctypes.Structure):
    _fields_ = [
        ("size", wintypes.DWORD), ("flags", wintypes.DWORD),
        ("active", wintypes.HWND), ("focus", wintypes.HWND),
        ("capture", wintypes.HWND), ("menu", wintypes.HWND),
        ("move", wintypes.HWND), ("caret", wintypes.HWND), ("rect", wintypes.RECT),
    ]


def _focus_fault(api, hwnd, info):
    # GUI_INMOVESIZE, GUI_INMENUMODE, GUI_SYSTEMMENUMODE, GUI_POPUPMENUMODE
    if info.flags & 0x1E:
        return "window_busy"
    if info.active != hwnd or not info.focus or not (
        info.focus == hwnd or api.IsChild(wintypes.HWND(hwnd), wintypes.HWND(info.focus))
    ):
        return "keyboard_focus_lost"
    return None


def check_window(target: WindowInfo, *, gameplay_only=False) -> str | None:
    """Read only the emergency key, foreground and visible window geometry."""
    api = ctypes.windll.user32
    if api.GetAsyncKeyState(0x7B) & 0x8000:  # F12
        return "manual_takeover"
    if foreground_window() != target.hwnd:
        return "focus_lost"
    title = ctypes.create_unicode_buffer(len(target.title) + 3)
    hwnd = ctypes.c_void_p(target.hwnd)
    if target.pid:
        pid = wintypes.DWORD()
        api.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value != target.pid or api.IsIconic(hwnd):
            return "window_changed"
    info = _GuiThreadInfo()
    info.size = ctypes.sizeof(info)
    if not api.GetGUIThreadInfo(0, ctypes.byref(info)):
        return "focus_unknown"
    fault = _focus_fault(api, target.hwnd, info)
    if fault:
        return fault
    if gameplay_only and (info.focus != target.hwnd or info.caret or api.GetAsyncKeyState(0x0D) & 0x8000):
        return "text_input"
    rect, origin = wintypes.RECT(), wintypes.POINT()
    if (not api.GetWindowTextW(hwnd, title, len(title)) or title.value != target.title
            or not api.GetClientRect(hwnd, ctypes.byref(rect))
            or not api.ClientToScreen(hwnd, ctypes.byref(origin))
            or target.region != (origin.x, origin.y, origin.x + rect.right, origin.y + rect.bottom)):
        return "window_changed"
    return None


def _identity(kind, allow_high):
    rid = controller_rid()
    require_input_level(rid, kind, allow_high=allow_high)
    import simulate_keyboard
    import simulate_mouse

    return {"pid": os.getpid(), "integrity_rid": rid, "python": sys.version.split()[0],
            "keyboard_backend": "simulate_keyboard", "keyboard_version": simulate_keyboard.__version__,
            "mouse_backend": "simulate_mouse", "mouse_version": simulate_mouse.__version__}


def _input_loop(pipe, target: WindowInfo | None, lease_ms: int, kind: str, keys, points,
                allow_high=False):
    try:
        identity = _identity(kind, allow_high)
    except (OSError, ImportError) as exc:
        pipe.send((False, str(exc)))
        return
    if target is None:  # Preflight never opens an input backend.
        pipe.send((True, identity))
        return
    enable_per_monitor_dpi_awareness()
    fault = None

    def permitted():
        nonlocal fault
        fault = fault or (check_window(target, gameplay_only=True) if kind == "maplestory_n_window"
                          else check_window(target))
        return fault is None

    if not permitted():
        pipe.send((False, fault))
        return
    try:
        service = Win32SendInputService(
            SystemClock(), target_hwnd=target.hwnd, environment_kind=kind,
            live_input=True, lease_duration_ms=lease_ms, window_check=permitted, allow_high=allow_high,
        )
    except (OSError, InputRejectedError) as exc:
        pipe.send((False, str(exc)))
        return
    operations = {
        "lease": service.grant_or_renew_lease, "check": service.check_lease_expiry,
        "finish_lease": service.finish_lease,
        "revoke": service.revoke_lease, "release_all": service.release_owned_controls,
        "release": service.release, "press": service.press, "move": service.move_cursor,
        "held": lambda: service.held_controls, "events": lambda: service.events,
    }
    orderly = False
    try:
        pipe.send((True, identity))
        while True:
            op, args, kwargs = pipe.recv()
            if op == "close":
                orderly = True
                return
            try:
                if op not in operations:
                    raise InputRejectedError("unsupported_input_operation")
                if op == "lease" and kwargs["observation"].is_duplicate_frame:
                    raise InputRejectedError("duplicate_observation")
                if op == "press" and not (
                    (kwargs["kind"] == "key" and args[0] in keys)
                    or (kwargs["kind"] == "mouse_button" and args[0] == "mouse_left" and points)
                ):
                    raise InputRejectedError("control_not_allowed")
                if op == "move" and args not in points:
                    raise InputRejectedError("point_not_allowed")
                result = operations[op](*args, **kwargs)
            except InputRejectedError as exc:
                pipe.send((False, fault or str(exc)))
            else:
                pipe.send((True, result))
    except (EOFError, BrokenPipeError, OSError):
        pass
    finally:
        # Includes controller death. Never wait for parent I/O before release.
        try:
            report = service.close()
            if orderly:
                pipe.send((True, report))
        except OSError:
            pass
        finally:
            pipe.close()


def _receive(pipe, timeout):
    try:
        if not pipe.poll(timeout):
            pipe.close()
            raise InputRejectedError("input_process_timeout")
        ok, result = pipe.recv()
    except (OSError, EOFError) as exc:
        pipe.close()
        raise InputRejectedError("input_process_disconnected") from exc
    if not ok:
        raise InputRejectedError(result)
    return result


def _start_worker(target, lease_ms, kind, keys, points, allow_high=False):
    ctx = get_context("spawn")
    pipe, child = ctx.Pipe()
    process = ctx.Process(name="windows-input", target=_input_loop,
                          args=(child, target, lease_ms, kind, keys, points, allow_high))
    try:
        process.start()
    except BaseException:
        pipe.close()
        raise
    finally:
        child.close()
    try:
        identity = _receive(pipe, 10)
        if identity["pid"] != process.pid:
            raise InputRejectedError("unexpected_input_process")
        require_input_level(identity["integrity_rid"], kind, allow_high=allow_high)
        return pipe, process, identity
    except BaseException:
        pipe.close()
        process.join(timeout=2)
        raise


def preflight_input():
    """Run the actual worker startup without targeting a window or emitting input."""
    pipe, process, identity = _start_worker(None, 0, "sandbox", (), ())
    pipe.close()
    process.join(timeout=2)
    if process.exitcode != 0:
        raise InputRejectedError("input_preflight_exit_failed")
    return identity


class TaskInput:
    """Synchronous InputBackend proxy. No queue of future actions or frames."""

    def __init__(self, target: WindowInfo, lease_ms: int, *, environment_kind: str, live_input: bool,
                 keys: frozenset[str], points: frozenset[tuple[int, int]], allow_high: bool = False,
                 approved_keys: frozenset[str] = frozenset()):
        if live_input is not True:
            raise PermissionError("Explicit authorization required")
        if environment_kind == "maplestory_n_window":
            from .maple_scene import MapleScene
            from .win32_input import WIN32_VK_MAP
            permitted = approved_keys & (WIN32_VK_MAP.keys() - {"enter", "esc", "alt", "shift"})
            if (target.title != "MapleStory N" or not keys <= permitted
                    or not points <= {MapleScene(target).click}):
                raise PermissionError("Out of scope for the foreground task")
        elif (environment_kind not in ("single_player", "sandbox") or not target.title
              or "maplestory" in target.title.casefold().replace(" ", "") or "冒险岛" in target.title):
            raise PermissionError("Unsupported target window")
        left, top, right, bottom = target.region
        if any(not (left <= x < right and top <= y < bottom) for x, y in points):
            raise ValueError("Click outside bound client area")
        self._lock = threading.Lock()
        self.close_report = None
        self._pipe, self._process, self.identity = _start_worker(
            target, lease_ms, environment_kind, keys, points, allow_high)

    def _call(self, name, *args, **kwargs):
        with self._lock:
            try:
                self._pipe.send((name, args, kwargs))
            except (OSError, EOFError) as exc:
                self._pipe.close()
                raise InputRejectedError("input_process_disconnected") from exc
            return _receive(self._pipe, 0.5)

    def grant_or_renew_lease(self, **kwargs):
        # Keep only freshness, identity and capture health. No player state crosses the pipe.
        kwargs["observation"] = replace(kwargs["observation"], player_state={}, scene_id=None,
                                        unknown_fields=(), frame_ref="input_check")
        return self._call("lease", **kwargs)

    def check_lease_expiry(self):
        return self._call("check")

    def finish_lease(self, **kwargs):
        return self._call("finish_lease", **kwargs)

    def revoke_lease(self, new_guard_epoch):
        return self._call("revoke", new_guard_epoch)

    def press(self, control_id, **kwargs):
        return self._call("press", control_id, **kwargs)

    def release(self, control_id, **kwargs):
        return self._call("release", control_id, **kwargs)

    def move_cursor(self, x, y, **kwargs):
        return self._call("move", x, y, **kwargs)

    def release_owned_controls(self, reason="guard_stop"):
        return self._call("release_all", reason)

    @property
    def held_controls(self):
        return self._call("held")

    @property
    def events(self):
        return self._call("events")

    def close(self):
        with self._lock:
            try:
                if not self._pipe.closed:
                    self._pipe.send(("close", (), {}))
                    self.close_report = _receive(self._pipe, 1)
            except (EOFError, OSError, InputRejectedError):
                self.close_report = None
            finally:
                self._pipe.close()
                self._process.join(timeout=2)
            return self.close_report
