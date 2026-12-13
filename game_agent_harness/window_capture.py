"""Follow one foreground window in read-only DXGI sessions."""
from __future__ import annotations

import time

from .capture import CaptureError, WindowsDesktopCaptureSource
from .window_locator import foreground_window, list_visible_windows, resolve_window


class WindowCapture:
    """Discard the crop and buffered frames whenever focus or geometry changes."""

    def __init__(self, target, clock, fps, *, windows=list_visible_windows, focus=foreground_window,
                 factory=WindowsDesktopCaptureSource, now=time.monotonic):
        self.target, self.clock, self.fps = target, clock, fps
        self.windows, self.focus, self.factory, self.now = windows, focus, factory, now
        self.source = None
        self.generation = 0
        self.state = "waiting"
        self.waiting_since = now()
        self.retry_at = 0
        self.error = ""

    def close(self):
        if self.source is not None:
            source, self.source = self.source, None
            source.close()

    def restart(self):
        self._wait("waiting_frame")
        self.retry_at = self.now() + 0.5

    def _wait(self, reason):
        self.close()
        self.state = reason

    def _current(self):
        window = resolve_window(self.windows(), self.target, reconnect=True)
        if window is None:
            self._wait("window_missing")
        elif window.minimized:
            self._wait("minimized")
        elif self.focus() != window.hwnd:
            self._wait("waiting_focus")
        elif min(window.region[:2]) < 0:
            self._wait("outside_display")
        else:
            return window
        return None

    def poll(self):
        window = self._current()
        if window is None:
            return None
        if window != self.target:
            self._wait("window_changed")
            self.target = window
        if self.now() < self.retry_at:
            return None
        try:
            if self.source is None:
                self.source = self.factory(self.clock, region=window.region, target_fps=self.fps)
                self.generation += 1
                self.state = "waiting_frame"
            frame = self.source.next_frame()
        except CaptureError as exc:
            self.error = str(exc)
            self.retry_at = self.now() + 1
            self._wait("capture_error")
            return None
        if frame is None or frame.is_duplicate_frame:
            return None
        current = self._current()
        if current is None:
            return None
        if current != window or (frame.width, frame.height) != (window.width, window.height):
            self._wait("window_changed")
            return None
        self.waiting_since = self.now()
        self.state, self.error = "connected", ""
        return frame
