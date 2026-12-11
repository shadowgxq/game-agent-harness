"""Pure-vision frame capture sources: lawful offline replay & Windows OS Desktop Duplication."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import itertools
from pathlib import Path
import sys
from typing import Optional, Protocol, Sequence, runtime_checkable

from game_agent_harness.clock import Clock
from game_agent_harness.config import ALLOWED_CAPTURE_BACKENDS


class CaptureError(RuntimeError):
    """Raised when a capture backend is unavailable, disallowed, or unhealthy."""


@dataclass(frozen=True)
class CapturedFrame:
    """Single pure-vision frame with original monotonic capture timestamp (never re-stamped)."""

    frame_id: str
    frame_ref: str
    captured_mono_ms: int
    width: int
    height: int
    backend: str
    is_duplicate_frame: bool = False
    backend_healthy: bool = True
    content_sha256: Optional[str] = None
    raw_bytes: Optional[bytes] = None


@runtime_checkable
class FrameSource(Protocol):
    """Pure-vision frame source returning CapturedFrame with original timestamps."""

    def next_frame(self) -> Optional[CapturedFrame]: ...


@dataclass(frozen=True)
class OfflineFrameEntry:
    """Single entry in a lawful offline recording sequence."""

    frame_ref: str
    pts_ms: int
    width: int = 1280
    height: int = 720
    backend_healthy: bool = True


class OfflineFrameSource:
    """Deterministic frame source for lawful offline recordings and test fixtures.

    Preserves original capture timestamps (pts_ms + origin_mono_ms); duplicate content
    frames retain the original captured_mono_ms rather than being re-stamped as fresh.
    """

    def __init__(
        self,
        entries: Sequence[OfflineFrameEntry],
        *,
        root_dir: Optional[Path] = None,
        origin_mono_ms: int = 0,
        backend: str = "offline_video",
    ) -> None:
        if backend not in ALLOWED_CAPTURE_BACKENDS:
            raise CaptureError(f"Disallowed capture backend: {backend!r}")
        self._entries = tuple(entries)
        self._root_dir = root_dir
        self._origin_mono_ms = int(origin_mono_ms)
        self._backend = backend
        self._index = 0
        self._last_hash: Optional[str] = None
        self._last_fresh_mono_ms: Optional[int] = None
        self._counter = itertools.count(1)

    def next_frame(self) -> Optional[CapturedFrame]:
        if self._index >= len(self._entries):
            return None
        entry = self._entries[self._index]
        self._index += 1

        raw_bytes: Optional[bytes] = None
        content_hash: Optional[str] = None
        if self._root_dir is not None:
            p = self._root_dir / entry.frame_ref
            if p.is_file():
                raw_bytes = p.read_bytes()
                content_hash = hashlib.sha256(raw_bytes).hexdigest()

        candidate_mono = self._origin_mono_ms + entry.pts_ms
        is_dup = content_hash is not None and content_hash == self._last_hash
        if is_dup and self._last_fresh_mono_ms is not None:
            # Never re-stamp a repeated frame as fresh!
            captured_mono = self._last_fresh_mono_ms
        else:
            captured_mono = candidate_mono
            self._last_hash = content_hash
            self._last_fresh_mono_ms = candidate_mono

        return CapturedFrame(
            frame_id=f"frame_{next(self._counter)}",
            frame_ref=entry.frame_ref,
            captured_mono_ms=captured_mono,
            width=entry.width,
            height=entry.height,
            backend=self._backend,
            is_duplicate_frame=is_dup,
            backend_healthy=entry.backend_healthy,
            content_sha256=content_hash,
            raw_bytes=raw_bytes,
        )


class WindowsDesktopCaptureSource:
    """Reviewed non-injecting Windows OS screen capture adapter (DXcam / WGC).

    Strictly refuses non-Windows hosts or unreviewed backends. Preserves original
    capture timestamps when duplicate frames occur.
    """

    def __init__(
        self,
        clock: Clock,
        *,
        backend: str = "dxcam_desktop_duplication",
        client_size: tuple[int, int] = (1280, 720),
        video_mode: bool = False,
        camera_factory: Optional[object] = None,
    ) -> None:
        if backend not in ("dxcam_desktop_duplication", "windows_graphics_capture"):
            raise CaptureError(
                f"WindowsDesktopCaptureSource only supports reviewed OS capture backends, got {backend!r}"
            )
        self._clock = clock
        self._backend = backend
        self._client_size = client_size
        self._video_mode = bool(video_mode)
        self._counter = itertools.count(1)
        self._last_hash: Optional[str] = None
        self._last_fresh_mono_ms: Optional[int] = None

        if camera_factory is not None:
            self._camera = camera_factory()  # type: ignore[operator]
        else:
            if sys.platform != "win32":
                raise CaptureError(
                    "WindowsDesktopCaptureSource requires Windows (win32); use OfflineFrameSource on macOS/Linux"
                )
            try:
                import dxcam  # type: ignore[import-not-found]
            except ImportError as exc:
                raise CaptureError("dxcam is not installed in the Windows environment") from exc
            self._camera = dxcam.create()

    def next_frame(self) -> Optional[CapturedFrame]:
        now = self._clock.now_mono_ms()
        frame = self._camera.grab()
        if frame is None:
            return CapturedFrame(
                frame_id=f"win_frame_{next(self._counter)}",
                frame_ref="memory://empty",
                captured_mono_ms=self._last_fresh_mono_ms if self._last_fresh_mono_ms is not None else now,
                width=self._client_size[0],
                height=self._client_size[1],
                backend=self._backend,
                is_duplicate_frame=True,
                backend_healthy=False,
            )

        raw = frame.tobytes() if hasattr(frame, "tobytes") else bytes(frame)
        digest = hashlib.sha256(raw).hexdigest()
        is_dup = digest == self._last_hash
        if is_dup and self._last_fresh_mono_ms is not None:
            captured_mono = self._last_fresh_mono_ms
        else:
            captured_mono = now
            self._last_hash = digest
            self._last_fresh_mono_ms = now

        return CapturedFrame(
            frame_id=f"win_frame_{next(self._counter)}",
            frame_ref=f"os_screen://{self._backend}/{now}",
            captured_mono_ms=captured_mono,
            width=self._client_size[0],
            height=self._client_size[1],
            backend=self._backend,
            is_duplicate_frame=is_dup,
            backend_healthy=True,
            content_sha256=digest,
            raw_bytes=raw,
        )
