"""Pure-vision frame capture sources: lawful offline replay & Windows OS Desktop Duplication."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import itertools
import math
from pathlib import Path
import sys
import threading
import time
from typing import Callable, Optional, Protocol, Sequence, runtime_checkable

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
    is_duplicate_frame: bool = False
    expected_sha256: Optional[str] = None


class OfflineFrameSource:
    """Deterministic frame source for lawful offline recordings and test fixtures.

    Preserves source PTS; only an explicitly repeated capture retains the prior
    capture time. Two separately recorded frames can have identical pixels.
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
        if entry.expected_sha256 is not None and content_hash != entry.expected_sha256:
            raise CaptureError("Offline frame disappeared or changed after index verification (SHA256)")

        candidate_mono = self._origin_mono_ms + entry.pts_ms
        is_dup = entry.is_duplicate_frame
        if is_dup and (self._last_fresh_mono_ms is None or content_hash != self._last_hash):
            raise CaptureError("Repeated offline capture has no matching preceding frame")
        if self._last_fresh_mono_ms is not None and candidate_mono < self._last_fresh_mono_ms:
            raise CaptureError("Offline capture timestamp went backwards")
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
    """Read-only DXGI adapter. Polling never waits for the next desktop update.

    DXcam pairs frames with QPC timestamps. The reader thread translates those
    into the SystemClock domain; polls never assign a new time to cached pixels.
    """

    def __init__(
        self,
        clock: Clock,
        *,
        backend: str = "dxcam_desktop_duplication",
        region: Optional[tuple[int, int, int, int]] = None,
        device_index: int = 0,
        output_index: int = 0,
        target_fps: int = 20,
        camera_factory: Optional[Callable[[], object]] = None,
        frame_transform: Optional[Callable] = None,
        uncompressed: bool = False,
    ) -> None:
        from game_agent_harness.clock import SystemClock

        if backend != "dxcam_desktop_duplication":
            raise CaptureError(f"Capture backend not implemented: {backend!r}")
        if camera_factory is None:
            if sys.platform != "win32":
                raise CaptureError("WindowsDesktopCaptureSource requires Windows")
            if not isinstance(clock, SystemClock):
                raise CaptureError("DXGI timestamps require SystemClock")
            import dxcam

            camera_factory = lambda: dxcam.create(
                device_idx=device_index, output_idx=output_index, output_color="BGR", backend="dxgi"
            )
        self._clock = clock
        self._backend = backend
        self._frame_transform = frame_transform
        self._uncompressed = uncompressed
        self._latest: Optional[CapturedFrame] = None
        self._last_polled: Optional[str] = None
        self._failure: Optional[str] = None
        self._lock = threading.Lock()
        self._closing = threading.Event()
        try:
            self._camera = camera_factory()
            self._camera.start(region=region, target_fps=target_fps, video_mode=False)
        except Exception as exc:
            if hasattr(self, "_camera"):
                self._camera.release()
            raise CaptureError(f"DXGI initialization failed ({type(exc).__name__}: {exc})") from exc
        self._reader = threading.Thread(target=self._read_frames, daemon=True, name="dxgi-frame-reader")
        self._reader.start()

    def _read_frames(self) -> None:
        import cv2

        previous_ts = 0.0
        counter = itertools.count(1)
        try:
            while not self._closing.is_set():
                result = self._camera.get_latest_frame(with_timestamp=True)
                if result is None:
                    if not self._closing.is_set():
                        raise CaptureError("DXGI capture stopped")
                    break
                frame, timestamp_s = result
                now_qpc_s = time.perf_counter()
                now_mono_ms = self._clock.now_mono_ms()
                if not math.isfinite(timestamp_s) or not 0 < timestamp_s <= now_qpc_s:
                    raise CaptureError("Invalid DXGI timestamp")
                if timestamp_s < previous_ts:
                    raise CaptureError("DXGI timestamp went backwards")
                if timestamp_s == previous_ts:
                    continue
                previous_ts = timestamp_s
                # Monotonic and perf_counter can have distinct origins on Python 3.11.
                captured_ms = math.floor(now_mono_ms - (now_qpc_s - timestamp_s) * 1000)
                if captured_ms < 0:
                    raise CaptureError("DXGI timestamp outside the current clock domain")
                if self._frame_transform is not None:
                    frame = self._frame_transform(frame)
                height, width = frame.shape[:2]
                # A local lossless BMP avoids spending the input freshness window
                # compressing and then decompressing the very same pixels.
                if self._uncompressed:
                    ok, encoded = cv2.imencode(".bmp", frame)
                else:
                    ok, encoded = cv2.imencode(".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                if not ok:
                    raise CaptureError("DXGI frame could not be encoded")
                raw = encoded.tobytes()
                frame_id = f"win_frame_{next(counter)}"
                with self._lock:
                    self._latest = CapturedFrame(
                        frame_id, f"os_screen://{self._backend}/{frame_id}", captured_ms,
                        width, height, self._backend,
                        content_sha256=hashlib.sha256(raw).hexdigest(), raw_bytes=raw,
                    )
        except Exception as exc:
            with self._lock:
                self._failure = f"{type(exc).__name__}: {exc}"

    def next_frame(self) -> Optional[CapturedFrame]:
        from dataclasses import replace

        with self._lock:
            if self._failure is not None:
                raise CaptureError(self._failure)
            frame = self._latest
            if frame is None or self._closing.is_set():
                return None
            duplicate = frame.frame_id == self._last_polled
            self._last_polled = frame.frame_id
            return replace(frame, is_duplicate_frame=duplicate) if duplicate else frame

    def close(self) -> None:
        if not self._closing.is_set():
            self._closing.set()
            self._camera.release()
            self._reader.join(timeout=1.0)

    def __enter__(self) -> WindowsDesktopCaptureSource:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
