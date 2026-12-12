"""Monotonic clock abstraction and Asia/Shanghai display formatting."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Optional, Protocol, runtime_checkable
from zoneinfo import ZoneInfo

DISPLAY_TIMEZONE_NAME = "Asia/Shanghai"
DISPLAY_TIMEZONE = ZoneInfo(DISPLAY_TIMEZONE_NAME)


@runtime_checkable
class Clock(Protocol):
    """Monotonic millisecond clock used by Runtime, RiskGuard, and simulations."""

    def now_mono_ms(self) -> int:
        """Return current monotonic timestamp in integer milliseconds."""
        ...

    def format_display_time(self, epoch_s: Optional[float] = None) -> str:
        """Return ISO-8601 display time in Asia/Shanghai timezone."""
        ...


class SystemClock:
    """Real OS monotonic clock with Asia/Shanghai display formatting."""

    def now_mono_ms(self) -> int:
        return time.monotonic_ns() // 1_000_000

    def format_display_time(self, epoch_s: Optional[float] = None) -> str:
        if epoch_s is None:
            dt = datetime.now(tz=DISPLAY_TIMEZONE)
        else:
            dt = datetime.fromtimestamp(epoch_s, tz=timezone.utc).astimezone(DISPLAY_TIMEZONE)
        return dt.isoformat(timespec="milliseconds")


class FakeClock:
    """Deterministic monotonic clock for unit tests and offline simulations."""

    def __init__(
        self,
        start_mono_ms: int = 0,
        start_epoch_s: float = 1_765_424_400.0,  # 2025-12-11T11:40:00+08:00
    ) -> None:
        if start_mono_ms < 0:
            raise ValueError("start_mono_ms must be >= 0")
        self._mono_ms = int(start_mono_ms)
        self._start_mono_ms = int(start_mono_ms)
        self._start_epoch_s = float(start_epoch_s)

    def now_mono_ms(self) -> int:
        return self._mono_ms

    def advance(self, delta_ms: int) -> int:
        """Advance monotonic time by a non-negative delta in milliseconds."""
        if not isinstance(delta_ms, int) or isinstance(delta_ms, bool):
            raise TypeError("delta_ms must be an integer")
        if delta_ms < 0:
            raise ValueError(f"Cannot move monotonic clock backwards by {delta_ms}ms")
        self._mono_ms += delta_ms
        return self._mono_ms

    def set_mono_ms(self, target_mono_ms: int) -> int:
        """Set monotonic time to a value >= current monotonic time."""
        if not isinstance(target_mono_ms, int) or isinstance(target_mono_ms, bool):
            raise TypeError("target_mono_ms must be an integer")
        if target_mono_ms < self._mono_ms:
            raise ValueError(
                f"Cannot set monotonic clock backwards ({target_mono_ms} < {self._mono_ms})"
            )
        self._mono_ms = target_mono_ms
        return self._mono_ms

    def format_display_time(self, epoch_s: Optional[float] = None) -> str:
        if epoch_s is None:
            elapsed_s = (self._mono_ms - self._start_mono_ms) / 1000.0
            effective_epoch_s = self._start_epoch_s + elapsed_s
        else:
            effective_epoch_s = epoch_s
        dt = datetime.fromtimestamp(effective_epoch_s, tz=timezone.utc).astimezone(
            DISPLAY_TIMEZONE
        )
        return dt.isoformat(timespec="milliseconds")
