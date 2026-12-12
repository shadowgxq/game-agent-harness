"""Budget reservation and rolling-hour rate limiter (FR-10)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import itertools
from typing import Optional

from game_agent_harness.clock import Clock


class BudgetExceededError(RuntimeError):
    """Raised when a session USD cap or rolling-hour call cap would be exceeded."""


@dataclass
class BudgetReservation:
    """Active or settled cost reservation for a single cloud Manager call."""

    reservation_id: str
    created_mono_ms: int
    reserved_usd: float
    settled_usd: Optional[float] = None
    status: str = "reserved"  # "reserved", "settled", "timed_out_retained", "cancelled_before_send"


class BudgetTracker:
    """Tracks cloud Manager calls with pre-call reservation and timeout-not-free policy."""

    ROLLING_HOUR_MS = 3_600_000

    def __init__(
        self,
        clock: Clock,
        *,
        max_session_usd: float = 2.0,
        max_calls_rolling_hour: int = 120,
    ) -> None:
        if max_session_usd < 0:
            raise ValueError("max_session_usd must be >= 0")
        if max_calls_rolling_hour < 0:
            raise ValueError("max_calls_rolling_hour must be >= 0")
        self._clock = clock
        self._max_session_usd = float(max_session_usd)
        self._max_calls_rolling_hour = int(max_calls_rolling_hour)
        self._call_timestamps: deque[int] = deque()
        self._reservations: dict[str, BudgetReservation] = {}
        self._counter = itertools.count(1)

    def _prune_old_calls(self, now_mono_ms: int) -> None:
        cutoff = now_mono_ms - self.ROLLING_HOUR_MS
        while self._call_timestamps and self._call_timestamps[0] <= cutoff:
            self._call_timestamps.popleft()

    @property
    def committed_usd(self) -> float:
        """Total USD committed (active reservations + settled + timeout-retained)."""
        total = 0.0
        for res in self._reservations.values():
            if res.status == "cancelled_before_send":
                continue
            total += res.settled_usd if res.settled_usd is not None else res.reserved_usd
        return total

    def calls_in_rolling_hour(self) -> int:
        now = self._clock.now_mono_ms()
        self._prune_old_calls(now)
        return len(self._call_timestamps)

    def reserve(self, estimated_usd: float) -> BudgetReservation:
        """Reserve budget before sending a cloud request; blocks when cap is reached."""
        if estimated_usd < 0:
            raise ValueError("estimated_usd must be >= 0")
        now = self._clock.now_mono_ms()
        self._prune_old_calls(now)

        if len(self._call_timestamps) >= self._max_calls_rolling_hour:
            raise BudgetExceededError(
                f"Rolling-hour call limit reached ({self._max_calls_rolling_hour})"
            )
        if self.committed_usd + estimated_usd > self._max_session_usd + 1e-12:
            raise BudgetExceededError(
                f"Session USD limit exceeded: committed={self.committed_usd:.4f} + "
                f"estimated={estimated_usd:.4f} > max={self._max_session_usd:.4f}"
            )

        res = BudgetReservation(
            reservation_id=f"bres_{next(self._counter)}",
            created_mono_ms=now,
            reserved_usd=float(estimated_usd),
        )
        self._reservations[res.reservation_id] = res
        self._call_timestamps.append(now)
        return res

    def settle(self, reservation_id: str, actual_usd: float) -> BudgetReservation:
        """Reconcile a reservation with actual billed usage."""
        if actual_usd < 0:
            raise ValueError("actual_usd must be >= 0")
        res = self._reservations[reservation_id]
        res.settled_usd = float(actual_usd)
        res.status = "settled"
        return res

    def settle_timeout_or_unknown(self, reservation_id: str) -> BudgetReservation:
        """FR-10: Timed-out or unknown-billing calls are NOT treated as free."""
        res = self._reservations[reservation_id]
        res.settled_usd = res.reserved_usd
        res.status = "timed_out_retained"
        return res
