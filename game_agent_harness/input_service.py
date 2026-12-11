"""Independent input service protocol, lease ledger, and FakeInputService."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
import math
from typing import Any, Optional, Protocol, runtime_checkable

from game_agent_harness.clock import Clock
from game_agent_harness.contracts import Observation, ReleaseStatus


class InputRejectedError(RuntimeError):
    """Raised when an ordinary input request fails lease, epoch, focus, safety limit, or deadline checks."""


@dataclass(frozen=True)
class InputSafetyLimits:
    """Deterministic runaway-loop & physical sanity limits enforced by the input service.

    Only gates ordinary press/move requests; NEVER blocks safety release or keyup.
    """

    max_presses_per_min_per_key: int = 180
    max_total_presses_per_min: int = 360
    min_key_repeat_interval_ms: int = 20
    max_cursor_speed_px_per_ms: Optional[float] = 15.0
    enabled: bool = True

    def __post_init__(self) -> None:
        if self.max_presses_per_min_per_key <= 0:
            raise ValueError("max_presses_per_min_per_key must be > 0")
        if self.max_total_presses_per_min <= 0:
            raise ValueError("max_total_presses_per_min must be > 0")
        if self.min_key_repeat_interval_ms < 0:
            raise ValueError("min_key_repeat_interval_ms must be >= 0")
        if self.max_cursor_speed_px_per_ms is not None and self.max_cursor_speed_px_per_ms <= 0:
            raise ValueError("max_cursor_speed_px_per_ms must be > 0 or None")


class InputSafetyEnforcer:
    """Rolling-window rate limiter and cursor speed sanity checker for input backends."""

    WINDOW_MS = 60_000

    def __init__(self, limits: Optional[InputSafetyLimits] = None) -> None:
        self._limits = limits or InputSafetyLimits()
        self._global_presses: deque[int] = deque()
        self._per_key_presses: dict[str, deque[int]] = defaultdict(deque)
        self._last_key_press_ms: dict[str, int] = {}
        self._last_cursor: Optional[tuple[float, float, int]] = None

    @property
    def limits(self) -> InputSafetyLimits:
        return self._limits

    def _prune(self, queue: deque[int], now_mono_ms: int) -> None:
        cutoff = now_mono_ms - self.WINDOW_MS
        while queue and queue[0] <= cutoff:
            queue.popleft()

    def check_and_record_press(self, control_id: str, now_mono_ms: int) -> Optional[str]:
        """Return rejection reason if a press violates safety limits; otherwise record and return None."""
        if not self._limits.enabled:
            return None

        last_ms = self._last_key_press_ms.get(control_id)
        if last_ms is not None and (now_mono_ms - last_ms) < self._limits.min_key_repeat_interval_ms:
            return (
                f"min_repeat_interval:{control_id} "
                f"({now_mono_ms - last_ms}ms < {self._limits.min_key_repeat_interval_ms}ms)"
            )

        key_q = self._per_key_presses[control_id]
        self._prune(key_q, now_mono_ms)
        if len(key_q) >= self._limits.max_presses_per_min_per_key:
            return (
                f"rate_limit_per_key:{control_id} "
                f"({len(key_q)}/{self._limits.max_presses_per_min_per_key} per 60s)"
            )

        self._prune(self._global_presses, now_mono_ms)
        if len(self._global_presses) >= self._limits.max_total_presses_per_min:
            return (
                f"rate_limit_global "
                f"({len(self._global_presses)}/{self._limits.max_total_presses_per_min} per 60s)"
            )

        key_q.append(now_mono_ms)
        self._global_presses.append(now_mono_ms)
        self._last_key_press_ms[control_id] = now_mono_ms
        return None

    def check_and_record_cursor_move(self, x: float, y: float, now_mono_ms: int) -> Optional[str]:
        """Return rejection reason if cursor jump exceeds max_cursor_speed_px_per_ms."""
        if not self._limits.enabled or self._limits.max_cursor_speed_px_per_ms is None:
            self._last_cursor = (float(x), float(y), now_mono_ms)
            return None

        if self._last_cursor is not None:
            prev_x, prev_y, prev_ms = self._last_cursor
            dist = math.hypot(x - prev_x, y - prev_y)
            dt_ms = now_mono_ms - prev_ms
            if dist > 0.0:
                if dt_ms <= 0:
                    return f"cursor_speed_exceeded:instant_jump({dist:.2f}px in 0ms)"
                speed = dist / float(dt_ms)
                if speed > self._limits.max_cursor_speed_px_per_ms:
                    return (
                        f"cursor_speed_exceeded:"
                        f"{speed:.2f}px/ms > {self._limits.max_cursor_speed_px_per_ms:.2f}px/ms"
                    )

        self._last_cursor = (float(x), float(y), now_mono_ms)
        return None


@dataclass(frozen=True)
class HeldControl:
    """Active key or mouse button owned by this harness."""

    control_id: str
    kind: str  # "key" or "mouse_button"
    press_id: str
    session_id: str
    guard_epoch: int
    acquired_mono_ms: int
    expires_mono_ms: int


@dataclass
class InputLease:
    """Short-lived input lease checked independently of model/runtime state."""

    session_id: str
    guard_epoch: int
    granted_mono_ms: int
    expires_mono_ms: int
    observation_id: str
    observation_captured_mono_ms: int
    revoked: bool = False

    def is_active(self, now_mono_ms: int) -> bool:
        return not self.revoked and now_mono_ms < self.expires_mono_ms


@dataclass(frozen=True)
class ReleaseReport:
    """Separates OS/input API acceptance, held ledger state, and visible evidence."""

    reason: str
    requested_controls: tuple[str, ...]
    api_accepted_controls: tuple[str, ...]
    failed_controls: tuple[str, ...]
    remaining_ledger_controls: tuple[str, ...]
    status: ReleaseStatus
    completed_mono_ms: int
    visible_evidence: Optional[str] = None


@dataclass(frozen=True)
class InputEventRecord:
    """Immutable audit record of every input service action."""

    mono_ms: int
    event_type: str
    control_id: Optional[str] = None
    press_id: Optional[str] = None
    guard_epoch: Optional[int] = None
    accepted: bool = True
    reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class InputBackend(Protocol):
    """Pluggable input backend interface (FakeInput now; Win32 SendInput later)."""

    def grant_or_renew_lease(
        self,
        *,
        session_id: str,
        guard_epoch: int,
        observation: Observation,
        max_observation_age_ms: int,
    ) -> InputLease: ...

    def revoke_lease(self, new_guard_epoch: int) -> None: ...

    def press(
        self,
        control_id: str,
        *,
        kind: str,
        press_id: str,
        session_id: str,
        guard_epoch: int,
        expires_mono_ms: int,
    ) -> None: ...

    def release(
        self,
        control_id: str,
        *,
        press_id: str,
        session_id: str,
        guard_epoch: int,
    ) -> None: ...

    def move_cursor(
        self,
        x: float,
        y: float,
        *,
        session_id: str,
        guard_epoch: int,
        expires_mono_ms: int,
    ) -> None: ...

    def release_owned_controls(self, reason: str = "guard_stop") -> ReleaseReport: ...

    def check_lease_expiry(self) -> Optional[ReleaseReport]: ...

    @property
    def held_controls(self) -> dict[str, HeldControl]: ...


class FakeInputService:
    """In-memory independent input service for offline testing and simulations.

    Never touches OS devices. Enforces focus, lease expiry, guard_epoch,
    press_id matching, and supports fault injection for RiskGuard verification.
    """

    def __init__(
        self,
        clock: Clock,
        *,
        lease_duration_ms: int = 150,
        window_focused: bool = True,
        safety_limits: Optional[InputSafetyLimits] = None,
    ) -> None:
        if lease_duration_ms <= 0:
            raise ValueError("lease_duration_ms must be > 0")
        self._clock = clock
        self._lease_duration_ms = lease_duration_ms
        self._window_focused = window_focused
        self._safety = InputSafetyEnforcer(safety_limits)
        self._min_valid_guard_epoch = 0
        self._active_lease: Optional[InputLease] = None
        self._held: dict[str, HeldControl] = {}
        self._cursor: tuple[float, float] = (0.0, 0.0)
        self._events: list[InputEventRecord] = []

        # Fault-injection controls for RiskGuard verification matrix
        self.inject_partial_release_failure: set[str] = set()
        self.inject_release_unknown: bool = False

    @property
    def window_focused(self) -> bool:
        return self._window_focused

    @window_focused.setter
    def window_focused(self, value: bool) -> None:
        self._window_focused = bool(value)

    @property
    def active_lease(self) -> Optional[InputLease]:
        return self._active_lease

    @property
    def held_controls(self) -> dict[str, HeldControl]:
        return dict(self._held)

    @property
    def cursor_pos(self) -> tuple[float, float]:
        return self._cursor

    @property
    def events(self) -> tuple[InputEventRecord, ...]:
        return tuple(self._events)

    def _record(
        self,
        event_type: str,
        *,
        control_id: Optional[str] = None,
        press_id: Optional[str] = None,
        guard_epoch: Optional[int] = None,
        accepted: bool = True,
        reason: str = "",
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        self._events.append(
            InputEventRecord(
                mono_ms=self._clock.now_mono_ms(),
                event_type=event_type,
                control_id=control_id,
                press_id=press_id,
                guard_epoch=guard_epoch,
                accepted=accepted,
                reason=reason,
                details=dict(details or {}),
            )
        )

    def grant_or_renew_lease(
        self,
        *,
        session_id: str,
        guard_epoch: int,
        observation: Observation,
        max_observation_age_ms: int,
    ) -> InputLease:
        now = self._clock.now_mono_ms()
        if not self._window_focused:
            self._record("lease_grant", guard_epoch=guard_epoch, accepted=False, reason="focus_lost")
            raise InputRejectedError("Cannot grant/renew input lease: target window not focused")
        if guard_epoch < self._min_valid_guard_epoch:
            self._record("lease_grant", guard_epoch=guard_epoch, accepted=False, reason="stale_guard_epoch")
            raise InputRejectedError(
                f"Stale guard_epoch {guard_epoch} < {self._min_valid_guard_epoch}"
            )
        if not observation.capture_backend_healthy:
            self._record("lease_grant", guard_epoch=guard_epoch, accepted=False, reason="capture_unhealthy")
            raise InputRejectedError("Cannot grant/renew lease: capture backend unhealthy")
        obs_age = observation.age_ms(now)
        if obs_age > max_observation_age_ms:
            self._record("lease_grant", guard_epoch=guard_epoch, accepted=False, reason="stale_observation")
            raise InputRejectedError(
                f"Cannot grant/renew lease: observation age {obs_age}ms > {max_observation_age_ms}ms"
            )

        lease = InputLease(
            session_id=session_id,
            guard_epoch=guard_epoch,
            granted_mono_ms=now,
            expires_mono_ms=now + self._lease_duration_ms,
            observation_id=observation.observation_id,
            observation_captured_mono_ms=observation.captured_mono_ms,
            revoked=False,
        )
        self._active_lease = lease
        self._record(
            "lease_grant",
            guard_epoch=guard_epoch,
            accepted=True,
            details={"expires_mono_ms": lease.expires_mono_ms, "observation_id": observation.observation_id},
        )
        return lease

    def revoke_lease(self, new_guard_epoch: int) -> None:
        if new_guard_epoch > self._min_valid_guard_epoch:
            self._min_valid_guard_epoch = new_guard_epoch
        if self._active_lease is not None:
            self._active_lease.revoked = True
        self._record("lease_revoke", guard_epoch=new_guard_epoch, accepted=True)

    def _validate_ordinary_action(
        self,
        *,
        session_id: str,
        guard_epoch: int,
        expires_mono_ms: int,
        event_type: str,
        control_id: Optional[str] = None,
        press_id: Optional[str] = None,
    ) -> int:
        now = self._clock.now_mono_ms()
        if not self._window_focused:
            self._record(
                event_type,
                control_id=control_id,
                press_id=press_id,
                guard_epoch=guard_epoch,
                accepted=False,
                reason="focus_lost",
            )
            raise InputRejectedError("Input rejected: target window not focused")
        if self._active_lease is None or not self._active_lease.is_active(now):
            self._record(
                event_type,
                control_id=control_id,
                press_id=press_id,
                guard_epoch=guard_epoch,
                accepted=False,
                reason="no_active_lease",
            )
            raise InputRejectedError("Input rejected: no active lease")
        if self._active_lease.session_id != session_id:
            self._record(
                event_type,
                control_id=control_id,
                press_id=press_id,
                guard_epoch=guard_epoch,
                accepted=False,
                reason="session_mismatch",
            )
            raise InputRejectedError("Input rejected: session_id mismatch")
        if guard_epoch != self._active_lease.guard_epoch or guard_epoch < self._min_valid_guard_epoch:
            self._record(
                event_type,
                control_id=control_id,
                press_id=press_id,
                guard_epoch=guard_epoch,
                accepted=False,
                reason="stale_guard_epoch",
            )
            raise InputRejectedError(
                f"Input rejected: guard_epoch {guard_epoch} != active {self._active_lease.guard_epoch}"
            )
        if now >= expires_mono_ms:
            self._record(
                event_type,
                control_id=control_id,
                press_id=press_id,
                guard_epoch=guard_epoch,
                accepted=False,
                reason="action_expired",
            )
            raise InputRejectedError(
                f"Input rejected: now {now}ms >= expires_mono_ms {expires_mono_ms}ms"
            )
        return now

    def press(
        self,
        control_id: str,
        *,
        kind: str = "key",
        press_id: str,
        session_id: str,
        guard_epoch: int,
        expires_mono_ms: int,
    ) -> None:
        if kind not in ("key", "mouse_button"):
            raise ValueError(f"Unsupported control kind: {kind!r}")
        event_type = "keydown" if kind == "key" else "mousedown"
        now = self._validate_ordinary_action(
            session_id=session_id,
            guard_epoch=guard_epoch,
            expires_mono_ms=expires_mono_ms,
            event_type=event_type,
            control_id=control_id,
            press_id=press_id,
        )
        if control_id in self._held:
            self._record(
                event_type,
                control_id=control_id,
                press_id=press_id,
                guard_epoch=guard_epoch,
                accepted=False,
                reason="duplicate_hold",
            )
            raise InputRejectedError(f"Control {control_id!r} is already held")

        limit_reason = self._safety.check_and_record_press(control_id, now)
        if limit_reason is not None:
            self._record(
                event_type,
                control_id=control_id,
                press_id=press_id,
                guard_epoch=guard_epoch,
                accepted=False,
                reason=limit_reason,
            )
            raise InputRejectedError(f"Input safety limit triggered: {limit_reason}")

        self._held[control_id] = HeldControl(
            control_id=control_id,
            kind=kind,
            press_id=press_id,
            session_id=session_id,
            guard_epoch=guard_epoch,
            acquired_mono_ms=now,
            expires_mono_ms=expires_mono_ms,
        )
        self._record(
            event_type,
            control_id=control_id,
            press_id=press_id,
            guard_epoch=guard_epoch,
            accepted=True,
        )

    def release(
        self,
        control_id: str,
        *,
        press_id: str,
        session_id: str,
        guard_epoch: int,
    ) -> None:
        """Ordinary queued release: enforces guard_epoch and press_id ownership."""
        held = self._held.get(control_id)
        if held is None:
            self._record(
                "keyup",
                control_id=control_id,
                press_id=press_id,
                guard_epoch=guard_epoch,
                accepted=False,
                reason="not_held",
            )
            raise InputRejectedError(f"Control {control_id!r} is not held")

        event_type = "keyup" if held.kind == "key" else "mouseup"
        if (
            held.session_id != session_id
            or held.guard_epoch != guard_epoch
            or held.press_id != press_id
        ):
            self._record(
                event_type,
                control_id=control_id,
                press_id=press_id,
                guard_epoch=guard_epoch,
                accepted=False,
                reason="ownership_mismatch",
            )
            raise InputRejectedError(
                f"Ordinary release rejected: press_id/epoch mismatch for {control_id!r}"
            )

        del self._held[control_id]
        self._record(
            event_type,
            control_id=control_id,
            press_id=press_id,
            guard_epoch=guard_epoch,
            accepted=True,
        )

    def move_cursor(
        self,
        x: float,
        y: float,
        *,
        session_id: str,
        guard_epoch: int,
        expires_mono_ms: int,
    ) -> None:
        now = self._validate_ordinary_action(
            session_id=session_id,
            guard_epoch=guard_epoch,
            expires_mono_ms=expires_mono_ms,
            event_type="mouse_move",
        )
        limit_reason = self._safety.check_and_record_cursor_move(float(x), float(y), now)
        if limit_reason is not None:
            self._record(
                "mouse_move",
                guard_epoch=guard_epoch,
                accepted=False,
                reason=limit_reason,
            )
            raise InputRejectedError(f"Input safety limit triggered: {limit_reason}")
        self._cursor = (float(x), float(y))
        self._record(
            "mouse_move",
            guard_epoch=guard_epoch,
            accepted=True,
            details={"x": self._cursor[0], "y": self._cursor[1]},
        )

    def release_owned_controls(self, reason: str = "guard_stop") -> ReleaseReport:
        """Trusted safety release path: never blocked by revoked lease or old guard_epoch."""
        now = self._clock.now_mono_ms()
        requested = tuple(sorted(self._held.keys()))
        if not requested:
            self._record("release_all", accepted=True, reason=reason, details={"count": 0})
            return ReleaseReport(
                reason=reason,
                requested_controls=(),
                api_accepted_controls=(),
                failed_controls=(),
                remaining_ledger_controls=(),
                status=ReleaseStatus.API_ACCEPTED,
                completed_mono_ms=now,
                visible_evidence=None,
            )

        if self.inject_release_unknown:
            # Keep controls in ledger because release state is unconfirmed.
            self._record(
                "release_all",
                accepted=False,
                reason=f"{reason}:release_unknown",
                details={"requested": list(requested)},
            )
            return ReleaseReport(
                reason=reason,
                requested_controls=requested,
                api_accepted_controls=(),
                failed_controls=requested,
                remaining_ledger_controls=requested,
                status=ReleaseStatus.UNKNOWN,
                completed_mono_ms=now,
                visible_evidence=None,
            )

        api_accepted: list[str] = []
        failed: list[str] = []
        for ctrl in requested:
            if ctrl in self.inject_partial_release_failure:
                failed.append(ctrl)
                self._record(
                    "safety_release",
                    control_id=ctrl,
                    accepted=False,
                    reason=f"{reason}:api_failure",
                )
            else:
                held = self._held.pop(ctrl)
                api_accepted.append(ctrl)
                self._record(
                    "safety_release",
                    control_id=ctrl,
                    press_id=held.press_id,
                    guard_epoch=held.guard_epoch,
                    accepted=True,
                    reason=reason,
                )

        remaining = tuple(sorted(self._held.keys()))
        if not failed:
            status = ReleaseStatus.API_ACCEPTED
        elif api_accepted:
            status = ReleaseStatus.PARTIAL_FAILURE
        else:
            status = ReleaseStatus.FAILED

        return ReleaseReport(
            reason=reason,
            requested_controls=requested,
            api_accepted_controls=tuple(api_accepted),
            failed_controls=tuple(failed),
            remaining_ledger_controls=remaining,
            status=status,
            completed_mono_ms=now,
            visible_evidence=None,
        )

    def check_lease_expiry(self) -> Optional[ReleaseReport]:
        """Independent lease watchdog: releases held controls if lease or hold expired."""
        now = self._clock.now_mono_ms()
        lease_expired = (
            self._active_lease is not None
            and not self._active_lease.revoked
            and now >= self._active_lease.expires_mono_ms
        )
        any_hold_expired = any(now >= h.expires_mono_ms for h in self._held.values())
        if lease_expired or any_hold_expired:
            if self._active_lease is not None:
                self._active_lease.revoked = True
            return self.release_owned_controls(reason="lease_expired")
        return None
