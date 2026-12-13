"""Input contracts and a fail-closed lease/held-control ledger.

The optional watchdog is a *thread in this Python process*. It covers a stalled
controller/model thread, not process termination, a stuck input API, or a thread
that monopolizes the interpreter. It is not an out-of-process safety boundary.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field, replace
import math
import threading
from typing import Any, Optional, Protocol, runtime_checkable

from game_agent_harness.clock import Clock, FakeClock
from game_agent_harness.contracts import Observation, ReleaseStatus


class InputRejectedError(RuntimeError):
    """An input request failed permission, ownership, focus, or safety checks."""


@dataclass(frozen=True)
class InputSafetyLimits:
    """Limits ordinary press/move requests, NEVER safety release or keyup."""

    max_presses_per_min_per_key: int = 180
    max_total_presses_per_min: int = 360
    min_key_repeat_interval_ms: int = 20
    max_cursor_speed_px_per_ms: Optional[float] = 15.0
    enabled: bool = True

    def __post_init__(self) -> None:
        for name in ("max_presses_per_min_per_key", "max_total_presses_per_min"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.min_key_repeat_interval_ms) is not int or self.min_key_repeat_interval_ms < 0:
            raise ValueError("min_key_repeat_interval_ms must be a non-negative integer")
        speed = self.max_cursor_speed_px_per_ms
        if speed is not None and (
            isinstance(speed, bool) or not isinstance(speed, (int, float))
            or not math.isfinite(speed) or speed <= 0
        ):
            raise ValueError("max_cursor_speed_px_per_ms must be finite and > 0, or None")
        if type(self.enabled) is not bool:
            raise ValueError("enabled must be a bool")


class InputSafetyEnforcer:
    """Rolling-window rate limiter and cursor speed sanity checker."""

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
        if not self._limits.enabled:
            return None
        last_ms = self._last_key_press_ms.get(control_id)
        if last_ms is not None and now_mono_ms - last_ms < self._limits.min_key_repeat_interval_ms:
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
        # Non-finite coordinates must not poison subsequent speed checks, even
        # when rate limiting is disabled.
        if not math.isfinite(x) or not math.isfinite(y):
            return "cursor_coordinates_not_finite"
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
    """An accepted or potentially accepted press owned by this service."""

    control_id: str
    kind: str
    press_id: str
    session_id: str
    guard_epoch: int
    acquired_mono_ms: int
    expires_mono_ms: int


@dataclass
class InputLease:
    """A returned lease is a snapshot, not a mutable permission handle."""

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
    """API acceptance, retained ledger, and visible confirmation are distinct."""

    reason: str
    requested_controls: tuple[str, ...]
    api_accepted_controls: tuple[str, ...]
    failed_controls: tuple[str, ...]
    remaining_ledger_controls: tuple[str, ...]
    status: ReleaseStatus
    completed_mono_ms: int
    visible_evidence: Optional[str] = None
    guard_epoch: Optional[int] = None


@dataclass(frozen=True)
class InputEventRecord:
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
    """Common input API; real backends must provide their own watchdog."""

    def grant_or_renew_lease(
        self, *, session_id: str, guard_epoch: int, observation: Observation,
        max_observation_age_ms: int,
    ) -> InputLease: ...

    def finish_lease(self, *, session_id: str, guard_epoch: int) -> None: ...

    def revoke_lease(self, new_guard_epoch: int) -> None: ...

    def press(
        self, control_id: str, *, kind: str, press_id: str, session_id: str,
        guard_epoch: int, expires_mono_ms: int,
    ) -> None: ...

    def release(
        self, control_id: str, *, press_id: str, session_id: str, guard_epoch: int,
    ) -> None: ...

    def move_cursor(
        self, x: float, y: float, *, session_id: str, guard_epoch: int,
        expires_mono_ms: int,
    ) -> None: ...

    def release_owned_controls(self, reason: str = "guard_stop") -> ReleaseReport: ...

    def check_lease_expiry(self) -> Optional[ReleaseReport]: ...

    @property
    def held_controls(self) -> dict[str, HeldControl]: ...


class _LeasedInputService:
    """Shared synchronized ledger, not a FakeInput subtype or an OS adapter.

    All input/lease transitions are serialized with safety release. A watchdog
    fault is latched until a strictly newer guard epoch is explicitly granted;
    a fresh heartbeat alone cannot resurrect expired permission. Expiry is
    bounded by BOTH the lease duration and the original capture timestamp.
    """

    def __init__(
        self, clock: Clock, *, lease_duration_ms: int = 150,
        safety_limits: Optional[InputSafetyLimits] = None,
        start_watchdog: Optional[bool] = None, watchdog_poll_s: float = 0.01,
    ) -> None:
        if type(lease_duration_ms) is not int or lease_duration_ms <= 0:
            raise ValueError("lease_duration_ms must be a positive integer")
        if (
            isinstance(watchdog_poll_s, bool) or not isinstance(watchdog_poll_s, (int, float))
            or not math.isfinite(watchdog_poll_s) or watchdog_poll_s <= 0
        ):
            raise ValueError("watchdog_poll_s must be finite and > 0")
        if start_watchdog is not None and type(start_watchdog) is not bool:
            raise ValueError("start_watchdog must be a bool or None")
        self._clock = clock
        self._lease_duration_ms = lease_duration_ms
        self._safety = InputSafetyEnforcer(safety_limits)
        self._lock = threading.RLock()
        self._min_valid_guard_epoch = 0
        self._active_lease: Optional[InputLease] = None
        self._last_revocation_epoch: Optional[int] = None
        self._session_id: Optional[str] = None
        self._last_capture_ms = -1
        self._capture_timestamps: dict[str, int] = {}
        self._held: dict[str, HeldControl] = {}
        self._cursor: tuple[float, float] = (0.0, 0.0)
        self._events: list[InputEventRecord] = []
        self._fault_reason: Optional[str] = None
        self._fault_report: Optional[ReleaseReport] = None
        self._closed = False
        self._stop_watchdog = threading.Event()
        self._watchdog_thread: Optional[threading.Thread] = None
        # Deterministic FakeClock tests explicitly opt into real thread tests.
        enabled = not isinstance(clock, FakeClock) if start_watchdog is None else start_watchdog
        if enabled:
            self._watchdog_thread = threading.Thread(
                target=self._watchdog_loop,
                args=(min(float(watchdog_poll_s), lease_duration_ms / 1000.0),),
                daemon=True, name="input-lease-watchdog",
            )
            self._watchdog_thread.start()

    def _watchdog_loop(self, poll_s: float) -> None:
        while not self._stop_watchdog.wait(poll_s):
            self.check_lease_expiry()

    def close(self) -> ReleaseReport:
        """Revoke/release before joining the thread; never re-open this service.

        A failed/unknown report retains the ledger for an explicit release retry.
        This is orderly shutdown, NOT protection against whole-process death.
        """
        with self._lock:
            self._closed = True
            self._trip_fault_locked("service_close")
            report = self._release_owned_locked("service_close")
            self._stop_watchdog.set()
        if self._watchdog_thread is not None and self._watchdog_thread is not threading.current_thread():
            self._watchdog_thread.join(timeout=0.5)
        return report

    @property
    def active_lease(self) -> Optional[InputLease]:
        with self._lock:
            return replace(self._active_lease) if self._active_lease is not None else None

    @property
    def held_controls(self) -> dict[str, HeldControl]:
        with self._lock:
            return dict(self._held)

    @property
    def cursor_pos(self) -> tuple[float, float]:
        with self._lock:
            return self._cursor

    @property
    def events(self) -> tuple[InputEventRecord, ...]:
        with self._lock:
            return tuple(replace(event, details=dict(event.details)) for event in self._events)

    def _record(
        self, event_type: str, *, control_id: Optional[str] = None,
        press_id: Optional[str] = None, guard_epoch: Optional[int] = None,
        accepted: bool = True, reason: str = "", details: Optional[dict[str, Any]] = None,
    ) -> None:
        self._events.append(InputEventRecord(
            mono_ms=self._clock.now_mono_ms(), event_type=event_type,
            control_id=control_id, press_id=press_id, guard_epoch=guard_epoch,
            accepted=accepted, reason=reason, details=dict(details or {}),
        ))

    def _is_target_focused(self) -> bool:
        raise NotImplementedError

    def _normalize_control_id(self, control_id: str) -> str:
        if not isinstance(control_id, str) or not control_id.strip():
            raise InputRejectedError("control_id must be a non-empty string")
        return control_id

    def _validate_control(self, control_id: str, kind: str) -> None:
        if kind not in ("key", "mouse_button"):
            raise InputRejectedError(f"Unsupported control kind: {kind!r}")

    def _send_press(self, held: HeldControl) -> bool:
        raise NotImplementedError

    def _send_release(self, held: HeldControl) -> ReleaseStatus:
        raise NotImplementedError

    def _send_move(self, x: float, y: float) -> bool:
        raise NotImplementedError

    def _trip_fault_locked(self, reason: str) -> None:
        if self._fault_reason is None:
            self._fault_reason = reason
        if self._active_lease is not None:
            self._active_lease.revoked = True
            self._min_valid_guard_epoch = max(
                self._min_valid_guard_epoch, self._active_lease.guard_epoch + 1,
            )

    def _check_safety_locked(self) -> Optional[ReleaseReport]:
        now = self._clock.now_mono_ms()
        lease = self._active_lease
        reason: Optional[str] = None
        if lease is not None and not lease.revoked:
            try:
                focused = self._is_target_focused()
            except Exception:  # A failed foreground API is not permission.
                focused = False
                reason = "focus_unknown"
            if not focused:
                reason = reason or "focus_lost"
            elif now >= lease.expires_mono_ms:
                reason = "lease_expired"
        if any(now >= held.expires_mono_ms for held in self._held.values()):
            reason = reason or "lease_expired"
        if self._held and (lease is None or lease.revoked):
            reason = reason or self._fault_reason or "lease_revoked"
        if reason is not None:
            self._trip_fault_locked(reason)
        if self._fault_reason is not None:
            # Retry unconfirmed keyups, and retain even a completed watchdog
            # report until the Guard has observed the fault/new epoch arrives.
            if self._held or self._fault_report is None:
                self._fault_report = self._release_owned_locked(self._fault_reason)
            return self._fault_report
        return None

    def grant_or_renew_lease(
        self, *, session_id: str, guard_epoch: int, observation: Observation,
        max_observation_age_ms: int,
    ) -> InputLease:
        with self._lock:
            now = self._clock.now_mono_ms()
            if not isinstance(session_id, str) or not session_id.strip():
                raise InputRejectedError("session_id must be non-empty")
            if type(guard_epoch) is not int or guard_epoch < 0:
                raise InputRejectedError("guard_epoch must be a non-negative integer")
            if type(max_observation_age_ms) is not int or max_observation_age_ms <= 0:
                raise InputRejectedError("max_observation_age_ms must be a positive integer")
            if observation.session_id != session_id or self._session_id not in (None, session_id):
                raise InputRejectedError("Input lease observation/session_id mismatch")
            if not observation.capture_backend_healthy:
                raise InputRejectedError("Cannot grant/renew lease: capture backend unhealthy")
            obs_age = now - observation.captured_mono_ms
            if obs_age < 0 or obs_age > max_observation_age_ms:
                raise InputRejectedError(
                    f"Cannot grant/renew lease: observation age {obs_age}ms outside 0..{max_observation_age_ms}ms"
                )
            if self._closed:
                raise InputRejectedError("Input service is closed")
            # A late heartbeat may not erase an expiry that occurred while the
            # controller was blocked, even if its incoming observation is fresh.
            self._check_safety_locked()
            if guard_epoch < self._min_valid_guard_epoch:
                raise InputRejectedError(f"Stale guard_epoch {guard_epoch} < {self._min_valid_guard_epoch}")
            try:
                focused = self._is_target_focused()
            except Exception as exc:
                raise InputRejectedError("Cannot verify target window focus") from exc
            if not focused:
                raise InputRejectedError("Cannot grant/renew input lease: target window not focused")
            if self._held and (
                self._active_lease is None or self._active_lease.revoked
                or self._active_lease.guard_epoch != guard_epoch
            ):
                raise InputRejectedError("Cannot replace lease while unconfirmed owned controls remain")
            if observation.captured_mono_ms < self._last_capture_ms:
                raise InputRejectedError("Observation capture timestamp moved backwards")
            original_timestamp = self._capture_timestamps.get(observation.observation_id)
            if original_timestamp is not None and original_timestamp != observation.captured_mono_ms:
                raise InputRejectedError("Observation original capture timestamp changed")
            lease = InputLease(
                session_id=session_id, guard_epoch=guard_epoch, granted_mono_ms=now,
                # Observation.age_ms considers age == max_age fresh; the next
                # integral millisecond is the first invalid instant.
                expires_mono_ms=min(now + self._lease_duration_ms, observation.captured_mono_ms + max_observation_age_ms + 1),
                observation_id=observation.observation_id,
                observation_captured_mono_ms=observation.captured_mono_ms,
            )
            self._active_lease = lease
            self._session_id = session_id
            self._min_valid_guard_epoch = max(self._min_valid_guard_epoch, guard_epoch)
            self._last_capture_ms = observation.captured_mono_ms
            self._capture_timestamps[observation.observation_id] = observation.captured_mono_ms
            if len(self._capture_timestamps) > 4096:
                del self._capture_timestamps[next(iter(self._capture_timestamps))]
            self._fault_reason = None
            self._fault_report = None
            self._record("lease_grant", guard_epoch=guard_epoch, details={
                "expires_mono_ms": lease.expires_mono_ms, "observation_id": observation.observation_id,
            })
            return replace(lease)

    def finish_lease(self, *, session_id: str, guard_epoch: int) -> None:
        """End a completed input pulse without revoking the running guard epoch."""
        with self._lock:
            fault = self._check_safety_locked()
            if fault is not None:
                raise InputRejectedError(fault.reason)
            lease = self._active_lease
            if (self._held or lease is None or lease.revoked
                    or lease.session_id != session_id or lease.guard_epoch != guard_epoch):
                raise InputRejectedError("Cannot finish an unconfirmed input lease")
            self._active_lease = None
            self._record("lease_finish", guard_epoch=guard_epoch)

    def revoke_lease(self, new_guard_epoch: int) -> None:
        with self._lock:
            if type(new_guard_epoch) is not int or new_guard_epoch < 0:
                raise InputRejectedError("new_guard_epoch must be a non-negative integer")
            # The stop epoch itself cannot authorize input. Manual rearm must
            # advance again, rather than a caller guessing the paused epoch.
            self._min_valid_guard_epoch = max(self._min_valid_guard_epoch, new_guard_epoch + 1)
            self._last_revocation_epoch = new_guard_epoch
            self._trip_fault_locked("lease_revoked")
            self._record("lease_revoke", guard_epoch=new_guard_epoch)

    def _validate_ordinary_action(
        self, *, session_id: str, guard_epoch: int, expires_mono_ms: int,
        event_type: str, control_id: Optional[str] = None, press_id: Optional[str] = None,
    ) -> int:
        self._check_safety_locked()
        now = self._clock.now_mono_ms()
        lease = self._active_lease
        reason = ""
        if self._closed:
            reason = "service_closed"
        elif lease is None or not lease.is_active(now) or self._fault_reason is not None:
            reason = self._fault_reason or "no_active_lease"
        elif lease.session_id != session_id:
            reason = "session_id mismatch"
        elif type(guard_epoch) is not int or guard_epoch != lease.guard_epoch or guard_epoch < self._min_valid_guard_epoch:
            reason = "stale_guard_epoch"
        elif type(expires_mono_ms) is not int or now >= expires_mono_ms:
            reason = "action_expired"
        if reason:
            self._record(event_type, control_id=control_id, press_id=press_id,
                         guard_epoch=guard_epoch, accepted=False, reason=reason)
            raise InputRejectedError(f"Input rejected: {reason}")
        return now

    def press(
        self, control_id: str, *, kind: str = "key", press_id: str,
        session_id: str, guard_epoch: int, expires_mono_ms: int,
    ) -> None:
        with self._lock:
            control_id = self._normalize_control_id(control_id)
            self._validate_control(control_id, kind)
            if not isinstance(press_id, str) or not press_id.strip():
                raise InputRejectedError("press_id must be non-empty")
            event_type = "keydown" if kind == "key" else "mousedown"
            self._validate_ordinary_action(
                session_id=session_id, guard_epoch=guard_epoch, expires_mono_ms=expires_mono_ms,
                event_type=event_type, control_id=control_id, press_id=press_id,
            )
            if control_id in self._held:
                raise InputRejectedError(f"Control {control_id!r} already held")
            reason = self._safety.check_and_record_press(control_id, self._clock.now_mono_ms())
            if reason is not None:
                self._record(event_type, control_id=control_id, accepted=False, reason=reason)
                raise InputRejectedError(f"Input safety limit triggered: {reason}")
            now = self._validate_ordinary_action(
                session_id=session_id, guard_epoch=guard_epoch, expires_mono_ms=expires_mono_ms,
                event_type=event_type, control_id=control_id, press_id=press_id,
            )
            held = HeldControl(control_id, kind, press_id, session_id, guard_epoch, now, expires_mono_ms)
            # Record *before* the API call: an exception might occur after the
            # OS accepted the event. Never lose ownership of an uncertain press.
            self._held[control_id] = held
            try:
                accepted = self._send_press(held)
            except Exception as exc:
                self._trip_fault_locked("keydown_unknown")
                self._fault_report = self._release_owned_locked("keydown_unknown")
                raise InputRejectedError(f"Input keydown state unknown for {control_id!r}") from exc
            if not accepted:
                del self._held[control_id]
                self._record(event_type, control_id=control_id, accepted=False, reason="api_failure")
                raise InputRejectedError(f"Input keydown API rejected {control_id!r}")
            self._record(event_type, control_id=control_id, press_id=press_id, guard_epoch=guard_epoch)

    def release(
        self, control_id: str, *, press_id: str, session_id: str, guard_epoch: int,
    ) -> None:
        """Owned ordinary keyup is allowed even after focus/permission is lost."""
        with self._lock:
            control_id = self._normalize_control_id(control_id)
            held = self._held.get(control_id)
            if held is None:
                raise InputRejectedError(f"Control {control_id!r} is not held")
            if held.session_id != session_id or held.guard_epoch != guard_epoch or held.press_id != press_id:
                raise InputRejectedError(f"Ordinary release rejected: press_id/epoch mismatch for {control_id!r}")
            try:
                status = self._send_release(held)
            except Exception:
                status = ReleaseStatus.UNKNOWN
            if status != ReleaseStatus.API_ACCEPTED:
                self._trip_fault_locked("keyup_unconfirmed")
                self._record("keyup", control_id=control_id, accepted=False, reason=status.value)
                raise InputRejectedError(f"Input keyup unconfirmed for {control_id!r}: {status.value}")
            del self._held[control_id]
            self._record("keyup" if held.kind == "key" else "mouseup", control_id=control_id,
                         press_id=press_id, guard_epoch=guard_epoch)

    def move_cursor(
        self, x: float, y: float, *, session_id: str, guard_epoch: int, expires_mono_ms: int,
    ) -> None:
        with self._lock:
            self._validate_ordinary_action(session_id=session_id, guard_epoch=guard_epoch,
                                           expires_mono_ms=expires_mono_ms, event_type="mouse_move")
            try:
                x, y = float(x), float(y)
            except (TypeError, ValueError, OverflowError) as exc:
                raise InputRejectedError("Cursor coordinates must be finite numbers") from exc
            reason = self._safety.check_and_record_cursor_move(x, y, self._clock.now_mono_ms())
            if reason is not None:
                self._record("mouse_move", accepted=False, reason=reason)
                raise InputRejectedError(f"Input safety limit triggered: {reason}")
            self._validate_ordinary_action(session_id=session_id, guard_epoch=guard_epoch,
                                           expires_mono_ms=expires_mono_ms, event_type="mouse_move")
            try:
                accepted = self._send_move(x, y)
            except InputRejectedError:
                raise
            except Exception as exc:
                raise InputRejectedError("Cursor move API state unknown") from exc
            if not accepted:
                raise InputRejectedError("Cursor move API rejected request")
            self._cursor = (x, y)
            self._record("mouse_move", guard_epoch=guard_epoch, details={"x": x, "y": y})

    def _release_owned_locked(self, reason: str) -> ReleaseReport:
        requested = tuple(sorted(self._held))
        accepted: list[str] = []
        failed: list[str] = []
        unknown = False
        for control_id in requested:
            held = self._held[control_id]
            try:
                status = self._send_release(held)
            except Exception:
                status = ReleaseStatus.UNKNOWN
            if status == ReleaseStatus.API_ACCEPTED:
                del self._held[control_id]
                accepted.append(control_id)
            else:
                failed.append(control_id)
                unknown = unknown or status == ReleaseStatus.UNKNOWN
            self._record("safety_release", control_id=control_id, press_id=held.press_id,
                         guard_epoch=held.guard_epoch, accepted=status == ReleaseStatus.API_ACCEPTED,
                         reason=reason if status == ReleaseStatus.API_ACCEPTED else f"{reason}:{status.value}")
        status = (
            ReleaseStatus.UNKNOWN if unknown else
            ReleaseStatus.PARTIAL_FAILURE if failed and accepted else
            ReleaseStatus.FAILED if failed else ReleaseStatus.API_ACCEPTED
        )
        report = ReleaseReport(
            reason=reason, requested_controls=requested,
            api_accepted_controls=tuple(accepted), failed_controls=tuple(failed),
            remaining_ledger_controls=tuple(sorted(self._held)), status=status,
            completed_mono_ms=self._clock.now_mono_ms(), visible_evidence=None,
            guard_epoch=self._active_lease.guard_epoch if self._active_lease is not None else self._last_revocation_epoch,
        )
        self._record("release_all", accepted=not failed, reason=reason, details={"count": len(requested)})
        if self._fault_reason is not None:
            self._fault_report = report
        return report

    def release_owned_controls(self, reason: str = "guard_stop") -> ReleaseReport:
        """Safety path bypasses focus, leases, rate limits, and ordinary epochs."""
        with self._lock:
            return self._release_owned_locked(reason)

    def check_lease_expiry(self) -> Optional[ReleaseReport]:
        """Poll safety/latch status; the watchdog thread calls the same method.

        Calling this method on the controller thread alone is NOT independent
        protection. A latched report remains available after background release.
        """
        with self._lock:
            return self._check_safety_locked()


class FakeInputService(_LeasedInputService):
    """No OS input. FakeClock is deterministic unless start_watchdog=True.

    Real-clock simulations enable the in-process thread by default. Tests can
    explicitly exercise that thread with FakeClock plus synchronization events.
    """

    def __init__(
        self, clock: Clock, *, lease_duration_ms: int = 150, window_focused: bool = True,
        safety_limits: Optional[InputSafetyLimits] = None,
        start_watchdog: Optional[bool] = None, watchdog_poll_s: float = 0.01,
    ) -> None:
        self._window_focused = bool(window_focused)
        self.inject_partial_release_failure: set[str] = set()
        self.inject_release_unknown = False
        super().__init__(clock, lease_duration_ms=lease_duration_ms, safety_limits=safety_limits,
                         start_watchdog=start_watchdog, watchdog_poll_s=watchdog_poll_s)

    @property
    def window_focused(self) -> bool:
        with self._lock:
            return self._window_focused

    @window_focused.setter
    def window_focused(self, value: bool) -> None:
        with self._lock:
            self._window_focused = bool(value)

    def _is_target_focused(self) -> bool:
        return self._window_focused

    def _send_press(self, held: HeldControl) -> bool:
        return True

    def _send_release(self, held: HeldControl) -> ReleaseStatus:
        if self.inject_release_unknown:
            return ReleaseStatus.UNKNOWN
        if held.control_id in self.inject_partial_release_failure:
            return ReleaseStatus.FAILED
        return ReleaseStatus.API_ACCEPTED

    def _send_move(self, x: float, y: float) -> bool:
        return True
