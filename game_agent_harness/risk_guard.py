"""Model-independent RiskGuard state machine and stop-first controller."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import wraps
import math
import threading
import time
from typing import Callable, Optional, Sequence

from game_agent_harness.clock import Clock
from game_agent_harness.contracts import GuardState, Observation, Plan, ReleaseStatus
from game_agent_harness.input_service import InputBackend, ReleaseReport


class GuardTransitionError(RuntimeError):
    """Invalid state transition or unsafe arm/rearm attempt."""


@dataclass(frozen=True)
class VisibleAlert:
    kind: str
    detector_version: str = "reviewed_templates_v1"
    evidence_region: Optional[tuple[int, int, int, int]] = None
    detail: str = ""


@dataclass(frozen=True)
class RiskEvent:
    kind: str
    detected_mono_ms: int
    detected_display_time: str
    observation_id: Optional[str]
    frame_ref: Optional[str]
    evidence_region: Optional[tuple[int, int, int, int]]
    detector_version: str
    guard_epoch: int
    action: str
    release_status: ReleaseStatus
    triggered_to_revoke_ms: int = 0
    triggered_to_release_ms: int = 0
    detail: str = ""
    release_report: Optional[ReleaseReport] = None
    post_stop_errors: tuple[str, ...] = ()


def _synchronized(method):
    @wraps(method)
    def locked(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return locked


class RiskGuard:
    """Stop ordering: revoke permission/epoch, revoke lease, submit owned keyups.

    Cancellation runs on a daemon thread ONLY AFTER release submission. Evidence
    is queued, never written on the stop path. Neither callback can block the
    caller's stop return. Input API calls themselves must be bounded by the
    adapter/OS; this in-process controller cannot survive a dead interpreter.
    """

    def __init__(
        self, clock: Clock, input_service: InputBackend, *, max_observation_age_ms: int = 100,
        allowed_live_environment_kinds: Sequence[str] = ("single_player", "sandbox"),
        release_failure_action: str = "stop",
    ) -> None:
        if type(max_observation_age_ms) is not int or max_observation_age_ms <= 0:
            raise ValueError("max_observation_age_ms must be a positive integer")
        if not set(allowed_live_environment_kinds) <= {"single_player", "sandbox"}:
            raise ValueError("Live input can only be allowed in single_player or sandbox")
        if release_failure_action != "stop":
            raise ValueError("Unconfirmed release must stop the session")
        self._clock = clock
        self._input_service = input_service
        self._max_observation_age_ms = max_observation_age_ms
        self._allowed_live_kinds = frozenset(allowed_live_environment_kinds)
        self._lock = threading.RLock()
        self._state = GuardState.OBSERVE
        self._guard_epoch = 0
        self._permission_granted = False
        self._session_id: Optional[str] = None
        self._last_stop_mono_ms: Optional[int] = None
        self._events: list[RiskEvent] = []
        self._deferred_evidence_queue: list[tuple[RiskEvent, Callable[[RiskEvent], None]]] = []
        self._cancel_threads: set[threading.Thread] = set()
        self._cancellation_errors: list[str] = []

    @property
    @_synchronized
    def state(self) -> GuardState:
        return self._state

    @property
    @_synchronized
    def guard_epoch(self) -> int:
        return self._guard_epoch

    @property
    @_synchronized
    def permission_granted(self) -> bool:
        return self._permission_granted

    @property
    @_synchronized
    def events(self) -> tuple[RiskEvent, ...]:
        """Latest audit snapshots, including completed async cancellation errors."""
        return tuple(self._events)

    @property
    @_synchronized
    def pending_evidence_count(self) -> int:
        return len(self._deferred_evidence_queue)

    @property
    @_synchronized
    def pending_cancellation_count(self) -> int:
        return len(self._cancel_threads)

    @property
    @_synchronized
    def cancellation_errors(self) -> tuple[str, ...]:
        return tuple(self._cancellation_errors)

    def wait_for_cancellations(self, timeout_s: float = 1.0) -> bool:
        """Optional diagnostic/test join, NEVER used by trigger_stop()."""
        if not isinstance(timeout_s, (int, float)) or not math.isfinite(timeout_s) or timeout_s < 0:
            raise ValueError("timeout_s must be finite and non-negative")
        deadline = time.monotonic() + timeout_s
        with self._lock:
            threads = tuple(self._cancel_threads)
        for thread in threads:
            if thread is not threading.current_thread():
                thread.join(timeout=max(0.0, deadline - time.monotonic()))
        return self.pending_cancellation_count == 0

    @_synchronized
    def arm(
        self, observation: Observation, *, environment_kind: str, live_input: bool,
        window_focused: bool, calibration_valid: bool = True,
        stop_self_check_passed: bool = True, visible_alerts: Sequence[VisibleAlert] = (),
    ) -> int:
        if self._state != GuardState.OBSERVE:
            raise GuardTransitionError(f"arm() requires OBSERVE state; current state is {self._state.value}")
        self._verify_ready_for_arm(
            observation=observation, environment_kind=environment_kind, live_input=live_input,
            window_focused=window_focused, calibration_valid=calibration_valid,
            stop_self_check_passed=stop_self_check_passed, visible_alerts=visible_alerts,
        )
        self._session_id = observation.session_id
        self._guard_epoch += 1
        self._state = GuardState.ARMED
        self._permission_granted = False
        return self._guard_epoch

    @_synchronized
    def start_running(self, plan: Plan) -> None:
        """Grant logical permission, not an input lease; each input still needs a fresh frame."""
        if self._state != GuardState.ARMED:
            raise GuardTransitionError(f"start_running() requires ARMED state; current state is {self._state.value}")
        if plan.guard_epoch != self._guard_epoch:
            raise GuardTransitionError(f"Plan guard_epoch {plan.guard_epoch} != current guard_epoch {self._guard_epoch}")
        if plan.session_id != self._session_id:
            raise GuardTransitionError("Plan session_id does not match the armed session")
        now = self._clock.now_mono_ms()
        if plan.created_mono_ms > now or now >= plan.expires_mono_ms:
            raise GuardTransitionError("Cannot start running with a future or expired plan")
        self._state = GuardState.RUNNING
        self._permission_granted = True

    @_synchronized
    def manual_rearm(
        self, new_observation: Observation, *, environment_kind: str, live_input: bool,
        window_focused: bool, calibration_valid: bool = True,
        visible_alerts: Sequence[VisibleAlert] = (),
    ) -> int:
        if self._state != GuardState.PAUSED_RISK:
            raise GuardTransitionError(
                f"manual_rearm() only allowed from PAUSED_RISK; current state is {self._state.value}"
            )
        if new_observation.session_id != self._session_id:
            raise GuardTransitionError("manual_rearm() requires the same authorized session")
        if self._last_stop_mono_ms is not None and new_observation.captured_mono_ms <= self._last_stop_mono_ms:
            raise GuardTransitionError("manual_rearm() requires a new observation captured after the pause")
        self._verify_ready_for_arm(
            observation=new_observation, environment_kind=environment_kind, live_input=live_input,
            window_focused=window_focused, calibration_valid=calibration_valid,
            stop_self_check_passed=True, visible_alerts=visible_alerts,
        )
        self._guard_epoch += 1
        self._state = GuardState.ARMED
        self._permission_granted = False
        return self._guard_epoch

    def _verify_ready_for_arm(
        self, *, observation: Observation, environment_kind: str, live_input: bool,
        window_focused: bool, calibration_valid: bool, stop_self_check_passed: bool,
        visible_alerts: Sequence[VisibleAlert],
    ) -> None:
        if type(live_input) is not bool:
            raise GuardTransitionError("live_input must be an explicit bool")
        if live_input and environment_kind not in self._allowed_live_kinds:
            raise GuardTransitionError(f"live_input not permitted for environment_kind={environment_kind!r}")
        if not stop_self_check_passed:
            raise GuardTransitionError("Stop self-check must pass before arming")
        if not calibration_valid:
            raise GuardTransitionError("Calibration must be valid before arming")
        if not window_focused:
            raise GuardTransitionError("Target window must be focused before arming")
        if not observation.capture_backend_healthy:
            raise GuardTransitionError("Capture backend must be healthy before arming")
        if observation.is_duplicate_frame:
            raise GuardTransitionError("Arming requires a new nonduplicate observation")
        age = self._clock.now_mono_ms() - observation.captured_mono_ms
        if age < 0 or age > self._max_observation_age_ms:
            raise GuardTransitionError(f"Observation too old or future-dated ({age}ms)")
        if visible_alerts:
            raise GuardTransitionError(f"Visible risk alerts still present: {[a.kind for a in visible_alerts]}")
        try:
            held = self._input_service.held_controls
        except Exception as exc:
            raise GuardTransitionError("Cannot verify held-control ledger before arming") from exc
        if held:
            raise GuardTransitionError("Arming refused while unconfirmed held controls remain in ledger")

    @_synchronized
    def evaluate_tick(
        self, observation: Observation, *, window_focused: bool, emergency_stop: bool = False,
        visible_alerts: Sequence[VisibleAlert] = (), cancel_callback: Optional[Callable[[], None]] = None,
        evidence_callback: Optional[Callable[[RiskEvent], None]] = None,
    ) -> Optional[RiskEvent]:
        if self._state not in (GuardState.ARMED, GuardState.RUNNING):
            return None
        common = dict(observation=observation, cancel_callback=cancel_callback, evidence_callback=evidence_callback)
        # Give explicit/manual and visible causes priority over an expiry report
        # so the audit does not relabel focus loss as a generic lease timeout.
        if emergency_stop:
            return self.trigger_stop("manual_takeover", detail="Emergency stop / manual takeover requested", **common)
        if not window_focused:
            return self.trigger_stop("focus_lost", detail="Target window lost focus", **common)
        if observation.session_id != self._session_id:
            return self.trigger_stop("observation_session_mismatch", detail="Observation is from another session", **common)
        age = self._clock.now_mono_ms() - observation.captured_mono_ms
        if not observation.capture_backend_healthy or age < 0 or age > self._max_observation_age_ms:
            return self.trigger_stop(
                "stale_observation", detail=f"Capture unhealthy or observation age {age}ms outside 0..{self._max_observation_age_ms}ms",
                **common,
            )
        if visible_alerts:
            alert = visible_alerts[0]
            return self.trigger_stop(
                "disconnect" if alert.kind == "disconnect" else "verification_or_unknown_modal",
                evidence_region=alert.evidence_region, detector_version=alert.detector_version,
                detail=alert.detail or f"Visible alert detected: {alert.kind}", **common,
            )
        try:
            report = self._input_service.check_lease_expiry()
        except Exception as exc:
            return self.trigger_stop(
                "input_watchdog_error", detail=f"Input watchdog failed: {type(exc).__name__}",
                force_stop_session=True, **common,
            )
        if report is not None and self._state == GuardState.RUNNING:
            # Old fault reports remain latched in the input process until the
            # first explicit grant in a manually rearmed epoch. Ignore only
            # reports demonstrably older than this new permission generation.
            if report.guard_epoch is None or report.guard_epoch >= self._guard_epoch:
                kind = "focus_lost" if report.reason in ("focus_lost", "focus_unknown") else "lease_expired"
                return self.trigger_stop(
                    kind, preexisting_release_report=report,
                    detail=f"Input safety watchdog: {report.reason}", **common,
                )
        return None

    @_synchronized
    def trigger_stop(
        self, kind: str, *, observation: Optional[Observation] = None,
        evidence_region: Optional[tuple[int, int, int, int]] = None,
        detector_version: str = "risk_guard_core_v1", cancel_callback: Optional[Callable[[], None]] = None,
        evidence_callback: Optional[Callable[[RiskEvent], None]] = None, detail: str = "",
        force_stop_session: bool = False, preexisting_release_report: Optional[ReleaseReport] = None,
    ) -> RiskEvent:
        t_start = self._clock.now_mono_ms()
        first_stop = self._state not in (GuardState.PAUSED_RISK, GuardState.STOPPED)
        self._permission_granted = False
        if first_stop:
            self._guard_epoch += 1
            self._last_stop_mono_ms = t_start
            self._state = GuardState.STOPPED if force_stop_session else GuardState.PAUSED_RISK
        elif force_stop_session:
            self._state = GuardState.STOPPED
        t_revoked = self._clock.now_mono_ms()
        post_errors: list[str] = []
        revoke_failed = False
        try:
            self._input_service.revoke_lease(self._guard_epoch)
        except Exception as exc:
            revoke_failed = True
            post_errors.append(f"revoke_error:{type(exc).__name__}")
        # Revocation errors must not skip the independent best-effort release.
        report = preexisting_release_report
        if report is None:
            try:
                report = self._input_service.release_owned_controls(reason=kind)
            except Exception as exc:
                post_errors.append(f"release_error:{type(exc).__name__}")
                try:
                    remaining = tuple(sorted(self._input_service.held_controls))
                except Exception:
                    remaining = ()
                    post_errors.append("held_ledger_unknown")
                report = ReleaseReport(
                    reason=kind, requested_controls=remaining, api_accepted_controls=(),
                    failed_controls=remaining, remaining_ledger_controls=remaining,
                    status=ReleaseStatus.UNKNOWN, completed_mono_ms=self._clock.now_mono_ms(),
                    guard_epoch=self._guard_epoch,
                )
        if revoke_failed:
            report = replace(report, status=ReleaseStatus.UNKNOWN)
        t_released = self._clock.now_mono_ms()
        if report.status != ReleaseStatus.API_ACCEPTED or report.remaining_ledger_controls:
            self._state = GuardState.STOPPED
        try:
            display_time = self._clock.format_display_time()
        except Exception as exc:
            display_time = "unavailable"
            post_errors.append(f"display_time_error:{type(exc).__name__}")
        event = RiskEvent(
            kind=kind, detected_mono_ms=t_start, detected_display_time=display_time,
            observation_id=observation.observation_id if observation else None,
            frame_ref=observation.frame_ref if observation else None,
            evidence_region=evidence_region, detector_version=detector_version,
            guard_epoch=self._guard_epoch,
            action="stop" if self._state == GuardState.STOPPED else "pause_for_review",
            release_status=report.status, triggered_to_revoke_ms=t_revoked - t_start,
            triggered_to_release_ms=t_released - t_start, detail=detail,
            release_report=report, post_stop_errors=tuple(post_errors),
        )
        event_index = len(self._events)
        self._events.append(event)
        if first_stop and evidence_callback is not None:
            self._deferred_evidence_queue.append((event, evidence_callback))
        if first_stop and cancel_callback is not None:
            thread = threading.Thread(
                target=self._run_cancel_callback, args=(event_index, cancel_callback),
                daemon=True, name="risk-guard-cancellation",
            )
            self._cancel_threads.add(thread)
            try:
                thread.start()
            except Exception as exc:
                self._cancel_threads.discard(thread)
                error = f"cancel_start_error:{type(exc).__name__}"
                self._cancellation_errors.append(error)
                self._events[event_index] = replace(event, post_stop_errors=event.post_stop_errors + (error,))
        return event

    def _run_cancel_callback(self, event_index: int, callback: Callable[[], None]) -> None:
        error: Optional[str] = None
        try:
            callback()
        except Exception as exc:
            error = f"cancel_error:{type(exc).__name__}"
        finally:
            with self._lock:
                if error is not None:
                    self._cancellation_errors.append(error)
                    event = self._events[event_index]
                    self._events[event_index] = replace(event, post_stop_errors=event.post_stop_errors + (error,))
                self._cancel_threads.discard(threading.current_thread())

    def flush_async_evidence(self) -> list[str]:
        """Explicit best-effort I/O drain, outside all guard/stop locks."""
        with self._lock:
            queued, self._deferred_evidence_queue = self._deferred_evidence_queue, []
        errors: list[str] = []
        for event, callback in queued:
            try:
                callback(event)
            except Exception as exc:
                errors.append(f"evidence_error:{type(exc).__name__}")
        return errors
