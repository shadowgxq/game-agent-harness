"""Independent RiskGuard state machine and stop-first safety controller."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

from game_agent_harness.clock import Clock
from game_agent_harness.contracts import GuardState, Observation, Plan, ReleaseStatus
from game_agent_harness.input_service import InputBackend, ReleaseReport


class GuardTransitionError(RuntimeError):
    """Raised on invalid RiskGuard state transitions or unsafe arm/rearm attempts."""


@dataclass(frozen=True)
class VisibleAlert:
    """Registered visible warning, verification, disconnect, or unknown modal alert."""

    kind: str  # e.g., "warning", "verification", "disconnect", "unknown_modal"
    detector_version: str = "reviewed_templates_v1"
    evidence_region: Optional[tuple[int, int, int, int]] = None
    detail: str = ""


@dataclass(frozen=True)
class RiskEvent:
    """Audit record matching docs/RISK_GUARD.md §4."""

    kind: str
    detected_mono_ms: int
    detected_display_time: str
    observation_id: Optional[str]
    frame_ref: Optional[str]
    evidence_region: Optional[tuple[int, int, int, int]]
    detector_version: str
    guard_epoch: int
    action: str  # "pause_for_review" or "stop"
    release_status: ReleaseStatus
    triggered_to_revoke_ms: int = 0
    triggered_to_release_ms: int = 0
    detail: str = ""
    release_report: Optional[ReleaseReport] = None
    post_stop_errors: tuple[str, ...] = ()


class RiskGuard:
    """Model-independent RiskGuard controlling input permission and emergency stop.

    Critical path invariant:
    1. Revoke permission & increment guard_epoch atomically (once per stop cycle).
    2. Revoke lease & immediately request release of all owned controls.
    3. Only AFTER release submission, run cancellation and async/best-effort evidence write.
    Failures in cancellation or disk/evidence write never delay or undo release.
    """

    def __init__(
        self,
        clock: Clock,
        input_service: InputBackend,
        *,
        max_observation_age_ms: int = 100,
        allowed_live_environment_kinds: Sequence[str] = ("single_player", "sandbox"),
        release_failure_action: str = "stop",
    ) -> None:
        if max_observation_age_ms <= 0:
            raise ValueError("max_observation_age_ms must be > 0")
        self._clock = clock
        self._input_service = input_service
        self._max_observation_age_ms = max_observation_age_ms
        self._allowed_live_kinds = frozenset(allowed_live_environment_kinds)
        self._release_failure_action = release_failure_action

        self._state: GuardState = GuardState.OBSERVE
        self._guard_epoch: int = 0
        self._permission_granted: bool = False
        self._last_stop_mono_ms: Optional[int] = None
        self._events: list[RiskEvent] = []
        self._deferred_evidence_queue: list[tuple[RiskEvent, Callable[[RiskEvent], None]]] = []

    @property
    def state(self) -> GuardState:
        return self._state

    @property
    def guard_epoch(self) -> int:
        return self._guard_epoch

    @property
    def permission_granted(self) -> bool:
        return self._permission_granted

    @property
    def events(self) -> tuple[RiskEvent, ...]:
        return tuple(self._events)

    @property
    def pending_evidence_count(self) -> int:
        return len(self._deferred_evidence_queue)

    def arm(
        self,
        observation: Observation,
        *,
        environment_kind: str,
        live_input: bool,
        window_focused: bool,
        calibration_valid: bool = True,
        stop_self_check_passed: bool = True,
        visible_alerts: Sequence[VisibleAlert] = (),
    ) -> int:
        """Explicit OBSERVE -> ARMED transition after verifying all safety prerequisites."""
        if self._state != GuardState.OBSERVE:
            raise GuardTransitionError(
                f"arm() requires OBSERVE state; current state is {self._state.value}"
            )
        self._verify_ready_for_arm(
            observation=observation,
            environment_kind=environment_kind,
            live_input=live_input,
            window_focused=window_focused,
            calibration_valid=calibration_valid,
            stop_self_check_passed=stop_self_check_passed,
            visible_alerts=visible_alerts,
        )
        self._guard_epoch += 1
        self._state = GuardState.ARMED
        self._permission_granted = False
        return self._guard_epoch

    def start_running(self, plan: Plan) -> None:
        """Explicit ARMED -> RUNNING transition bound to a plan matching current guard_epoch."""
        if self._state != GuardState.ARMED:
            raise GuardTransitionError(
                f"start_running() requires ARMED state; current state is {self._state.value}"
            )
        if plan.guard_epoch != self._guard_epoch:
            raise GuardTransitionError(
                f"Plan guard_epoch {plan.guard_epoch} != current guard_epoch {self._guard_epoch}"
            )
        if plan.is_expired(self._clock.now_mono_ms()):
            raise GuardTransitionError("Cannot start running with an expired plan")
        self._state = GuardState.RUNNING
        self._permission_granted = True

    def manual_rearm(
        self,
        new_observation: Observation,
        *,
        environment_kind: str,
        live_input: bool,
        window_focused: bool,
        calibration_valid: bool = True,
        visible_alerts: Sequence[VisibleAlert] = (),
    ) -> int:
        """Explicit human recovery PAUSED_RISK -> ARMED.

        Requires a fresh observation captured AFTER the pause, cleared alerts,
        and increments guard_epoch so paused-era replies can never resurrect.
        """
        if self._state != GuardState.PAUSED_RISK:
            raise GuardTransitionError(
                f"manual_rearm() only allowed from PAUSED_RISK; current state is {self._state.value}"
            )
        if (
            self._last_stop_mono_ms is not None
            and new_observation.captured_mono_ms <= self._last_stop_mono_ms
        ):
            raise GuardTransitionError(
                "manual_rearm() requires a new observation captured after the pause"
            )
        if self._input_service.held_controls:
            raise GuardTransitionError(
                "manual_rearm() refused while unconfirmed held controls remain in ledger"
            )

        self._verify_ready_for_arm(
            observation=new_observation,
            environment_kind=environment_kind,
            live_input=live_input,
            window_focused=window_focused,
            calibration_valid=calibration_valid,
            stop_self_check_passed=True,
            visible_alerts=visible_alerts,
        )
        self._guard_epoch += 1
        self._state = GuardState.ARMED
        self._permission_granted = False
        return self._guard_epoch

    def _verify_ready_for_arm(
        self,
        *,
        observation: Observation,
        environment_kind: str,
        live_input: bool,
        window_focused: bool,
        calibration_valid: bool,
        stop_self_check_passed: bool,
        visible_alerts: Sequence[VisibleAlert],
    ) -> None:
        now = self._clock.now_mono_ms()
        if live_input and environment_kind not in self._allowed_live_kinds:
            raise GuardTransitionError(
                f"live_input not permitted for environment_kind={environment_kind!r}"
            )
        if not stop_self_check_passed:
            raise GuardTransitionError("Stop self-check must pass before arming")
        if not calibration_valid:
            raise GuardTransitionError("Calibration must be valid before arming")
        if not window_focused:
            raise GuardTransitionError("Target window must be focused before arming")
        if not observation.capture_backend_healthy:
            raise GuardTransitionError("Capture backend must be healthy before arming")
        obs_age = observation.age_ms(now)
        if obs_age > self._max_observation_age_ms:
            raise GuardTransitionError(
                f"Observation too old ({obs_age}ms > {self._max_observation_age_ms}ms)"
            )
        if visible_alerts:
            raise GuardTransitionError(
                f"Visible risk alerts still present: {[a.kind for a in visible_alerts]}"
            )

    def evaluate_tick(
        self,
        observation: Observation,
        *,
        window_focused: bool,
        emergency_stop: bool = False,
        visible_alerts: Sequence[VisibleAlert] = (),
        cancel_callback: Optional[Callable[[], None]] = None,
        evidence_callback: Optional[Callable[[RiskEvent], None]] = None,
    ) -> Optional[RiskEvent]:
        """Run deterministic RiskGuard checks before any candidate generation or input."""
        now = self._clock.now_mono_ms()

        # Check independent lease watchdog even if caller hasn't triggered anything else.
        lease_report = self._input_service.check_lease_expiry()
        if lease_report is not None and self._state == GuardState.RUNNING:
            return self.trigger_stop(
                "lease_expired",
                observation=observation,
                cancel_callback=cancel_callback,
                evidence_callback=evidence_callback,
                detail="Independent input lease expired",
                preexisting_release_report=lease_report,
            )

        if self._state not in (GuardState.ARMED, GuardState.RUNNING):
            return None

        if emergency_stop:
            return self.trigger_stop(
                "manual_takeover",
                observation=observation,
                cancel_callback=cancel_callback,
                evidence_callback=evidence_callback,
                detail="Emergency stop / manual takeover requested",
            )

        if not window_focused:
            return self.trigger_stop(
                "focus_lost",
                observation=observation,
                cancel_callback=cancel_callback,
                evidence_callback=evidence_callback,
                detail="Target window lost focus",
            )

        if not observation.capture_backend_healthy:
            return self.trigger_stop(
                "stale_observation",
                observation=observation,
                cancel_callback=cancel_callback,
                evidence_callback=evidence_callback,
                detail="Capture backend reported unhealthy",
            )

        obs_age = observation.age_ms(now)
        if obs_age > self._max_observation_age_ms:
            return self.trigger_stop(
                "stale_observation",
                observation=observation,
                cancel_callback=cancel_callback,
                evidence_callback=evidence_callback,
                detail=f"Observation age {obs_age}ms exceeded {self._max_observation_age_ms}ms",
            )

        if visible_alerts:
            first_alert = visible_alerts[0]
            kind = (
                "disconnect"
                if first_alert.kind == "disconnect"
                else "verification_or_unknown_modal"
            )
            return self.trigger_stop(
                kind,
                observation=observation,
                evidence_region=first_alert.evidence_region,
                detector_version=first_alert.detector_version,
                cancel_callback=cancel_callback,
                evidence_callback=evidence_callback,
                detail=first_alert.detail or f"Visible alert detected: {first_alert.kind}",
            )

        return None

    def trigger_stop(
        self,
        kind: str,
        *,
        observation: Optional[Observation] = None,
        evidence_region: Optional[tuple[int, int, int, int]] = None,
        detector_version: str = "risk_guard_core_v1",
        cancel_callback: Optional[Callable[[], None]] = None,
        evidence_callback: Optional[Callable[[RiskEvent], None]] = None,
        detail: str = "",
        force_stop_session: bool = False,
        preexisting_release_report: Optional[ReleaseReport] = None,
    ) -> RiskEvent:
        """Stop-first critical path: revoke permission + increment epoch + release immediately."""
        t_start = self._clock.now_mono_ms()

        # 1. Atomically revoke permission & bump guard_epoch once per active cycle.
        first_stop = self._state not in (GuardState.PAUSED_RISK, GuardState.STOPPED)
        self._permission_granted = False
        if first_stop:
            self._guard_epoch += 1
            self._last_stop_mono_ms = t_start
            self._state = GuardState.STOPPED if force_stop_session else GuardState.PAUSED_RISK
        elif force_stop_session:
            self._state = GuardState.STOPPED

        t_revoked = self._clock.now_mono_ms()

        # 2. Immediately revoke lease and release all owned controls (never wait on cancel/disk).
        self._input_service.revoke_lease(self._guard_epoch)
        release_report = (
            preexisting_release_report
            if preexisting_release_report is not None
            else self._input_service.release_owned_controls(reason=kind)
        )
        t_released = self._clock.now_mono_ms()

        # 3. Escalate to STOPPED if release is partial, failed, or unknown.
        release_unconfirmed = release_report.status in (
            ReleaseStatus.PARTIAL_FAILURE,
            ReleaseStatus.FAILED,
            ReleaseStatus.UNKNOWN,
        )
        if release_unconfirmed and self._release_failure_action == "stop":
            self._state = GuardState.STOPPED

        action = "stop" if self._state == GuardState.STOPPED else "pause_for_review"

        # 4. Run cancellation best-effort AFTER release; never block or fail stop.
        post_errors: list[str] = []
        if first_stop and cancel_callback is not None:
            try:
                cancel_callback()
            except Exception as exc:  # noqa: BLE001
                post_errors.append(f"cancel_error:{type(exc).__name__}:{exc}")

        event = RiskEvent(
            kind=kind,
            detected_mono_ms=t_start,
            detected_display_time=self._clock.format_display_time(),
            observation_id=observation.observation_id if observation else None,
            frame_ref=observation.frame_ref if observation else None,
            evidence_region=evidence_region,
            detector_version=detector_version,
            guard_epoch=self._guard_epoch,
            action=action,
            release_status=release_report.status,
            triggered_to_revoke_ms=t_revoked - t_start,
            triggered_to_release_ms=t_released - t_start,
            detail=detail,
            release_report=release_report,
            post_stop_errors=tuple(post_errors),
        )
        self._events.append(event)

        # 5. Enqueue evidence write asynchronously (never blocks stop/release critical path).
        if first_stop and evidence_callback is not None:
            self._deferred_evidence_queue.append((event, evidence_callback))

        return event

    def flush_async_evidence(self) -> list[str]:
        """Drain queued async evidence writes; errors are captured and never re-enable input."""
        errors: list[str] = []
        while self._deferred_evidence_queue:
            event, cb = self._deferred_evidence_queue.pop(0)
            try:
                cb(event)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"evidence_error:{type(exc).__name__}:{exc}")
        return errors
