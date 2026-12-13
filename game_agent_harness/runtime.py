"""Feedback-driven short-skill runtime with fail-closed input boundaries."""

from __future__ import annotations

import copy
import itertools
from dataclasses import dataclass
import threading
from typing import Any, Callable, Optional, Protocol, Sequence, runtime_checkable

from game_agent_harness.clock import Clock
from game_agent_harness.config import RuntimeConfig
from game_agent_harness.contracts import (
    CandidateOption, CandidateSnapshot, Choice, GuardState, Observation, Plan,
    ReleaseStatus, SkillResult, SkillStatus,
)
from game_agent_harness.input_service import InputBackend, InputRejectedError
from game_agent_harness.risk_guard import GuardTransitionError, RiskEvent, RiskGuard, VisibleAlert


@runtime_checkable
class ManagerClient(Protocol):
    def create_plan(
        self, *, session_id: str, plan_generation: int, guard_epoch: int,
        observation: Observation, goal_hint: str, now_mono_ms: int,
        image_bytes: Optional[bytes] = None,
    ) -> Plan: ...


@runtime_checkable
class WorkerClient(Protocol):
    def select_choice(
        self, *, observation: Observation, plan: Plan, snapshot: CandidateSnapshot,
        now_mono_ms: int, image_bytes: Optional[bytes] = None,
    ) -> Choice: ...


# Must recapture and independently check the selected option, including focus,
# risk, scene and preconditions. None means the situation changed: discard it.
ReviewAction = Callable[[CandidateOption], Optional[Observation]]


class FixtureManager:
    """Deterministic zero-network Manager for offline tests."""

    def __init__(self, default_goal: str = "到达目标平台并站稳", plan_ttl_ms: int = 30_000) -> None:
        self._default_goal = default_goal
        self._plan_ttl_ms = plan_ttl_ms
        self._counter = itertools.count(1)

    def create_plan(
        self, *, session_id: str, plan_generation: int, guard_epoch: int,
        observation: Observation, goal_hint: str, now_mono_ms: int,
        image_bytes: Optional[bytes] = None,
    ) -> Plan:
        goal = goal_hint.strip() or self._default_goal
        return Plan(
            plan_id=f"fixture_plan_{next(self._counter)}", session_id=session_id,
            plan_generation=plan_generation, guard_epoch=guard_epoch, goal=goal,
            created_mono_ms=now_mono_ms, expires_mono_ms=now_mono_ms + self._plan_ttl_ms,
            provider="fixture", model=None, subgoals=(goal,),
        )


class RuleWorker:
    """Deterministic rule-based Worker stub; never produces raw OS events."""

    def __init__(
        self, selector: Optional[Callable[[Observation, Plan, CandidateSnapshot], str]] = None,
        choice_ttl_ms: int = 900,
    ) -> None:
        self._selector = selector
        self._choice_ttl_ms = choice_ttl_ms
        self._counter = itertools.count(1)

    def select_choice(
        self, *, observation: Observation, plan: Plan, snapshot: CandidateSnapshot,
        now_mono_ms: int, image_bytes: Optional[bytes] = None,
    ) -> Choice:
        if self._selector is not None:
            selected_id = self._selector(observation, plan, snapshot)
        else:
            passive = {"wait_and_observe", "request_review", "stop"}
            active = [o for o in snapshot.options if o.skill not in passive]
            selected_id = active[0].id if active else snapshot.options[0].id
        return Choice(
            choice_id=f"choice_{next(self._counter)}", session_id=snapshot.session_id,
            guard_epoch=snapshot.guard_epoch, plan_generation=plan.plan_generation,
            candidate_set_id=snapshot.candidate_set_id, observation_id=observation.observation_id,
            choice=selected_id, created_mono_ms=now_mono_ms,
            expires_mono_ms=now_mono_ms + self._choice_ttl_ms, source="rule_worker_stub",
        )


@dataclass
class ActiveSkillExecution:
    """One active pulse, optionally followed by visible target verification."""

    action_id: str
    session_id: str
    guard_epoch: int
    plan_generation: int
    candidate_set_id: str
    option: CandidateOption
    started_mono_ms: int
    expires_mono_ms: int
    held_control_id: Optional[str] = None
    press_id: Optional[str] = None
    origin_observation_id: str = ""
    origin_captured_mono_ms: int = 0
    input_completed: bool = False
    release_status: Optional[ReleaseStatus] = None
    feedback_deadline_mono_ms: int = 0
    target_samples: int = 0
    target_since_mono_ms: Optional[int] = None
    last_feedback_captured_mono_ms: int = -1
    moved_at_ms: Optional[int] = None
    click_deadline_ms: int = 0


@dataclass(frozen=True)
class RejectionRecord:
    mono_ms: int
    item_type: str
    reason: str
    item_guard_epoch: int
    current_guard_epoch: int


class AgentRuntime:
    """Coordinates immutable choices, short inputs, and observable outcomes.

    Worker/Manager calls never run under the runtime state lock. A separate
    input-service watchdog covers those blocking calls. Every input is checked
    again AFTER the Worker returns, against the original observation timestamp,
    current epoch, plan, snapshot, focus, and choice deadline. An action ID has
    at most one terminal result, including stop/release-failure paths.
    """

    _ACTIVE_SKILLS = frozenset({"traverse_edge", "move_short", "jump_short", "click_left"})
    _PASSIVE_SKILLS = frozenset({"wait_and_observe", "request_review", "stop"})

    def __init__(
        self, config: RuntimeConfig, clock: Clock, guard: RiskGuard, input_service: InputBackend,
        manager: Optional[ManagerClient] = None, worker: Optional[WorkerClient] = None,
        session_id: str = "session_default",
        client_region: Optional[tuple[int, int, int, int]] = None,
    ) -> None:
        self._config = config
        self._clock = clock
        self._guard = guard
        self._input = input_service
        self._manager = manager or FixtureManager()
        self._worker = worker or RuleWorker()
        self._session_id = session_id
        self._client_region = client_region
        self._lock = threading.RLock()
        self._step_lock = threading.Lock()
        self._plan_generation = 0
        self._accepted_plan_generation = 0
        self._active_plan: Optional[Plan] = None
        self._active_snapshot: Optional[CandidateSnapshot] = None
        self._snapshot_capture_ms: Optional[int] = None
        self._pending_choice: Optional[Choice] = None
        self._pending_snapshot: Optional[CandidateSnapshot] = None
        self._active_skill: Optional[ActiveSkillExecution] = None
        self._consumed_snapshot_ids: set[str] = set()
        self._terminal_action_ids: set[str] = set()
        self._edge_failure_counts: dict[str, int] = {}
        self._blocked_edges: set[str] = set()
        self._results: list[SkillResult] = []
        self._rejections: list[RejectionRecord] = []
        self._action_counter = itertools.count(1)
        self._result_counter = itertools.count(1)
        self._snapshot_counter = itertools.count(1)

    @property
    def session_id(self) -> str:
        return self._session_id

    def _sync_guard_state(self) -> None:
        if self._guard.state not in (GuardState.ARMED, GuardState.RUNNING) or (
            self._active_plan is not None and self._active_plan.guard_epoch != self._guard.guard_epoch
        ):
            self._invalidate_in_flight()

    @property
    def active_plan(self) -> Optional[Plan]:
        with self._lock:
            self._sync_guard_state()
            return self._active_plan

    @property
    def active_skill(self) -> Optional[ActiveSkillExecution]:
        with self._lock:
            self._sync_guard_state()
            return copy.deepcopy(self._active_skill)

    @property
    def pending_choice(self) -> Optional[Choice]:
        with self._lock:
            self._sync_guard_state()
            return self._pending_choice

    @property
    def blocked_edges(self) -> frozenset[str]:
        with self._lock:
            return frozenset(self._blocked_edges)

    @property
    def results(self) -> tuple[SkillResult, ...]:
        with self._lock:
            self._sync_guard_state()
            return tuple(copy.deepcopy(self._results))

    @property
    def rejections(self) -> tuple[RejectionRecord, ...]:
        with self._lock:
            return tuple(self._rejections)

    def _record_terminal(
        self, skill: ActiveSkillExecution, status: SkillStatus, evidence: dict[str, Any],
        release_status: Optional[ReleaseStatus] = None,
    ) -> None:
        if skill.action_id in self._terminal_action_ids:
            return
        self._terminal_action_ids.add(skill.action_id)
        self._results.append(SkillResult(
            result_id=f"res_{next(self._result_counter)}", session_id=skill.session_id,
            guard_epoch=skill.guard_epoch, plan_generation=skill.plan_generation,
            candidate_set_id=skill.candidate_set_id, action_id=skill.action_id,
            skill=skill.option.skill, status=status, started_mono_ms=skill.started_mono_ms,
            ended_mono_ms=self._clock.now_mono_ms(), evidence=copy.deepcopy(evidence),
            release_status=release_status,
        ))

    def _invalidate_in_flight(
        self, *, status: SkillStatus = SkillStatus.ABORTED_RISK, reason: str = "guard_stop",
        release_status: Optional[ReleaseStatus] = None, stopped_epoch: Optional[int] = None,
    ) -> None:
        with self._lock:
            # A stop completion can race manual rearm. Never erase an object
            # created in a newer authorized generation, even if this cleanup
            # was delayed behind a different controller thread.
            def invalidated(item) -> bool:
                return item is not None and (stopped_epoch is None or item.guard_epoch <= stopped_epoch)

            if release_status is None and self._guard.events:
                release_status = self._guard.events[-1].release_status
            if invalidated(self._active_skill):
                skill, self._active_skill = self._active_skill, None
                self._record_terminal(skill, status, {
                    "reason": reason, "success_scope": "none", "game_outcome_confirmed": False,
                }, release_status)
            if invalidated(self._pending_choice):
                self._pending_choice = None
            if invalidated(self._pending_snapshot):
                self._pending_snapshot = None
            if invalidated(self._active_snapshot):
                self._active_snapshot = None
            if self._active_snapshot is None and self._pending_snapshot is None:
                self._snapshot_capture_ms = None
            if invalidated(self._active_plan):
                self._active_plan = None

    @staticmethod
    def _deferred_cancellation(callback: Optional[Callable[[], None]]):
        """Let the Guard start a daemon, but keep arbitrary code behind cleanup.

        No background task mutates runtime execution state. In particular, a
        delayed cancellation cannot erase a plan accepted after manual rearm.
        """
        ready = threading.Event()
        if callback is None:
            return None, ready

        def cancel() -> None:
            ready.wait()
            callback()
        return cancel, ready

    def _evaluate_guard_tick(
        self, observation: Observation, *, window_focused: bool, emergency_stop: bool = False,
        visible_alerts: Sequence[VisibleAlert] = (), cancel_callback: Optional[Callable[[], None]] = None,
        evidence_callback: Optional[Callable[[RiskEvent], None]] = None,
    ) -> Optional[RiskEvent]:
        cancel, ready = self._deferred_cancellation(cancel_callback)
        try:
            event = self._guard.evaluate_tick(
                observation, window_focused=window_focused, emergency_stop=emergency_stop,
                visible_alerts=visible_alerts, cancel_callback=cancel, evidence_callback=evidence_callback,
            )
            if event is not None:
                self._invalidate_in_flight(
                    reason=event.kind, release_status=event.release_status, stopped_epoch=event.guard_epoch,
                )
            return event
        finally:
            ready.set()

    def _stop(
        self, kind: str, *, observation: Optional[Observation] = None, detail: str = "",
        cancel_callback: Optional[Callable[[], None]] = None,
        evidence_callback: Optional[Callable[[RiskEvent], None]] = None,
        force_stop_session: bool = False, status: SkillStatus = SkillStatus.ABORTED_RISK,
    ) -> RiskEvent:
        cancel, ready = self._deferred_cancellation(cancel_callback)
        try:
            event = self._guard.trigger_stop(
                kind, observation=observation, detail=detail, force_stop_session=force_stop_session,
                cancel_callback=cancel, evidence_callback=evidence_callback,
            )
            self._invalidate_in_flight(
                status=status, reason=kind, release_status=event.release_status, stopped_epoch=event.guard_epoch,
            )
            return event
        finally:
            ready.set()

    def stop_session(
        self, kind: str = "session_complete", *, observation: Optional[Observation] = None,
        cancel_callback: Optional[Callable[[], None]] = None,
        evidence_callback: Optional[Callable[[RiskEvent], None]] = None, detail: str = "",
    ) -> RiskEvent:
        """Orderly stop: Guard revoke/release FIRST, then synchronous invalidation.

        This is suitable for a CLI finally block. It does not wait for arbitrary
        cancellation or evidence I/O and cannot protect against process death.
        """
        return self._stop(
            kind, observation=observation, detail=detail, force_stop_session=True,
            cancel_callback=cancel_callback, evidence_callback=evidence_callback,
        )

    def request_plan(
        self, observation: Observation, goal_hint: str = "", image_bytes: Optional[bytes] = None,
    ) -> Plan:
        with self._lock:
            self._sync_guard_state()
            self._plan_generation += 1
            generation = self._plan_generation
            epoch = self._guard.guard_epoch
        request = {
            "session_id": self._session_id, "plan_generation": generation, "guard_epoch": epoch,
            "observation": copy.deepcopy(observation), "goal_hint": goal_hint,
            "now_mono_ms": self._clock.now_mono_ms(),
        }
        if image_bytes is not None:
            request["image_bytes"] = image_bytes
        return self._manager.create_plan(**request)

    def _reject(self, item_type: str, reason: str, epoch: int) -> bool:
        self._rejections.append(RejectionRecord(
            self._clock.now_mono_ms(), item_type, reason, epoch, self._guard.guard_epoch,
        ))
        return False

    def accept_plan(self, plan: Plan) -> bool:
        with self._lock:
            self._sync_guard_state()
            now = self._clock.now_mono_ms()
            if self._guard.state not in (GuardState.ARMED, GuardState.RUNNING):
                return self._reject("plan", f"guard_state:{self._guard.state.value}", plan.guard_epoch)
            if plan.session_id != self._session_id:
                return self._reject("plan", "session_mismatch", plan.guard_epoch)
            if plan.guard_epoch != self._guard.guard_epoch:
                return self._reject("plan", "stale_guard_epoch", plan.guard_epoch)
            if now >= plan.expires_mono_ms or plan.created_mono_ms > now:
                return self._reject("plan", "plan_expired_or_future", plan.guard_epoch)
            if plan.plan_generation != self._plan_generation or plan.plan_generation <= self._accepted_plan_generation:
                return self._reject("plan", "stale_or_unrequested_plan_generation", plan.guard_epoch)
            if self._active_skill is not None:
                # Never silently orphan an existing press/terminal result when
                # a newer Manager reply arrives. Finish/cancel it explicitly.
                return self._reject("plan", "busy_active_skill", plan.guard_epoch)
            if self._guard.state == GuardState.ARMED:
                try:
                    self._guard.start_running(plan)
                except GuardTransitionError:
                    return self._reject("plan", "guard_transition_rejected", plan.guard_epoch)
            self._accepted_plan_generation = plan.plan_generation
            self._active_plan = plan
            self._pending_choice = None
            self._pending_snapshot = None
            self._active_snapshot = None
            self._snapshot_capture_ms = None
            return True

    def build_candidate_snapshot(
        self, observation: Observation, options: Sequence[CandidateOption],
    ) -> CandidateSnapshot:
        with self._lock:
            age = self._clock.now_mono_ms() - observation.captured_mono_ms
            if (observation.session_id != self._session_id or not observation.capture_backend_healthy
                    or not 0 <= age <= self._config.runtime["max_observation_age_ms"]):
                raise ValueError("Candidate snapshot requires a fresh healthy observation in this session")
            filtered = [copy.deepcopy(option) for option in options
                        if option.args.get("edge_id") not in self._blocked_edges]
            if not filtered:
                filtered = [CandidateOption("wait", "wait_and_observe", {}, "无可用已验证路线，松键并等待可靠新画面")]
            snapshot = CandidateSnapshot(
                candidate_set_id=f"cs_{next(self._snapshot_counter)}", session_id=self._session_id,
                guard_epoch=self._guard.guard_epoch, observation_id=observation.observation_id,
                created_mono_ms=self._clock.now_mono_ms(), options=tuple(filtered),
                max_candidate_options=self._config.runtime["max_candidate_options"],
            )
            # Keep a private copy; frozen dataclasses alone do not freeze args.
            self._active_snapshot = copy.deepcopy(snapshot)
            self._snapshot_capture_ms = observation.captured_mono_ms
            return snapshot

    def accept_choice(self, choice: Choice, snapshot: CandidateSnapshot) -> bool:
        return self._accept_choice(choice, snapshot, None)

    def _accept_choice(self, choice: Choice, snapshot: CandidateSnapshot, reviewed: Optional[Observation]) -> bool:
        with self._lock:
            self._sync_guard_state()
            now = self._clock.now_mono_ms()
            if self._guard.state != GuardState.RUNNING or not self._guard.permission_granted:
                return self._reject("choice", f"guard_not_running:{self._guard.state.value}", choice.guard_epoch)
            plan = self._active_plan
            if plan is None:
                return self._reject("choice", "no_active_plan", choice.guard_epoch)
            if choice.session_id != self._session_id or snapshot.session_id != self._session_id:
                return self._reject("choice", "session_mismatch", choice.guard_epoch)
            if choice.guard_epoch != self._guard.guard_epoch or snapshot.guard_epoch != self._guard.guard_epoch:
                return self._reject("choice", "stale_guard_epoch", choice.guard_epoch)
            if choice.plan_generation != plan.plan_generation:
                return self._reject("choice", "stale_plan_generation", choice.guard_epoch)
            if plan.guard_epoch != self._guard.guard_epoch or now >= plan.expires_mono_ms:
                return self._reject("choice", "plan_expired", choice.guard_epoch)
            if (self._active_snapshot is None or snapshot != self._active_snapshot
                    or snapshot.candidate_set_id in self._consumed_snapshot_ids):
                return self._reject("choice", "inactive_or_modified_snapshot", choice.guard_epoch)
            if choice.candidate_set_id != snapshot.candidate_set_id:
                return self._reject("choice", "candidate_set_mismatch", choice.guard_epoch)
            if choice.observation_id != snapshot.observation_id:
                return self._reject("choice", "observation_mismatch", choice.guard_epoch)
            limit = self._config.runtime["max_observation_age_ms"]
            if reviewed is not None:
                if (reviewed.session_id != self._session_id or reviewed.is_duplicate_frame
                        or not reviewed.capture_backend_healthy or reviewed.observation_id == snapshot.observation_id
                        or not snapshot.created_mono_ms < reviewed.captured_mono_ms <= now
                        or now - reviewed.captured_mono_ms > limit):
                    return self._reject("choice", "invalid_action_review", choice.guard_epoch)
                # The inference may take longer than a frame lease. Only the
                # decision has a longer TTL. The input lease uses the NEW frame.
                limit = self._config.worker["deadline_ms"]
            if (self._snapshot_capture_ms is None or snapshot.created_mono_ms > now
                    or not 0 <= now - self._snapshot_capture_ms <= limit):
                return self._reject("choice", "snapshot_observation_expired", choice.guard_epoch)
            if choice.created_mono_ms < snapshot.created_mono_ms or choice.created_mono_ms > now or now >= choice.expires_mono_ms:
                return self._reject("choice", "choice_expired_or_future", choice.guard_epoch)
            if snapshot.get(choice.choice) is None:
                return self._reject("choice", "choice_not_in_snapshot", choice.guard_epoch)
            if self._pending_choice is not None or self._active_skill is not None:
                return self._reject("choice", "busy_active_or_pending", choice.guard_epoch)
            self._pending_choice = choice
            self._pending_snapshot = self._active_snapshot
            self._consumed_snapshot_ids.add(snapshot.candidate_set_id)
            self._active_snapshot = None
            return True

    def step(
        self, observation: Observation, *, candidate_options: Sequence[CandidateOption],
        image_bytes: Optional[bytes] = None,
        window_focused: bool = True, emergency_stop: bool = False,
        visible_alerts: Sequence[VisibleAlert] = (), cancel_callback: Optional[Callable[[], None]] = None,
        evidence_callback: Optional[Callable[[RiskEvent], None]] = None, skill_duration_ms: int = 120,
        review_action: Optional[ReviewAction] = None,
    ) -> Optional[RiskEvent]:
        """Guard -> lease -> Worker -> RECHECK -> bounded input/visual feedback."""
        observation = copy.deepcopy(observation)
        callbacks = dict(cancel_callback=cancel_callback, evidence_callback=evidence_callback)
        event = self._evaluate_guard_tick(
            observation, window_focused=window_focused, emergency_stop=emergency_stop,
            visible_alerts=visible_alerts, **callbacks,
        )
        if event is not None:
            return event
        # A second caller can still stop the Guard above while the first Worker
        # is blocked, but cannot start a second pending Worker/action.
        if not self._step_lock.acquire(blocking=False):
            return None
        try:
            return self._step_impl(
                observation, candidate_options=candidate_options, window_focused=window_focused,
                visible_alerts=visible_alerts, skill_duration_ms=skill_duration_ms,
                image_bytes=image_bytes, review_action=review_action, **callbacks,
            )
        finally:
            self._step_lock.release()

    def _step_impl(
        self, observation: Observation, *, candidate_options: Sequence[CandidateOption],
        window_focused: bool, visible_alerts: Sequence[VisibleAlert], skill_duration_ms: int,
        image_bytes: Optional[bytes], review_action: Optional[ReviewAction],
        cancel_callback: Optional[Callable[[], None]],
        evidence_callback: Optional[Callable[[RiskEvent], None]],
    ) -> Optional[RiskEvent]:
        callbacks = dict(cancel_callback=cancel_callback, evidence_callback=evidence_callback)
        with self._lock:
            self._sync_guard_state()
            plan = self._active_plan
            if self._guard.state != GuardState.RUNNING or plan is None:
                return None
            if self._clock.now_mono_ms() >= plan.expires_mono_ms:
                return self._stop("plan_expired", observation=observation, status=SkillStatus.EXPIRED, **callbacks)
            if type(skill_duration_ms) is not int or not 0 < skill_duration_ms <= self._config.runtime["rolling_window_ms"]:
                return self._stop("invalid_skill_duration", observation=observation, **callbacks)
        try:
            self._input.grant_or_renew_lease(
                session_id=self._session_id, guard_epoch=plan.guard_epoch, observation=observation,
                max_observation_age_ms=self._config.runtime["max_observation_age_ms"],
            )
        except Exception as exc:
            detail = str(exc) if isinstance(exc, InputRejectedError) else type(exc).__name__
            return self._stop("lease_rejected", observation=observation, detail=detail, **callbacks)
        with self._lock:
            self._sync_guard_state()
            if self._guard.state != GuardState.RUNNING or self._active_plan != plan:
                return None
            if self._active_skill is not None:
                if self._active_skill.moved_at_ms is not None:
                    return self._confirm_click(self._active_skill, observation, candidate_options, **callbacks)
                return self._advance_active_skill(observation, **callbacks)
            if self._config.live_input and review_action is None:
                return self._stop("missing_live_review", observation=observation, **callbacks)
            try:
                snapshot = self.build_candidate_snapshot(observation, candidate_options)
            except Exception as exc:
                return self._stop("invalid_candidates", observation=observation, detail=type(exc).__name__, **callbacks)
        try:
            request = {
                "observation": copy.deepcopy(observation), "plan": plan,
                "snapshot": copy.deepcopy(snapshot), "now_mono_ms": self._clock.now_mono_ms(),
            }
            if image_bytes is not None:
                request["image_bytes"] = image_bytes
            choice = self._worker.select_choice(**request)
        except Exception as exc:
            return self._stop("worker_error", observation=observation, detail=type(exc).__name__, **callbacks)
        reviewed = None
        if review_action is not None and isinstance(choice, Choice):
            selected = snapshot.get(choice.choice)
            if selected is None:
                return self._stop("invalid_choice", observation=observation, **callbacks)
            try:
                reviewed = review_action(copy.deepcopy(selected))
            except Exception as exc:
                return self._stop("review_failed", observation=observation, detail=type(exc).__name__, **callbacks)
            if reviewed is None or reviewed.scene_id != observation.scene_id:
                with self._lock:
                    self._reject("choice", "precondition_changed", choice.guard_epoch)
                    self._active_snapshot = None
                return None
            observation = reviewed
        event = self._evaluate_guard_tick(
            observation, window_focused=window_focused, visible_alerts=visible_alerts, **callbacks,
        )
        if event is not None:
            return event
        with self._lock:
            if not isinstance(choice, Choice):
                return self._stop("invalid_choice", observation=observation, **callbacks)
            if not self._accept_choice(choice, snapshot, reviewed):
                return None
            # Resolve only our private immutable-in-practice snapshot, never a
            # mutable object retained by the Worker/caller.
            assert self._pending_snapshot is not None
            option = copy.deepcopy(self._pending_snapshot.resolve(choice.choice))
            self._pending_choice = None
            self._pending_snapshot = None
            now = self._clock.now_mono_ms()
            skill = ActiveSkillExecution(
                action_id=f"act_{next(self._action_counter)}", session_id=self._session_id,
                guard_epoch=choice.guard_epoch, plan_generation=choice.plan_generation,
                candidate_set_id=snapshot.candidate_set_id, option=option,
                started_mono_ms=now, expires_mono_ms=now + skill_duration_ms,
                origin_observation_id=observation.observation_id,
                origin_captured_mono_ms=observation.captured_mono_ms,
                last_feedback_captured_mono_ms=observation.captured_mono_ms,
            )
            self._active_skill = skill
            if option.skill in self._PASSIVE_SKILLS:
                try:
                    report = self._input.release_owned_controls(reason=option.skill)
                except Exception as exc:
                    return self._stop("release_failed", observation=observation, detail=type(exc).__name__, **callbacks)
                if report.status != ReleaseStatus.API_ACCEPTED or report.remaining_ledger_controls:
                    return self._stop("release_failed", observation=observation, **callbacks)
                self._active_skill = None
                self._record_terminal(skill, SkillStatus.SUCCEEDED, {
                    "passive_skill": True, "success_scope": "control_command_only", "game_outcome_confirmed": False,
                }, report.status)
                if option.skill in ("stop", "request_review"):
                    return self._stop(
                        "worker_stop" if option.skill == "stop" else "review_requested",
                        observation=observation, force_stop_session=option.skill == "stop", **callbacks,
                    )
                return None
            click = option.skill == "click_left"
            key = "mouse_left" if click else option.args.get("key")
            if option.skill not in self._ACTIVE_SKILLS or not isinstance(key, str) or not key.strip():
                return self._stop("unsupported_skill_or_key", observation=observation, status=SkillStatus.FAILED, **callbacks)
            effect = "target_effect" in option.args
            target = option.args.get("target_effect" if effect else "target_platform")
            field = "observed_effect" if effect else "platform_id"
            if self._config.live_input and (not target or target == observation.player_state.get(field)):
                return self._stop("missing_distinct_visual_target", observation=observation, **callbacks)
            if target is not None and (not isinstance(target, str) or not target.strip()):
                return self._stop("invalid_target_platform", observation=observation, status=SkillStatus.FAILED, **callbacks)
            skill.held_control_id = key.lower()
            skill.press_id = f"press_{skill.action_id}"
            skill.feedback_deadline_mono_ms = (
                skill.expires_mono_ms + self._config.runtime["target_stable_ms"]
                + self._config.runtime["rolling_window_ms"]
                + self._config.runtime["max_observation_age_ms"] * self._config.runtime["landing_samples"]
            )
            try:
                # The backend independently rechecks focus/epoch/lease/deadline
                # immediately before the OS boundary, including the Worker gap.
                self._input.grant_or_renew_lease(
                    session_id=self._session_id, guard_epoch=skill.guard_epoch, observation=observation,
                    max_observation_age_ms=self._config.runtime["max_observation_age_ms"],
                )
                if click:
                    point = option.args.get("client_point")
                    if (self._client_region is None or not isinstance(point, (list, tuple))
                            or len(point) != 2 or any(type(v) is not int for v in point)):
                        raise InputRejectedError("Missing calibrated client point")
                    left, top, right, bottom = self._client_region
                    x, y = left + point[0], top + point[1]
                    if not (left <= x < right and top <= y < bottom):
                        raise InputRejectedError("Point outside bound client")
                    skill.click_deadline_ms = min(choice.expires_mono_ms, plan.expires_mono_ms,
                                                  now + self._config.runtime["max_observation_age_ms"])
                    self._input.move_cursor(x, y, session_id=skill.session_id, guard_epoch=skill.guard_epoch,
                                            expires_mono_ms=skill.click_deadline_ms)
                    skill.moved_at_ms = self._clock.now_mono_ms()
                    return None
                self._input.press(
                    skill.held_control_id, kind="key", press_id=skill.press_id,
                    session_id=skill.session_id, guard_epoch=skill.guard_epoch,
                    expires_mono_ms=skill.expires_mono_ms + 20,
                )
            except Exception as exc:
                detail = str(exc) if isinstance(exc, InputRejectedError) else type(exc).__name__
                return self._stop("input_rejected", observation=observation, detail=detail, status=SkillStatus.FAILED, **callbacks)
        return None

    def _confirm_click(self, skill, observation, options, **callbacks):
        """A move never implies a click. Require the same legal edge after moving."""
        now = self._clock.now_mono_ms()
        if now >= skill.click_deadline_ms:
            return self._stop("click_expired", observation=observation, **callbacks)
        if observation.is_duplicate_frame or observation.captured_mono_ms <= skill.moved_at_ms:
            return None
        if skill.option not in options or observation.observation_id == skill.origin_observation_id:
            return self._stop("click_target_changed", observation=observation, **callbacks)
        # The pulse starts at actual button down, not at cursor movement.
        delta = now - skill.started_mono_ms
        skill.expires_mono_ms += delta
        skill.feedback_deadline_mono_ms += delta
        skill.moved_at_ms = None
        try:
            self._input.press("mouse_left", kind="mouse_button", press_id=skill.press_id,
                              session_id=skill.session_id, guard_epoch=skill.guard_epoch,
                              expires_mono_ms=skill.expires_mono_ms + 20)
        except Exception as exc:
            return self._stop("input_rejected", observation=observation, detail=type(exc).__name__,
                              status=SkillStatus.FAILED, **callbacks)
        return None

    def release_due(self) -> Optional[RiskEvent]:
        """Release on time even between frames. Never synthesize fresh feedback."""
        with self._lock:
            self._sync_guard_state()
            skill = self._active_skill
            if (skill is not None and skill.moved_at_ms is None and not skill.input_completed
                    and self._clock.now_mono_ms() >= skill.expires_mono_ms):
                try:
                    self._release_active_input(skill)
                except Exception as exc:
                    return self._stop("release_failed", detail=type(exc).__name__)
        return None

    def _release_active_input(self, skill: ActiveSkillExecution) -> None:
        if skill.input_completed:
            return
        if skill.held_control_id is not None and skill.press_id is not None:
            if skill.held_control_id not in self._input.held_controls:
                raise InputRejectedError("Owned press disappeared before normal completion")
            self._input.release(
                skill.held_control_id, press_id=skill.press_id,
                session_id=skill.session_id, guard_epoch=skill.guard_epoch,
            )
        skill.input_completed = True
        skill.release_status = ReleaseStatus.API_ACCEPTED

    def _advance_active_skill(
        self, observation: Observation, *, cancel_callback: Optional[Callable[[], None]],
        evidence_callback: Optional[Callable[[RiskEvent], None]],
    ) -> Optional[RiskEvent]:
        skill = self._active_skill
        if skill is None:
            return None
        now = self._clock.now_mono_ms()
        if now < skill.expires_mono_ms:
            return None
        callbacks = dict(cancel_callback=cancel_callback, evidence_callback=evidence_callback)
        try:
            self._release_active_input(skill)
        except Exception as exc:
            detail = str(exc) if isinstance(exc, InputRejectedError) else type(exc).__name__
            return self._stop("release_failed", observation=observation, detail=detail, **callbacks)
        self._sync_guard_state()
        if self._active_skill is not skill:
            return None
        effect = "target_effect" in skill.option.args
        target_key = "target_effect" if effect else "target_platform"
        observed_key = "observed_effect" if effect else "platform_id"
        target = skill.option.args.get(target_key)
        if target is None:
            # Backward-compatible pulse result, expressly NOT an edge traversal
            # or game success claim. CLI/reporting must keep this scope distinct.
            self._active_skill = None
            self._record_terminal(skill, SkillStatus.SUCCEEDED, {
                "completed_at": now, "success_scope": "input_sequence_only", "game_outcome_confirmed": False,
                "origin_observation_id": skill.origin_observation_id,
            }, skill.release_status)
            return None
        if (not observation.is_duplicate_frame
                and observation.captured_mono_ms > skill.last_feedback_captured_mono_ms
                and observation.captured_mono_ms >= skill.expires_mono_ms):
            skill.last_feedback_captured_mono_ms = observation.captured_mono_ms
            visible_target = (
                observation.player_state.get(observed_key) == target
                and observed_key not in observation.unknown_fields
                and observation.player_state.get("grounded", True) is not False
            )
            if visible_target:
                skill.target_samples += 1
                if skill.target_since_mono_ms is None:
                    skill.target_since_mono_ms = observation.captured_mono_ms
            else:
                skill.target_samples = 0
                skill.target_since_mono_ms = None
        stable_ms = (
            skill.last_feedback_captured_mono_ms - skill.target_since_mono_ms
            if skill.target_since_mono_ms is not None else 0
        )
        if skill.target_samples >= self._config.runtime["landing_samples"] and stable_ms >= self._config.runtime["target_stable_ms"]:
            self._active_skill = None
            self._record_terminal(skill, SkillStatus.SUCCEEDED, {
                "success_scope": "visible_effect" if effect else "visible_target_platform",
                "game_outcome_confirmed": True, target_key: target, "target_samples": skill.target_samples,
                "target_stable_ms": stable_ms, "observation_id": observation.observation_id,
                "frame_ref": observation.frame_ref, "verification_source": "screen_pixels",
            }, skill.release_status)
        elif now >= skill.feedback_deadline_mono_ms:
            self._active_skill = None
            edge_id = skill.option.args.get("edge_id")
            blocked = self.record_edge_failure(edge_id) if isinstance(edge_id, str) else False
            self._record_terminal(skill, SkillStatus.FAILED, {
                "reason": "target_not_verified", "success_scope": "none", "game_outcome_confirmed": False,
                target_key: target, "edge_blocked": blocked, "requires_replan": True,
            }, skill.release_status)
            self._active_plan = None
            self._active_snapshot = None
            self._pending_choice = None
            self._pending_snapshot = None
        return None

    def _finish_active_skill(self, status: SkillStatus, *, evidence: dict[str, Any]) -> None:
        """Compatibility helper; visible target success is decided only by feedback."""
        with self._lock:
            skill = self._active_skill
            if skill is None:
                return
            self._release_active_input(skill)
            if status == SkillStatus.SUCCEEDED and any(
                skill.option.args.get(k) is not None for k in ("target_platform", "target_effect")
            ):
                raise ValueError("Target-bearing skills require visible feedback verification")
            self._active_skill = None
            evidence = {**evidence, "success_scope": "input_sequence_only", "game_outcome_confirmed": False}
            self._record_terminal(skill, status, evidence, skill.release_status)

    def record_edge_failure(self, edge_id: str) -> bool:
        with self._lock:
            count = self._edge_failure_counts.get(edge_id, 0) + 1
            self._edge_failure_counts[edge_id] = count
            if count >= self._config.runtime["max_same_edge_failures"]:
                self._blocked_edges.add(edge_id)
                return True
            return False
