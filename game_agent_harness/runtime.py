"""V3.0 Runtime scheduler, pluggable Manager/Worker/Executor interfaces, and fixture loop."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any, Callable, Optional, Protocol, Sequence, runtime_checkable

from game_agent_harness.clock import Clock
from game_agent_harness.config import RuntimeConfig
from game_agent_harness.contracts import (
    CandidateOption,
    CandidateSnapshot,
    Choice,
    GuardState,
    Observation,
    Plan,
    SkillResult,
    SkillStatus,
)
from game_agent_harness.input_service import InputBackend, InputRejectedError
from game_agent_harness.risk_guard import RiskEvent, RiskGuard, VisibleAlert


@runtime_checkable
class ManagerClient(Protocol):
    """Pluggable stage-level Manager (fixture by default; cloud provider in Batch 3)."""

    def create_plan(
        self,
        *,
        session_id: str,
        plan_generation: int,
        guard_epoch: int,
        observation: Observation,
        goal_hint: str,
        now_mono_ms: int,
    ) -> Plan: ...


@runtime_checkable
class WorkerClient(Protocol):
    """Pluggable short-skill selector returning a Choice for a CandidateSnapshot."""

    def select_choice(
        self,
        *,
        observation: Observation,
        plan: Plan,
        snapshot: CandidateSnapshot,
        now_mono_ms: int,
    ) -> Choice: ...


class FixtureManager:
    """Deterministic zero-network Manager for V3.0 baseline and offline tests."""

    def __init__(self, default_goal: str = "到达目标平台并站稳", plan_ttl_ms: int = 30_000) -> None:
        self._default_goal = default_goal
        self._plan_ttl_ms = plan_ttl_ms
        self._counter = itertools.count(1)

    def create_plan(
        self,
        *,
        session_id: str,
        plan_generation: int,
        guard_epoch: int,
        observation: Observation,
        goal_hint: str,
        now_mono_ms: int,
    ) -> Plan:
        goal = goal_hint.strip() or self._default_goal
        return Plan(
            plan_id=f"fixture_plan_{next(self._counter)}",
            session_id=session_id,
            plan_generation=plan_generation,
            guard_epoch=guard_epoch,
            goal=goal,
            created_mono_ms=now_mono_ms,
            expires_mono_ms=now_mono_ms + self._plan_ttl_ms,
            provider="fixture",
            model=None,
            subgoals=(goal,),
        )


class RuleWorker:
    """Deterministic rule-based Worker stub for offline harness testing."""

    def __init__(
        self,
        selector: Optional[Callable[[Observation, Plan, CandidateSnapshot], str]] = None,
        choice_ttl_ms: int = 900,
    ) -> None:
        self._selector = selector
        self._choice_ttl_ms = choice_ttl_ms
        self._counter = itertools.count(1)

    def select_choice(
        self,
        *,
        observation: Observation,
        plan: Plan,
        snapshot: CandidateSnapshot,
        now_mono_ms: int,
    ) -> Choice:
        if self._selector is not None:
            selected_id = self._selector(observation, plan, snapshot)
        else:
            # Prefer first non-wait/ask/stop option, else first option.
            passive = {"wait_and_observe", "request_review", "stop"}
            active = [o for o in snapshot.options if o.skill not in passive]
            selected_id = active[0].id if active else snapshot.options[0].id
        return Choice(
            choice_id=f"choice_{next(self._counter)}",
            session_id=snapshot.session_id,
            guard_epoch=snapshot.guard_epoch,
            plan_generation=plan.plan_generation,
            candidate_set_id=snapshot.candidate_set_id,
            observation_id=observation.observation_id,
            choice=selected_id,
            created_mono_ms=now_mono_ms,
            expires_mono_ms=now_mono_ms + self._choice_ttl_ms,
            source="rule_worker_stub",
        )


@dataclass
class ActiveSkillExecution:
    """Tracks the single active short skill in flight (max_active_skills=1)."""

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


@dataclass(frozen=True)
class RejectionRecord:
    """Recorded whenever a stale/invalid Plan or Choice is rejected."""

    mono_ms: int
    item_type: str  # "plan" or "choice"
    reason: str
    item_guard_epoch: int
    current_guard_epoch: int


class AgentRuntime:
    """V3.0 Runtime coordinating RiskGuard, Manager, Worker, and InputBackend."""

    def __init__(
        self,
        config: RuntimeConfig,
        clock: Clock,
        guard: RiskGuard,
        input_service: InputBackend,
        manager: Optional[ManagerClient] = None,
        worker: Optional[WorkerClient] = None,
        session_id: str = "session_default",
    ) -> None:
        self._config = config
        self._clock = clock
        self._guard = guard
        self._input = input_service
        self._manager: ManagerClient = manager or FixtureManager()
        self._worker: WorkerClient = worker or RuleWorker()
        self._session_id = session_id

        self._plan_generation: int = 0
        self._active_plan: Optional[Plan] = None
        self._active_snapshot: Optional[CandidateSnapshot] = None
        self._pending_choice: Optional[Choice] = None
        self._active_skill: Optional[ActiveSkillExecution] = None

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

    @property
    def active_plan(self) -> Optional[Plan]:
        return self._active_plan

    @property
    def active_skill(self) -> Optional[ActiveSkillExecution]:
        return self._active_skill

    @property
    def pending_choice(self) -> Optional[Choice]:
        return self._pending_choice

    @property
    def blocked_edges(self) -> frozenset[str]:
        return frozenset(self._blocked_edges)

    @property
    def results(self) -> tuple[SkillResult, ...]:
        return tuple(self._results)

    @property
    def rejections(self) -> tuple[RejectionRecord, ...]:
        return tuple(self._rejections)

    def _invalidate_in_flight(self) -> None:
        """Clear pending choices, snapshots, plans, and active skill on stop/pause."""
        now = self._clock.now_mono_ms()
        if self._active_skill is not None:
            skill = self._active_skill
            self._active_skill = None
            self._results.append(
                SkillResult(
                    result_id=f"res_{next(self._result_counter)}",
                    session_id=skill.session_id,
                    guard_epoch=skill.guard_epoch,
                    plan_generation=skill.plan_generation,
                    candidate_set_id=skill.candidate_set_id,
                    action_id=skill.action_id,
                    skill=skill.option.skill,
                    status=SkillStatus.ABORTED_RISK,
                    started_mono_ms=skill.started_mono_ms,
                    ended_mono_ms=now,
                    evidence={"reason": "guard_stop"},
                )
            )
        self._pending_choice = None
        self._active_snapshot = None
        self._active_plan = None

    def request_plan(self, observation: Observation, goal_hint: str = "") -> Plan:
        """Ask Manager for a fresh plan under the current guard_epoch."""
        self._plan_generation += 1
        plan = self._manager.create_plan(
            session_id=self._session_id,
            plan_generation=self._plan_generation,
            guard_epoch=self._guard.guard_epoch,
            observation=observation,
            goal_hint=goal_hint,
            now_mono_ms=self._clock.now_mono_ms(),
        )
        return plan

    def accept_plan(self, plan: Plan) -> bool:
        """Validate and install a Plan; rejects stale guard_epoch or expired plans."""
        now = self._clock.now_mono_ms()
        if self._guard.state not in (GuardState.ARMED, GuardState.RUNNING):
            self._rejections.append(
                RejectionRecord(now, "plan", f"guard_state:{self._guard.state.value}", plan.guard_epoch, self._guard.guard_epoch)
            )
            return False
        if plan.session_id != self._session_id:
            self._rejections.append(
                RejectionRecord(now, "plan", "session_mismatch", plan.guard_epoch, self._guard.guard_epoch)
            )
            return False
        if plan.guard_epoch != self._guard.guard_epoch:
            self._rejections.append(
                RejectionRecord(now, "plan", "stale_guard_epoch", plan.guard_epoch, self._guard.guard_epoch)
            )
            return False
        if plan.is_expired(now):
            self._rejections.append(
                RejectionRecord(now, "plan", "plan_expired", plan.guard_epoch, self._guard.guard_epoch)
            )
            return False

        self._active_plan = plan
        self._pending_choice = None
        self._active_snapshot = None
        if self._guard.state == GuardState.ARMED:
            self._guard.start_running(plan)
        return True

    def build_candidate_snapshot(
        self,
        observation: Observation,
        options: Sequence[CandidateOption],
    ) -> CandidateSnapshot:
        """Filter out blocked edges and freeze a CandidateSnapshot for the current epoch."""
        filtered: list[CandidateOption] = []
        for opt in options:
            edge_id = opt.args.get("edge_id")
            if isinstance(edge_id, str) and edge_id in self._blocked_edges:
                continue
            filtered.append(opt)
        if not filtered:
            filtered.append(
                CandidateOption(
                    id="wait",
                    skill="wait_and_observe",
                    args={},
                    description="无可用已验证路线，松键并等待可靠新画面",
                )
            )
        snapshot = CandidateSnapshot(
            candidate_set_id=f"cs_{next(self._snapshot_counter)}",
            session_id=self._session_id,
            guard_epoch=self._guard.guard_epoch,
            observation_id=observation.observation_id,
            created_mono_ms=self._clock.now_mono_ms(),
            options=tuple(filtered),
            max_candidate_options=self._config.runtime["max_candidate_options"],
        )
        self._active_snapshot = snapshot
        return snapshot

    def accept_choice(self, choice: Choice, snapshot: CandidateSnapshot) -> bool:
        """Validate a Worker Choice; rejects stale guard_epoch, expired, or mismatched replies."""
        now = self._clock.now_mono_ms()
        if self._guard.state != GuardState.RUNNING or not self._guard.permission_granted:
            self._rejections.append(
                RejectionRecord(now, "choice", f"guard_not_running:{self._guard.state.value}", choice.guard_epoch, self._guard.guard_epoch)
            )
            return False
        if self._active_plan is None:
            self._rejections.append(
                RejectionRecord(now, "choice", "no_active_plan", choice.guard_epoch, self._guard.guard_epoch)
            )
            return False
        if choice.session_id != self._session_id:
            self._rejections.append(
                RejectionRecord(now, "choice", "session_mismatch", choice.guard_epoch, self._guard.guard_epoch)
            )
            return False
        if choice.guard_epoch != self._guard.guard_epoch:
            self._rejections.append(
                RejectionRecord(now, "choice", "stale_guard_epoch", choice.guard_epoch, self._guard.guard_epoch)
            )
            return False
        if choice.plan_generation != self._active_plan.plan_generation:
            self._rejections.append(
                RejectionRecord(now, "choice", "stale_plan_generation", choice.guard_epoch, self._guard.guard_epoch)
            )
            return False
        if choice.candidate_set_id != snapshot.candidate_set_id:
            self._rejections.append(
                RejectionRecord(now, "choice", "candidate_set_mismatch", choice.guard_epoch, self._guard.guard_epoch)
            )
            return False
        if choice.is_expired(now):
            self._rejections.append(
                RejectionRecord(now, "choice", "choice_expired", choice.guard_epoch, self._guard.guard_epoch)
            )
            return False
        if snapshot.get(choice.choice) is None:
            self._rejections.append(
                RejectionRecord(now, "choice", "choice_not_in_snapshot", choice.guard_epoch, self._guard.guard_epoch)
            )
            return False
        if self._pending_choice is not None or self._active_skill is not None:
            # Enforce max_pending_choices=1 and max_active_skills=1
            self._rejections.append(
                RejectionRecord(now, "choice", "busy_active_or_pending", choice.guard_epoch, self._guard.guard_epoch)
            )
            return False

        self._pending_choice = choice
        return True

    def step(
        self,
        observation: Observation,
        *,
        candidate_options: Sequence[CandidateOption],
        window_focused: bool = True,
        emergency_stop: bool = False,
        visible_alerts: Sequence[VisibleAlert] = (),
        cancel_callback: Optional[Callable[[], None]] = None,
        evidence_callback: Optional[Callable[[RiskEvent], None]] = None,
        skill_duration_ms: int = 120,
    ) -> Optional[RiskEvent]:
        """Execute one controlled runtime tick: Guard -> Lease -> Choice -> Short Skill."""
        def _combined_cancel() -> None:
            self._invalidate_in_flight()
            if cancel_callback is not None:
                cancel_callback()

        risk_event = self._guard.evaluate_tick(
            observation,
            window_focused=window_focused,
            emergency_stop=emergency_stop,
            visible_alerts=visible_alerts,
            cancel_callback=_combined_cancel,
            evidence_callback=evidence_callback,
        )
        if risk_event is not None:
            self._invalidate_in_flight()
            return risk_event

        if self._guard.state != GuardState.RUNNING or self._active_plan is None:
            return None

        now = self._clock.now_mono_ms()

        # Renew independent input lease with the fresh observation.
        try:
            self._input.grant_or_renew_lease(
                session_id=self._session_id,
                guard_epoch=self._guard.guard_epoch,
                observation=observation,
                max_observation_age_ms=self._config.runtime["max_observation_age_ms"],
            )
        except InputRejectedError as exc:
            return self._guard.trigger_stop(
                "lease_rejected",
                observation=observation,
                cancel_callback=_combined_cancel,
                evidence_callback=evidence_callback,
                detail=str(exc),
            )

        # Complete active skill if its deadline elapsed.
        if self._active_skill is not None:
            if now >= self._active_skill.expires_mono_ms:
                self._finish_active_skill(SkillStatus.SUCCEEDED, evidence={"completed_at": now})
            return None

        # No active skill: build snapshot, query Worker, validate Choice, start short skill.
        snapshot = self.build_candidate_snapshot(observation, candidate_options)
        choice = self._worker.select_choice(
            observation=observation,
            plan=self._active_plan,
            snapshot=snapshot,
            now_mono_ms=now,
        )
        if not self.accept_choice(choice, snapshot):
            return None

        option = snapshot.resolve(choice.choice)
        self._pending_choice = None

        if option.skill in ("wait_and_observe", "request_review", "stop"):
            self._results.append(
                SkillResult(
                    result_id=f"res_{next(self._result_counter)}",
                    session_id=self._session_id,
                    guard_epoch=self._guard.guard_epoch,
                    plan_generation=self._active_plan.plan_generation,
                    candidate_set_id=snapshot.candidate_set_id,
                    action_id=f"act_{next(self._action_counter)}",
                    skill=option.skill,
                    status=SkillStatus.SUCCEEDED,
                    started_mono_ms=now,
                    ended_mono_ms=now,
                    evidence={"passive_skill": True},
                )
            )
            return None

        action_id = f"act_{next(self._action_counter)}"
        control_id = str(option.args.get("key", "right"))
        press_id = f"press_{action_id}"
        planned_end_mono_ms = now + skill_duration_ms
        # Give independent input service a hard safety deadline slightly after planned completion
        # so normal completion releases cleanly while a stalled executor still triggers watchdog release.
        hard_hold_expires_mono_ms = planned_end_mono_ms + 20
        try:
            self._input.press(
                control_id,
                kind="key",
                press_id=press_id,
                session_id=self._session_id,
                guard_epoch=self._guard.guard_epoch,
                expires_mono_ms=hard_hold_expires_mono_ms,
            )
        except InputRejectedError as exc:
            return self._guard.trigger_stop(
                "input_rejected",
                observation=observation,
                cancel_callback=_combined_cancel,
                evidence_callback=evidence_callback,
                detail=str(exc),
            )

        self._active_skill = ActiveSkillExecution(
            action_id=action_id,
            session_id=self._session_id,
            guard_epoch=self._guard.guard_epoch,
            plan_generation=self._active_plan.plan_generation,
            candidate_set_id=snapshot.candidate_set_id,
            option=option,
            started_mono_ms=now,
            expires_mono_ms=planned_end_mono_ms,
            held_control_id=control_id,
            press_id=press_id,
        )
        return None

    def _finish_active_skill(self, status: SkillStatus, *, evidence: dict[str, Any]) -> None:
        skill = self._active_skill
        if skill is None:
            return
        now = self._clock.now_mono_ms()
        if skill.held_control_id is not None and skill.press_id is not None:
            if skill.held_control_id in self._input.held_controls:
                self._input.release(
                    skill.held_control_id,
                    press_id=skill.press_id,
                    session_id=skill.session_id,
                    guard_epoch=skill.guard_epoch,
                )
        self._active_skill = None
        self._results.append(
            SkillResult(
                result_id=f"res_{next(self._result_counter)}",
                session_id=skill.session_id,
                guard_epoch=skill.guard_epoch,
                plan_generation=skill.plan_generation,
                candidate_set_id=skill.candidate_set_id,
                action_id=skill.action_id,
                skill=skill.option.skill,
                status=status,
                started_mono_ms=skill.started_mono_ms,
                ended_mono_ms=now,
                evidence=evidence,
            )
        )

    def record_edge_failure(self, edge_id: str) -> bool:
        """Record a failed edge; returns True if the edge is now blocked."""
        count = self._edge_failure_counts.get(edge_id, 0) + 1
        self._edge_failure_counts[edge_id] = count
        if count >= self._config.runtime["max_same_edge_failures"]:
            self._blocked_edges.add(edge_id)
            return True
        return False
