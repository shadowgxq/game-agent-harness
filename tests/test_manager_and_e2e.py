"""Unit and end-to-end tests for BudgetTracker, and full closed loop."""

from __future__ import annotations

from pathlib import Path

import pytest

from game_agent_harness.budget import BudgetExceededError, BudgetTracker
from game_agent_harness.clock import FakeClock
from game_agent_harness.config import load_runtime_config
from game_agent_harness.contracts import (
    CandidateOption,
    GuardState,
    Observation,
    ReleaseStatus,
    SkillStatus,
)
from game_agent_harness.input_service import FakeInputService
from game_agent_harness.risk_guard import RiskGuard
from game_agent_harness.runtime import AgentRuntime, FixtureManager, RuleWorker

REPO_ROOT = Path(__file__).resolve().parent.parent
ORI2_CFG = REPO_ROOT / "configs" / "ori2.yaml"


def test_budget_tracker_reserve_settle_timeout_and_limits() -> None:
    clock = FakeClock(start_mono_ms=0)
    tracker = BudgetTracker(clock, max_session_usd=0.05, max_calls_rolling_hour=2)

    r1 = tracker.reserve(0.02)
    assert tracker.committed_usd == pytest.approx(0.02)
    tracker.settle(r1.reservation_id, 0.01)
    assert tracker.committed_usd == pytest.approx(0.01)

    # Timeout must NOT be treated as free
    r2 = tracker.reserve(0.03)
    tracker.settle_timeout_or_unknown(r2.reservation_id)
    assert tracker.committed_usd == pytest.approx(0.04)

    # Rolling-hour call cap (2 calls already made)
    with pytest.raises(BudgetExceededError, match="Rolling-hour"):
        tracker.reserve(0.005)

    # Advance past 1 hour: rolling cap clears, but session USD cap (0.05) still applies
    clock.advance(3_600_001)
    assert tracker.calls_in_rolling_hour() == 0
    with pytest.raises(BudgetExceededError, match="Session USD"):
        tracker.reserve(0.02)
    r3 = tracker.reserve(0.01)
    assert r3.reserved_usd == pytest.approx(0.01)


def test_end_to_end_closed_loop_with_fixture_fake_input_and_guard_recovery() -> None:
    clock = FakeClock(start_mono_ms=1000)
    cfg = load_runtime_config(
        ORI2_CFG,
    )
    fake_input = FakeInputService(clock, lease_duration_ms=cfg.runtime["input_lease_ms"])
    guard = RiskGuard(clock, fake_input, max_observation_age_ms=cfg.runtime["max_observation_age_ms"])
    manager = FixtureManager()
    runtime = AgentRuntime(
        cfg,
        clock,
        guard,
        fake_input,
        manager=manager,
        worker=RuleWorker(),
        session_id="sess_e2e",
    )
    options = (
        CandidateOption("a", "traverse_edge", {"edge_id": "E01", "key": "right"}, "P0->P1"),
        CandidateOption("b", "traverse_edge", {"edge_id": "E02", "key": "left"}, "P0->P3"),
        CandidateOption("wait", "wait_and_observe", {}, "等待新画面"),
    )

    # 1. Arm and obtain initial fixture plan
    obs0 = Observation("obs_0", "sess_e2e", clock.now_mono_ms(), "frames/0.png", scene_id="room_a")
    epoch1 = guard.arm(obs0, environment_kind="sandbox", live_input=False, window_focused=True)
    plan1 = runtime.request_plan(obs0, goal_hint="到达 P2")
    assert plan1.guard_epoch == epoch1
    assert runtime.accept_plan(plan1) is True

    # 2. Execute one full short skill to completion
    assert runtime.step(obs0, candidate_options=options, skill_duration_ms=80) is None
    assert "right" in fake_input.held_controls
    clock.advance(runtime.active_skill.expires_mono_ms - clock.now_mono_ms() + 5)
    obs1 = Observation("obs_1", "sess_e2e", clock.now_mono_ms(), "frames/1.png", scene_id="room_a")
    assert runtime.step(obs1, candidate_options=options, skill_duration_ms=80) is None
    assert fake_input.held_controls == {}
    assert runtime.results[-1].status == SkillStatus.SUCCEEDED

    # 3. Start next skill, then trigger RiskGuard emergency stop mid-hold
    clock.advance(10)
    obs2 = Observation("obs_2", "sess_e2e", clock.now_mono_ms(), "frames/2.png", scene_id="room_a")
    assert runtime.step(obs2, candidate_options=options, skill_duration_ms=80) is None
    assert "right" in fake_input.held_controls

    clock.advance(20)
    obs3 = Observation("obs_3", "sess_e2e", clock.now_mono_ms(), "frames/3.png", scene_id="room_a")
    risk_ev = runtime.step(obs3, candidate_options=options, emergency_stop=True)
    assert risk_ev is not None
    assert risk_ev.release_status == ReleaseStatus.API_ACCEPTED
    assert guard.state == GuardState.PAUSED_RISK
    assert fake_input.held_controls == {}

    # 4. Old-epoch plan cannot be accepted after pause
    assert runtime.accept_plan(plan1) is False

    # 5. Manual rearm with fresh observation -> new epoch -> fresh plan -> resume cleanly
    clock.advance(50)
    obs4 = Observation("obs_4", "sess_e2e", clock.now_mono_ms(), "frames/4.png", scene_id="room_a")
    epoch3 = guard.manual_rearm(obs4, environment_kind="sandbox", live_input=False, window_focused=True)
    assert epoch3 > epoch1 + 1
    plan2 = runtime.request_plan(obs4, goal_hint="恢复后继续到 P2")
    assert plan2.guard_epoch == epoch3
    assert runtime.accept_plan(plan2) is True
    assert runtime.step(obs4, candidate_options=options, skill_duration_ms=60) is None
    assert "right" in fake_input.held_controls
    assert plan2.plan_generation > plan1.plan_generation
