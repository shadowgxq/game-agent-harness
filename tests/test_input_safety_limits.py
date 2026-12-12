"""Unit tests for InputSafetyLimits runaway-loop & physical sanity circuit breaker."""

from __future__ import annotations

from pathlib import Path

import pytest

from game_agent_harness.clock import FakeClock
from game_agent_harness.config import load_runtime_config
from game_agent_harness.contracts import CandidateOption, GuardState, Observation
from game_agent_harness.input_service import (
    FakeInputService,
    InputRejectedError,
    InputSafetyLimits,
)
from game_agent_harness.risk_guard import RiskGuard
from game_agent_harness.runtime import AgentRuntime, FixtureManager, RuleWorker
from game_agent_harness.win32_input import Win32SendInputService
from tests.test_win32_input import _MockWin32Shim

REPO_ROOT = Path(__file__).resolve().parent.parent
ORI2_CFG = REPO_ROOT / "configs" / "ori2.yaml"


def _grant(svc, clock: FakeClock, obs_id: str) -> Observation:
    obs = Observation(obs_id, "s1", clock.now_mono_ms(), f"{obs_id}.png")
    svc.grant_or_renew_lease(session_id="s1", guard_epoch=1, observation=obs, max_observation_age_ms=100)
    return obs


def test_per_key_and_global_rolling_minute_rate_limits() -> None:
    clock = FakeClock(start_mono_ms=1000)
    limits = InputSafetyLimits(
        max_presses_per_min_per_key=3,
        max_total_presses_per_min=5,
        min_key_repeat_interval_ms=20,
    )
    svc = FakeInputService(clock, lease_duration_ms=150, safety_limits=limits)

    # 3 presses of 'right' succeed
    for i in range(3):
        _grant(svc, clock, f"obs_r{i}")
        svc.press("right", press_id=f"pr_{i}", session_id="s1", guard_epoch=1, expires_mono_ms=clock.now_mono_ms() + 100)
        clock.advance(25)
        svc.release("right", press_id=f"pr_{i}", session_id="s1", guard_epoch=1)
        clock.advance(25)

    # 4th press of 'right' within 60s is blocked by per-key limit
    _grant(svc, clock, "obs_r_over")
    with pytest.raises(InputRejectedError, match="rate_limit_per_key"):
        svc.press("right", press_id="pr_3", session_id="s1", guard_epoch=1, expires_mono_ms=clock.now_mono_ms() + 100)

    # 2 presses of 'left' bring global count to 5/5
    for i in range(2):
        _grant(svc, clock, f"obs_l{i}")
        svc.press("left", press_id=f"pl_{i}", session_id="s1", guard_epoch=1, expires_mono_ms=clock.now_mono_ms() + 100)
        clock.advance(25)
        svc.release("left", press_id=f"pl_{i}", session_id="s1", guard_epoch=1)
        clock.advance(25)

    # 6th total press (even on a brand-new key 'space') is blocked by global limit
    _grant(svc, clock, "obs_g_over")
    with pytest.raises(InputRejectedError, match="rate_limit_global"):
        svc.press("space", press_id="ps_0", session_id="s1", guard_epoch=1, expires_mono_ms=clock.now_mono_ms() + 100)

    # The rate window clears after 60s, but an expired permission must NOT
    # resurrect in the same epoch just because a new heartbeat arrives.
    clock.advance(60_001)
    with pytest.raises(InputRejectedError, match="Stale guard_epoch"):
        _grant(svc, clock, "obs_after_window")
    fresh = Observation("obs_rearmed", "s1", clock.now_mono_ms(), "fresh.png")
    svc.grant_or_renew_lease(session_id="s1", guard_epoch=2, observation=fresh, max_observation_age_ms=100)
    svc.press("right", press_id="pr_fresh", session_id="s1", guard_epoch=2, expires_mono_ms=clock.now_mono_ms() + 100)
    assert "right" in svc.held_controls


def test_min_repeat_interval_and_cursor_teleport_rejection() -> None:
    clock = FakeClock(start_mono_ms=1000)
    limits = InputSafetyLimits(
        max_presses_per_min_per_key=100,
        max_total_presses_per_min=200,
        min_key_repeat_interval_ms=30,
        max_cursor_speed_px_per_ms=5.0,
    )
    svc = FakeInputService(clock, lease_duration_ms=150, safety_limits=limits)
    _grant(svc, clock, "obs_0")

    svc.press("space", press_id="p1", session_id="s1", guard_epoch=1, expires_mono_ms=1100)
    clock.advance(10)
    svc.release("space", press_id="p1", session_id="s1", guard_epoch=1)
    # Only 10ms since previous press (< 30ms cooldown) -> rejected
    with pytest.raises(InputRejectedError, match="min_repeat_interval"):
        svc.press("space", press_id="p2", session_id="s1", guard_epoch=1, expires_mono_ms=1100)

    # Cursor smooth move succeeds, teleport fails
    svc.move_cursor(100.0, 100.0, session_id="s1", guard_epoch=1, expires_mono_ms=1100)
    clock.advance(10)
    svc.move_cursor(130.0, 100.0, session_id="s1", guard_epoch=1, expires_mono_ms=1150)  # 3.0 px/ms ok
    # Instant jump at same timestamp (0ms) -> rejected
    with pytest.raises(InputRejectedError, match="cursor_speed_exceeded"):
        svc.move_cursor(500.0, 100.0, session_id="s1", guard_epoch=1, expires_mono_ms=1150)
    # 10ms later, 400px jump = 40 px/ms > 5.0 px/ms -> rejected
    clock.advance(10)
    with pytest.raises(InputRejectedError, match="cursor_speed_exceeded"):
        svc.move_cursor(530.0, 100.0, session_id="s1", guard_epoch=1, expires_mono_ms=1150)


def test_runtime_pauses_via_risk_guard_when_safety_rate_limit_trips() -> None:
    cfg = load_runtime_config(ORI2_CFG)
    clock = FakeClock(start_mono_ms=1000)
    fake_input = FakeInputService(
        clock,
        lease_duration_ms=150,
        safety_limits=InputSafetyLimits(max_presses_per_min_per_key=1, max_total_presses_per_min=10, min_key_repeat_interval_ms=10),
    )
    guard = RiskGuard(clock, fake_input, max_observation_age_ms=100)
    runtime = AgentRuntime(cfg, clock, guard, fake_input, FixtureManager(), RuleWorker(), session_id="s1")
    opts = (CandidateOption("a", "traverse_edge", {"edge_id": "E01", "key": "right"}, "P0->P1"),)

    obs0 = Observation("obs_0", "s1", clock.now_mono_ms(), "f0.png")
    guard.arm(obs0, environment_kind="sandbox", live_input=False, window_focused=True)
    runtime.accept_plan(runtime.request_plan(obs0, "go"))

    # 1st skill runs & completes
    assert runtime.step(obs0, candidate_options=opts, skill_duration_ms=40) is None
    clock.advance(45)
    assert runtime.step(Observation("obs_1", "s1", clock.now_mono_ms(), "f1.png"), candidate_options=opts) is None
    assert fake_input.held_controls == {}

    # 2nd skill within 60s trips per-key limit=1 -> RiskGuard immediately enters PAUSED_RISK
    clock.advance(20)
    ev = runtime.step(Observation("obs_2", "s1", clock.now_mono_ms(), "f2.png"), candidate_options=opts)
    assert ev is not None
    assert ev.kind == "input_rejected"
    assert "rate_limit_per_key" in ev.detail
    assert guard.state == GuardState.PAUSED_RISK
    assert fake_input.held_controls == {}


def test_win32_input_enforces_safety_limits_without_blocking_release() -> None:
    clock = FakeClock(start_mono_ms=1000)
    shim = _MockWin32Shim(fg_hwnd=1001)
    svc = Win32SendInputService(
        clock,
        target_hwnd=1001,
        environment_kind="sandbox",
        live_input=True,
        safety_limits=InputSafetyLimits(max_presses_per_min_per_key=1, max_total_presses_per_min=5, min_key_repeat_interval_ms=10),
        api_shim=shim,
    )
    _grant(svc, clock, "obs_w0")
    svc.press("right", press_id="p1", session_id="s1", guard_epoch=1, expires_mono_ms=1100)
    # Safety release is NEVER blocked by limits
    report = svc.release_owned_controls(reason="guard_stop")
    assert report.api_accepted_controls == ("right",)

    clock.advance(20)
    _grant(svc, clock, "obs_w1")
    with pytest.raises(InputRejectedError, match="rate_limit_per_key"):
        svc.press("right", press_id="p2", session_id="s1", guard_epoch=1, expires_mono_ms=1150)
