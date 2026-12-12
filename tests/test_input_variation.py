"""Unit tests for docs/INPUT_VARIATION.md algorithms and FakeInput SimulationScheduler."""

from __future__ import annotations

import pytest

from game_agent_harness.clock import FakeClock
from game_agent_harness.contracts import GuardState, Observation, Plan, ReleaseStatus
from game_agent_harness.input_service import FakeInputService
from game_agent_harness.input_variation import (
    ActionEnvelope,
    KeyPulseSpec,
    MouseTrajectorySpec,
    Point2D,
    Rect2D,
    SimulationScheduler,
    TimingVariationParams,
    VariationError,
    VariationMode,
    generate_key_pulse_schedule,
    generate_mouse_trajectory,
)
from game_agent_harness.risk_guard import RiskGuard


def _envelope(action_id: str = "act_1", seed: int = 37, expires_mono_ms: int = 5000, guard_epoch: int = 1) -> ActionEnvelope:
    return ActionEnvelope(
        session_id="sess_sim",
        guard_epoch=guard_epoch,
        plan_generation=1,
        candidate_set_id="cs_1",
        observation_id="obs_1",
        action_id=action_id,
        expires_mono_ms=expires_mono_ms,
        master_seed=seed,
    )


def test_mouse_trajectory_locked_vs_bounded_geometry_and_reproducibility() -> None:
    bounds = Rect2D(0.0, 0.0, 200.0, 100.0)
    p0 = Point2D(10.0, 50.0)
    p3 = Point2D(190.0, 50.0)

    # Locked mode -> zero offset, straight line, exact endpoints
    locked_spec = MouseTrajectorySpec(
        p0=p0,
        p3=p3,
        bounds=bounds,
        duration_ms=200,
        dt_ms=20,
        mode=VariationMode.LOCKED,
        max_offset=40.0,
        offset_ratio=0.3,
    )
    locked_plan = generate_mouse_trajectory(_envelope(), locked_spec, start_mono_ms=1000)
    assert locked_plan.events[0].x == p0.x and locked_plan.events[0].y == p0.y
    assert locked_plan.events[-1].x == p3.x and locked_plan.events[-1].y == p3.y
    assert all(abs((ev.y or 0.0) - 50.0) < 1e-9 for ev in locked_plan.events)

    # Bounded mode -> reproducible with same seed, stays inside R, forward projection non-decreasing
    bounded_spec = MouseTrajectorySpec(
        p0=p0,
        p3=p3,
        bounds=bounds,
        duration_ms=200,
        dt_ms=10,
        mode=VariationMode.BOUNDED,
        max_offset=45.0,
        offset_ratio=0.35,
    )
    plan_a = generate_mouse_trajectory(_envelope(seed=42), bounded_spec, start_mono_ms=1000)
    plan_b = generate_mouse_trajectory(_envelope(seed=42), bounded_spec, start_mono_ms=1000)
    assert plan_a.events_hash == plan_b.events_hash
    assert plan_a.control_points is not None
    for pt in plan_a.control_points:
        assert bounds.contains(pt)
    xs = [ev.x for ev in plan_a.events if ev.x is not None]
    assert xs[0] == p0.x and xs[-1] == p3.x
    # Monotonic forward projection along d=(180, 0)
    assert all(xs[i] <= xs[i + 1] + 1e-9 for i in range(len(xs) - 1))
    assert all(bounds.contains(Point2D(ev.x or 0.0, ev.y or 0.0)) for ev in plan_a.events)


def test_mouse_trajectory_edge_cases_and_kinematic_limits() -> None:
    bounds = Rect2D(0.0, 0.0, 100.0, 100.0)
    # Zero distance -> 0 events, no jitter
    zero_spec = MouseTrajectorySpec(
        p0=Point2D(50.0, 50.0),
        p3=Point2D(50.0, 50.0),
        bounds=bounds,
        duration_ms=100,
        mode=VariationMode.BOUNDED,
        max_offset=20.0,
        offset_ratio=0.2,
    )
    zero_plan = generate_mouse_trajectory(_envelope(), zero_spec, start_mono_ms=0)
    assert zero_plan.events == ()

    # Excess samples rejected
    with pytest.raises(VariationError, match="max_samples"):
        generate_mouse_trajectory(
            _envelope(),
            MouseTrajectorySpec(Point2D(0.0, 0.0), Point2D(50.0, 50.0), bounds, duration_ms=1000, dt_ms=1, max_samples=100),
            start_mono_ms=0,
        )

    # Speed limit exceeded rejected
    with pytest.raises(VariationError, match="speed upper bound"):
        generate_mouse_trajectory(
            _envelope(),
            MouseTrajectorySpec(Point2D(0.0, 0.0), Point2D(100.0, 0.0), bounds, duration_ms=50, max_speed_px_per_ms=0.5),
            start_mono_ms=0,
        )


def test_key_pulse_schedule_bounds_reproducibility_and_rejection() -> None:
    pulses = (
        KeyPulseSpec("right", h_base_ms=100, g_base_ms=200, h_min_ms=90, h_max_ms=110, g_min_ms=180, g_max_ms=220, mode=VariationMode.BOUNDED),
        KeyPulseSpec("right", h_base_ms=100, g_base_ms=0, h_min_ms=90, h_max_ms=110, g_min_ms=0, g_max_ms=0, mode=VariationMode.BOUNDED),
    )
    params = TimingVariationParams(rho=0.6, alpha_h=0.1, alpha_g=0.1)

    sched_a = generate_key_pulse_schedule(_envelope(seed=99), pulses, params, start_mono_ms=1000)
    sched_b = generate_key_pulse_schedule(_envelope(seed=99), pulses, params, start_mono_ms=1000)
    assert sched_a.events_hash == sched_b.events_hash
    assert len(sched_a.events) == 4

    # Check hold and gap bounds on generated events
    h1 = sched_a.events[1].scheduled_mono_ms - sched_a.events[0].scheduled_mono_ms
    g1 = sched_a.events[2].scheduled_mono_ms - sched_a.events[1].scheduled_mono_ms
    h2 = sched_a.events[3].scheduled_mono_ms - sched_a.events[2].scheduled_mono_ms
    assert 90 <= h1 <= 110
    assert 180 <= g1 <= 220
    assert 90 <= h2 <= 110

    # Alpha exceeding skill bounds is rejected before sampling
    with pytest.raises(VariationError, match="exceeds skill bounds"):
        generate_key_pulse_schedule(
            _envelope(seed=99),
            pulses,
            TimingVariationParams(rho=0.5, alpha_h=0.25, alpha_g=0.1),
            start_mono_ms=1000,
        )

    # Deadline violation rejected
    with pytest.raises(VariationError, match="violating deadline"):
        generate_key_pulse_schedule(
            _envelope(seed=99, expires_mono_ms=1200),
            pulses,
            params,
            start_mono_ms=1000,
        )


def test_simulation_scheduler_execution_guard_preemption_and_dispatch_tolerance() -> None:
    clock = FakeClock(start_mono_ms=1000)
    fake_input = FakeInputService(clock, lease_duration_ms=200)
    guard = RiskGuard(clock, fake_input, max_observation_age_ms=100)
    obs0 = Observation("obs_0", "sess_sim", 1000, "f0.png")
    epoch = guard.arm(obs0, environment_kind="sandbox", live_input=False, window_focused=True)
    plan = Plan("p1", "sess_sim", 1, epoch, "sim", 1000, 5000)
    guard.start_running(plan)
    fake_input.grant_or_renew_lease(session_id="sess_sim", guard_epoch=epoch, observation=obs0, max_observation_age_ms=100)

    scheduler = SimulationScheduler(clock, guard, fake_input, dispatch_tolerance_ms=15)
    env = _envelope(guard_epoch=epoch, expires_mono_ms=2000)
    sched = generate_key_pulse_schedule(
        env,
        (KeyPulseSpec("space", 80, 0, 70, 90, 0, 0, mode=VariationMode.LOCKED),),
        start_mono_ms=1000,
    )
    scheduler.load(sched)

    # Tick at 1000ms -> presses 'space'
    assert scheduler.tick(obs0) is None
    assert "space" in fake_input.held_controls

    # Mid-hold emergency stop at 1040ms -> immediately releases & marks interrupted
    clock.advance(40)
    obs1 = Observation("obs_1", "sess_sim", 1040, "f1.png")
    risk_ev = scheduler.tick(obs1, emergency_stop=True)
    assert risk_ev is not None
    assert risk_ev.release_status == ReleaseStatus.API_ACCEPTED
    assert fake_input.held_controls == {}
    assert scheduler.last_status == "interrupted"
    assert scheduler.pending_count == 0
    assert guard.state == GuardState.PAUSED_RISK
