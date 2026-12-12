"""RiskGuard 9-fault acceptance matrix and Runtime/FakeInput integration tests.

Directly covers docs/RISK_GUARD.md §7.
"""

from __future__ import annotations

from pathlib import Path
import random

import pytest

from game_agent_harness.clock import FakeClock
from game_agent_harness.config import load_runtime_config
from game_agent_harness.contracts import (
    CandidateOption,
    Choice,
    GuardState,
    Observation,
    Plan,
    ReleaseStatus,
)
from game_agent_harness.input_service import FakeInputService, InputRejectedError
from game_agent_harness.risk_guard import GuardTransitionError, RiskGuard, VisibleAlert
from game_agent_harness.runtime import AgentRuntime, FixtureManager, RuleWorker

REPO_ROOT = Path(__file__).resolve().parent.parent
ORI2_CFG = REPO_ROOT / "configs" / "ori2.yaml"


def _make_obs(clock: FakeClock, obs_id: str, captured_mono_ms: int | None = None) -> Observation:
    return Observation(
        observation_id=obs_id,
        session_id="sess_test",
        captured_mono_ms=clock.now_mono_ms() if captured_mono_ms is None else captured_mono_ms,
        frame_ref=f"frames/{obs_id}.png",
        scene_id="room_a",
    )


def _sample_options() -> tuple[CandidateOption, ...]:
    return (
        CandidateOption(
            id="a",
            skill="traverse_edge",
            args={"edge_id": "E01", "key": "right"},
            description="从 P0 到 P1",
        ),
        CandidateOption(
            id="b",
            skill="traverse_edge",
            args={"edge_id": "E02", "key": "left"},
            description="从 P0 到 P3",
        ),
        CandidateOption(
            id="wait",
            skill="wait_and_observe",
            args={},
            description="松键并等待可靠新画面",
        ),
    )


def _setup_running_runtime(start_ms: int = 1000):
    cfg = load_runtime_config(ORI2_CFG)
    clock = FakeClock(start_mono_ms=start_ms)
    fake_input = FakeInputService(
        clock,
        lease_duration_ms=cfg.runtime["input_lease_ms"],
        window_focused=True,
    )
    guard = RiskGuard(
        clock,
        fake_input,
        max_observation_age_ms=cfg.runtime["max_observation_age_ms"],
    )
    runtime = AgentRuntime(
        cfg,
        clock,
        guard,
        fake_input,
        manager=FixtureManager(),
        worker=RuleWorker(),
        session_id="sess_test",
    )
    obs0 = _make_obs(clock, "obs_0")
    guard.arm(
        obs0,
        environment_kind="sandbox",
        live_input=False,
        window_focused=True,
    )
    plan = runtime.request_plan(obs0, goal_hint="到达 P2 平台")
    assert runtime.accept_plan(plan) is True
    assert guard.state == GuardState.RUNNING
    return cfg, clock, fake_input, guard, runtime


# Matrix #1: 持键中急停或失焦 -> 关闭许可，立即提交自身持键释放，无新增 keydown
def test_matrix_1_emergency_stop_and_focus_lost_while_holding_key() -> None:
    _, clock, fake_input, guard, runtime = _setup_running_runtime()
    obs1 = _make_obs(clock, "obs_1")
    assert runtime.step(obs1, candidate_options=_sample_options()) is None
    assert "right" in fake_input.held_controls
    epoch_before = guard.guard_epoch

    # Emergency stop while holding 'right'
    clock.advance(20)
    obs2 = _make_obs(clock, "obs_2")
    event = runtime.step(obs2, candidate_options=_sample_options(), emergency_stop=True)
    assert event is not None
    assert event.kind == "manual_takeover"
    assert event.release_status == ReleaseStatus.API_ACCEPTED
    assert guard.state == GuardState.PAUSED_RISK
    assert guard.permission_granted is False
    assert guard.guard_epoch == epoch_before + 1
    assert fake_input.held_controls == {}

    # Any new keydown after stop is rejected
    with pytest.raises(InputRejectedError):
        fake_input.press(
            "right",
            kind="key",
            press_id="late_p",
            session_id="sess_test",
            guard_epoch=epoch_before,
            expires_mono_ms=clock.now_mono_ms() + 100,
        )

    # Now test focus_lost in a fresh session
    _, clock2, fake_input2, guard2, runtime2 = _setup_running_runtime()
    assert runtime2.step(_make_obs(clock2, "obs_f1"), candidate_options=_sample_options()) is None
    assert "right" in fake_input2.held_controls
    clock2.advance(15)
    fake_input2.window_focused = False
    ev_focus = runtime2.step(
        _make_obs(clock2, "obs_f2"),
        candidate_options=_sample_options(),
        window_focused=False,
    )
    assert ev_focus is not None
    assert ev_focus.kind == "focus_lost"
    assert fake_input2.held_controls == {}
    assert guard2.state == GuardState.PAUSED_RISK


# Matrix #2: 采集冻结但控制心跳正常 -> 按原始采集时间过期，旧帧无法续租
def test_matrix_2_frozen_capture_expires_by_original_timestamp() -> None:
    _, clock, fake_input, guard, runtime = _setup_running_runtime(start_ms=1000)
    frozen_obs = _make_obs(clock, "obs_frozen", captured_mono_ms=1000)
    assert runtime.step(frozen_obs, candidate_options=_sample_options()) is None
    assert "right" in fake_input.held_controls

    # Control loop keeps ticking, but frame timestamp stays at 1000ms (> 100ms age)
    clock.advance(105)
    ev = runtime.step(frozen_obs, candidate_options=_sample_options())
    assert ev is not None
    assert ev.kind == "stale_observation"
    assert guard.state == GuardState.PAUSED_RISK
    assert fake_input.held_controls == {}

    # Direct attempt to renew lease with the old frame also fails
    with pytest.raises(InputRejectedError, match="observation age"):
        fake_input.grant_or_renew_lease(
            session_id="sess_test",
            guard_epoch=guard.guard_epoch,
            observation=frozen_obs,
            max_observation_age_ms=100,
        )


# Matrix #3: 已登记警告、验证或未知模态界面 -> 暂停；不点击、不回答、不自动恢复
def test_matrix_3_visible_verification_or_unknown_modal_pauses_without_auto_resume() -> None:
    _, clock, fake_input, guard, runtime = _setup_running_runtime()
    assert runtime.step(_make_obs(clock, "obs_1"), candidate_options=_sample_options()) is None
    keydowns_before = sum(1 for e in fake_input.events if e.event_type == "keydown" and e.accepted)

    clock.advance(20)
    ev = runtime.step(
        _make_obs(clock, "obs_modal"),
        candidate_options=_sample_options(),
        visible_alerts=(VisibleAlert(kind="verification", evidence_region=(100, 100, 400, 300)),),
    )
    assert ev is not None
    assert ev.kind == "verification_or_unknown_modal"
    assert ev.evidence_region == (100, 100, 400, 300)
    assert guard.state == GuardState.PAUSED_RISK
    assert fake_input.held_controls == {}

    # Even after time passes and alerts disappear, it NEVER auto-resumes or clicks
    clock.advance(5000)
    assert runtime.step(_make_obs(clock, "obs_clean"), candidate_options=_sample_options()) is None
    assert guard.state == GuardState.PAUSED_RISK
    keydowns_after = sum(1 for e in fake_input.events if e.event_type == "keydown" and e.accepted)
    assert keydowns_after == keydowns_before


# Matrix #4: 暂停后 Worker / Manager 回复才到达 -> 旧 guard_epoch 被拒绝，无法重开输入
def test_matrix_4_late_worker_and_manager_replies_rejected_after_pause() -> None:
    _, clock, fake_input, guard, runtime = _setup_running_runtime()
    old_epoch = guard.guard_epoch
    old_plan = runtime.active_plan
    assert old_plan is not None
    obs1 = _make_obs(clock, "obs_1")
    snap = runtime.build_candidate_snapshot(obs1, _sample_options())

    # Pause occurs
    clock.advance(10)
    guard.trigger_stop("focus_lost", observation=obs1)
    assert guard.state == GuardState.PAUSED_RISK
    assert guard.guard_epoch == old_epoch + 1

    # Late Worker Choice arrives with old_epoch
    late_choice = Choice(
        choice_id="late_ch",
        session_id="sess_test",
        guard_epoch=old_epoch,
        plan_generation=old_plan.plan_generation,
        candidate_set_id=snap.candidate_set_id,
        observation_id=obs1.observation_id,
        choice="a",
        created_mono_ms=clock.now_mono_ms() - 5,
        expires_mono_ms=clock.now_mono_ms() + 500,
    )
    assert runtime.accept_choice(late_choice, snap) is False

    # Late Manager Plan arrives with old_epoch
    late_plan = Plan(
        plan_id="late_plan",
        session_id="sess_test",
        plan_generation=old_plan.plan_generation + 1,
        guard_epoch=old_epoch,
        goal="旧代次计划",
        created_mono_ms=clock.now_mono_ms() - 5,
        expires_mono_ms=clock.now_mono_ms() + 5000,
    )
    assert runtime.accept_plan(late_plan) is False
    assert guard.state == GuardState.PAUSED_RISK
    assert guard.permission_granted is False


# Matrix #5: 持键中控制进程退出 -> 独立租约到期触发释放
def test_matrix_5_control_exit_triggers_independent_lease_expiry_release() -> None:
    _, clock, fake_input, guard, runtime = _setup_running_runtime(start_ms=1000)
    assert runtime.step(_make_obs(clock, "obs_1"), candidate_options=_sample_options()) is None
    assert "right" in fake_input.held_controls

    # Simulate control loop crash: runtime stops calling step(), time passes past 150ms lease
    clock.advance(150)
    report = fake_input.check_lease_expiry()
    assert report is not None
    assert report.reason == "lease_expired"
    assert report.status == ReleaseStatus.API_ACCEPTED
    assert report.api_accepted_controls == ("right",)
    assert fake_input.held_controls == {}


# Matrix #6: 输入接口部分成功或释放失败 -> 保留未确认状态并停止，不报告成功
def test_matrix_6_partial_or_unknown_release_failure_stops_and_preserves_unconfirmed_state() -> None:
    _, clock, fake_input, guard, runtime = _setup_running_runtime()
    assert runtime.step(_make_obs(clock, "obs_1"), candidate_options=_sample_options()) is None
    # Hold a second key to simulate partial failure
    fake_input.press(
        "space",
        kind="key",
        press_id="p_jump",
        session_id="sess_test",
        guard_epoch=guard.guard_epoch,
        expires_mono_ms=clock.now_mono_ms() + 200,
    )
    fake_input.inject_partial_release_failure.add("space")

    ev = guard.trigger_stop("manual_takeover", observation=_make_obs(clock, "obs_2"))
    assert ev.release_status == ReleaseStatus.PARTIAL_FAILURE
    assert ev.action == "stop"
    assert guard.state == GuardState.STOPPED
    assert ev.release_report is not None
    assert ev.release_report.api_accepted_controls == ("right",)
    assert ev.release_report.failed_controls == ("space",)
    assert ev.release_report.remaining_ledger_controls == ("space",)
    # STOPPED cannot be rearmed
    clock.advance(50)
    with pytest.raises(GuardTransitionError):
        guard.manual_rearm(
            _make_obs(clock, "obs_3"),
            environment_kind="sandbox",
            live_input=False,
            window_focused=True,
        )


# Matrix #7: 停止时任务取消卡住、截图写盘失败 -> 释放不等待取消或写盘
def test_matrix_7_cancel_error_and_evidence_write_failure_never_block_release() -> None:
    _, clock, fake_input, guard, runtime = _setup_running_runtime()
    assert runtime.step(_make_obs(clock, "obs_1"), candidate_options=_sample_options()) is None
    assert "right" in fake_input.held_controls

    call_order: list[str] = []

    def failing_cancel() -> None:
        # Release must ALREADY have completed before cancel runs
        assert fake_input.held_controls == {}
        call_order.append("cancel_attempted")
        raise RuntimeError("task cancellation hung/failed")

    def failing_evidence_writer(_event) -> None:
        call_order.append("evidence_attempted")
        raise OSError("disk full")

    ev = guard.trigger_stop(
        "manual_takeover",
        observation=_make_obs(clock, "obs_2"),
        cancel_callback=failing_cancel,
        evidence_callback=failing_evidence_writer,
    )
    assert ev.release_status == ReleaseStatus.API_ACCEPTED
    assert fake_input.held_controls == {}
    # Arbitrary cancellation is genuinely off the stop path. Only diagnostics
    # explicitly join it; the immutable returned event need not include errors
    # which happen later on that background thread.
    assert guard.wait_for_cancellations(timeout_s=1.0)
    assert call_order == ["cancel_attempted"]
    assert any("cancel_error" in err for err in guard.events[-1].post_stop_errors)
    # Evidence write is deferred (async), not on the stop critical path
    assert guard.pending_evidence_count == 1
    ev_errors = guard.flush_async_evidence()
    assert call_order == ["cancel_attempted", "evidence_attempted"]
    assert any("evidence_error" in err for err in ev_errors)
    assert guard.state == GuardState.PAUSED_RISK


# Matrix #8: 人工重新启用 -> 新画面、新计划、新候选；旧动作不恢复
def test_matrix_8_manual_rearm_requires_new_frame_epoch_and_plan() -> None:
    _, clock, fake_input, guard, runtime = _setup_running_runtime(start_ms=1000)
    obs1 = _make_obs(clock, "obs_1")
    assert runtime.step(obs1, candidate_options=_sample_options()) is None
    paused_epoch = guard.guard_epoch

    clock.advance(20)
    assert runtime.step(_make_obs(clock, "obs_stop"), candidate_options=_sample_options(), emergency_stop=True) is not None
    assert guard.state == GuardState.PAUSED_RISK
    assert runtime.active_skill is None
    assert runtime.active_plan is None

    # Old frame captured before/at pause cannot rearm
    with pytest.raises(GuardTransitionError, match="new observation captured after"):
        guard.manual_rearm(
            obs1,
            environment_kind="sandbox",
            live_input=False,
            window_focused=True,
        )

    # New frame after pause succeeds and bumps guard_epoch again
    clock.advance(30)
    obs_new = _make_obs(clock, "obs_after_pause")
    new_epoch = guard.manual_rearm(
        obs_new,
        environment_kind="sandbox",
        live_input=False,
        window_focused=True,
    )
    assert new_epoch > paused_epoch + 1
    assert guard.state == GuardState.ARMED

    # Must create a fresh plan under the new epoch
    new_plan = runtime.request_plan(obs_new, goal_hint="重新规划路线")
    assert new_plan.guard_epoch == new_epoch
    assert runtime.accept_plan(new_plan) is True
    assert guard.state == GuardState.RUNNING


# Matrix #9: 沙盒随机测试开启 -> 种子可复现；停止逻辑不受随机影响
def test_matrix_9_seeded_sandbox_reproducibility_and_deterministic_stop() -> None:
    def _run_seeded_trial(seed: int) -> tuple[list[str], GuardState]:
        rng = random.Random(seed)
        _, clock, fake_input, guard, runtime = _setup_running_runtime(start_ms=2000)

        def seeded_selector(_obs, _plan, snap):
            active = [o.id for o in snap.options if o.skill == "traverse_edge"]
            return rng.choice(active)

        runtime._worker = RuleWorker(selector=seeded_selector)
        chosen: list[str] = []
        for idx in range(3):
            obs = _make_obs(clock, f"obs_{idx}")
            runtime.step(obs, candidate_options=_sample_options(), skill_duration_ms=40)
            if runtime.active_skill is not None:
                chosen.append(runtime.active_skill.option.id)
            clock.advance(45)
            runtime.step(_make_obs(clock, f"obs_done_{idx}"), candidate_options=_sample_options())

        # Trigger deterministic stop regardless of seed
        ev = runtime.step(_make_obs(clock, "obs_emerg"), candidate_options=_sample_options(), emergency_stop=True)
        assert ev is not None and ev.release_status == ReleaseStatus.API_ACCEPTED
        assert fake_input.held_controls == {}
        return chosen, guard.state

    seq_a, state_a = _run_seeded_trial(seed=37)
    seq_b, state_b = _run_seeded_trial(seed=37)
    assert seq_a == seq_b
    assert state_a == state_b == GuardState.PAUSED_RISK


def test_runtime_edge_blocking_and_ordinary_release_ownership() -> None:
    _, clock, fake_input, guard, runtime = _setup_running_runtime()
    assert runtime.record_edge_failure("E01") is False
    assert runtime.record_edge_failure("E01") is True
    assert "E01" in runtime.blocked_edges

    snap = runtime.build_candidate_snapshot(_make_obs(clock, "obs_blk"), _sample_options())
    assert "a" not in snap.option_ids()
    assert "b" in snap.option_ids()

    # Ordinary release cannot release a key with wrong press_id
    fake_input.grant_or_renew_lease(
        session_id="sess_test",
        guard_epoch=guard.guard_epoch,
        observation=_make_obs(clock, "obs_own"),
        max_observation_age_ms=100,
    )
    fake_input.press(
        "left",
        kind="key",
        press_id="p_new",
        session_id="sess_test",
        guard_epoch=guard.guard_epoch,
        expires_mono_ms=clock.now_mono_ms() + 100,
    )
    with pytest.raises(InputRejectedError, match="press_id/epoch mismatch"):
        fake_input.release(
            "left",
            press_id="p_old",
            session_id="sess_test",
            guard_epoch=guard.guard_epoch,
        )
    assert "left" in fake_input.held_controls
