"""Safety regressions. Every Win32 boundary is a shim; NEVER real SendInput.

Thread tests synchronize with Events rather than relying on controller polling
or sleep. They cover controller/Worker stalls, not process death/GIL/API hangs.
"""

from __future__ import annotations

import ctypes
from dataclasses import replace
from pathlib import Path
import threading
import time

import pytest

from game_agent_harness.clock import FakeClock, SystemClock
from game_agent_harness.config import load_runtime_config
from game_agent_harness.contracts import (
    CandidateOption, GuardState, Observation, ReleaseStatus, SkillStatus,
)
from game_agent_harness.input_service import (
    FakeInputService, InputRejectedError, InputSafetyLimits,
)
from game_agent_harness.risk_guard import GuardTransitionError, RiskGuard
from game_agent_harness.runtime import AgentRuntime, RuleWorker
from game_agent_harness import win32_input
from game_agent_harness.win32_input import WIN32_VK_MAP, Win32SendInputService


@pytest.fixture(autouse=True)
def forbid_real_win32(monkeypatch):
    def forbidden():
        raise AssertionError("Automated tests must not construct the real user32 adapter")
    monkeypatch.setattr(win32_input, "_RealWin32Api", forbidden)


class _Shim:
    def __init__(self):
        self.foreground = 1001
        self.key_log: list[tuple[int, bool]] = []
        self.moves: list[tuple[float, float]] = []
        self.released = threading.Event()
        self.raise_keydown = False
        self.raise_keyup = False

    def get_foreground_window(self):
        return self.foreground

    def send_key_event(self, vk_code, *, is_key_up):
        self.key_log.append((vk_code, is_key_up))
        if is_key_up:
            self.released.set()
            if self.raise_keyup:
                raise OSError("unknown keyup acceptance")
        elif self.raise_keydown:
            raise OSError("unknown keydown acceptance")
        return 1

    def send_mouse_move(self, x, y):
        self.moves.append((x, y))
        return 1


class _SignalledFake(FakeInputService):
    def __init__(self, *args, **kwargs):
        self.released = threading.Event()
        super().__init__(*args, **kwargs)

    def _send_release(self, held):
        status = super()._send_release(held)
        self.released.set()
        return status


def _backend(kind, clock, *, thread=False, **kwargs):
    if kind == "fake":
        svc = _SignalledFake(clock, start_watchdog=thread, watchdog_poll_s=0.002, **kwargs)
        return svc, svc.released, None
    shim = _Shim()
    svc = Win32SendInputService(
        clock, target_hwnd=1001, environment_kind="sandbox", live_input=True,
        api_shim=shim, start_watchdog=thread, watchdog_poll_s=0.002, **kwargs,
    )
    return svc, shim.released, shim


def _obs(clock, label=None, **changes):
    now = clock.now_mono_ms()
    return replace(Observation(label or f"obs_{now}", "safe_session", now, "fixture.png"), **changes)


def _grant(svc, clock, *, epoch=1, observation=None, age=100):
    return svc.grant_or_renew_lease(
        session_id="safe_session", guard_epoch=epoch,
        observation=observation or _obs(clock), max_observation_age_ms=age,
    )


def _press(svc, clock, *, epoch=1, key="right", ttl=500):
    svc.press(
        key, press_id="owned_press", session_id="safe_session", guard_epoch=epoch,
        expires_mono_ms=clock.now_mono_ms() + ttl,
    )


def _options(*, skill="traverse_edge", args=None):
    return (CandidateOption("go", skill, args if args is not None else {"edge_id": "E1", "key": "right"}, "Fixture action"),)


def _runtime(*, worker=None):
    cfg = load_runtime_config(Path(__file__).resolve().parents[1] / "configs" / "ori2.yaml")
    clock = FakeClock(start_mono_ms=1000)
    svc = FakeInputService(clock)
    guard = RiskGuard(clock, svc, max_observation_age_ms=100)
    runtime = AgentRuntime(cfg, clock, guard, svc, worker=worker, session_id="safe_session")
    obs = _obs(clock)
    guard.arm(obs, environment_kind="sandbox", live_input=False, window_focused=True)
    assert runtime.accept_plan(runtime.request_plan(obs))
    return cfg, clock, svc, guard, runtime


def test_runtime_passes_live_frame_bytes_directly_to_vision_worker():
    class ImageWorker:
        def __init__(self):
            self.received = None

        def select_choice(self, *, observation, plan, snapshot, now_mono_ms, image_bytes=None):
            from game_agent_harness.contracts import Choice

            self.received = image_bytes
            return Choice(
                choice_id="image_choice", session_id=snapshot.session_id,
                guard_epoch=snapshot.guard_epoch, plan_generation=plan.plan_generation,
                candidate_set_id=snapshot.candidate_set_id, observation_id=observation.observation_id,
                choice="go", created_mono_ms=now_mono_ms, expires_mono_ms=now_mono_ms + 500,
                source="test_image_worker",
            )

    worker = ImageWorker()
    _cfg, clock, _svc, _guard, runtime = _runtime(worker=worker)
    image = b"\x89PNG\r\n\x1a\nframe"
    runtime.step(_obs(clock), candidate_options=_options(), image_bytes=image, skill_duration_ms=40)
    assert worker.received == image


@pytest.mark.parametrize("kind", ["fake", "win32_shim"])
@pytest.mark.parametrize("cause", ["observation_deadline", "hold_deadline", "focus"])
def test_watchdog_releases_without_any_controller_poll_and_latches_fault(kind, cause):
    clock = FakeClock(start_mono_ms=1000)
    svc, released, shim = _backend(kind, clock, thread=True)
    try:
        _grant(svc, clock)
        _press(svc, clock, ttl=30 if cause == "hold_deadline" else 500)
        if cause == "focus":
            if shim is None:
                svc.window_focused = False
            else:
                shim.foreground = 9999
        else:
            clock.advance(31 if cause == "hold_deadline" else 101)
        # No check_lease_expiry/Guard tick/controller cleanup before this event.
        assert released.wait(timeout=1.0), "independent watchdog never submitted keyup"
        assert svc.held_controls == {}
        report = svc.check_lease_expiry()
        assert report is not None and report.status == ReleaseStatus.API_ACCEPTED
        assert report.visible_evidence is None
        assert svc.check_lease_expiry() is report
        if shim is None:
            svc.window_focused = True
        else:
            shim.foreground = 1001
        with pytest.raises(InputRejectedError, match="Stale guard_epoch"):
            _grant(svc, clock)  # even a genuinely fresh frame cannot resurrect epoch 1
        _grant(svc, clock, epoch=2)
        assert svc.check_lease_expiry() is None
    finally:
        svc.close()


@pytest.mark.parametrize("kind", ["fake", "win32_shim"])
def test_real_clock_watchdog_runs_while_controller_does_nothing(kind):
    clock = SystemClock()
    svc, released, _ = _backend(kind, clock, thread=True)
    try:
        _grant(svc, clock, age=25)
        _press(svc, clock)
        assert released.wait(timeout=1.0)
        assert svc.held_controls == {}
        assert svc.check_lease_expiry() is not None
    finally:
        svc.close()


@pytest.mark.parametrize("kind", ["fake", "win32_shim"])
def test_original_capture_timestamp_bounds_renewal_and_returned_lease_is_a_copy(kind):
    clock = FakeClock(start_mono_ms=1000)
    svc, _, _ = _backend(kind, clock)
    frozen = _obs(clock)
    lease = _grant(svc, clock, observation=frozen)
    assert lease.expires_mono_ms == 1101
    lease.expires_mono_ms = 99_999
    assert svc.active_lease.expires_mono_ms == 1101
    _press(svc, clock)
    clock.advance(90)
    renewed = _grant(svc, clock, observation=frozen)
    assert renewed.expires_mono_ms == 1101
    clock.advance(11)
    assert svc.check_lease_expiry().status == ReleaseStatus.API_ACCEPTED
    assert svc.held_controls == {}
    with pytest.raises(InputRejectedError):
        _press(svc, clock, key="left")


@pytest.mark.parametrize("kind", ["fake", "win32_shim"])
@pytest.mark.parametrize("fault", ["session", "future", "unhealthy", "retimestamp", "backward"])
def test_lease_rejects_wrong_session_health_future_and_relabelled_capture(kind, fault):
    clock = FakeClock(start_mono_ms=1000)
    svc, _, _ = _backend(kind, clock)
    obs = _obs(clock, "original")
    _grant(svc, clock, observation=obs)
    clock.advance(10)
    changes = {
        "session": {"session_id": "other"},
        "future": {"captured_mono_ms": 1011},
        "unhealthy": {"capture_backend_healthy": False},
        "retimestamp": {"captured_mono_ms": 1010},
        "backward": {"observation_id": "older", "captured_mono_ms": 999},
    }[fault]
    with pytest.raises(InputRejectedError):
        _grant(svc, clock, observation=replace(obs, **changes))


@pytest.mark.parametrize("operation", ["press", "move_cursor"])
def test_focus_is_rechecked_immediately_after_rate_validation_before_api(operation, monkeypatch):
    clock = FakeClock(start_mono_ms=1000)
    svc, _, shim = _backend("win32_shim", clock)
    _grant(svc, clock)
    method_name = "check_and_record_press" if operation == "press" else "check_and_record_cursor_move"
    original = getattr(svc._safety, method_name)

    def lose_focus(*args):
        result = original(*args)
        shim.foreground = 9999
        return result
    monkeypatch.setattr(svc._safety, method_name, lose_focus)
    with pytest.raises(InputRejectedError, match="focus"):
        if operation == "press":
            _press(svc, clock)
        else:
            svc.move_cursor(1, 2, session_id="safe_session", guard_epoch=1, expires_mono_ms=1100)
    assert shim.key_log == [] and shim.moves == []
    assert svc.held_controls == {}


def test_win32_unknown_acceptance_retains_owned_ledger_and_never_claims_visible_release():
    clock = FakeClock(start_mono_ms=1000)
    svc, _, shim = _backend("win32_shim", clock)
    _grant(svc, clock)
    shim.raise_keydown = True
    shim.raise_keyup = True
    with pytest.raises(InputRejectedError, match="unknown"):
        _press(svc, clock)
    report = svc.check_lease_expiry()
    assert report.status == ReleaseStatus.UNKNOWN
    assert report.remaining_ledger_controls == ("right",)
    assert report.visible_evidence is None
    assert (WIN32_VK_MAP["right"], True) in shim.key_log
    shim.raise_keyup = False
    recovered = svc.release_owned_controls("operator_retry")
    assert recovered.status == ReleaseStatus.API_ACCEPTED and svc.held_controls == {}
    assert recovered.visible_evidence is None


def test_close_revokes_releases_before_join_and_retains_failures_for_retry():
    clock = FakeClock(start_mono_ms=1000)
    svc, released, _ = _backend("fake", clock, thread=True)
    _grant(svc, clock)
    _press(svc, clock)
    svc.inject_release_unknown = True
    report = svc.close()
    assert released.is_set()
    assert report.status == ReleaseStatus.UNKNOWN and report.remaining_ledger_controls == ("right",)
    assert not svc._watchdog_thread.is_alive()
    with pytest.raises(InputRejectedError, match="closed"):
        _grant(svc, clock, epoch=99)
    svc.inject_release_unknown = False
    assert svc.release_owned_controls("explicit_retry").status == ReleaseStatus.API_ACCEPTED
    assert svc.held_controls == {}


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_cursor_is_rejected_even_with_rate_limits_disabled(invalid):
    clock = FakeClock(start_mono_ms=1000)
    svc, _, shim = _backend("win32_shim", clock, safety_limits=InputSafetyLimits(enabled=False))
    _grant(svc, clock)
    with pytest.raises(InputRejectedError, match="finite"):
        svc.move_cursor(invalid, 0, session_id="safe_session", guard_epoch=1, expires_mono_ms=1100)
    assert shim.moves == []


def test_win32_input_layout_and_fake_only_simulation_boundary():
    # Layout only; does not instantiate or invoke user32.
    assert ctypes.sizeof(win32_input._Win32Input) == (40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28)
    svc, _, _ = _backend("win32_shim", FakeClock())
    assert not isinstance(svc, FakeInputService)
    with pytest.raises(PermissionError, match="watchdog"):
        Win32SendInputService(SystemClock(), target_hwnd=1001, environment_kind="sandbox", live_input=True, start_watchdog=False)
    with pytest.raises(PermissionError, match="FakeClock"):
        Win32SendInputService(FakeClock(), target_hwnd=1001, environment_kind="sandbox", live_input=True)


@pytest.mark.parametrize("mutation", ["future", "session", "duplicate", "unhealthy"])
def test_guard_arm_rejects_invalid_observation_without_future_time_exception(mutation):
    clock = FakeClock(start_mono_ms=1000)
    svc = FakeInputService(clock)
    guard = RiskGuard(clock, svc)
    changes = {"future": {"captured_mono_ms": 1001}, "duplicate": {"is_duplicate_frame": True}, "unhealthy": {"capture_backend_healthy": False}}
    if mutation == "session":
        # Initial arm binds an arbitrary authorized session; rearm must not swap.
        guard.arm(_obs(clock), environment_kind="sandbox", live_input=False, window_focused=True)
        guard.trigger_stop("manual_takeover")
        clock.advance(1)
        with pytest.raises(GuardTransitionError, match="same authorized session"):
            guard.manual_rearm(_obs(clock, session_id="other"), environment_kind="sandbox", live_input=False, window_focused=True)
    else:
        with pytest.raises(GuardTransitionError):
            guard.arm(_obs(clock, **changes[mutation]), environment_kind="sandbox", live_input=False, window_focused=True)
        assert guard.state == GuardState.OBSERVE


def test_worker_delay_is_rechecked_against_original_frame_not_pre_call_clock():
    holder = {}
    def slow_selector(_obs, _plan, snapshot):
        holder["clock"].advance(110)
        return snapshot.options[0].id
    _, clock, svc, guard, runtime = _runtime(worker=RuleWorker(selector=slow_selector))
    holder["clock"] = clock
    event = runtime.step(_obs(clock), candidate_options=_options())
    assert event.kind == "stale_observation"
    assert not any(e.event_type == "keydown" and e.accepted for e in svc.events)
    assert guard.state == GuardState.PAUSED_RISK and runtime.active_plan is None


def test_concurrent_emergency_stop_does_not_wait_for_blocked_worker_or_accept_late_reply():
    entered, resume = threading.Event(), threading.Event()
    def blocked_selector(_obs, _plan, snapshot):
        entered.set()
        assert resume.wait(2.0)
        return snapshot.options[0].id
    _, clock, svc, guard, runtime = _runtime(worker=RuleWorker(selector=blocked_selector))
    errors = []
    def run():
        try:
            runtime.step(_obs(clock), candidate_options=_options())
        except Exception as exc:
            errors.append(exc)
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    try:
        assert entered.wait(1.0)
        start = time.perf_counter()
        event = runtime.step(_obs(clock), candidate_options=_options(), emergency_stop=True)
        assert time.perf_counter() - start < 1.0
        assert event is not None and runtime.active_plan is None
        assert svc.held_controls == {} and not runtime.results
    finally:
        resume.set()
        thread.join(2.0)
    assert not thread.is_alive() and not errors
    assert guard.state == GuardState.PAUSED_RISK
    assert not any(e.event_type == "keydown" and e.accepted for e in svc.events)


def test_hanging_cancellation_never_blocks_release_or_synchronous_runtime_cleanup():
    _, clock, svc, guard, runtime = _runtime()
    runtime.step(_obs(clock), candidate_options=_options(), skill_duration_ms=40)
    entered, resume = threading.Event(), threading.Event()
    def blocking_cancel():
        assert svc.held_controls == {} and runtime.active_skill is None
        entered.set()
        assert resume.wait(2.0)
    try:
        start = time.perf_counter()
        event = runtime.step(_obs(clock), candidate_options=_options(), emergency_stop=True, cancel_callback=blocking_cancel)
        assert time.perf_counter() - start < 1.0
        assert event is not None and svc.held_controls == {} and runtime.active_plan is None
        assert entered.wait(1.0)
        assert not guard.wait_for_cancellations(timeout_s=0)
        assert len(runtime.results) == 1 and runtime.results[0].status == SkillStatus.ABORTED_RISK
    finally:
        resume.set()
        assert guard.wait_for_cancellations(1.0)
    runtime.stop_session()
    assert len(runtime.results) == 1


def test_delayed_old_cancellation_cannot_erase_rearmed_plan_or_new_action(monkeypatch):
    _, clock, svc, guard, runtime = _runtime()
    runtime.step(_obs(clock), candidate_options=_options(), skill_duration_ms=40)
    entered, resume = threading.Event(), threading.Event()
    original = guard._run_cancel_callback
    def delayed(index, callback):
        entered.set()
        assert resume.wait(2.0)
        original(index, callback)
    monkeypatch.setattr(guard, "_run_cancel_callback", delayed)
    called = []
    try:
        runtime.step(_obs(clock), candidate_options=_options(), emergency_stop=True, cancel_callback=lambda: called.append(True))
        assert entered.wait(1.0)
        clock.advance(25)
        obs = _obs(clock)
        guard.manual_rearm(obs, environment_kind="sandbox", live_input=False, window_focused=True)
        plan = runtime.request_plan(obs)
        assert runtime.accept_plan(plan)
        assert runtime.step(obs, candidate_options=_options(), skill_duration_ms=40) is None
        action = runtime.active_skill
        assert action is not None and svc.held_controls
        resume.set()
        assert guard.wait_for_cancellations(1.0)
        assert called == [True] and runtime.active_plan == plan
        assert runtime.active_skill.action_id == action.action_id
        assert len(runtime.results) == 1
    finally:
        resume.set()
        guard.wait_for_cancellations(1.0)
        runtime.stop_session()


def test_delayed_synchronous_stop_cleanup_is_epoch_scoped(monkeypatch):
    _, clock, svc, guard, runtime = _runtime()
    runtime.step(_obs(clock), candidate_options=_options(), skill_duration_ms=40)
    entered, resume = threading.Event(), threading.Event()
    original = runtime._invalidate_in_flight
    def delayed(**kwargs):
        if kwargs.get("reason") == "manual_takeover":
            entered.set()
            assert resume.wait(2.0)
        return original(**kwargs)
    monkeypatch.setattr(runtime, "_invalidate_in_flight", delayed)
    events = []
    thread = threading.Thread(target=lambda: events.append(runtime.step(_obs(clock), candidate_options=_options(), emergency_stop=True)), daemon=True)
    thread.start()
    try:
        assert entered.wait(1.0)
        assert svc.held_controls == {}  # release precedes delayed bookkeeping
        clock.advance(25)
        obs = _obs(clock)
        guard.manual_rearm(obs, environment_kind="sandbox", live_input=False, window_focused=True)
        plan = runtime.request_plan(obs)
        assert runtime.accept_plan(plan)
        # Old Worker step's mutex is not held on the emergency-stop path.
        runtime.step(obs, candidate_options=_options(), skill_duration_ms=40)
        action = runtime.active_skill
        assert action is not None
        resume.set()
        thread.join(2.0)
        assert not thread.is_alive() and events
        assert runtime.active_plan == plan and runtime.active_skill.action_id == action.action_id
        assert len(runtime.results) == 1
    finally:
        resume.set()
        thread.join(2.0)
        runtime.stop_session()


def test_duplicate_frame_cannot_satisfy_manual_rearm_new_frame_requirement():
    _, clock, _, guard, runtime = _runtime()
    runtime.step(_obs(clock), candidate_options=_options(), emergency_stop=True)
    clock.advance(1)
    with pytest.raises(GuardTransitionError, match="nonduplicate"):
        guard.manual_rearm(_obs(clock, is_duplicate_frame=True), environment_kind="sandbox", live_input=False, window_focused=True)


@pytest.mark.parametrize("case", ["observation", "future_choice", "session", "mutation", "inactive_snapshot", "replay"])
def test_choice_is_bound_to_private_current_snapshot_original_observation_and_single_use(case):
    _, clock, _, guard, runtime = _runtime()
    obs = _obs(clock)
    snapshot = runtime.build_candidate_snapshot(obs, _options())
    choice = RuleWorker().select_choice(observation=obs, plan=runtime.active_plan, snapshot=snapshot, now_mono_ms=clock.now_mono_ms())
    if case == "observation":
        choice = replace(choice, observation_id="other_frame")
    elif case == "future_choice":
        choice = replace(choice, created_mono_ms=1001)
    elif case == "session":
        choice = replace(choice, session_id="other_session")
    elif case == "mutation":
        snapshot.options[0].args["key"] = "left"
    elif case == "inactive_snapshot":
        runtime.build_candidate_snapshot(obs, _options())
    else:
        assert runtime.accept_choice(choice, snapshot)
    assert not runtime.accept_choice(choice, snapshot)
    assert guard.state == GuardState.RUNNING


def test_plan_only_accepts_latest_requested_generation_and_cannot_orphan_active_skill():
    _, clock, svc, _, runtime = _runtime()
    old = runtime.request_plan(_obs(clock))
    newer = runtime.request_plan(_obs(clock))
    assert not runtime.accept_plan(old)
    assert not runtime.accept_plan(replace(newer, created_mono_ms=1001))
    assert runtime.accept_plan(newer)
    assert not runtime.accept_plan(newer)
    runtime.step(_obs(clock), candidate_options=_options(), skill_duration_ms=40)
    active = runtime.active_skill
    latest = runtime.request_plan(_obs(clock))
    assert not runtime.accept_plan(latest)
    assert runtime.active_skill.action_id == active.action_id and svc.held_controls
    runtime.stop_session()
    assert len(runtime.results) == 1


def test_worker_cannot_mutate_runtime_owned_candidate_arguments():
    class MutatingWorker(RuleWorker):
        def select_choice(self, **kwargs):
            choice = super().select_choice(**kwargs)
            kwargs["snapshot"].options[0].args["key"] = "left"
            return choice
    _, clock, svc, _, runtime = _runtime(worker=MutatingWorker())
    runtime.step(_obs(clock), candidate_options=_options(), skill_duration_ms=40)
    assert set(svc.held_controls) == {"right"}
    exposed = runtime.active_skill
    exposed.option.args["key"] = "left"
    assert runtime.active_skill.option.args["key"] == "right"
    runtime.stop_session()


@pytest.mark.parametrize("skill,args", [("arbitrary_os_command", {"key": "right"}), ("traverse_edge", {}), ("move_short", {"key": ""})])
def test_unsupported_or_missing_key_never_defaults_to_a_real_input(skill, args):
    _, clock, svc, _, runtime = _runtime()
    assert runtime.step(_obs(clock), candidate_options=_options(skill=skill, args=args)) is not None
    assert not any(e.event_type == "keydown" and e.accepted for e in svc.events)
    assert len(runtime.results) == 1 and runtime.results[0].status == SkillStatus.FAILED


@pytest.mark.parametrize("skill,state", [("request_review", GuardState.PAUSED_RISK), ("stop", GuardState.STOPPED)])
def test_passive_stop_and_review_commands_actually_revoke_permission(skill, state):
    _, clock, svc, guard, runtime = _runtime()
    assert runtime.step(_obs(clock), candidate_options=_options(skill=skill, args={})) is not None
    assert guard.state == state and not guard.permission_granted and svc.held_controls == {}
    assert len(runtime.results) == 1 and runtime.results[0].evidence["success_scope"] == "control_command_only"


@pytest.mark.parametrize("unknown", [False, True])
def test_failed_normal_release_stops_and_records_exactly_one_terminal_result(unknown):
    _, clock, svc, guard, runtime = _runtime()
    runtime.step(_obs(clock), candidate_options=_options(), skill_duration_ms=40)
    if unknown:
        svc.inject_release_unknown = True
    else:
        svc.inject_partial_release_failure.add("right")
    clock.advance(45)
    event = runtime.step(_obs(clock), candidate_options=_options(), skill_duration_ms=40)
    assert event is not None and guard.state == GuardState.STOPPED
    assert set(svc.held_controls) == {"right"} and runtime.active_skill is None
    assert len(runtime.results) == 1 and runtime.results[0].status == SkillStatus.ABORTED_RISK
    assert runtime.results[0].release_status == (ReleaseStatus.UNKNOWN if unknown else ReleaseStatus.FAILED)
    runtime.stop_session()
    runtime.step(_obs(clock), candidate_options=_options())
    assert len(runtime.results) == 1
    svc.inject_release_unknown = False
    svc.inject_partial_release_failure.clear()
    assert svc.release_owned_controls("retry").status == ReleaseStatus.API_ACCEPTED


@pytest.mark.parametrize("between_frames", [False, True])
def test_no_target_pulse_reports_only_input_sequence_not_visible_game_success(between_frames):
    _, clock, svc, _, runtime = _runtime()
    runtime.step(_obs(clock), candidate_options=_options(), skill_duration_ms=40)
    hold_ms = runtime.active_skill.expires_mono_ms - clock.now_mono_ms()
    assert 27 <= hold_ms <= 40
    clock.advance(hold_ms - 1)
    if between_frames:
        assert runtime.release_due() is None and "right" in svc.held_controls
    clock.advance(1)
    if between_frames:
        assert runtime.release_due() is None and not svc.held_controls
        assert runtime.release_due() is None and not runtime.results
    runtime.step(_obs(clock), candidate_options=_options(), skill_duration_ms=40)
    assert svc.held_controls == {} and runtime.active_skill is None
    (result,) = runtime.results
    assert result.status == SkillStatus.SUCCEEDED and result.release_status == ReleaseStatus.API_ACCEPTED
    assert result.evidence["success_scope"] == "input_sequence_only"
    assert result.evidence["game_outcome_confirmed"] is False


def test_target_requires_new_unique_frames_landing_samples_and_visible_stability():
    _, clock, svc, _, runtime = _runtime()
    options = _options(args={"edge_id": "E1", "key": "right", "target_platform": "P1"})
    runtime.step(_obs(clock, player_state={"platform_id": "P0"}), candidate_options=options, skill_duration_ms=40)
    clock.advance(45)
    runtime.step(_obs(clock, player_state={"platform_id": "P1"}), candidate_options=options, skill_duration_ms=40)
    assert svc.held_controls == {} and not runtime.results
    for index in range(4):
        clock.advance(75)
        runtime.step(_obs(clock, player_state={"platform_id": "P1"}, is_duplicate_frame=index == 0), candidate_options=options, skill_duration_ms=40)
        if index < 3:
            assert not runtime.results
    assert runtime.active_skill is None and len(runtime.results) == 1
    result = runtime.results[0]
    assert result.status == SkillStatus.SUCCEEDED
    assert result.evidence["success_scope"] == "visible_target_platform"
    assert result.evidence["game_outcome_confirmed"] is True
    assert result.evidence["target_samples"] == 4 and result.evidence["target_stable_ms"] == 300
    runtime.stop_session()
    assert len(runtime.results) == 1


def test_unverified_target_times_out_replans_and_blocks_repeated_failed_edge():
    _, clock, svc, guard, runtime = _runtime()
    options = _options(args={"edge_id": "E1", "key": "right", "target_platform": "P1"})
    for attempt in range(2):
        if attempt:
            assert runtime.accept_plan(runtime.request_plan(_obs(clock)))
        runtime.step(_obs(clock, player_state={"platform_id": "P0"}), candidate_options=options, skill_duration_ms=40)
        for _ in range(20):
            clock.advance(45)
            runtime.step(_obs(clock, player_state={"platform_id": "P0"}), candidate_options=options, skill_duration_ms=40)
            if runtime.active_skill is None:
                break
        assert runtime.active_skill is None and runtime.active_plan is None
        assert len(runtime.results) == attempt + 1
        assert runtime.results[-1].status == SkillStatus.FAILED
        assert runtime.results[-1].evidence["requires_replan"] is True
        assert svc.held_controls == {} and guard.state == GuardState.RUNNING
    assert "E1" in runtime.blocked_edges
    snapshot = runtime.build_candidate_snapshot(_obs(clock), options)
    assert snapshot.options[0].skill == "wait_and_observe"
