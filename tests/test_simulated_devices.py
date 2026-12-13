"""Exercise the SDKs and lease service with fake user32 and Interception DLLs."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import simulate_keyboard
import simulate_mouse
from game_agent_harness import task_input, win32_input
from game_agent_harness.clock import SystemClock
from game_agent_harness.contracts import Observation, ReleaseStatus
from game_agent_harness.input_service import InputRejectedError


@pytest.fixture
def windows(monkeypatch):
    user32 = Mock()
    user32.GetForegroundWindow.return_value = 1
    user32.GetSystemMetrics.side_effect = {76: -1920, 77: 0, 78: 4480, 79: 1440}.__getitem__
    monkeypatch.setattr(win32_input.ctypes, "windll", SimpleNamespace(user32=user32), raising=False)
    driver = Mock()
    driver.interception_create_context.return_value = 42
    driver.interception_send.return_value = 1
    driver.mouse.interception_create_context.return_value = 43
    driver.mouse.interception_send.return_value = 1
    monkeypatch.setattr(simulate_keyboard, "_load_dll", lambda: driver)
    monkeypatch.setattr(simulate_mouse, "_load_dll", lambda: driver.mouse)
    monkeypatch.setattr(win32_input, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(win32_input.ctypes, "WinDLL", lambda *a, **kw: user32, raising=False)
    monkeypatch.setattr(win32_input, "controller_rid", lambda: 0x2000)
    yield user32, driver
    user32.SendInput.assert_not_called()


@pytest.fixture
def session(windows):
    clock = SystemClock()
    service = win32_input.Win32SendInputService(
        clock, target_hwnd=1, environment_kind="sandbox", live_input=True,
        lease_duration_ms=30000, watchdog_poll_s=30,
    )
    try:
        now = clock.now_mono_ms()
        permit = dict(session_id="s", guard_epoch=1)
        service.grant_or_renew_lease(**permit, observation=Observation("f", "s", now, "frame"),
                                     max_observation_age_ms=30000)
        yield service, dict(**permit, press_id="p", expires_mono_ms=now + 30000)
    finally:
        service.close()


def strokes(driver):
    return [bytes(call.args[2])[:4] for call in driver.interception_send.call_args_list]


def test_keyboard_sdk_samples_once_per_timed_key(windows, monkeypatch):
    from random import Random

    rng = Mock(wraps=Random(14))
    delays = []
    monkeypatch.setattr(simulate_keyboard, "time", SimpleNamespace(sleep=delays.append))
    with simulate_keyboard.Keyboard(timing_rng=rng) as keyboard:
        keyboard.tap("a")
        keyboard.tap("a")
        keyboard.hold("w", .2)
        keyboard.chord("shift", "w")
        keyboard.down("left")
        keyboard.up("left")
        assert not keyboard._held
    assert [call.args for call in rng.triangular.call_args_list] == [
        (20, 61, 40.5), (20, 61, 40.5), (180, 221, 200.5), (1, 20, 10.5), (20, 61, 40.5)
    ]
    assert delays[0] != delays[1]
    assert all(.020 <= delay <= .060 for delay in delays[:2])
    assert .180 <= delays[2] <= .220
    assert .001 <= delays[3] <= .019 and .030 <= delays[4] <= .070
    assert delays[5:] == [.01, .01]


def test_sdk_uses_extended_arrows_and_releases_before_close(session, windows):
    service, press = session
    _, driver = windows
    service.press("right", **press)
    service.release("right", press_id="p", session_id="s", guard_epoch=1)
    service.press("A", **dict(press, press_id="p2"))
    assert service.close().remaining_ledger_controls == ()
    service.close()
    assert strokes(driver) == [
        b"\x4d\x00\x02\x00", b"\x4d\x00\x03\x00",
        b"\x1e\x00\x00\x00", b"\x1e\x00\x01\x00",
    ]
    driver.interception_create_context.assert_called_once()
    driver.interception_destroy_context.assert_called_once_with(42)
    driver.mouse.interception_destroy_context.assert_called_once_with(43)


def test_sdk_release_failure_on_focus_loss_is_retried(session, windows):
    service, press = session
    user32, driver = windows
    service.press("left", **press)
    user32.GetForegroundWindow.return_value = 2
    driver.interception_send.return_value = 0
    report = service.check_lease_expiry()
    assert report.reason == "focus_lost" and report.status == ReleaseStatus.FAILED
    assert report.remaining_ledger_controls == ("left",)
    driver.interception_send.return_value = 1
    assert service.check_lease_expiry().remaining_ledger_controls == ()
    assert strokes(driver) == [b"\x4b\x00\x02\x00"] + [b"\x4b\x00\x03\x00"] * 2


def test_sdk_rejection_does_not_fall_back_to_sendinput(session, windows):
    service, press = session
    _, driver = windows
    driver.interception_send.return_value = 0
    with pytest.raises(InputRejectedError, match="API rejected"):
        service.press("space", **press)
    assert not service.held_controls
    driver.interception_send.assert_called_once()


def test_sdk_worker_startup_error_reaches_controller(windows, monkeypatch):
    _, driver = windows
    driver.interception_create_context.return_value = None
    monkeypatch.setattr(task_input, "controller_rid", lambda: 0x2000)
    monkeypatch.setattr(task_input, "enable_per_monitor_dpi_awareness", lambda: None)
    monkeypatch.setattr(task_input, "check_window", lambda target: None)
    pipe = Mock()
    task_input._input_loop(pipe, SimpleNamespace(hwnd=1), 150, "sandbox", {"left"}, ())
    ok, error = pipe.send.call_args.args[0]
    assert not ok and "DRIVER_NOT_READY" in error
    driver.interception_send.assert_not_called()


def test_mouse_startup_failure_closes_keyboard(windows):
    _, driver = windows
    driver.mouse.interception_create_context.return_value = None
    with pytest.raises(InputRejectedError, match="DRIVER_NOT_READY"):
        win32_input._RealWin32Api()
    driver.interception_destroy_context.assert_called_once_with(42)
    driver.mouse.interception_send.assert_not_called()


def test_mouse_absolute_move_and_safety_release(session, windows, monkeypatch):
    service, press = session
    user32, driver = windows
    at_target = Mock(return_value=True)
    monkeypatch.setattr(service._api, "cursor_at_target", at_target)
    permit = {k: v for k, v in press.items() if k != "press_id"}
    service.move_cursor(-1500, 300, **permit)
    service.press("mouse_left", kind="mouse_button", **press)
    assert at_target.call_count == 2
    at_target.assert_called_with(1, -1500, 300)
    user32.GetForegroundWindow.return_value = 2
    assert service.check_lease_expiry().api_accepted_controls == ("mouse_left",)
    move, down, up = driver.mouse.interception_send.call_args_list
    assert all(call.args[1] == 11 for call in (move, down, up))
    stroke = simulate_mouse._InterceptionMouseStroke.from_buffer_copy(move.args[2])
    assert stroke.flags == 3 and stroke.state == 0
    assert stroke.x * 4480 // 65536 - 1920 == -1500
    assert stroke.y * 1440 // 65536 == 300
    assert bytes(down.args[2])[:2] == b"\x01\x00"
    assert bytes(up.args[2])[:2] == b"\x02\x00"
    driver.interception_send.assert_not_called()


def test_mouse_move_rejects_outside_desktop_before_sdk_clamps(session, windows):
    service, press = session
    _, driver = windows
    permit = {k: v for k, v in press.items() if k != "press_id"}
    with pytest.raises(InputRejectedError, match="outside_virtual_desktop"):
        service.move_cursor(-1921, 100, **permit)
    driver.mouse.interception_send.assert_not_called()


def test_rejected_mouse_move_cannot_authorize_click(session, windows):
    service, press = session
    _, driver = windows
    permit = {k: v for k, v in press.items() if k != "press_id"}
    driver.mouse.interception_send.return_value = 0
    with pytest.raises(InputRejectedError, match="Cursor move API rejected"):
        service.move_cursor(-1920, 100, **permit)
    with pytest.raises(InputRejectedError, match="API rejected"):
        service.press("mouse_left", kind="mouse_button", **press)
    driver.mouse.interception_send.assert_called_once()
