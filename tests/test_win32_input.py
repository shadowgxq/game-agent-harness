"""Unit tests for Win32SendInputService via injectable Win32ApiShim."""

from __future__ import annotations

import pytest

from game_agent_harness.clock import FakeClock
from game_agent_harness.contracts import Observation, ReleaseStatus
from game_agent_harness.input_service import InputRejectedError
from game_agent_harness.win32_input import WIN32_VK_MAP, Win32SendInputService


class _MockWin32Shim:
    def __init__(self, fg_hwnd: int = 1001) -> None:
        self.fg_hwnd = fg_hwnd
        self.fail_keyup_vks: set[int] = set()
        self.log: list[tuple[str, int, bool]] = []

    def get_foreground_window(self) -> int:
        return self.fg_hwnd

    def send_key_event(self, vk_code: int, *, is_key_up: bool) -> int:
        self.log.append(("key", vk_code, is_key_up))
        if is_key_up and vk_code in self.fail_keyup_vks:
            return 0
        return 1

    def send_mouse_move(self, x: float, y: float) -> int:
        return 1


def test_win32_input_refuses_offline_or_disabled_live_input() -> None:
    clock = FakeClock()
    shim = _MockWin32Shim()
    with pytest.raises(PermissionError, match="live_input=True"):
        Win32SendInputService(
            clock, target_hwnd=1001, environment_kind="single_player", live_input=False, api_shim=shim
        )
    with pytest.raises(PermissionError, match="offline_recording"):
        Win32SendInputService(
            clock, target_hwnd=1001, environment_kind="offline_recording", live_input=True, api_shim=shim
        )


def test_win32_input_lease_focus_partial_release_and_expiry() -> None:
    clock = FakeClock(start_mono_ms=1000)
    shim = _MockWin32Shim(fg_hwnd=1001)
    svc = Win32SendInputService(
        clock,
        target_hwnd=1001,
        environment_kind="sandbox",
        live_input=True,
        lease_duration_ms=150,
        api_shim=shim,
    )
    obs = Observation("obs_1", "s1", 1000, "f1.png")
    svc.grant_or_renew_lease(session_id="s1", guard_epoch=1, observation=obs, max_observation_age_ms=100)
    svc.press("right", press_id="p1", session_id="s1", guard_epoch=1, expires_mono_ms=1120)
    svc.press("space", press_id="p2", session_id="s1", guard_epoch=1, expires_mono_ms=1120)
    assert set(svc.held_controls.keys()) == {"right", "space"}

    # Inject before release: focus rejection now actively releases existing
    # holds too, rather than waiting for a later controller cleanup call.
    shim.fail_keyup_vks.add(WIN32_VK_MAP["space"])
    report = svc.release_owned_controls(reason="guard_stop")
    assert report.status == ReleaseStatus.PARTIAL_FAILURE
    assert report.api_accepted_controls == ("right",)
    assert report.failed_controls == ("space",)
    assert report.remaining_ledger_controls == ("space",)
    assert report.visible_evidence is None

    # Focus loss blocks new presses and independently retries owned releases.
    shim.fg_hwnd = 9999
    with pytest.raises(InputRejectedError, match="focus"):
        svc.press("left", press_id="p3", session_id="s1", guard_epoch=1, expires_mono_ms=1120)
    assert set(svc.held_controls) == {"space"}

    # Once SendInput recovers, lease expiry releases the remaining held key
    shim.fail_keyup_vks.clear()
    clock.advance(200)
    exp_report = svc.check_lease_expiry()
    assert exp_report is not None
    assert exp_report.status == ReleaseStatus.API_ACCEPTED
    assert svc.held_controls == {}
