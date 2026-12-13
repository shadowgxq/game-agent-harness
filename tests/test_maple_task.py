"""OS-free tests for the foreground task, including stale and withheld feedback."""

import pytest

from game_agent_harness.clock import FakeClock
from game_agent_harness.contracts import Observation
from game_agent_harness.input_service import InputRejectedError
from game_agent_harness.win32_input import Win32SendInputService


def test_wrong_cursor_target_and_button_release_after_focus_loss():
    class Api:
        focused = True
        on_target = False
        events = []

        def get_foreground_window(self):
            return 1 if self.focused else 2

        def send_mouse_move(self, x, y):
            return 1

        def cursor_at_target(self, hwnd, x, y):
            return self.on_target and (hwnd, x, y) == (1, 25, 35)

        def send_left_button(self, *, is_up):
            self.events.append(is_up)
            return 1

    api, clock = Api(), FakeClock()
    svc = Win32SendInputService(clock, target_hwnd=1, live_input=True,
                                environment_kind="maplestory_n_window", api_shim=api, window_check=lambda: True)
    svc.grant_or_renew_lease(session_id="s",guard_epoch=1,observation=Observation("f","s",0,"ref"),
                             max_observation_age_ms=100)
    args = dict(session_id="s",guard_epoch=1,expires_mono_ms=95)
    with pytest.raises(InputRejectedError, match="cursor_position_or_window_mismatch"):
        svc.move_cursor(25,35,**args)
    assert not any(e.event_type == "mouse_move" and e.accepted for e in svc.events)
    api.on_target = True
    clock.advance(25)
    svc.move_cursor(25,35,**args)
    api.on_target = False
    with pytest.raises(InputRejectedError):
        svc.press("mouse_left",kind="mouse_button",press_id="p",**args)
    assert api.events == []
    api.on_target = True
    clock.advance(30)
    svc.move_cursor(25,35,**args)
    svc.press("mouse_left",kind="mouse_button",press_id="p2",**args)
    api.focused = False
    assert svc.check_lease_expiry().reason == "focus_lost"
    assert api.events == [False,True] and svc.held_controls == {}


