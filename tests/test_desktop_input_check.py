"""No real user32 calls or desktop input in the automated suite."""

import pytest

from game_agent_harness import cli
from game_agent_harness.win32_input import _RealWin32Api


def test_input_check_requires_explicit_enablement(capsys):
    assert cli.main(["input-check"]) == 2
    assert "--live-input" in capsys.readouterr().err


@pytest.mark.parametrize("hit, child, expected", [
    (1, False, True),   # top-level client
    (2, True, True),    # embedded canvas
    (3, False, False),  # unrelated window over the target
    (None, False, False),
])
def test_cursor_ownership_and_client_bounds(hit, child, expected):
    class WindowApi:
        cursor = (52, 48)

        def GetCursorPos(self, ref):
            ref._obj.x, ref._obj.y = self.cursor
            return True

        def WindowFromPoint(self, point):
            return hit

        def IsChild(self, parent, window):
            return parent == 1 and window == hit and child

        def ScreenToClient(self, hwnd, ref):
            ref._obj.x -= 10
            ref._obj.y -= 20
            return True

        def GetClientRect(self, hwnd, ref):
            ref._obj.right, ref._obj.bottom = 80, 60
            return True

    api = object.__new__(_RealWin32Api)
    api._user32 = WindowApi()
    assert api.cursor_at_target(1, 52, 48) is expected
    assert not api.cursor_at_target(1, 51, 48)
    api._user32.cursor = (90, 48)
    assert not api.cursor_at_target(1, 90, 48)


@pytest.mark.parametrize("kind", ["single_player", "maplestory_n_window"])
def test_low_integrity_rejected_before_real_backend(monkeypatch, kind):
    from game_agent_harness import win32_input
    from game_agent_harness.clock import SystemClock

    monkeypatch.setattr(win32_input, "controller_rid", lambda: 0x1000)
    monkeypatch.setattr(win32_input, "_RealWin32Api", lambda: pytest.fail("unexpected real input"))
    with pytest.raises(PermissionError, match="0x1000"):
        win32_input.Win32SendInputService(
            SystemClock(), target_hwnd=1, live_input=True, environment_kind=kind,
            window_check=lambda: True,
        )


def test_normal_desktop_integrity_does_not_require_admin():
    from game_agent_harness.input_integrity import require_desktop_level

    require_desktop_level(0x2000)
