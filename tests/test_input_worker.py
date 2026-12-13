"""Worker safety tests. No Windows input, activation or process privileges."""
from types import SimpleNamespace

import pytest

import simulate_mouse

from game_agent_harness.contracts import Observation
from game_agent_harness.input_integrity import require_input_level
from game_agent_harness.input_service import InputRejectedError
from game_agent_harness import task_input
from game_agent_harness.win32_input import _check_pixel


@pytest.mark.parametrize("rid,kind,allow", [
    (0x1000, "sandbox", True),
    (0x3000, "sandbox", True),
    (0x3000, "single_player", False),
    (0x3000, "maplestory_n_window", True),
    (0x4000, "single_player", True),
])
def test_disallowed_worker_levels(rid, kind, allow):
    with pytest.raises(PermissionError):
        require_input_level(rid, kind, allow_high=allow)


def test_high_only_if_explicit_for_authorized_single_player():
    require_input_level(0x2000, "sandbox")
    require_input_level(0x3000, "single_player", allow_high=True)


@pytest.mark.parametrize("start,extent", [(0, 2560), (-1920, 4480), (0, 1)])
def test_normalized_position_hits_exact_pixel(monkeypatch, start, extent):
    metrics = {76: start, 77: start, 78: extent, 79: extent}
    api = SimpleNamespace(GetSystemMetrics=metrics.__getitem__)
    monkeypatch.setattr(simulate_mouse.ctypes, "windll", SimpleNamespace(user32=api), raising=False)
    for offset in range(extent):
        _check_pixel(start + offset, start, extent)
        pos, y = simulate_mouse._to_absolute(start + offset, start + offset, virtual_desktop=True)
        assert y == pos
        assert 0 <= pos <= 65535 and pos * extent // 65536 == offset
    for outside in (start - 1, start + extent):
        with pytest.raises(InputRejectedError):
            _check_pixel(outside, start, extent)


def test_focus_must_be_owned_and_not_in_menu():
    api = SimpleNamespace(IsChild=lambda hwnd, child: hwnd.value == 7 and child.value == 8)
    info = SimpleNamespace(flags=1, active=7, focus=8)
    assert task_input._focus_fault(api, 7, info) is None
    info.focus = 42
    assert task_input._focus_fault(api, 7, info) == "keyboard_focus_lost"
    info.focus = 7
    info.flags = 4
    assert task_input._focus_fault(api, 7, info) == "window_busy"


def test_worker_lease_omits_game_state_and_preserves_age():
    proxy = object.__new__(task_input.TaskInput)
    proxy._call = lambda name, **kwargs: kwargs["observation"]
    original = Observation("id", "s", 123, "private", player_state={"x": 42})
    sent = proxy.grant_or_renew_lease(observation=original)
    assert sent.player_state == {} and sent.frame_ref != original.frame_ref
    assert sent.captured_mono_ms == 123 and original.player_state == {"x": 42}


def test_finish_lease_cannot_hide_held_key_or_watchdog_fault():
    from game_agent_harness.clock import FakeClock
    from game_agent_harness.input_service import FakeInputService

    clock = FakeClock()
    backend = FakeInputService(clock)
    permit = dict(session_id="s", guard_epoch=1)
    backend.grant_or_renew_lease(**permit, observation=Observation("o", "s", 0, "f"),
                                 max_observation_age_ms=100)
    backend.press("right", **permit, kind="key", press_id="p", expires_mono_ms=140)
    with pytest.raises(InputRejectedError, match="unconfirmed"):
        backend.finish_lease(**permit)
    assert backend.held_controls
    clock.advance(101)
    with pytest.raises(InputRejectedError, match="lease_expired"):
        backend.finish_lease(**permit)
    assert not backend.held_controls and backend.check_lease_expiry().reason == "lease_expired"
    backend.close()


def test_preflight_does_not_inspect_windows_or_open_backend(monkeypatch):
    sent = []
    monkeypatch.setattr(task_input, "controller_rid", lambda: 0x2000)
    monkeypatch.setattr(task_input, "enable_per_monitor_dpi_awareness", lambda: pytest.fail("unexpected GUI"))
    task_input._input_loop(SimpleNamespace(send=sent.append), None, 0, "sandbox", (), ())
    assert sent[0][0] and sent[0][1]["integrity_rid"] == 0x2000


@pytest.mark.parametrize("orderly", [False, True])
def test_worker_releases_owned_key_on_pipe_eof_or_close(monkeypatch, orderly):
    from game_agent_harness.clock import FakeClock
    from game_agent_harness.input_service import FakeInputService

    clock = FakeClock(start_mono_ms=1000)
    backend = FakeInputService(clock)
    monkeypatch.setattr(task_input, "controller_rid", lambda: 0x2000)
    monkeypatch.setattr(task_input, "enable_per_monitor_dpi_awareness", lambda: None)
    monkeypatch.setattr(task_input, "check_window", lambda target: None)
    monkeypatch.setattr(task_input, "Win32SendInputService", lambda *a, **kw: backend)
    permit = dict(session_id="s", guard_epoch=1)
    lease = dict(**permit, observation=Observation("o", "s", 1000, "frame"), max_observation_age_ms=100)
    press = dict(**permit, kind="key", press_id="p", expires_mono_ms=1090)
    calls = [
        ("lease", (), dict(lease, observation=Observation("dup", "s", 1000, "f", is_duplicate_frame=True))),
        ("lease", (), lease),
        ("press", ("left",), press),
        ("move", (5, 5), {}),
        ("press", ("right",), press),
    ]
    if orderly:
        calls.append(("close", (), {}))

    def receive():
        if calls:
            return calls.pop(0)
        raise EOFError

    sent, closed = [], []
    pipe = SimpleNamespace(send=sent.append, recv=receive, close=lambda: closed.append(True))
    task_input._input_loop(pipe, SimpleNamespace(hwnd=1), 150, "sandbox", {"right"}, ())
    assert sent[1] == (False, "duplicate_observation")
    assert sent[3:5] == [(False, "control_not_allowed"), (False, "point_not_allowed")]
    assert sent[5][0]
    assert closed and not backend.held_controls
    assert [e.control_id for e in backend.events if e.event_type == "safety_release"] == ["right"]
    if orderly:
        assert sent[-1][1].remaining_ledger_controls == ()


@pytest.mark.parametrize("timeout", [True, False])
def test_broken_channel_is_not_reused(timeout):
    closed = []

    def disconnect():
        raise EOFError

    pipe = SimpleNamespace(poll=lambda t: not timeout, recv=disconnect, close=lambda: closed.append(True))
    with pytest.raises(InputRejectedError, match="timeout" if timeout else "disconnected"):
        task_input._receive(pipe, .01)
    assert closed
