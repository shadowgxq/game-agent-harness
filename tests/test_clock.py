"""Unit tests for monotonic clock and Asia/Shanghai formatting."""

from __future__ import annotations

import pytest

from game_agent_harness.clock import Clock, FakeClock, SystemClock


def test_fake_clock_monotonic_advance_and_set() -> None:
    clock = FakeClock(start_mono_ms=1000)
    assert isinstance(clock, Clock)
    assert clock.now_mono_ms() == 1000
    assert clock.advance(150) == 1150
    assert clock.set_mono_ms(1150) == 1150
    assert clock.set_mono_ms(2000) == 2000

    with pytest.raises(ValueError):
        clock.advance(-1)
    with pytest.raises(ValueError):
        clock.set_mono_ms(1999)
    with pytest.raises(TypeError):
        clock.advance(True)  # type: ignore[arg-type]


def test_clock_display_time_uses_asia_shanghai_offset() -> None:
    clock = FakeClock(start_mono_ms=0, start_epoch_s=0.0)
    assert clock.format_display_time() == "1970-01-01T08:00:00.000+08:00"
    clock.advance(1500)
    assert clock.format_display_time() == "1970-01-01T08:00:01.500+08:00"

    sys_clock = SystemClock()
    assert isinstance(sys_clock, Clock)
    assert sys_clock.now_mono_ms() >= 0
    assert sys_clock.format_display_time().endswith("+08:00")
