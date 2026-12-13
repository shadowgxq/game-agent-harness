"""Bind semantic control states to short windows. No physical keys or model-supplied times."""

from __future__ import annotations

from dataclasses import dataclass, replace

from .button_timing import ButtonPlan
from .maple_movement import DIRECTIONS


@dataclass(frozen=True)
class ControlSlice:
    start_ms: int
    end_ms: int
    buttons: tuple[str, ...]


@dataclass(frozen=True)
class ActionChunk:
    start_ms: int
    end_ms: int
    slices: tuple[ControlSlice, ...]


def bind_windows(options, profile, window_ms):
    """Expose only the window limit. Speculative choices never consume press samples."""
    if window_ms <= 0:
        raise ValueError("Invalid control window")
    result = []
    for option in options:
        if option.skill in DIRECTIONS:
            args = dict(option.args, chunk_ms=min(window_ms, profile.walk_timeout_ms))
        elif option.skill in profile.timings:
            args = dict(option.args, chunk_ms=min(window_ms, profile.timings[option.skill].max_duration_ms))
        else:
            result.append(option)
            continue
        result.append(replace(option, args=args))
    return tuple(result)


def action_chunks(name, gesture, timing: ButtonPlan | None, window_ms, control_hz, *, walk_ms=None):
    """Cut at both control ticks and exact button edges. No rounding of gesture durations."""
    if min(window_ms, control_hz) <= 0:
        raise ValueError("Invalid action cadence")
    phases = []
    if name in DIRECTIONS:
        if not walk_ms or walk_ms <= 0:
            raise ValueError("Walk has no remaining budget")
        phases.append((walk_ms, (name,)))
    else:
        hold = (gesture["hold"],) if gesture.get("hold") else ()
        tap = gesture.get("tap", name)
        cursor = timing.lead_ms
        if cursor:
            phases.append((cursor, hold))
        for i, duration in enumerate(timing.holds_ms):
            if i:
                cursor += timing.gaps_ms[i - 1]
                phases.append((cursor, hold))
            cursor += duration
            phases.append((cursor, (*hold, tap)))

    total = phases[-1][0]
    phase = 0
    for start in range(0, total, window_ms):
        end = min(start + window_ms, total)
        tick = 1
        cursor = start
        slices = []
        while cursor < end:
            boundary, buttons = phases[phase]
            tick_end = start + max(1, round(1000 * tick / control_hz))
            stop = min(end, boundary, tick_end)
            if stop > cursor:
                slices.append(ControlSlice(cursor, stop, buttons))
                cursor = stop
            if stop == boundary:
                phase += 1
            if stop == tick_end:
                tick += 1
        yield ActionChunk(start, end, tuple(slices))
