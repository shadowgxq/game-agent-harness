"""Horizontal walks expressed in logical minimap pixels, independent of key timing."""

from __future__ import annotations

from dataclasses import dataclass

DIRECTIONS = {"move_left": -1, "move_right": 1}
# Logical coordinates of the minimap crop at 1x zoom.
LEFT, RIGHT = 19, 191
MAX_DISTANCE = RIGHT - LEFT


def valid_action(value, choices):
    if isinstance(value, str):
        return value in choices and value not in DIRECTIONS
    return (
        isinstance(value, dict)
        and set(value) == {"action", "distance_px"}
        and isinstance(value["action"], str)
        and value["action"] in DIRECTIONS
        and value["action"] in choices
        and type(value["distance_px"]) is int
        and 1 <= value["distance_px"] <= MAX_DISTANCE
    )


def available_distance(name, x):
    return (RIGHT - x if DIRECTIONS[name] > 0 else x - LEFT) if x is not None else MAX_DISTANCE


def action_schema(choices, x=None):
    simple = [a for a in choices if a not in DIRECTIONS]
    moves = [a for a in choices if a in DIRECTIONS]
    fixed = {"type": "string", "enum": simple}
    if not moves:
        return fixed
    branches = [fixed] if simple else []
    for name in moves:
        limit = available_distance(name, x)
        if limit > 0:
            branches.append(
                {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": [name]},
                        "distance_px": {"type": "integer", "minimum": 1, "maximum": limit},
                    },
                    "required": ["action", "distance_px"],
                    "additionalProperties": False,
                }
            )
    return {"anyOf": branches} if len(branches) != 1 else branches[0]


@dataclass
class Walk:
    origin: tuple[int, int]
    sign: int
    distance: int
    last_progress_ms: int
    last_dx: int = 0
    best: int = 0

    def update(self, xy, now, stall_ms):
        if xy is None:
            return "marker_lost"
        dx = xy[0] - self.origin[0]
        if abs(dx - self.last_dx) > 10:
            return "marker_jump"
        self.last_dx = dx
        if abs(xy[1] - self.origin[1]) > 2:
            return "platform_changed"
        progress = dx * self.sign
        if progress >= self.distance:
            return "reached"
        if progress < self.best - 1:
            return "reversed"
        if progress > self.best:
            self.best = progress
            self.last_progress_ms = now
        if now - self.last_progress_ms >= stall_ms:
            return "stalled"
        return None
