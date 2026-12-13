"""Horizontal walks expressed in logical minimap pixels, independent of key timing."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

DIRECTIONS = {"move_left": -1, "move_right": 1}
# Logical coordinates of the minimap crop at 1x zoom.
LEFT, RIGHT = 19, 191
MAX_DISTANCE = RIGHT - LEFT


def platform_support(minimap):
    """Recognize the compact forest minimap using independent terrain strips."""
    b, g, r = cv2.split(minimap[:120, :192].astype(np.int16))
    earth = (b > 54) & (g >= 100) & (r >= 119) & (r-b > 44) & (r >= g) & (g-b > 20)
    if (earth[98:105, 24:75].mean() < .55 or earth[98:105, 140:188].mean() < .55
            or earth[73:76, 87:125].mean() < .26 or earth[57:60, 48:75].mean() < .26
            or earth[57:60, 140:163].mean() < .26):
        return None
    # Shaded stretches of the floating ledges have a two-pixel soil strip.
    # Accept those darker palette entries only directly under visible grass.
    grass = (g > r) & (g >= 102) & (b <= 51)
    shaded = (b == 51) & ((g == 85) | (g == 102)) & ((r == 119) | (r == 102))
    earth[2:] |= shaded[2:] & (grass[:-2] | grass[1:-1])
    return earth


def walking_limits(earth, xy):
    """At 1x the topsoil is about eight pixels below the marker center."""
    if earth is None or xy is None:
        return None
    x, y = xy
    row = earth[y+5:y+12].any(axis=0)
    # Bridge only isolated holes in textured ground. Reserve room for coasting.
    row[1:-1] |= row[:-2] & row[2:]
    limits = {}
    for name, sign in DIRECTIONS.items():
        length = 0
        for i in range(x, RIGHT+1 if sign == 1 else LEFT-1, sign):
            if not row[i]:
                break
            length += 1
        limits[name] = max(0, length-3)
    return limits


def upper_landing(earth, xy):
    """The measured lift on this layout is 24 px. Leave a pixel above the ledge."""
    x, y = xy
    for row in range(max(1, y-15), y+2):
        if earth[row-1:row+2, x-3:x+4].any(axis=0).sum() >= 5:
            return True
    return False


def lateral_landings(earth, xy):
    """Check terrain under the observed 30 px lateral jump, with an 8 px rise."""
    x, y = xy
    landings = []
    for side, sign in (("left", -1), ("right", 1)):
        center = x + sign * 30
        if not LEFT+4 <= center <= RIGHT-4:
            continue
        # The marker sits eight pixels above the soil. Require a broad landing
        # surface within the vertical range visible on the calibrated minimap.
        strip = earth[y+1:min(y+39, 109), center-4:center+5]
        if any(strip[i:i+3].any(axis=0).sum() >= 7 for i in range(len(strip)-2)):
            landings.append(side)
    return landings


def available_distance(name, x, limits=None):
    bound = (RIGHT - x if DIRECTIONS[name] > 0 else x - LEFT) if x is not None else MAX_DISTANCE
    return min(bound, limits[name]) if limits is not None else bound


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
