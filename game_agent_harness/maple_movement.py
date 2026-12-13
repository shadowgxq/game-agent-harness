"""Horizontal walks expressed in logical minimap pixels, independent of key timing."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

DIRECTIONS = {"move_left": -1, "move_right": 1}
# Logical coordinates of the minimap crop at 1x zoom.
LEFT, RIGHT = 19, 191
MAX_DISTANCE = RIGHT - LEFT


def harp_platforms(minimap):
    """Read the grass/soil ledges on the compact Blood Harp minimap at 1x."""
    b, g, r = cv2.split(minimap[:120, :192].astype(np.int16))
    grass = (g > r) & (g >= 90) & (b < 65)
    soil = (r >= 119) & (g >= 100) & (r >= g) & (r - b > 44) & (g - b > 20)
    if (grass[97, 47:160].mean() < .65 or soil[99:102, 47:160].mean() < .65
            or grass[45, 82:135].mean() < .45 or soil[46:48, 82:135].mean() < .35
            or soil[79:81, 56:96].mean() < .35 or soil[83:85, 121:150].mean() < .35):
        return None
    # The marker center is about eight pixels above the soil. Narrow vertical
    # columns are decorations, not launch points. The middle ledge slopes.
    platforms = []
    for y in (46, 61, 69, 72, 79, 83, 99):
        turf = np.convolve(grass[y-3:y].any(axis=0), [1, 1, 1], mode="same")
        row = soil[y:y+2].any(axis=0) & (turf > 0)
        xs = np.flatnonzero(row)
        for span in np.split(xs, np.flatnonzero(np.diff(xs) > 4) + 1):
            if len(span) >= 5 and span[-1] - span[0] >= 7:
                platforms.append((int(span[0]), int(span[-1]), y - 8))
    return tuple(platforms)


def platform_options(platforms, xy):
    """Derive walking room and the takeoff intervals that reach a higher ledge."""
    x, y = xy
    floor = [(a, b) for a, b, h in platforms if abs(h-y) <= 2 and a-1 <= x <= b+1]
    if not floor:
        return {}
    left, right = max(floor, key=lambda p: p[1]-p[0])
    launches = []
    lateral = set()
    lower = False
    for a, b, h in platforms:
        if 3 < y-h <= 23:
            lo, hi = max(a+2, left+2), min(b-2, right-2)
            if lo <= hi:
                launches.append((lo, hi, h))
        if h-y > 3 and a+2 <= x <= b-2:
            lower = True
        for side, sign in (("left", -1), ("right", 1)):
            if -7 <= h-y <= 30 and a+2 <= x + sign*35 <= b-2:
                lateral.add(side)
    return dict(walk_limits={"move_left": max(0, x-left-2), "move_right": max(0, right-x-2)},
                upper_landing=any(a <= x <= b for a, b, _ in launches),
                lower_landing=lower, lateral_landings=sorted(lateral), takeoffs=launches)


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


class LandingHistory:
    """Keep short-lived evidence of failed takeoffs and immediate return trips."""

    def __init__(self):
        self.avoid = {}
        self.launches = {}
        self.retry_after = 0

    def record(self, origin, action, motion, now):
        if not origin or not motion or "rise" not in motion:
            return
        dx, dy = motion["minimap_dx"], motion["minimap_dy"]
        if action == "wings" and abs(dx) <= 2 and dy < -2:
            self.launches[origin] = origin[1] + dy
        elif abs(dx) <= 2 and abs(dy) <= 2:
            # Includes a completed jump arc back to the original platform.
            if action == "wings":
                self.launches.pop(origin, None)
            self.avoid[origin, action] = now + 20000
        elif action in ("jump_left", "jump_right") and abs(dy) <= 2 and abs(dx) >= 20:
            reverse = "jump_left" if dx > 0 else "jump_right"
            self.avoid[(origin[0]+dx, origin[1]+dy), reverse] = now + 4000

    def nearby(self, xy, now):
        self.avoid = {key: until for key, until in self.avoid.items() if until > now}
        return sorted({name for ((x, y), name) in self.avoid
                       if abs(xy[0]-x) <= 4 and abs(xy[1]-y) <= 2})

    def approach(self, view, choices, offset):
        """Choose a reachable launch corridor, then reassess on arrival."""
        if (not view.xy or view.targets or view.tag_layer == "below"
                or view.obs.captured_mono_ms < self.retry_after):
            return None
        state = view.obs.player_state
        x, y = view.xy
        failed = [u for ((u, v), name) in self.avoid if name == "wings" and abs(y-v) <= 2]
        missed = any(abs(x-u) <= 4 for u in failed)
        if not missed and (view.tag_layer != "above" or state.get("upper_landing") is not False):
            return None
        limits = state.get("walk_limits")
        toward = offset[0] if offset else 0
        routes = []
        spans = list(state.get("takeoffs", ()))
        for (u, v), height in self.launches.items():
            if abs(y-v) <= 2 and ("takeoffs" not in state or any(a <= u <= b for a, b, _ in spans)):
                spans.append((u, u, height))
        for lo, hi, height in spans:
            margin = min(2, (hi-lo)//2)
            for goal in range(lo+margin, hi-margin+1):
                if any(abs(goal-u) <= 4 for u in failed):
                    continue
                delta = goal - x
                name = "move_right" if delta > 0 else "move_left"
                if name not in choices or abs(delta) > available_distance(name, x, limits):
                    continue
                proven = (goal, y) in self.launches
                cost = abs(delta) + (6 if delta*toward < 0 else 0) - (5 if proven else 0)
                routes.append((cost, goal, height, name))
        if routes:
            _, goal, height, name = min(routes)
            distance = abs(goal-x)
            lateral = "jump_" + name[5:]
            if distance >= 26 and lateral in choices and name[5:] in state.get("lateral_landings", ()):
                return dict(skill=lateral, takeoff_x=goal, landing_y=height)
            step = min(max(4, distance), 24, available_distance(name, x, limits))
            return dict(skill=name, distance_px=step, takeoff_x=goal, landing_y=height)
        # No calibrated overlap. Move away from an unsuccessful launch only
        # along a path that the worker can verify in the current image.
        if missed:
            sides = [k for k in DIRECTIONS if k in choices]
            if sides:
                name = max(sides, key=lambda k: (DIRECTIONS[k]*toward > 0, available_distance(k, x, limits)))
                return dict(skill=name, distance_px=min(10, available_distance(name, x, limits)))
        return None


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
