"""Original-resolution location cues for the current MapleStory N skin."""

import cv2
import numpy as np


# Orange 'Lv.' prefix. A match alone says nothing about attackability.
_LEVEL = np.array([
    [int(c) for c in row] for row in (
        "1000000000", "1000000000", "1000100010", "1000100010",
        "1000010100", "1000010100", "1111001001", "0000000001",
    )
], np.uint8) * 255


def minimap_marker(roi, *, left, top):
    """Return the unique yellow player dot in client coordinates, or None."""
    mask = cv2.inRange(roi, (28, 216, 248), (77, 242, 255))
    stats = cv2.connectedComponentsWithStats(mask)[2][1:]
    dots = [(left + int(x) + 3, top + int(y) + 3)
            for x, y, w, h, area in stats if (w, h, area) == (6, 6, 24)]
    return dots[0] if len(dots) == 1 else None


def hobi_anchors(screen):
    """Locate unlabelled Hobi variants by the face palette and seven-row eye shape."""
    for color in ((85, 136, 102), (119, 153, 170)):
        mask = cv2.inRange(screen, color, color)
        for x, y, width, height, area in cv2.connectedComponentsWithStats(mask)[2][1:].tolist():
            if (width, height, area) not in ((24, 25, 360), (24, 23, 334)):
                continue
            patch = screen[y:y+height, x:x+width]
            white = cv2.inRange(patch, (255, 255, 255), (255, 255, 255))
            eyes = cv2.connectedComponentsWithStats(white)[2][1:].tolist()
            if any(u in (0, 15) and v == height-15 and (w, h, n) == (9, 7, 49)
                   for u, v, w, h, n in eyes):
                # Normalize to the same reference point as a visible level prefix.
                yield x - 30, y + height + 43


def markers(pixels):
    """Locate the gold plate and normalized mob anchors, without reading names."""
    screen = pixels[:738]
    gold = cv2.inRange(screen, (102, 255, 255), (102, 255, 255))
    border = cv2.inRange(screen, (0, 85, 170), (0, 85, 170))
    line = cv2.bitwise_and(gold[:-4], border[4:])
    _, _, stats, _ = cv2.connectedComponentsWithStats(line)
    plates = [(int(x + w // 2), int(y)) for x, y, w, h, _ in stats[1:] if 42 <= w <= 200 and h == 1]
    if len(plates) != 1:
        return None, ()
    orange = cv2.inRange(screen, (0, 153, 255), (0, 170, 255))
    # Higher-level monsters also use a pure white Lv. glyph on a dark tag.
    white = cv2.inRange(screen, (255, 255, 255), (255, 255, 255))
    orange = cv2.bitwise_or(orange, white)
    # Restrict full glyph comparisons to possible top left corners.
    starts = cv2.erode(orange, np.ones((7, 1), np.uint8), anchor=(0, 0), borderValue=0)
    # Intersect with the second stroke, the dot and a required gap. This
    # excludes wide orange spell effects before bounding the comparison cost.
    hits = starts[:-7, :-9] & orange[2:-5, 4:-5] & orange[7:, 9:] & ~orange[:-7, 1:-8]
    tags = []
    points = cv2.findNonZero(hits)
    if points is not None and len(points) <= 256:
        for x, y in points.reshape(-1, 2).tolist():
            if np.array_equal(orange[y:y+8, x:x+10], _LEVEL):
                tags.append((x, y))
    for x, y in hobi_anchors(screen):
        if (x >= 0 and y < 730
                and not any(abs(x-u) < 35 and abs(y-v) < 25 for u, v in tags)):
            tags.append((x, y))
    return plates[0], tuple(tags)


def nearby_targets(player, tags):
    """Conservative overlap with the ground row. Require independent visual classification too."""
    if not player:
        return {}
    x, y = player
    result = {}
    for left, top in tags:
        # The player plate hangs below the smaller mob tag. Omit ambiguous crossings.
        dx = left + 42 - x
        if abs(top + 20 - y) > 85 or abs(dx) > 360:
            continue
        side = "left" if dx < 0 else "right"
        result.setdefault(side, []).append((left, top))
    return result


def matching_targets(view, visual, action):
    sides = ("left", "right") if visual.get("target") == "both" else (visual.get("target"),)
    return [point for side in sides if action in ("primary_skill", "attack_" + str(side))
            for point in view.targets.get(side, ())]


def target_still_visible(before, after, visual, action, *, offset=(0, 0)):
    """Reject a changed target between the decision image and the input frame."""
    old = matching_targets(before, visual, action)
    new = matching_targets(after, visual, action)
    dx, dy = offset
    return any(abs(x+dx-u) <= 65 and abs(y+dy-v) <= 35 for x, y in old for u, v in new)


def health_bars(pixels):
    """Read the solid green part of framed mob bars, excluding the player HUD."""
    green = cv2.inRange(pixels[:690], (0, 255, 0), (0, 255, 0))
    bars = []
    for x, y, w, h, area in cv2.connectedComponentsWithStats(green)[2][1:].tolist():
        if h != 3 or not 1 <= w <= 46 or area != 3*w or x < 3 or y < 3 or x+48 >= 1024:
            continue
        if np.all(pixels[y-2, x-2:x+48] == 255) and np.all(pixels[y:y+3, x-2] == 255):
            bars.append((x+23, y, w))
    return tuple(bars)


def target_widths(frame, left, top):
    return [w for cx, cy, w in frame.bars if abs(cx-left-50) <= 20 and 90 <= top-cy <= 150]


def bar_change(before, later, visual, action):
    """Require a new or decreasing health bar at a tracked tag. Disappearance is ambiguous."""
    for x, y in matching_targets(before, visual, action):
        for view in later:
            if not view or not view.player or not before.player:
                continue
            dx, dy = (a-b for a, b in zip(view.player, before.player))
            if abs(dx) > 55 or abs(dy) > 35:
                continue
            for u, v in matching_targets(view, visual, action):
                if abs(u-x-dx) > 35 or abs(v-y-dy) > 20:
                    continue
                old, new = target_widths(before, x, y), target_widths(view, u, v)
                if len(new) == 1 and len(old) <= 1:
                    if not old:
                        return "appeared"
                    if new[0] < old[0]:
                        return "decreased"
    return "unknown"
