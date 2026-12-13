"""Local rune cues for the 1024 × 768 client. Coordinates are client pixels."""

from dataclasses import dataclass

import cv2
import numpy as np


def _diamond(mini):
    color = (255, 102, 221)
    mask = cv2.inRange(mini[30:158, 16:194], color, color)
    hits = []
    for x, y, w, h, area in cv2.connectedComponentsWithStats(mask)[2][1:].tolist():
        if (w, h, area) == (7, 7, 25) and np.array_equal(mask[y:y+7, x:x+7], _DIAMOND):
            hits.append((x + 19, y + 33))
    return hits[0] if len(hits) == 1 else None


_DIAMOND = ((np.abs(np.arange(7) - 3)[:, None] + np.abs(np.arange(7) - 3)) <= 3).astype(np.uint8) * 255


def _stone(screen):
    # Both rune variants in the recordings share the carved stone rim.
    # The center glyph and glow vary, and the NPC label is translucent.
    rim = (136, 153, 153)
    mask = cv2.inRange(screen[70:660], rim, rim)
    if cv2.countNonZero(mask) < 96:
        return None
    shapes = cv2.connectedComponentsWithStats(mask)[2][1:].tolist()
    curls = {(x, y) for x, y, w, h, n in shapes if (w, h, n) == (9, 6, 22)}
    hits = []
    for x, y, w, h, n in shapes:
        if (w, h, n) != (26, 12, 74) or (x-24, y+4) not in curls:
            continue
        cx, cy = x+1, y+103
        if not 36 <= cx <= 988:
            continue
        label = screen[cy-82:cy-60, cx-36:cx+36]
        blue = cv2.inRange(label, (245, 215, 125), (251, 235, 175))
        letters = cv2.inRange(label, (210, 105, 0), (255, 180, 70))
        if cv2.countNonZero(blue) >= 350 and cv2.countNonZero(letters) >= 65:
            hits.append((cx, cy))
    return hits[0] if len(hits) == 1 else None


def _buff_count(screen):
    # Each occupied slot has a rounded black frame at 32 px pitch.
    border = cv2.inRange(screen[3:35, 637:1021], (0, 0, 0), (30, 30, 30))
    slots = border.reshape(32, 12, 32).transpose(1, 0, 2)
    edges = (slots[:, [0, -1], 3:29].sum(axis=(1, 2)) +
             slots[:, 3:29, [0, -1]].sum(axis=(1, 2)))
    interior = slots[:, 4:28, 4:28].mean(axis=(1, 2))
    return int(np.count_nonzero((edges >= 100 * 255) & (interior < 200)))


# Compare silhouettes after normalizing the bounding box, independent of hue.
_UP = np.zeros((28, 28), np.uint8)
cv2.fillPoly(_UP, [np.array([(0, 13), (13, 0), (27, 13), (20, 13), (20, 27), (7, 27), (7, 13)])], 1)
_SHAPES = np.stack([np.rot90(_UP, k) for k in range(4)])
_DIRECTIONS = (None, "up", "left", "down", "right")


def _direction(mask):
    hits = []
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    for i, (x, y, w, h, n) in enumerate(stats[1:].tolist(), 1):
        if not (16 <= w <= 38 and 16 <= h <= 38 and .7 <= w/h <= 1.4 and .40 < n/(w*h) < .84):
            continue
        component = (labels[y:y+h, x:x+w] == i).astype(np.uint8)
        shape = cv2.resize(component, (28, 28), interpolation=cv2.INTER_NEAREST)
        scores = (shape & _SHAPES).sum((1, 2)) / (shape | _SHAPES).sum((1, 2))
        best, second = scores.argsort()[-1:-3:-1]
        if scores[best] >= .68 and scores[best] - scores[second] >= .06:
            hits.append(_DIRECTIONS[best + 1])
    return hits[0] if len(hits) == 1 else None


def _panel(screen):
    # The translucent English heading has fixed vertical strokes in "Tap",
    # "the" and "in". Compare the strokes with the adjacent gaps. A blast can
    # have the same colors as the dialog, but lacks these aligned letters.
    text = screen[145:157]
    strokes = text[:, [248, 265, 288, 430, 457]].min(axis=2)
    gaps = text[:, [245, 263, 286, 428, 455]].min(axis=2)
    native = np.count_nonzero((strokes > 145) & (gaps < 135)) >= 39
    if not native:
        # Scaled photos lack exact text pixels. Require the entire heading,
        # two highlighted phrases and a continuous blue background.
        header = screen[115:195, 230:795]
        orange = cv2.inRange(header, (0, 65, 155), (120, 200, 255))
        if cv2.countNonZero(orange[:, 85:220]) < 55 or cv2.countNonZero(orange[:, 475:]) < 30:
            return ()
        dark = cv2.inRange(header, (0, 0, 0), (145, 102, 100))
        if (min(map(cv2.countNonZero, np.hsplit(dark, 5))) < 4100
                or cv2.countNonZero(cv2.inRange(header, (165, 165, 165), (255, 255, 255))) < 400):
            return ()
        tray = screen[210:298, 330:694]
        if cv2.countNonZero(cv2.inRange(tray, (110, 35, 0), (255, 155, 119))) < 17000:
            return ()
    tray = screen[211:278, 310:705]
    b, g, r = cv2.split(tray.astype(np.int16))
    green = ((g > b+35) & (g > 160)) if native else ((g > r+45) & (g > b-15) & (g > 125))
    warm = (r > b-25) & (r > (160 if native else 125)) & ((r > g+30) | (g > b+50))
    mask = (green | warm).astype(np.uint8)
    return tuple(_direction(slot) for slot in np.hsplit(mask, (96, 182, 272)))


@dataclass(frozen=True)
class RuneSight:
    marker: tuple | None = None
    stone: tuple | None = None
    curse: bool = False
    arrows: tuple = ()
    buffs: int = 0
    notice: bool = False

    @property
    def visible(self):
        return bool(self.marker or self.stone or self.curse or self.arrows)

    def within_reach(self, view, target):
        if not self.stone or not view.player or not view.xy:
            return False
        x, y = self.stone
        px, py = view.player
        # The nameplate sits below the feet. The stone floats above its label.
        return (abs(x-px) <= 64 and 80 <= py-y <= 135
                and (not target or all(abs(a-b) <= 4 for a, b in zip(view.xy, target))))

    @classmethod
    def detect(cls, screen):
        ink = cv2.inRange(screen[220:264, 305:750], (240, 95, 165), (255, 140, 215))
        curse = cv2.countNonZero(ink[:20]) > 200 and cv2.countNonZero(ink[23:]) > 300
        # Bright green activation message spans the upper play area.
        green = cv2.inRange(screen[137:154], (0, 200, 0), (80, 255, 80))
        notice = cv2.countNonZero(green) >= 900 and sum(
            cv2.countNonZero(part) > 80 for part in np.hsplit(green, 8)
        ) >= 5
        return cls(_diamond(screen), _stone(screen), curse, _panel(screen), _buff_count(screen), notice)

    def pack(self, row):
        # Preserve only measurements in the lossless evidence panel, never chat pixels.
        values = [*(self.marker or (0, 0)), *(self.stone or (0, 0)), self.curse, self.buffs,
                  self.notice, len(self.arrows), *(_DIRECTIONS.index(d) for d in self.arrows or (None,)*4)]
        row.reshape(-1)[:24].view("<u2")[:] = values

    @classmethod
    def unpack(cls, row):
        x, y, u, v, curse, buffs, notice, count, *codes = row.reshape(-1)[:24].view("<u2").tolist()
        if (count not in (0, 4) or max(codes) >= len(_DIRECTIONS) or max(curse, notice) > 1 or buffs > 12
                or x >= 194 or y >= 158 or u >= 1024 or v >= 768):
            raise ValueError("invalid_rune_evidence")
        return cls((x, y) if x else None, (u, v) if u else None, bool(curse),
                   tuple(_DIRECTIONS[i] for i in codes[:count]), buffs, bool(notice))


@dataclass
class RuneEncounter:
    """One bounded interruption. Never replay a sequence across encounters."""

    start: int
    target: tuple | None
    phase: str = "approach"
    deadline: int = 0
    lost_since: int | None = None
    previous: tuple = ()
    sequence: tuple = ()
    index: int = 0
    initial_buffs: int = 0
    clear_since: int | None = None
    origin: tuple | None = None

    def can_move(self, view):
        sight = view.rune
        # The player's ring starts covering the diamond before F is in range.
        overlap = (sight.stone and view.xy and self.target and not sight.marker
                   and abs(view.xy[0]-self.target[0]) <= 9 and abs(view.xy[1]-self.target[1]) <= 4)
        return (self.phase == "approach" and not sight.arrows and not sight.curse
                and self.target is not None and (sight.marker == self.target or overlap)
                and not sight.within_reach(view, self.target))

    def next_step(self, view, now, standing):
        sight = view.rune
        if self.phase == "approach":
            if sight.arrows:
                return "rune_unexpected_panel"
            if now - self.start >= 30000:
                return "rune_unreachable"
            if sight.marker:
                if self.target and self.target != sight.marker:
                    return "rune_target_changed"
                self.target = sight.marker
            if sight.within_reach(view, self.target):
                return "interact" if standing else "wait"
            if sight.curse:
                return "wait"
            if self.can_move(view):
                self.lost_since = None
                return "seek"
            # Overlap with the player dot can obscure the diamond at arrival.
            if self.lost_since is None:
                self.lost_since = now
            return "rune_target_lost" if now - self.lost_since >= 1800 else "wait"

        if self.phase == "verify":
            if now >= self.deadline:
                return "rune_unconfirmed"
            if not sight.visible and sight.notice and sight.buffs > self.initial_buffs and standing and view.player:
                if self.clear_since is None:
                    self.clear_since = now
                if now - self.clear_since >= 300:
                    return "done"
            else:
                self.clear_since = None
            return "wait"

        if now >= self.deadline:
            return "rune_arrows_timeout"
        if not view.xy or abs(self.origin[0]-view.xy[0]) > 6 or abs(self.origin[1]-view.xy[1]) > 2:
            return "rune_position_changed"
        arrows = sight.arrows
        if self.phase == "opening":
            if arrows and all(arrows) and arrows == self.previous:
                self.sequence = arrows
                self.phase = "answer"
                self.deadline = now + 3000
            else:
                self.previous = arrows
                return "wait"
        # Consumed arrows may dim. Each remaining arrow must still match.
        if not arrows or any(seen and seen != expected
                             for seen, expected in zip(arrows[self.index:], self.sequence[self.index:])):
            return "rune_arrows_changed"
        if not all(arrows[self.index:]):
            return "wait"
        return self.sequence[self.index]

    def tapped(self, key, before, now):
        if key == "interact":
            self.initial_buffs = before.rune.buffs
            self.origin = before.xy
            self.phase = "opening"
            self.deadline = now + 3000
        else:
            self.index += 1
            if self.index == 4:
                self.phase = "verify"
                self.deadline = now + 4000
