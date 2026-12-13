"""Visible minimap and journey tracker calibration for foreground tasks."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace

import cv2
import numpy as np

from .capture import CapturedFrame
from .contracts import Observation
from .maple_experience import Experience, read_experience
from .maple_markers import health_bars, markers, minimap_marker, nearby_targets
from .maple_movement import (
    LEFT, RIGHT, harp_platforms, lateral_landings, platform_options, platform_support,
    upper_landing, walking_limits,
)
from .maple_runes import RuneSight
from .maple_summons import buff_visible
from .window_locator import WindowInfo


class TaskStop(RuntimeError):
    pass


# White text mask of the two title lines "El Nath" / "The Door to Zakum".
# This map also passes the older Cranky Forest row-count heuristic.
ZAKUM_TITLE = "3f257ac6d6a479f5784f5a1fa5437e20a5dad17057a6ea47ed16a1092a424543"


@dataclass(frozen=True)
class View:
    obs: Observation
    image: bytes
    play: np.ndarray | None = None
    level_crop: np.ndarray | None = None

    player: tuple | None = None
    tags: tuple = ()
    bars: tuple = ()
    rune: RuneSight = RuneSight()

    def changed_fraction(self, other):
        if self.play is None or other.play is None or self.play.shape != other.play.shape:
            return None
        return float((cv2.absdiff(self.play, other.play) > 45).mean())

    def matches_scene(self, other):
        if (self.tracker != other.tracker or
                self.obs.player_state.get("level_signature") != other.obs.player_state.get("level_signature")):
            return False
        changed = self.changed_fraction(other)
        return changed is not None and changed <= 0.18

    def scroll_offset(self, other):
        """Screen displacement for a stationary player during camera follow, or None."""
        if (not self.xy or self.xy != other.xy or not self.player or not other.player
                or self.obs.scene_id != other.obs.scene_id or self.tracker != other.tracker
                or self.obs.player_state.get("level_signature") != other.obs.player_state.get("level_signature")
                or self.play is None or other.play is None or self.play.shape != other.play.shape):
            return None
        # play is a 480 x 270 crop from the 768 x 576 overview. Nameplate coordinates
        # are still in the 1024 x 768 capture. Require agreement with independent image motion.
        (dx, dy), confidence = cv2.phaseCorrelate(self.play.astype(np.float32), other.play.astype(np.float32))
        if not (confidence >= .25 and abs(dx) <= 60 and abs(dy) <= 36):
            return None
        screen = (round(dx / .75), round(dy / (.75 * 270 / 330)))
        if any(abs(b-a-delta) > 12 for a,b,delta in zip(self.player,other.player,screen)):
            return None
        x, y = round(dx), round(dy)
        h, w = self.play.shape
        first = self.play[max(0,-y):h-max(0,y), max(0,-x):w-max(0,x)]
        last = other.play[max(0,y):h-max(0,-y), max(0,x):w-max(0,-x)]
        if x == y == 0:
            return None
        # The estimated translation is rounded to integral pixels. Compare at the
        # same resolution after suppressing single-pixel resampling differences.
        residual = cv2.absdiff(cv2.GaussianBlur(first, (3, 3), 0), cv2.GaussianBlur(last, (3, 3), 0))
        if (residual > 45).mean() > .18:
            return None
        return screen

    @property
    def targets(self):
        return nearby_targets(self.player, self.tags)

    @property
    def tag_layer(self):
        if self.targets:
            return "same"
        if self.player:
            x, y = self.player
            labels = [(abs(v+20-y), v+20-y) for u, v in self.tags if abs(u+42-x) <= 360]
            if labels:
                return "above" if min(labels)[1] < 0 else "below"
        return "unknown"

    @property
    def xy(self):
        xy = self.obs.player_state.get("minimap_xy")
        return tuple(xy) if xy is not None else None

    @property
    def tracker(self):
        return self.obs.player_state["tracker"]


class MapleScene:
    """Coordinates below are minimap pixels at 1x UI zoom, not world coordinates."""

    def __init__(self, target: WindowInfo, *, resources=False, slots=None):
        self.title_reference = None
        self.forest_layout = None
        self.deferred_rune = None
        self.experience = Experience()
        self.level_reference = None
        self.resources = resources
        self.slots = slots or {}
        self.summon_keys = ()
        self.summon_icons = {}
        self.window = target
        self.zoom = {(1024, 768): 1, (1920, 1080): 1, (2560, 1440): 2}.get((target.width, target.height))
        if not self.zoom:
            raise TaskStop("uncalibrated_resolution")
        x, y, _, _ = target.region
        self.point = (209 * self.zoom, 13 * self.zoom)
        self.click = (x + self.point[0], y + self.point[1])
        if resources and (target.width, target.height) != (1024, 768):
            raise TaskStop("uncalibrated_resource_hud")
        self.region = (
            target.region if resources else (x, y, x + target.width * 3 // 4, y + target.height * 3 // 4)
        )

    def relocate(self, target: WindowInfo):
        """Update only screen coordinates after closing capture and releasing input."""
        old = self.window
        if (not self.resources or target.minimized or not old.pid
                or (target.pid, target.hwnd, target.title, target.width, target.height)
                != (old.pid, old.hwnd, old.title, old.width, old.height)):
            raise TaskStop("window_changed")
        self.window = target
        self.region = target.region
        self.click = (self.region[0] + self.point[0], self.region[1] + self.point[1])

    def _tracker(self, hud):
        white = hud.min(axis=2) > 210
        if white[4:17, 20:119].sum() < 85:
            return "unknown"
        # At (209, 13) the hand covers the center and right arm. Require
        # its black outline, the exposed left arm and the green button.
        if (
            white[10, 204:206].all()
            and (hud[10, 206] == 0).all()
            and white[10:13, 207:210].all()
            and (hud[8:13, 203, 1] > 180).all()
        ):
            if white[8, 206]:
                return "collapsed"
            b, g, r = hud[8, 206]
            return "expanded" if b < 60 and g > 180 and r > 100 else "unknown"
        if not white[10, 204:209].all():
            return "unknown"
        vertical = int(white[8:13, 206].sum())
        return "collapsed" if vertical == 5 else "expanded" if vertical == 1 else "unknown"

    @staticmethod
    def _check_modal(center):
        # Platforms and desaturated scenery are normal. Look for a closed,
        # near-rectangular panel covering the middle of the play area.
        gray = cv2.cvtColor(center, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 60, 150)
        outlines, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cy, cx = gray.shape[0] // 2, gray.shape[1] // 2
        for outline in outlines:
            x, y, w, h = cv2.boundingRect(outline)
            if w < 142 or h < 72 or not (x < cx < x + w and y < cy < y + h):
                continue
            if cv2.contourArea(outline) >= 0.90 * w * h:
                raise TaskStop("unknown_modal")

    def pack(self, pixels):
        """Pack the local view and original-resolution evidence into one lossless frame."""
        x, y, right, bottom = self.region
        h, w = pixels.shape[:2]
        if (h, w) != (bottom - y, right - x):
            raise TaskStop("wrong_crop")
        if self.resources:
            packed = np.zeros((576, 998, 3), np.uint8)
            # Keep the original 4:3 framing, including the lowest platform.
            # Mask the chat area before resizing so text cannot bleed into the view.
            screen = pixels.copy()
            screen[600:756, :428] = 0
            packed[:, :768] = cv2.resize(screen, (768, 576), interpolation=cv2.INTER_AREA)
            evidence = packed[:, 768:]
            evidence[:170] = pixels[:170, :230]
            # Quest Helper lives at the right edge of the calibrated training HUD.
            evidence[277:297, :224] = pixels[50:70, 800:1024]
            evidence[170:193, :180] = pixels[715:738, 435:615]
            evidence[193:207, :50] = pixels[694:708, 435:485]
            evidence[207:271, :128] = pixels[760:768].reshape(64, 128, 3)
            for i, (name, slot) in enumerate(self.slots.items()):
                x, y, w, h = slot["roi"]
                # Expanded hotbar shifts the Q/W/E/R row six slots to the left.
                columns = (x, x-210) if (y, w, h) == (687, 30, 30) and x in (851, 886, 921, 956) else (x,)
                for left in columns:
                    icon = pixels[y:y+h, left:left+w]
                    if hashlib.sha256(icon.tobytes()).hexdigest() == slot["digest"]:
                        evidence[271, i, 0] = 1
                        break
                if name in self.summon_keys:
                    if evidence[271, i, 0] and name not in self.summon_icons:
                        self.summon_icons[name] = icon.copy()
                    if name in self.summon_icons:
                        evidence[271, i, 1] = buff_visible(pixels, self.summon_icons[name])
            # Only coordinates survive the original-resolution marker pass.
            player, tags = markers(pixels)
            if player:
                bars = health_bars(pixels)[:32]
                evidence[272, 1, 0] = len(bars)
                buf = np.asarray(bars, dtype="<u2").tobytes()
                evidence[274].reshape(-1)[:len(buf)] = np.frombuffer(buf, np.uint8)
                points = (player, *tags[:32])
                evidence[272, 0, 0] = len(points)
                data = np.asarray(points, dtype="<u2").tobytes()
                evidence[273].reshape(-1)[:len(data)] = np.frombuffer(data, np.uint8)
            RuneSight.detect(pixels).pack(evidence[275])
            return packed
        packed = np.zeros((340, 940, 3), np.uint8)
        packed[:, :460] = pixels[:340, :460]
        packed[:270, 460:] = cv2.resize(pixels[h // 3 :, w // 3 :], (480, 270), interpolation=cv2.INTER_AREA)
        return packed

    def resources_state(self, evidence):
        hp = evidence[172, 5:169].astype(int)
        mp = evidence[189, 5:169].astype(int)
        health = float((hp[:, 2] - hp[:, 1] > 70).mean())
        mana = float((mp[:, 0] - mp[:, 2] > 70).mean())
        digits = evidence[193:207, :50]
        ink = (digits[:, :, 2] > 200) & (digits[:, :, 0] < 130) & (digits[:, :, 1] > 140)
        if ink.sum() < 30:
            raise TaskStop("unreadable_hud")
        # Animated scenery under the translucent HUD changes antialiased edges.
        # Compare solid strokes to the original mask, never to a drifting last frame.
        core = ink & (digits[:, :, 2] > 240)
        if self.level_reference is not None:
            old_ink, old_core = self.level_reference
            if np.any(old_core & ~ink) or np.any(core & ~old_ink):
                self.level_reference = None
        if self.level_reference is None:
            self.level_reference = ink, core
        exp = evidence[207:271, :128].reshape(8, 1024, 3)
        total, percent = read_experience(exp) or (None, None)
        return dict(
            hp=round(health, 3),
            mp=round(mana, 3),
            exp_total=total,
            exp_bp=percent,
            level_signature=hashlib.sha256(self.level_reference[0].tobytes()).hexdigest(),
            visible_slots=[name for i, name in enumerate(self.slots) if evidence[271, i, 0]],
        )

    def read(self, frame: CapturedFrame, session_id: str) -> View:
        if not frame.backend_healthy or frame.is_duplicate_frame or not frame.raw_bytes:
            raise TaskStop("invalid_frame")
        img = cv2.imdecode(np.frombuffer(frame.raw_bytes, np.uint8), cv2.IMREAD_COLOR)
        full = None
        if self.resources:
            if img is None or img.shape != (576, 998, 3):
                raise TaskStop("invalid_layout")
            full = img
            img = np.zeros((340, 940, 3), np.uint8)
            img[:170, :230] = full[:170, 768:]
            img[:270, 460:] = cv2.resize(full[112:442, 144:624], (480, 270))
        if img is None or img.shape != (340, 940, 3):
            raise TaskStop("invalid_layout")
        z = self.zoom
        hud = img[: 20 * z : z, : 230 * z : z]
        tracker = self._tracker(full[277:297, 768:] if full is not None else hud)
        center = img[:270, 460:]
        self._check_modal(center)
        # At 2x the minimap itself sits 10 logical pixels further up and left.
        offset = 10 if z == 2 else 0
        mini = img[: (169 - offset) * z : z, : (201 - offset) * z : z]
        title = mini[30 - offset : 58 - offset, 57 - offset : 175 - offset].min(axis=2) > 200
        if self.title_reference is None:
            self.title_reference = title.copy()
        elif np.count_nonzero(self.title_reference != title) > 60:
            raise TaskStop("map_title_changed")
        whites = title[:, :88]
        rows = whites.sum(1)
        if hashlib.sha256(title.tobytes()).hexdigest() == ZAKUM_TITLE:
            scene_id = "the_door_to_zakum"
        elif (
            title[:, 88:].any()
            or not 175 <= int(rows.sum()) <= 405
            or rows[11:15].sum() > 14
            or rows[5:10].min() < 7
            or rows[19:24].min() < 7
        ):
            scene_id = "maplestory_n_generic"
        else:
            scene_id = "cranky_forest"
        # Compact minimaps show platforms in the area used by map titles on
        # expanded minimaps. Use the same dot geometry as the demo analyzer.
        top = 30 if scene_id == "maplestory_n_generic" else 73
        # LEFT and RIGHT bound the centre, not the six-pixel marker itself.
        # Keep the full dot at either edge without expanding the walking range.
        roi = mini[top - offset : 158 - offset, LEFT - 3 - offset : RIGHT + 3 - offset]
        xy = minimap_marker(roi, left=LEFT - 3, top=top)
        if xy and not LEFT <= xy[0] <= RIGHT:
            xy = None
        state = {"minimap_xy": list(xy) if xy else None, "tracker": tracker}
        unknown = tuple(k for k, v in state.items() if v in (None, "unknown"))
        obs = Observation(
            frame.frame_id,
            session_id,
            frame.captured_mono_ms,
            frame.frame_ref,
            scene_id=scene_id,
            player_state=state,
            unknown_fields=unknown,
        )
        # The play region dominates the model input. The adjacent HUD is a reference.
        overview = cv2.resize(img[: 170 * z, : 230 * z], (230, 170), interpolation=cv2.INTER_AREA)
        panel = np.zeros((270, 230, 3), dtype=np.uint8)
        panel[:170] = overview
        picture = np.hstack((center, panel))
        points, bars = [], []
        if full is not None:
            count = int(full[272, 768, 0])
            if count > 33:
                raise TaskStop("invalid_layout")
            raw = full[273, 768:].reshape(-1)[:4*count]
            points = [tuple(row) for row in raw.view("<u2").reshape(-1, 2).tolist()]
            count = int(full[272, 769, 0])
            if count > 32:
                raise TaskStop("invalid_layout")
            raw = full[274, 768:].reshape(-1)[:6*count]
            bars = [tuple(row) for row in raw.view("<u2").reshape(-1, 3).tolist()]
            terrain = platform_support(mini)
            if self.forest_layout is None:
                self.forest_layout = terrain is not None
            if self.forest_layout != (terrain is not None):
                raise TaskStop("map_changed")
            if terrain is not None and xy:
                state["walk_limits"] = walking_limits(terrain, xy)
                state["upper_landing"] = upper_landing(terrain, xy)
                state["lateral_landings"] = lateral_landings(terrain, xy)
            elif xy and (platforms := harp_platforms(mini)):
                state.update(platform_options(platforms, xy))
            picture = full[:, :768]
            state.update(self.resources_state(full[:, 768:]))
            if self.summon_keys:
                state["active_summons"] = [name for i, name in enumerate(self.slots) if full[271,768+i,1]]
            self.experience.update(state, frame.captured_mono_ms)
            missing = tuple(k for k in ("exp_total", "exp_bp") if state[k] is None)
            obs = replace(obs, player_state=state, unknown_fields=unknown + missing)
        ok, encoded = cv2.imencode(".jpg", picture)
        if not ok:
            raise TaskStop("encode_failed")
        return View(
            obs,
            encoded.tobytes(),
            cv2.cvtColor(center, cv2.COLOR_BGR2GRAY),
            full[193:207, 768:818].copy() if full is not None else None,
            points[0] if points else None, tuple(points[1:]), tuple(bars),
            RuneSight.unpack(full[275, 768:]) if full is not None else RuneSight(),
        )
