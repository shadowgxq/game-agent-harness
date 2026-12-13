"""Visible minimap and journey tracker calibration for foreground tasks."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace

import cv2
import numpy as np

from .capture import CapturedFrame
from .contracts import Observation
from .maple_movement import LEFT, RIGHT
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

    @property
    def xy(self):
        xy = self.obs.player_state.get("minimap_xy")
        return tuple(xy) if xy is not None else None

    @property
    def tracker(self):
        return self.obs.player_state["tracker"]


class MapleScene:
    """Coordinates below are minimap pixels at 1x UI zoom, not world coordinates."""

    def __init__(self, target: WindowInfo, *, resources=None, slots=None):
        self.title_reference = None
        self.level_reference = None
        self.resources = resources
        self.slots = slots or {}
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
            evidence[170:193, :180] = pixels[715:738, 435:615]
            evidence[193:207, :50] = pixels[694:708, 435:485]
            evidence[207:271, :128] = pixels[760:768].reshape(64, 128, 3)
            for i, slot in enumerate(self.slots.values()):
                x, y, w, h = slot["roi"]
                evidence[271, i, 0] = (
                    hashlib.sha256(pixels[y : y + h, x : x + w].tobytes()).hexdigest() == slot["digest"]
                )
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
        if ink.sum() < 30 or health < self.resources["min_hp"] or mana < self.resources["min_mp"]:
            raise TaskStop("low_resources_or_unreadable_hud")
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
        yellow = ((exp[:, :, 1] > 160) & (exp[:, :, 2] > 140) & (exp[:, :, 0] < 90)).sum(0) >= 4
        end = np.flatnonzero(yellow[1:] & yellow[:-1])
        return dict(
            hp=round(health, 3),
            mp=round(mana, 3),
            exp_bar=int(end[-1] + 2) if end.size else 0,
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
        tracker = self._tracker(hud)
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
        roi = mini[top - offset : 158 - offset, LEFT - offset : RIGHT + 1 - offset]
        # The player dot has a yellow rim and a lighter 12-pixel core.
        mask = cv2.inRange(roi, (28, 216, 248), (77, 242, 255))
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        dots = [[int(a) + LEFT + 3, int(b) + top + 3]
                for a, b, w, h, area in stats[1:] if (w, h, area) == (6, 6, 24)]
        xy = dots[0] if len(dots) == 1 else None
        state = {"minimap_xy": xy, "tracker": tracker}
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
        if full is not None:
            picture = full[:, :768]
            state.update(self.resources_state(full[:, 768:]))
            obs = replace(obs, player_state=state)
        ok, encoded = cv2.imencode(".jpg", picture)
        if not ok:
            raise TaskStop("encode_failed")
        return View(
            obs,
            encoded.tobytes(),
            cv2.cvtColor(center, cv2.COLOR_BGR2GRAY),
            full[193:207, 768:818].copy() if full is not None else None,
        )


def terrain_shift(before, after):
    """Measure shared horizontal terrain drift outside the central animated avatar."""
    if before is None or after is None:
        return None
    h, w = before.shape
    mask = np.zeros_like(before)
    mask[h // 2 :, : w * 2 // 5] = 255
    mask[h // 2 :, w * 3 // 5 :] = 255
    points = cv2.goodFeaturesToTrack(before, 100, 0.02, 7, mask=mask)
    if points is None or len(points) < 12:
        return None
    moved, ok, err = cv2.calcOpticalFlowPyrLK(before, after, points, None, maxLevel=2)
    delta = (moved - points).reshape(-1, 2)
    valid = (ok.ravel() == 1) & (err.ravel() < 12) & (np.abs(delta[:, 1]) < 4)
    if valid.sum() < 12:
        return None
    dx = float(np.median(delta[valid, 0]))
    inliers = valid & (np.abs(delta[:, 0] - dx) < 2)
    left = points[:, 0, 0] < w // 2
    if inliers.sum() < 0.65 * valid.sum() or min((inliers & left).sum(), (inliers & ~left).sum()) < 4:
        return None
    return round(dx, 2)


def movement_evidence(before: View, after: View):
    """Opposite terrain scroll indicates relative movement. Conflicting cues never pass."""
    shift = terrain_shift(before.play, after.play)
    dx = None
    if before.xy and after.xy:
        if abs(before.xy[1] - after.xy[1]) > 2:
            raise TaskStop("platform_changed")
        dx = after.xy[0] - before.xy[0]
        if abs(dx) > 10:
            raise TaskStop("marker_jump")
    evidence = {"terrain_dx": shift, "minimap_dx": dx}
    if shift is not None and 3 <= abs(shift) <= 65:
        if dx and shift * dx > 0:
            raise TaskStop("conflicting_motion")
        direction = "right" if shift < 0 else "left"
        evidence["source"] = "terrain_scroll"
    elif dx:
        direction = "right" if dx > 0 else "left"
        evidence["source"] = "minimap_delta"
    else:
        return None, evidence
    return "progress_" + direction, evidence
