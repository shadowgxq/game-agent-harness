"""Vision task contract tests. No desktop, DLL or network access."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from game_agent_harness.capture import CapturedFrame
from game_agent_harness.clock import FakeClock
from game_agent_harness.contracts import Observation
from game_agent_harness.maple_scene import MapleScene, TaskStop, View, movement_evidence
from game_agent_harness.window_locator import WindowInfo

WINDOW = WindowInfo(1, "MapleStory N", (0, 0, 1024, 768))
PROFILE = Path(__file__).resolve().parents[1] / "games/maplestory_n/profile.yaml"


@pytest.mark.parametrize("training", [False, True])
def test_platforms_and_gray_scenery_pass_but_center_dialog_stops(training):
    resources = {"min_hp": 0.6, "min_mp": 0.18} if training else None
    scene = MapleScene(WINDOW, resources=resources)
    pixels = np.full((768, 1024, 3), (65, 145, 185), np.uint8)
    pixels[717, 440:604] = (0, 0, 240)
    pixels[734, 440:604] = (240, 0, 0)
    pixels[695:703, 441:470] = (0, 200, 255)

    def read(tick):
        _, _, right, bottom = scene.region
        packed = scene.pack(pixels[:bottom, :right])
        raw = cv2.imencode(".png", packed)[1].tobytes()
        frame = CapturedFrame(str(tick), "fixture", tick, packed.shape[1], packed.shape[0],
                              "screen", raw_bytes=raw)
        return scene.read(frame, "test")

    read(1)
    pixels[420:425, 310:760] = 10  # One long platform.
    read(2)
    pixels[180:600, 380:386] = 20  # A vertical edge crossing it.
    read(3)
    pixels[180:600, :] = 145  # Gray background.
    read(4)
    cv2.rectangle(pixels, (360, 280), (660, 465), (245, 245, 245), -1)
    cv2.putText(pixels, "Confirm", (412, 363), cv2.FONT_HERSHEY_SIMPLEX, 1, (15, 15, 15), 2)
    with pytest.raises(TaskStop, match="unknown_modal"):
        read(5)


def view(clock, pixels=None, tracker="collapsed", xy=None):
    now = clock.now_mono_ms()
    obs = Observation(str(now), "s", now, "screen", scene_id="maplestory_n_generic",
                      player_state={"tracker": tracker, "minimap_xy": xy})
    return View(obs, b"\xff\xd8\xfftest", pixels)


def test_missing_map_and_title_allow_visual_planning():
    scene = MapleScene(WINDOW)
    pixels = np.zeros((340, 940, 3), np.uint8)
    pixels[:, :, 2] = 150
    raw = cv2.imencode(".png", pixels)[1].tobytes()
    frame = CapturedFrame("id", "fixture", 1, 940, 340, "screen", raw_bytes=raw)
    current = scene.read(frame, "s")
    assert current.xy is None and current.tracker == "unknown"
    assert current.obs.scene_id == "maplestory_n_generic"
    assert "minimap_xy" in current.obs.unknown_fields


def test_terrain_and_marker_conflict_aborts():
    clock = FakeClock()
    img = np.random.default_rng(1).integers(0, 256, (270, 480), np.uint8)
    v = view(clock, img, xy=[30, 10])
    assert movement_evidence(v, v)[0] is None
    shifted = np.roll(img, -6, axis=1)
    with pytest.raises(TaskStop, match="conflicting_motion"):
        movement_evidence(v, view(clock, shifted, xy=[29, 10]))


@pytest.mark.parametrize("offset", [0, 1])
def test_animated_hand_and_ambiguous_icon(offset):
    scene = MapleScene(WINDOW)
    hud = np.zeros((20, 230, 3), np.uint8)
    hud[5:10, 25:80] = 255
    hud[8:13, 203] = (0, 238, 190)
    hud[10, 204:206] = 255
    hud[9+offset:13, 207:210] = 255
    hud[8, 206] = 255
    assert scene._tracker(hud) == "collapsed"
    hud[8, 206] = (0, 238, 190)
    assert scene._tracker(hud) == "expanded"
    hud[8, 206] = 0
    assert scene._tracker(hud) == "unknown"


