"""Vision task contract tests. No desktop, DLL or network access."""

import cv2
import numpy as np
import pytest

from game_agent_harness.capture import CapturedFrame
from game_agent_harness.maple_scene import MapleScene, TaskStop
from game_agent_harness.window_locator import WindowInfo

WINDOW = WindowInfo(1, "MapleStory N", (0, 0, 1024, 768))


def test_pet_resource_cycles_are_observations_only():
    scene = MapleScene(WINDOW, resources=True)
    evidence = np.zeros((576, 230, 3), np.uint8)
    evidence[193:201, :25] = (0, 200, 255)
    for hp, mp in [(164, 164), (98, 29), (0, 0), (164, 164)]:
        evidence[172:190] = 0
        evidence[172, 5:5+hp, 2] = 240
        evidence[189, 5:5+mp, 0] = 240
        state = scene.resources_state(evidence)
        assert (state["hp"], state["mp"]) == (round(hp/164, 3), round(mp/164, 3))
    evidence[193:201] = 0
    with pytest.raises(TaskStop, match="unreadable_hud"):
        scene.resources_state(evidence)


@pytest.mark.parametrize("training", [False, True])
def test_platforms_and_gray_scenery_pass_but_center_dialog_stops(training):
    scene = MapleScene(WINDOW, resources=training)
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


