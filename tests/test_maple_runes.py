"""Synthetic rune fixtures, with no desktop access or physical input."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

from game_agent_harness.input_service import FakeInputService
from game_agent_harness.maple_runes import RuneEncounter, RuneSight
from game_agent_harness.maple_task import TaskSession, task_config
from tests.test_agent import agent_env as agent_env  # noqa: PLC0414
from tests.test_maple_operations import Observer, pack, setup_operation


def stone(pixels, x, y):
    pixels[y-80:y-62, x-35:x+35] = (248, 219, 129)
    pixels[y-75:y-67, x-27:x+27] = (230, 140, 36)
    rim = (136, 153, 153)
    pixels[y-33:y-31, x-1:x+25] = rim
    pixels[y-31:y-21, x-1:x+1] = rim
    pixels[y-31, x+1:x+3] = rim
    pixels[y-29:y-27, x-25:x-16] = rim
    pixels[y-27:y-23, x-25] = rim


def arrows(pixels, directions):
    pixels[120:185, 225:800] = (70, 40, 15)
    pixels[140:156, 240:780] = 255
    for x in [330, 720]:
        pixels[140:156, x:x+38] = (40, 136, 240)
    pixels[211:293, 325:699] = (189, 96, 9)
    for i, direction in enumerate(directions):
        if direction is None:
            continue
        x = 376 + 91*i
        mask = np.zeros((25, 25), np.uint8)
        cv2.fillPoly(mask, [np.array([(0, 12), (12, 0), (24, 12), (18, 12), (18, 24), (6, 24), (6, 12)])], 1)
        mask = np.rot90(mask, ["up", "left", "down", "right"].index(direction))
        pixels[239:264, x-12:x+13][mask > 0] = [(40, 230, 75), (123, 45, 250),
                                                 (85, 25, 255), (10, 200, 245)][i]


def test_visible_cues_and_lossless_packing():
    pixels = np.zeros((768, 1024, 3), np.uint8)
    pixels[3:35, 637:1021] = 255
    assert not RuneSight.detect(pixels).visible
    stone(pixels, 165, 317)
    cv2.fillPoly(pixels, [np.array([(72, 46), (75, 49), (72, 52), (69, 49)])], (255, 102, 221))
    pixels[225:230, 367:676] = pixels[249:255, 322:689] = (255, 117, 188)
    sight = RuneSight.detect(pixels)
    assert sight == RuneSight((72, 49), (165, 317), True)
    row = np.zeros((230, 3), np.uint8)
    sight.pack(row)
    assert RuneSight.unpack(row) == sight
    pixels[220:264] = 0
    pixels[46, 72] = 0
    pixels[284:299, 135:195] = 0
    assert not RuneSight.detect(pixels).visible


@pytest.mark.parametrize("sequence", [
    ("left", "right", "up", "left"), ("down", "down", "left", "right"), ("up", None, "right", "up"),
])
def test_arrow_shape_not_color(sequence):
    pixels = np.zeros((768, 1024, 3), np.uint8)
    arrows(pixels, sequence)
    assert RuneSight.detect(pixels).arrows == sequence
    pixels[115:195] = 0
    assert not RuneSight.detect(pixels).arrows


def test_approach_needs_proximity_and_stability():
    event = RuneEncounter(0, (72, 49))
    view = SimpleNamespace(rune=RuneSight((72, 49), (161, 317)), xy=(95, 38), player=(544, 246))
    assert event.next_step(view, 1, True) == "seek"
    view.xy = (72, 49)
    assert event.next_step(view, 2, True) == "seek"
    view.player = (176, 421)
    view.rune = RuneSight(None, (161, 317))
    assert event.next_step(view, 3, False) == "wait"
    assert event.next_step(view, 4, True) == "interact"
    assert event.next_step(view, 30001, True) == "rune_unreachable"


def test_recorded_skill_rune_when_local_capture_is_available(env):
    folder = Path("data/raw/work/visual/demo_4afe1558ba374ba9")
    if not (folder / "7027879.png").is_file():
        pytest.skip("Optional local rune recording")
    profile, _, manager = setup_operation(env)
    manager.close("stop", released=True)

    def frame(ms):
        return profile.scene.read(pack(profile, cv2.imread(str(folder / f"{ms}.png")), ms), "replay")

    event = RuneEncounter(7026079, (154, 72))
    assert event.next_step(frame(7026079), 7026079, True) == "wait"
    near = frame(7027879)
    assert event.next_step(near, 7027879, True) == "interact"
    event.tapped("interact", near, 7028000)
    assert event.next_step(frame(7028479), 7028479, True) == "wait"
    for ms, direction in [(7028679, "left"), (7029545, "right"), (7030379, "left"), (7031012, "right")]:
        view = frame(ms)
        assert event.next_step(view, ms, True) == direction
        event.tapped(direction, view, ms)
    assert event.next_step(frame(7031446), 7031446, True) == "wait"
    assert event.next_step(frame(7031879), 7031879, True) == "done"


@pytest.mark.parametrize(("mode", "reason", "expected"), [
    ("success", "stop", ["f", "left", "right", "up", "left"]),
    ("changed", "rune_arrows_changed", ["f", "left"]),
    ("incomplete", "rune_arrows_timeout", ["f"]),
    ("focus", "focus_lost", ["f"]),
    ("no_buff", "rune_unconfirmed", ["f", "left", "right", "up", "left"]),
    ("no_notice", "rune_unconfirmed", ["f", "left", "right", "up", "left"]),
    ("approach", "stop", ["left", "f", "left", "right", "up", "left"]),
    ("unowned", "rune_unexpected_panel", []),
    ("skip_search", "stop", []),
    ("skip_with_panel", "stop", []),
    ("missing_key", "rune_bindings_unavailable", []),
    ("readonly", "observed", []),
])
def test_session_rune_interruption(env, mode, reason, expected):
    previous, clock, _ = env
    path = previous.paths[1]
    preset = yaml.safe_load(path.read_text())
    preset["keybindings"].update(move_left="left", move_right="right")
    preset["shortcuts"].update(interact="x" if mode == "missing_key" else "f", platform_up="up")
    path.write_text(yaml.safe_dump(preset))
    profile, pixels, manager = setup_operation(env)
    backend = FakeInputService(clock)
    assert "interact" not in profile.descriptions
    pixels[3:35, 637:1021] = 255
    near = pixels.copy()
    stone(near, 470, 417)
    sequence = ("left", "right", "up", "left")
    panel = near.copy()
    arrows(panel, (None, *sequence[1:]) if mode == "incomplete" else sequence)
    changed = panel.copy()
    arrows(changed, ("left", "down", "up", "left"))
    cleared = pixels.copy()
    if mode != "no_notice":
        cleared[142:146, 90:940] = (5, 250, 8)
    if mode != "no_buff":
        cv2.rectangle(cleared, (989, 3), (1020, 34), (0, 0, 0))
    frames = [pack(profile, image, 0) for image in (near, panel, changed, cleared)]
    if mode == "approach":
        far = pixels.copy()
        far[44:50, 105:111] = far[44:50, 97:103]
        far[44:50, 97:103] = 0
        cv2.fillPoly(far, [np.array([(100, 44), (103, 47), (100, 50), (97, 47)])], (255, 102, 221))
        frames.append(pack(profile, far, 0))
    resumed = []

    class Source:
        def next_frame(self):
            now = clock.advance(35)
            n = sum(e.event_type == "keyup" for e in backend.events)
            if mode == "approach":
                n -= 1
            index = 1 if mode == "unowned" or n else 0
            if mode == "skip_with_panel":
                index = 1 if now < 1500 else 3
            if n < 0:
                index = 0 if backend.held_controls else 4
            if mode == "changed" and n >= 2:
                index = 2
            if n >= 5:
                index = 3
            return replace(frames[index], frame_id=str(now), captured_mono_ms=now)

    class Worker(Observer):
        def decide(self, view, history, plan, state, snapshot, feedback):
            if mode == "approach" and not any(e.event_type == "keydown" for e in backend.events):
                assert state["rune_xy"] == (100, 47)
                assert "石碑" in plan["objective"]
                assert not {"primary_skill", "attack_right", "pickup"}.intersection(snapshot.option_ids())
                return "move_left_4", self.survey(None), {"decision_ms": 1}
            resumed.append(True)
            return "wait", self.survey(None), {"decision_ms": 1}

    def check(window):
        if mode == "focus" and backend.held_controls:
            return "focus_lost"
        if resumed and mode != "readonly":
            return "stop"

    session = TaskSession(task_config(mode != "readonly"), clock, profile, manager, Worker(), Source(),
                          backend, "session", 10, window_check=check, skip_rune_search=mode.startswith("skip_"))
    report = session.run()
    assert report["reason"] == reason, report
    assert [e.control_id for e in backend.events if e.event_type == "keydown"] == expected
    assert report["released"] and not backend.held_controls
    if mode == "skip_with_panel":
        assert resumed and [row["event"] for row in report["rune_events"]] == ["waiting_for_clear", "clear"]
    if mode == "skip_search":
        assert resumed and not report["rune_events"]
    if mode in ("success", "approach"):
        assert resumed and report["rune_events"][-1]["event"] == "confirmed"
