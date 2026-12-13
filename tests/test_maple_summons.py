"""Timer and input checks, isolated from the desktop."""

import argparse
import hashlib
from dataclasses import replace

import numpy as np
import yaml

from game_agent_harness.input_service import FakeInputService
from game_agent_harness.maple_summons import SummonRotation, buff_visible
from game_agent_harness.maple_task import (
    Profile,
    TaskSession,
    add_task_arguments,
    task_config,
)
from tests.test_agent import WINDOW
from tests.test_agent import agent_env as agent_env  # noqa: PLC0414
from tests.test_maple_operations import Observer, pack, setup_operation


def test_top_right_timer_matches_after_reordering_with_unrelated_icons():
    slot = np.random.default_rng(48).integers(0, 255, (30, 30, 3), dtype=np.uint8)
    frame = np.zeros((768, 1024, 3), np.uint8)
    for x in (989, 829, 701):
        frame[:] = 0
        assert not buff_visible(frame, slot)
        frame[4:10, x + 12 : x + 28] = slot[2:8, 11:27]
        frame[13:22, x + 8 : x + 24] = (0, 235, 235)
        assert buff_visible(frame, slot)
        assert not buff_visible(frame, np.flip(slot, 1))


def test_ready_icon_does_not_override_running_timer_or_flicker():
    rotation = SummonRotation(("q", "r", "e"))

    def observe(ms, active=(), slots=("q", "r", "e")):
        rotation.observe({"active_summons": active, "visible_slots": slots}, ms)

    observe(0, ("q", "r"))
    observe(500, ("q", "r"))
    assert rotation.due("qre", 500) == "e"
    rotation.pressed("e", 500)
    observe(600, ("r", "e"))
    observe(800, ("q", "r", "e"))
    assert rotation.due("qre", 850) is None
    observe(1000, ("r", "e"), ("r", "e"))
    assert rotation.due("qre", 2500) is None
    observe(2600, ("r", "e"))
    observe(2950, ("r", "e"))
    assert rotation.due("qre", 2950) == "q"
    rotation.pressed("q", 2950)
    observe(3020, ("r", "e"))
    assert rotation.due("qre", 4020) is None
    assert rotation.due("qre", 8200) == "q"
    rotation.pressed("q", 8200)
    observe(8300, ("r", "e"))
    assert rotation.due("qre", 15000) is None
    assert rotation.due("qre", 23200) == "q"
    observe(23300, ("q", "r", "e"))
    assert rotation.due("qre", 90000) is None


def test_ready_summon_then_continuous_attack_with_one_press(env):
    _, clock, _ = env
    original, pixels, manager = setup_operation(env)
    preset, vision = original.paths[1:3]
    keys = yaml.safe_load(preset.read_text())
    keys["shortcuts"]["roll_of_the_dice"] = "e"
    preset.write_text(yaml.safe_dump(keys))
    evidence = yaml.safe_load(vision.read_text())
    evidence.update(fixed_primary_key="b", sustain_primary=True, maintain_summons=True)
    icon = np.random.default_rng(80).integers(0, 255, (30, 30, 3), dtype=np.uint8)
    pixels[687:717, 991:1021] = icon
    evidence["slots"]["roll_of_the_dice"] = {
        "key": "e",
        "roi": [991, 687, 30, 30],
        "digest": hashlib.sha256(icon.tobytes()).hexdigest(),
    }
    vision.write_text(yaml.safe_dump(evidence))
    parser = argparse.ArgumentParser()
    add_task_arguments(parser)
    profile = Profile(
        parser.parse_args(
            [
                "--instruction",
                "test",
                "--scope",
                "training",
                "--key-preset",
                str(preset),
                "--live-input",
            ]
        ),
        WINDOW,
    )
    manager.capabilities = profile.descriptions
    backend = FakeInputService(clock)
    first = pack(profile, pixels, 1)
    pixels[4:10, 1001:1017] = icon[2:8, 11:27]
    active = pack(profile, pixels, 2)

    class Source:
        def next_frame(self):
            now = clock.advance(20)
            template = (
                active if any(e.control_id == "e" for e in backend.events) else first
            )
            return replace(template, frame_id=str(now), captured_mono_ms=now)

    class Worker(Observer):
        def decide(self, view, history, plan, state, snapshot, feedback):
            visual = dict(self.survey(None), target="right")
            return (
                (
                    "roll_of_the_dice"
                    if "roll_of_the_dice" in snapshot.option_ids()
                    else "attack_right"
                ),
                visual,
                {"decision_ms": 10},
            )

    cfg = task_config(True)
    cfg.runtime["prefetch_enabled"] = False
    session = TaskSession(
        cfg,
        clock,
        profile,
        manager,
        Worker(),
        Source(),
        backend,
        "s",
        12,
        intent_control=True,
        window_check=lambda _: "stop" if len(session.results) >= 2 else None,
    )
    report = session.run()
    assert report["released"] and report["reason"] == "stop", report
    assert [e.control_id for e in backend.events if e.event_type == "keydown"] == [
        "e",
        "d",
        "b",
    ]
    summon, attack = report["operations"]
    assert summon["effect"] == "summon_visible"
    assert (
        len(attack["timing"]["holds_ms"]) == 1
        and attack["timing"]["holds_ms"][0] >= 1878
    )


def test_training_tracker_reads_right_hud_not_scrolling_sky(env):
    profile, pixels, manager = setup_operation(env)
    manager.close("stop", released=True)
    pixels[55:60, 825:880] = 255
    pixels[60, 1004:1009] = 255
    pixels[58:63, 1006] = 255
    for i in range(3):
        pixels[:20, :230] = 255 if i == 1 else 0
        assert (
            profile.scene.read(pack(profile, pixels, i + 1), "s").tracker == "collapsed"
        )
    pixels[58:60, 1006] = 0
    pixels[61:63, 1006] = 0
    assert profile.scene.read(pack(profile, pixels, 4), "s").tracker == "expanded"
