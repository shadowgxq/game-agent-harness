"""Round-trip actual decision inputs, and exercise visual fail-closed behavior."""

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from game_agent_harness.contracts import CandidateSnapshot
from game_agent_harness.dataset import load_samples_jsonl, serialize_choice_input, serialize_skill_choice_prompt
from game_agent_harness.decision import VisualWorker, choice_input, compile_options
from game_agent_harness.ingest import DecisionRecorder, import_annotations_csv
from game_agent_harness.maple_experience import read_experience
from game_agent_harness.maple_markers import bar_change, health_bars, hobi_anchors, markers, nearby_targets, target_still_visible
from game_agent_harness.maple_movement import lateral_landings, platform_support, upper_landing, walking_limits
from game_agent_harness.maple_progress import TrainingProgress
from game_agent_harness.worker import WorkerError
from tests.test_agent import agent_env as agent_env
from tests.test_maple_operations import Observer, pack, setup_operation


def test_real_hud_when_local_capture_is_available():
    folder = Path("data/raw/work/visual/demo_4afe1558ba374ba9")
    if not (folder / "7106145.png").is_file():
        pytest.skip("Optional local game captures")
    for frame, total, bp in [(7106145,1479668,4507), (7108446,1490757,4540), (7108879,1490757,4540),
                             (7109111,1490757,4540), (7109312,1494435,4552), (7119811,1547020,4712),
                             (7140144,1561787,4757)]:
        image = cv2.imread(str(folder / f"{frame}.png"))
        assert read_experience(image[760:]) == (total, bp)
        if frame == 7108446:
            assert (300, 376, 26) in health_bars(image)
        if frame == 7109111:
            player, tags = markers(image)
            terrain = platform_support(image)
            assert lateral_landings(terrain, (183, 38)) == ["left"]
            assert "right" in lateral_landings(terrain, (128, 94))
            assert upper_landing(terrain, (160, 90))
            assert not upper_landing(terrain, (128, 94))
            assert walking_limits(terrain, (95, 38))["move_right"] == 0
            assert walking_limits(terrain, (144, 90))["move_right"] >= 12
            assert player == (465, 521)
            assert (292, 133) in set(hobi_anchors(image))
            image[75:82, 322:331] = 0
            assert (292, 133) not in set(hobi_anchors(image))
            assert nearby_targets(player, tags) == {"left": [(361, 496)]}


def test_walk_limits_require_continuous_ground_and_room_to_stop():
    earth = np.zeros((120, 192), bool)
    earth[46, 90:100] = True
    assert walking_limits(earth, (95, 38)) == {"move_left": 3, "move_right": 2}
    earth[46, 100:110] = True
    limits = walking_limits(earth, (95, 38))
    actions = {"move_left": "left", "move_right": "right"}
    assert [o.id for o in compile_options(actions, (95, 38), limits)][:2] == ["move_right_4", "move_right_12"]
    earth[46, 101:103] = False
    assert walking_limits(earth, (95, 38))["move_right"] < 4


def test_target_and_landing_revalidation(env):
    profile, pixels, manager = setup_operation(env)
    manager.close("stop", released=True)
    visual = Observer().survey(None)
    before = profile.scene.read(pack(profile, pixels, 0), "s")
    from dataclasses import replace
    with_hp = replace(before, bars=((353, 376, 23),))
    assert bar_change(with_hp, [before], visual, "attack_left") == "unknown"
    assert bar_change(with_hp, [replace(with_hp, bars=((353, 376, 18),))],
                      visual, "attack_left") == "decreased"
    assert set(before.targets) == {"left", "right"}
    pixels[496:504, 519:529] = 0
    after = profile.scene.read(pack(profile, pixels, 1), "s")
    from game_agent_harness.maple_task import TaskSession
    assert TaskSession._same_view(before, before)
    assert not TaskSession._same_view(before, replace(before, play=None))
    assert not TaskSession._same_view(before, replace(before, play=before.play[:-1]))
    assert not TaskSession._same_view(before, replace(before, play=before.play ^ 128))
    assert not TaskSession._same_view(before, after)
    assert target_still_visible(before, after, visual, "attack_left")
    assert not target_still_visible(before, after, visual, "attack_right")
    visual.update(landing_vertical="unknown", landing_horizontal="right")
    actions = profile.available(after, visual=visual)
    assert "jump_right" in actions and "attack_left" in actions
    same = profile.available(after, visual=dict(visual, tag_layer="same"))
    assert next(iter(same)) == "attack_left" and same.keys() == actions.keys()
    above = profile.available(after, visual=dict(visual, layer="above", tag_layer="above", landing_vertical="above"))
    assert next(iter(above)) == "wings" and "primary_skill" not in above
    assert not {"attack_right", "wings", "drop_through", "jump_left"}.intersection(actions)
    assert "primary_skill" not in profile.available(after, visual=dict(visual, layer="above"))
    assert not profile.available(after, visual=dict(visual, risk="unknown"))


def test_confirmed_walks_cannot_reset_progress_forever():
    progress = TrainingProgress(3, 2)
    for x in range(6):
        progress.record(dict(before={}, after={"minimap_xy": [x*4, 0]}, motion={"minimap_dx": 4},
                             confirmed=True, effect="progress_right"))
    assert progress.review_due() and progress.best_gain is None
    progress.observe(dict(exp_total=100, exp_bp=23, level_estimate="93"))
    progress.observe(dict(exp_total=102, exp_bp=23, level_estimate="93"))
    assert progress.best_gain == 2 and not progress.reviews


def test_local_survey_rejects_free_text_or_actions():
    class Capacity:
        def measure(self, prompt, shape, options):
            return {"input": 200, "window": 4096, "fits": True, "output": 64}

    directions = []

    def transport(url, headers, payload, timeout):
        schema = payload["response_format"]["json_schema"]["schema"]
        if "target" in schema["properties"]:
            directions.append(schema["properties"]["target"]["enum"])
        response = dict.fromkeys(schema["required"], "unknown")
        if "choice" in response:
            response["choice"] = "clear"
        if invalid:
            response["target"] = "press left"
        return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(response)}}]}

    worker = VisualWorker("http://127.0.0.1:1/v1/chat/completions", "fake", 2000,
                          capacity=Capacity(), transport=transport)
    image = cv2.imencode(".jpg", np.zeros((64, 64, 3), np.uint8))[1].tobytes()
    invalid = False
    assert "damage" not in worker.survey(image, player=(512, 480), targets={"left": [(300, 440)]})
    assert "left" in directions[0] and not {"right", "both"}.intersection(directions[0])
    assert worker.survey(image, before=image, during=image)["damage"] == "unknown"
    assert set(worker.survey(image, before=image, action="attack_left")) == {
        "attack_contact", "damage", "target_reaction"
    }
    invalid = True
    with pytest.raises(WorkerError, match="invalid_visual_observation"):
        worker.survey(image)


def test_decision_csv_is_pending_and_round_trips_the_original_prompt(tmp_path):
    recorder = DecisionRecorder(tmp_path, "session", "task")
    image = cv2.imencode(".jpg", np.zeros((64, 64, 3), np.uint8))[1].tobytes()
    snapshot = CandidateSnapshot("set1", "session", 1, "f", 103,
                                 compile_options({"move_left": "向左移动"}, (100, 47)))
    plan = dict(objective="到左边", success="已移动", interrupt="受阻", state_fields=["hp"])
    state = dict(scene_id="test", hp=1, exp_total=None, exp_bp=None, visual=Observer().survey(None))
    previous = dict(action="jump", confirmed=False, effect="unknown", before={}, after={}, duration_ms=90)
    inputs = choice_input(plan, state, snapshot, previous)
    recorder.append(image, 100, snapshot, inputs)
    with recorder.csv.open(encoding="utf-8-sig", newline="") as stream:
        row, = csv.DictReader(stream)
    assert row["review_status"] == row["candidate_review_status"] == "pending"
    assert not row["choice"] and not row["is_risk_or_sensitive"]
    assert (recorder.directory / row["frame_ref"]).read_bytes() == image
    assert import_annotations_csv([recorder.csv], tmp_path/"skip.jsonl")["skipped_unapproved"] == 1
    row.update(choice="move_left_4", candidate_review_status="approved", review_status="approved",
               is_risk_or_sensitive="no")
    with recorder.csv.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    path = recorder.directory / "sample.jsonl"
    import_annotations_csv([recorder.csv], path)
    sample, = load_samples_jsonl(path)
    assert serialize_skill_choice_prompt(sample) == serialize_choice_input(**inputs)
