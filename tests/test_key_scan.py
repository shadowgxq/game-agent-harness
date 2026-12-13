"""Synthetic keyboard faces and saved reports only. No desktop access or OS input."""
import json

import cv2
import numpy as np
import pytest

from game_agent_harness.cli import main
from game_agent_harness.key_feedback import feedback_hint, read_report
from game_agent_harness.key_scan import calibrate, compare, format_changes


def keyboard(path, labels, *, slot=1, scale=1.0):
    image = np.full((730, 1500, 3), 40, np.uint8)
    image[160:618, 120:1360] = 239
    cv2.putText(image, "KEYBOARD", (380, 130), 0, 1.1, (250, 250, 250), 2)
    x = 120 + 982 + 40 * (slot - 1)
    image[106:128, x - 11:x + 11] = (20, 200, 130)
    centers = {"space": (510, 376), "z": (212, 310), "x": (278, 310),
               "v": (410, 310), "a": (180, 244)}
    for key, seed in labels.items():
        x, y = centers[key]
        pixels = np.random.default_rng(seed).integers(40, 220, (10, 14), dtype=np.uint8)
        image[180+y:220+y, 92+x:148+x] = cv2.resize(pixels, (56, 40))[:, :, None]
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    path.write_bytes(cv2.imencode(".png", image)[1].tobytes())


@pytest.fixture
def baseline(tmp_path):
    preset = tmp_path / "current.yaml"
    preset.write_text("game_id: maplestory_n\npreset_id: fixture\n"
                      "keybindings: {jump: space, move_left: null, move_right: null, "
                      "basic_attack: null, primary_skill: null}\nshortcuts: {pickup: z, sit: x}\n")
    image = tmp_path / "keys.png"
    reference = tmp_path / "ref.npz"
    keyboard(image, {"space": 1, "z": 2, "x": 3})
    assert calibrate(image, preset, reference)["label_count"] == 3
    return image, preset, reference


def test_identity_and_no_overwrite(baseline):
    result = compare(*baseline)
    assert not result["changes"] and not result["visual_changes"]
    assert set(result["unchanged"]) == {"jump", "pickup", "sit"}
    with pytest.raises(FileExistsError):
        calibrate(*baseline)


@pytest.mark.parametrize("scale", [0.5, 1.0, 1.5])
def test_rebind_swap_preset_and_unknown_icon(baseline, scale):
    image, preset, ref = baseline
    before = preset.read_bytes(), ref.read_bytes()
    keyboard(image, {"v": 1, "x": 2, "z": 3, "a": 99}, slot=2, scale=scale)
    result = compare(*baseline)
    assert result["slot_changed"] and result["screenshot_slot"] == 2
    assert {c["action"]: c["after"] for c in result["changes"]} == {"jump": "v", "pickup": "x", "sit": "z"}
    assert result["unidentified_keys"] == ["a"]
    assert "space → v" in format_changes(result)
    assert before == (preset.read_bytes(), ref.read_bytes())
    preset.write_text(preset.read_text().replace("jump: space", "jump: v"))
    assert "jump" in compare(*baseline)["unchanged"]


def test_duplicates_or_obscured_labels_require_review(baseline):
    keyboard(baseline[0], {"space": 1, "v": 1, "z": 2})
    result = compare(*baseline)
    reasons = {r["action"]: r["reason"] for r in result["review"]}
    assert reasons["jump"] == "ambiguous" and reasons["sit"] == "not_visible"
    assert reasons["primary_skill"] == "no_reference"
    assert not result["changes"]


def test_cli_uses_selected_file_and_rejects_non_keyboard(baseline, capsys):
    image, preset, reference = baseline
    cmd = ["knowledge", "diff-keys", "--image", str(image), "--key-preset", str(preset),
           "--reference", str(reference)]
    assert main(cmd) == 0
    assert json.loads(capsys.readouterr().out)["preset_written"] is False
    image.write_bytes(cv2.imencode(".png", np.zeros((480, 640, 3), np.uint8))[1].tobytes())
    assert main(cmd) == 2
    assert "键盘区域" in capsys.readouterr().err


def test_event_report_review_requires_distinct_frames_and_release(tmp_path, capsys):
    event = dict(id=1, kind="feedback", action="jump", accepted=True, confirmed=False,
                 origin="a", frame="b", before={}, after={})
    data = dict(task="test", live_input=True, events=[event], profile_version="version", released=True)
    path = tmp_path / "report.json"
    path.write_text(json.dumps(data))
    assert main(["knowledge", "check-feedback", "--report", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["tasks"][0]["actions"]["jump"]["unknown"] == 1
    assert len(feedback_hint([data, data])["tasks"]) == 1
    assert not feedback_hint([data | {"released":False}])["tasks"]
    event["frame"] = "a"
    assert not feedback_hint([data])["tasks"]
    path.write_text('{"actions":[],"skills":[]}')
    with pytest.raises(ValueError):
        read_report(path)
