"""Exercise opt-in knowledge across real CLI wiring and a captured Manager request."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image

from game_agent_harness.cli import main
from game_agent_harness.dataset import freeze_dataset_bundle
from game_agent_harness.knowledge import load_game_knowledge
from tests.test_dataset_and_evals import _build_fixture_samples

ROOT = Path(__file__).resolve().parent.parent
PROFILE = ROOT / "games/maplestory_n/profile.yaml"
BASE_CONFIG = ROOT / "configs/ori2.yaml"
OVERLAY = ROOT / "configs/maplestory_offline.yaml"
SCENE = ROOT / "configs/scenes/maplestory_n_generic.yaml"


@pytest.mark.parametrize("reply", ["wait", "not_an_option"])
def test_offline_image_uses_scene_candidates_and_closes_owned_worker(tmp_path, monkeypatch, capsys, reply):
    image = tmp_path / "still.png"
    Image.new("RGB", (640, 360)).save(image)
    closed = []
    calls = []

    class Model:
        def ensure_url(self):
            return "http://127.0.0.1:7777/v1/chat/completions"

        def close(self):
            closed.append(True)

    def transport(url, headers, payload, timeout_s):
        calls.append(payload)
        return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"choice": reply})}}]}

    monkeypatch.setattr("game_agent_harness.cli.LocalObserverModel", Model)
    monkeypatch.setattr("game_agent_harness.worker._default_worker_transport", transport)
    goal = "靠近小地图目标 x=160"
    rc = main(["eval", "image", "--image", str(image), "--goal", goal,
               "--scene-config", str(SCENE), "--game-profile", str(PROFILE)])
    assert closed == [True]
    picture, prompt = calls[0]["messages"][0]["content"]
    assert picture["type"] == "image_url"
    assert "GameKnowledge" in prompt["text"] and f"Goal: {goal}\n" in prompt["text"]
    assert "UnknownFields: player_pos, platform_id, velocity" in prompt["text"]
    captured = capsys.readouterr()
    assert "base64" not in captured.out + captured.err
    if reply == "wait":
        assert rc == 0, captured.err
        result = json.loads(captured.out)
        assert result["choice"] == reply and result["live_input"] is False
        assert result["candidates"] == ["move_left", "move_right", "jump", "wait", "request_review"]
        assert result["game_knowledge"]["content_sha256"] == load_game_knowledge(PROFILE).content_sha256
        assert result["calibration_status"] == "incomplete"
    else:
        assert rc == 2 and not captured.out and "not in snapshot" in captured.err


def test_offline_image_honors_risk_template_before_model_start(tmp_path, monkeypatch, capsys):
    image = tmp_path / "risk.png"
    Image.new("RGB", (64, 48)).save(image)
    digest = hashlib.sha256(image.read_bytes()).hexdigest()
    scene = tmp_path / "scene.yaml"
    scene.write_text("scene_id: fixture\nclient_size: [64, 48]\nrisk_templates:\n"
                     f"  - {{name: risk, alert_kind: warning, content_sha256: '{digest}'}}\n")
    monkeypatch.setattr("game_agent_harness.cli.LocalObserverModel", lambda: pytest.fail("started model"))
    assert main(["eval", "image", "--image", str(image), "--goal", "observe",
                 "--scene-config", str(scene)]) == 2
    assert "risk template" in capsys.readouterr().err


def test_cli_validate_preview_and_pin_are_offline(capsys) -> None:
    assert main(["knowledge", "validate", "--game-profile", str(PROFILE)]) == 0
    validated = json.loads(capsys.readouterr().out)
    assert validated["calibration_status"] == "incomplete"
    assert validated["gameplay_validation"] == "not_assessed"
    assert "keybindings.jump" in validated["unresolved_fields"]
    assert main(["knowledge", "preview", "--game-profile", str(PROFILE), "--role", "worker",
                 "--scene-id", "maplestory_n_generic", "--candidate-skill", "basic_attack",
                 "--knowledge-sha256", validated["content_sha256"]]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["metadata"]["included_documents"] == []
    assert "basic_attack" in preview["text"]
    assert preview["metadata"]["char_count"] <= preview["metadata"]["char_budget"]
    assert main(["knowledge", "validate", "--game-profile", str(PROFILE),
                 "--knowledge-sha256", "0" * 64]) == 2
    assert "SHA256 mismatch" in capsys.readouterr().err


def test_cli_rejects_mismatched_profile_before_runtime(capsys) -> None:
    assert main(["run", "--config", str(BASE_CONFIG), "--game-profile", str(PROFILE)]) == 2
    assert "game_id" in capsys.readouterr().err
    assert main(["run", "--knowledge-sha256", "0" * 64]) == 2
    assert "requires --game-profile" in capsys.readouterr().err


def test_cli_profile_is_loaded_in_doctor_and_fake_runtime(capsys) -> None:
    common = ["--config", str(BASE_CONFIG), "--game-overlay", str(OVERLAY), "--game-profile", str(PROFILE)]
    assert main(["doctor", *common, "--dataset-config", str(ROOT / "configs/dataset_500.yaml")]) == 0
    doctor = json.loads(capsys.readouterr().out)
    assert doctor["game_knowledge"]["game_id"] == "maplestory_n"
    assert main(["run", *common, "--scene-config", str(SCENE), "--ticks", "2"]) == 0
    run = json.loads(capsys.readouterr().out)
    assert run["game_knowledge"]["content_sha256"] == doctor["game_knowledge"]["content_sha256"]
    assert run["live_input"] is False
    assert run["frame_source"] == "synthetic_fixture"
    assert run["visible_game_outcomes_confirmed"] == 0
    assert run["held_controls_after_stop"] == []


def test_cli_export_and_train_plan_share_knowledge_manifest(tmp_path, capsys) -> None:
    raw_root = tmp_path / "raw"
    curated = tmp_path / "curated"
    freeze_dataset_bundle(_build_fixture_samples(raw_root), root_dir=raw_root, output_dir=curated, seed=37)
    original_manifest = (curated / "manifest.json").read_bytes()
    output = tmp_path / "sft.jsonl"
    assert main(["dataset", "export-sft", "--curated-dir", str(curated), "--output", str(output),
                 "--game-profile", str(PROFILE)]) == 0
    export = json.loads(capsys.readouterr().out)
    sidecar = json.loads(Path(export["export_manifest"]).read_text(encoding="utf-8"))
    assert sidecar["game_knowledge"]["content_sha256"] == export["game_knowledge"]["content_sha256"]
    record = json.loads(output.read_text(encoding="utf-8").splitlines()[0])
    assert "GameKnowledge" in record["messages"][0]["content"][1]["text"]
    assert main(["train", "plan", "--dataset-config", str(ROOT / "configs/dataset_500.yaml"),
                 "--curated-dir", str(curated), "--game-profile", str(PROFILE),
                 "--knowledge-sha256", export["game_knowledge"]["content_sha256"]]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["game_knowledge"] == export["game_knowledge"]
    assert (curated / "manifest.json").read_bytes() == original_manifest


@pytest.mark.parametrize("target", ["frozen_manifest", "export_data"])
def test_export_checks_sidecar_aliases_before_writing(tmp_path, capsys, target) -> None:
    raw_root = tmp_path / "raw"
    curated = tmp_path / "curated"
    freeze_dataset_bundle(_build_fixture_samples(raw_root), root_dir=raw_root, output_dir=curated, seed=37)
    output = tmp_path / "sft.jsonl"
    output.write_text("existing-export", encoding="utf-8")
    sidecar = output.with_name(output.name + ".manifest.json")
    destination = curated / "manifest.json" if target == "frozen_manifest" else output
    before_manifest = (curated / "manifest.json").read_bytes()
    try:
        sidecar.symlink_to(destination)
    except OSError:
        pytest.skip("This host cannot create test symlinks")
    assert main(["dataset", "export-sft", "--curated-dir", str(curated), "--output", str(output),
                 "--game-profile", str(PROFILE)]) == 2
    capsys.readouterr()
    assert output.read_text(encoding="utf-8") == "existing-export"
    assert (curated / "manifest.json").read_bytes() == before_manifest
