"""Exercise opt-in knowledge across real CLI wiring and a captured Manager request."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from game_agent_harness.budget import BudgetTracker
from game_agent_harness.cli import main
from game_agent_harness.clock import FakeClock
from game_agent_harness.config import load_runtime_config
from game_agent_harness.context_builder import ContextBuilder
from game_agent_harness.contracts import Observation
from game_agent_harness.dataset import freeze_dataset_bundle
from game_agent_harness.knowledge import load_game_knowledge
from game_agent_harness.manager import ManagerError, OpenAIManagerClient, build_manager_client
from tests.test_dataset_and_evals import _build_fixture_samples


ROOT = Path(__file__).resolve().parent.parent
PROFILE = ROOT / "games/maplestory_n/profile.yaml"
BASE_CONFIG = ROOT / "configs/ori2.yaml"
OVERLAY = ROOT / "configs/maplestory_offline.yaml"
SCENE = ROOT / "configs/scenes/maplestory_n_generic.yaml"


def test_manager_receives_reference_without_turning_it_into_observed_state() -> None:
    builder = ContextBuilder(load_game_knowledge(PROFILE))
    calls = []

    def transport(url, headers, payload, timeout_s):
        calls.append(payload)
        return {"output_text": json.dumps({"goal": "复核当前位置", "subgoals": [], "plan_ttl_ms": 1000})}

    client = OpenAIManagerClient(
        api_key="test-only-not-a-real-key", model="fixture-model",
        budget_tracker=BudgetTracker(FakeClock(), max_session_usd=1, max_calls_rolling_hour=5),
        context_builder=builder, transport=transport,
    )
    observation = Observation("obs", "session", 0, "fixture.png", scene_id="maplestory_n_generic",
                              player_state={"hp_ratio": None}, unknown_fields=("hp_ratio", "player_pos"))
    plan = client.create_plan(session_id="session", plan_generation=1, guard_epoch=1,
                              observation=observation, goal_hint="研究单张地图", now_mono_ms=0)
    request = json.loads(calls[0]["input"][1]["content"])
    assert request["player_state"] == {"hp_ratio": None}
    assert request["unknown_fields"] == ["hp_ratio", "player_pos"]
    assert "ReferenceDocument: scene" in request["game_knowledge"]["reference_text"]
    assert request["game_knowledge"]["content_sha256"] == builder.knowledge.content_sha256
    assert plan.goal == "复核当前位置"
    assert client.audit_log[0]["game_knowledge"]["context_sha256"] == request["game_knowledge"]["context_sha256"]
    assert "reference_text" not in json.dumps(client.audit_log)
    assert "test-only-not-a-real-key" not in json.dumps(client.audit_log)


def test_manager_factory_rejects_a_different_runtime_game() -> None:
    builder = ContextBuilder(load_game_knowledge(PROFILE))
    with pytest.raises(ManagerError, match="runtime game_id"):
        build_manager_client(load_runtime_config(BASE_CONFIG), FakeClock(), context_builder=builder)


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
