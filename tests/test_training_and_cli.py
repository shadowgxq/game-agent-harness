"""Unit and CLI integration tests for P2 training runner and unified CLI."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from game_agent_harness.cli import main as cli_main
from game_agent_harness.config import load_dataset_config
from game_agent_harness.dataset import freeze_dataset_bundle
from game_agent_harness.training import (
    TrainingEnvironmentError,
    build_training_run_manifest,
    check_training_environment,
    load_frozen_split_sft_records,
    run_lora_training,
)
from tests.test_dataset_and_evals import _build_fixture_samples

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_CFG_PATH = REPO_ROOT / "configs" / "dataset_500.yaml"


def test_training_env_manifest_and_tamper_detection(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    curated_dir = tmp_path / "curated"
    samples = _build_fixture_samples(raw_root)
    freeze_dataset_bundle(samples, root_dir=raw_root, output_dir=curated_dir, seed=37)

    env_report = check_training_environment()
    assert isinstance(env_report.python_version, str)
    assert "torch" in env_report.packages

    ds_cfg = load_dataset_config(DATASET_CFG_PATH)
    manifest = build_training_run_manifest(
        ds_cfg, curated_dir=curated_dir, image_root=raw_root, mode="smoke"
    )
    assert manifest["run_mode"] == "smoke"
    assert manifest["max_steps"] == 30
    assert manifest["freeze_vision"] is True
    assert manifest["lora_target"] == "language_only"
    assert manifest["train_split_count"] >= 1

    # On non-GPU host, run_lora_training refuses to fake training
    with pytest.raises(TrainingEnvironmentError):
        run_lora_training(ds_cfg, curated_dir=curated_dir, image_root=raw_root, mode="smoke")

    # Tampering with samples.jsonl breaks manifest SHA256 verification
    (curated_dir / "samples.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(Exception, match="SHA256 mismatch"):
        load_frozen_split_sft_records(curated_dir, image_root=raw_root, split_name="train")


def test_unified_cli_end_to_end_commands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # 1. doctor
    assert cli_main(["doctor", "--config", str(REPO_ROOT / "configs" / "ori2.yaml"), "--dataset-config", str(DATASET_CFG_PATH)]) == 0
    doc_out = json.loads(capsys.readouterr().out)
    assert doc_out["status"] == "ok"
    assert doc_out["runtime_config"]["live_input"] is False

    # 2. sim input-variation
    assert cli_main(["sim", "input-variation", "--seed", "37"]) == 0
    sim_out = json.loads(capsys.readouterr().out)
    assert sim_out["mouse_locked_points"] == 21
    assert sim_out["key_bounded_events"] == 4

    # 3. run dry-run with JSONL log and reusable scene YAML
    log_file = tmp_path / "run.jsonl"
    assert cli_main([
        "run",
        "--config", str(REPO_ROOT / "configs" / "ori2.yaml"),
        "--scene-config", str(REPO_ROOT / "configs" / "scenes" / "ori2_room_a.yaml"),
        "--worker", "rule",
        "--ticks", "3",
        "--log-file", str(log_file),
    ]) == 0
    run_out = json.loads(capsys.readouterr().out)
    assert run_out["guard_state"] == "STOPPED"
    assert run_out["scene_id"] == "ori2_room_a"
    assert run_out["worker"] == "rule"
    assert run_out["held_controls_after_stop"] == []
    assert log_file.is_file()

    # 4. dataset validate -> freeze -> export-sft -> eval offline -> train plan
    raw_root = tmp_path / "raw"
    samples = _build_fixture_samples(raw_root)
    raw_jsonl = tmp_path / "raw_samples.jsonl"
    raw_jsonl.write_text("\n".join(json.dumps(s.to_dict(), ensure_ascii=False) for s in samples) + "\n", encoding="utf-8")

    curated_dir = tmp_path / "curated"
    assert cli_main(["dataset", "validate", "--samples", str(raw_jsonl), "--root", str(raw_root)]) == 0
    capsys.readouterr()
    assert cli_main(["dataset", "freeze", "--samples", str(raw_jsonl), "--root", str(raw_root), "--output", str(curated_dir)]) == 0
    capsys.readouterr()

    sft_out = tmp_path / "train_sft.jsonl"
    assert cli_main(["dataset", "export-sft", "--curated-dir", str(curated_dir), "--image-root", str(raw_root), "--split", "train", "--output", str(sft_out)]) == 0
    capsys.readouterr()
    assert sft_out.is_file()

    preds_path = tmp_path / "preds.jsonl"
    preds_path.write_text(
        "\n".join(json.dumps({"sample_id": s.id, "raw_output": f'{{"choice":"{s.choice}"}}', "latency_ms": 50.0}) for s in samples) + "\n",
        encoding="utf-8",
    )
    report_path = tmp_path / "report.md"
    assert cli_main(["eval", "offline", "--samples", str(curated_dir / "samples.jsonl"), "--predictions", str(preds_path), "--output", str(report_path)]) == 0
    capsys.readouterr()
    assert "10/10" in report_path.read_text(encoding="utf-8")

    assert cli_main(["train", "plan", "--dataset-config", str(DATASET_CFG_PATH), "--curated-dir", str(curated_dir), "--image-root", str(raw_root)]) == 0
    plan_out = json.loads(capsys.readouterr().out)
    assert plan_out["run_mode"] == "smoke"

    # 5. Subprocess smoke check: `python -m game_agent_harness doctor`
    proc = subprocess.run(
        [sys.executable, "-m", "game_agent_harness", "doctor"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout)["status"] == "ok"
