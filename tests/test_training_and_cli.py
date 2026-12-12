"""Unit and CLI integration tests for P2 training runner and unified CLI."""

from __future__ import annotations

from dataclasses import replace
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


def test_training_env_manifest_and_tamper_detection(tmp_path: Path, monkeypatch) -> None:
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

    # Simulate missing training readiness even on hosts that can train.
    monkeypatch.setattr("game_agent_harness.training.check_training_environment",
                        lambda: replace(env_report, ready_for_gpu_training=False))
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
    assert any(json.loads(line)["event_type"] == "guard_stop"
               for line in log_file.read_text(encoding="utf-8").splitlines())

    assert cli_main(["run", "--ticks", "8"]) == 0
    fixture_out = json.loads(capsys.readouterr().out)
    assert fixture_out["risk_event"] is None
    assert fixture_out["input_sequences_completed"] > 0
    assert fixture_out["visible_game_outcomes_confirmed"] == 0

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


def test_worker_eval_requires_verified_bundle_and_preserves_prompt_state(tmp_path, capsys, monkeypatch):
    from game_agent_harness import worker as worker_module
    from game_agent_harness.dataset import sha256_file

    raw = tmp_path / "raw"
    bundle = tmp_path / "frozen"
    samples = [replace(s, scene_id="synthetic", unknown_fields=("velocity",),
                       visible_state={"platform_id": "P0"}) for s in _build_fixture_samples(raw)]
    freeze_dataset_bundle(samples, root_dir=raw, output_dir=bundle, seed=37)
    digest = sha256_file(bundle / "manifest.json")
    calls = []

    def fake_transport(url, headers, payload, timeout):
        calls.append(payload)
        allowed = payload["response_format"]["json_schema"]["schema"]["properties"]["choice"]["enum"]
        return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"choice": allowed[0]})}}]}

    monkeypatch.setattr(worker_module, "_default_worker_transport", fake_transport)
    args = ["eval", "run-worker", "--curated-dir", str(bundle), "--split", "validation"]
    assert cli_main([*args, "--manifest-sha256", "0" * 64]) == 2
    assert cli_main([*args, "--manifest-sha256", digest, "--require-experiment-500"]) == 2
    assert cli_main([*args, "--output", str(bundle / "manifest.json")]) == 2
    assert cli_main(["dataset", "export-sft", "--curated-dir", str(bundle), "--split", "train",
                     "--output", str(bundle / "export.jsonl")]) == 2
    assert not calls
    capsys.readouterr()

    assert cli_main([*args, "--manifest-sha256", digest]) == 0
    assert calls
    records, _ = load_frozen_split_sft_records(bundle, split_name="validation")
    prompts = [p["messages"][0]["content"][1]["text"] for p in calls]
    sft_prompts = [r["messages"][0]["content"][1]["text"] for r in records]
    assert prompts == sft_prompts
    assert all('"platform_id"' in prompt and '"P0"' in prompt for prompt in prompts)
    report = capsys.readouterr().out
    assert digest in report
    assert "非正式 500 条基线" in report

    # A write after bundle verification must not silently change the pixels sent.
    from game_agent_harness import cli as cli_module
    verify = cli_module.verify_frozen_dataset_bundle
    def verify_then_change_image(*args, **kwargs):
        verified = verify(*args, **kwargs)
        all_samples, splits, _manifest = verified
        sample = next(s for s in all_samples if s.id == splits["validation"][0])
        image = bundle / sample.frame_ref
        image.write_bytes(image.read_bytes() + b"changed")
        return verified
    monkeypatch.setattr(cli_module, "verify_frozen_dataset_bundle", verify_then_change_image)
    calls.clear()
    assert cli_main([*args, "--manifest-sha256", digest]) == 2
    assert not calls


def test_formal_worker_rejects_imbalanced_grouped_split(tmp_path, capsys, monkeypatch):
    from game_agent_harness import cli as cli_module

    rows = [type("Row", (), {"id": str(i)})() for i in range(500)]
    manifest = {"total_samples": 500, "provenance_status": "recorded"}
    splits = {"train": [r.id for r in rows[:440]],
              "validation": [r.id for r in rows[440:470]],
              "test": [r.id for r in rows[470:]]}
    monkeypatch.setattr(cli_module, "verify_frozen_dataset_bundle", lambda *a, **kw: (rows, splits, manifest))
    assert cli_main(["eval", "run-worker", "--curated-dir", str(tmp_path),
                     "--manifest-sha256", "0" * 64, "--require-experiment-500"]) == 2
    assert "400/50/50" in capsys.readouterr().err


def test_video_replay_checks_index_and_stops_on_visible_alert(tmp_path, capsys):
    import cv2
    import numpy as np

    src = tmp_path / "demo.avi"
    writer = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (64, 48))
    assert writer.isOpened()
    try:
        for i in range(8):
            writer.write(np.full((48, 64, 3), 27 * i, dtype=np.uint8))
    finally:
        writer.release()
    root = tmp_path / "raw"
    assert cli_main(["dataset", "extract-video", "--video", str(src), "--output-dir", str(root),
                     "--session-id", "sample_video", "--episode-id", "ep1", "--fps", "25"]) == 0
    capsys.readouterr()
    index = root / "frame_index.json"
    entries = json.loads(index.read_text(encoding="utf-8"))["frames"]
    assert [r["video_pts_ms"] for r in entries[:3]] == pytest.approx([0, 40, 80])
    scene = tmp_path / "scene.yaml"
    scene.write_text(
        "scene_id: synthetic_replay\nclient_size: [64, 48]\nrisk_templates:\n"
        f"  - name: synthetic_warning\n    alert_kind: warning\n    content_sha256: {entries[2]['frame_sha256']}\n",
        encoding="utf-8",
    )
    run_args = ["run", "--frame-index", str(index), "--scene-config", str(scene), "--ticks", "6"]
    assert cli_main(run_args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["frame_source"] == "offline_replay"
    assert result["ticks"] == 2
    assert result["guard_state"] == "STOPPED"
    assert result["risk_event"] == "verification_or_unknown_modal"
    assert result["held_controls_after_stop"] == []
    assert result["visible_game_outcomes_confirmed"] == 0

    (root / entries[2]["frame_ref"]).write_bytes((root / entries[1]["frame_ref"]).read_bytes())
    assert cli_main(run_args) != 0
    assert "SHA256" in capsys.readouterr().err
