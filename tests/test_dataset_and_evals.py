"""Unit tests for P1 skill_choice_v1 dataset pipeline and offline evaluation skeleton.

Uses a tiny set of synthetic 1x1 PNG fixtures strictly for pipeline code verification
(never representing 500 real game samples).
"""

from __future__ import annotations

import json
from pathlib import Path
import struct
import zlib

import pytest

from game_agent_harness.contracts import (
    CandidateOption,
    LabelSource,
    ReviewStatus,
    SkillChoiceSample,
)
from game_agent_harness.dataset import (
    DatasetValidationError,
    assert_zero_session_leakage,
    deduplicate_samples,
    freeze_dataset_bundle,
    group_split_by_session,
    load_samples_jsonl,
    serialize_skill_choice_prompt,
    to_vision_sft_record,
    validate_dataset,
)
from game_agent_harness.evals import (
    PredictionRecord,
    evaluate_predictions,
    render_eval_report_markdown,
)


def _write_tiny_png(path: Path, r: int, g: int, b: int) -> None:
    """Create a valid minimal 1x1 RGB PNG file without external dependencies."""
    path.parent.mkdir(parents=True, exist_ok=True)

    def _chunk(chunk_type: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    raw_scanline = bytes([0, r, g, b])
    idat = zlib.compress(raw_scanline)
    png_bytes = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")
    path.write_bytes(png_bytes)


def _build_fixture_samples(root: Path) -> list[SkillChoiceSample]:
    samples: list[SkillChoiceSample] = []
    # 5 distinct sessions, 2 samples each = 10 synthetic fixture records
    idx = 0
    for s_num in range(1, 6):
        for ep_num in range(1, 3):
            idx += 1
            rel = f"images/fix_{idx:02d}.png"
            _write_tiny_png(root / rel, (idx * 23) % 255, (idx * 47) % 255, (idx * 71) % 255)
            choice_id = "wait" if idx == 10 else ("a" if idx % 2 == 1 else "b")
            samples.append(
                SkillChoiceSample(
                    schema_version="skill_choice_v1",
                    id=f"fix_{idx:04d}",
                    session_id=f"session_{s_num:02d}",
                    episode_id=f"episode_{s_num:02d}_{ep_num:02d}",
                    frame_ref=rel,
                    captured_mono_ms=10_000 + idx * 500,
                    goal="Synthetic fixture goal: reach P2",
                    candidate_set_id=f"cs_{idx:04d}",
                    candidates=(
                        CandidateOption("a", "traverse_edge", {"edge_id": "E01"}, "P0->P1"),
                        CandidateOption("b", "traverse_edge", {"edge_id": "E03"}, "P0->P3"),
                        CandidateOption("wait", "wait_and_observe", {}, "等待新画面"),
                    ),
                    label={"choice": choice_id},
                    label_source=LabelSource.HUMAN_REVIEW,
                    review_status=ReviewStatus.APPROVED,
                )
            )
    return samples


def test_dataset_validate_dedup_group_split_and_freeze(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    out_dir = tmp_path / "curated"
    samples = _build_fixture_samples(raw_root)

    # Add an exact duplicate (same image, goal, candidates) with a new id
    dup = SkillChoiceSample.from_dict(dict(samples[0].to_dict(), id="fix_dup"))
    audit_with_dup = validate_dataset(samples + [dup], root_dir=raw_root)
    assert audit_with_dup.duplicate_sample_ids == ("fix_dup",)

    deduped, removed = deduplicate_samples(samples + [dup], root_dir=raw_root)
    assert removed == ["fix_dup"]
    assert len(deduped) == 10

    # Freeze bundle and verify zero session leakage
    manifest = freeze_dataset_bundle(
        deduped,
        root_dir=raw_root,
        output_dir=out_dir,
        seed=37,
        metadata={"note": "synthetic_test_fixture_only"},
    )
    assert manifest["total_samples"] == 10
    assert manifest["unique_sessions"] == 5
    assert manifest["multichoice_count"] == 10
    assert manifest["passive_label_count"] == 1
    assert sum(manifest["split_counts"].values()) == 10
    assert all(count >= 1 for count in manifest["split_counts"].values())

    reloaded = load_samples_jsonl(out_dir / "samples.jsonl")
    assert len(reloaded) == 10
    splits_data = json.loads((out_dir / "splits.json").read_text(encoding="utf-8"))
    assert_zero_session_leakage(reloaded, splits_data["splits"])

    # Serialization & TRL vision SFT export
    prompt = serialize_skill_choice_prompt(reloaded[0])
    assert "Goal: Synthetic fixture goal: reach P2" in prompt
    assert "P0->P1" in prompt
    sft_rec = to_vision_sft_record(reloaded[0], root_dir=raw_root)
    assert sft_rec["messages"][1]["content"][0]["text"] == '{"choice":"a"}'


def test_dataset_rejects_corrupted_image_and_session_leakage(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    samples = _build_fixture_samples(raw_root)
    # Corrupt one image
    (raw_root / samples[0].frame_ref).write_bytes(b"not-a-valid-image")
    with pytest.raises(DatasetValidationError):
        validate_dataset(samples, root_dir=raw_root)

    # Direct leakage check detects cross-split session
    bad_splits = {
        "train": [samples[0].id],
        "validation": [samples[1].id],  # same session_01 as samples[0]!
        "test": [samples[2].id],
    }
    with pytest.raises(DatasetValidationError, match="Session leakage"):
        assert_zero_session_leakage(samples, bad_splits)


def test_offline_evaluator_and_markdown_report(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    samples = _build_fixture_samples(raw_root)[:5]

    preds = [
        PredictionRecord(samples[0].id, '{"choice":"a"}', latency_ms=100.0),  # ok
        PredictionRecord(samples[1].id, '{"choice":"a"}', latency_ms=120.0),  # wrong (gt=b)
        PredictionRecord(samples[2].id, '{"choice":"wait"}', latency_ms=150.0),  # passive FP (gt=a)
        PredictionRecord(samples[3].id, "not json", latency_ms=200.0),  # invalid_json
        PredictionRecord(samples[4].id, "", latency_ms=900.0, timed_out=True),  # timeout
    ]
    summary = evaluate_predictions(samples, preds)
    assert summary.total == 5
    assert summary.correct == 1
    assert summary.valid_json == 3
    assert summary.valid_candidate == 3
    assert summary.passive_false_positive == 1
    assert summary.timeout_count == 1
    assert summary.invalid_output_count == 1
    assert summary.latency_p50_ms == 150.0
    assert summary.latency_p95_ms == 900.0

    md = render_eval_report_markdown(
        summary,
        run_id="fixture_eval_001",
        model_label="stub_baseline",
        split_name="validation_fixture",
    )
    assert "# V3.0 实验报告 — fixture_eval_001" in md
    assert "1/5" in md
    assert "未测" in md
