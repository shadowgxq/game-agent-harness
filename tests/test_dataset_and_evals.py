"""Unit tests for P1 skill_choice_v1 dataset pipeline and offline evaluation skeleton.

Uses a tiny set of synthetic 1x1 PNG fixtures strictly for pipeline code verification
(never representing 500 real game samples).
"""

from __future__ import annotations

from dataclasses import replace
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
    resolve_dataset_path,
    serialize_choice_input,
    serialize_skill_choice_prompt,
    sha256_file,
    strict_json_loads,
    verify_frozen_dataset_bundle,
    verify_image_file,
    to_vision_sft_record,
    validate_dataset,
)
from game_agent_harness.evals import (
    PredictionRecord,
    evaluate_predictions,
    parse_choice_json,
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


@pytest.mark.parametrize("ref", [
    "../outside.png", "/absolute.png", "C:/outside.png", "C:outside.png",
    "//server/share/a.png", "images\\a.png", "images/../a.png", "images/a.png:stream",
    "images//a.png", "images/a. ", "images/CON.png", "images/a?.png",
])
def test_frame_references_cannot_escape_or_alias_windows_files(tmp_path: Path, ref: str) -> None:
    with pytest.raises(DatasetValidationError):
        resolve_dataset_path(tmp_path, ref)


def test_image_validation_decodes_pixels_not_just_headers(tmp_path: Path) -> None:
    good = tmp_path / "good.png"
    _write_tiny_png(good, 1, 2, 3)
    assert verify_image_file(good) == ("png", 1, 1)
    truncated = tmp_path / "truncated.png"
    truncated.write_bytes(good.read_bytes()[:33])
    with pytest.raises(DatasetValidationError):
        verify_image_file(truncated)
    # Structurally valid PNG chunks and CRCs, but an invalid compressed pixel stream.
    payload = b"this is not zlib-compressed image data"
    chunk = (struct.pack(">I", len(payload)) + b"IDAT" + payload
             + struct.pack(">I", zlib.crc32(b"IDAT" + payload) & 0xFFFFFFFF))
    bad_pixels = tmp_path / "bad_pixels.png"
    bad_pixels.write_bytes(good.read_bytes()[:33] + chunk + good.read_bytes()[-12:])
    with pytest.raises(DatasetValidationError):
        verify_image_file(bad_pixels)
    header_only_jpeg = tmp_path / "header.jpg"
    header_only_jpeg.write_bytes(b"\xff\xd8\xff\xc0\x00\x11\x08\x00\x01\x00\x01\x03\x01\x11\x00\x02\x11\x00\x03\x11\x00\xff\xd9")
    with pytest.raises(DatasetValidationError):
        verify_image_file(header_only_jpeg)


@pytest.mark.parametrize("payload", [
    {"nested": [{"future_frame_ref": "later.png"}]}, {"post_action_score": 100},
    {"nested": {"review_comment": "choose a"}}, {"answer": "a"},
    {"speed": float("nan")}, {"speed": float("inf")},
])
def test_nested_future_answers_and_nonfinite_numbers_never_enter_inputs(tmp_path: Path, payload) -> None:
    sample = _build_fixture_samples(tmp_path)[0]
    changed = replace(sample, candidates=(replace(sample.candidates[0], args=payload), *sample.candidates[1:]))
    with pytest.raises(DatasetValidationError):
        validate_dataset([changed], root_dir=tmp_path)
    with pytest.raises(DatasetValidationError):
        serialize_choice_input(goal=sample.goal, candidate_set_id=sample.candidate_set_id,
                               candidates=sample.candidates, visible_state=payload)


def test_shared_prompt_is_observable_only_and_revalidates_mutable_values(tmp_path: Path) -> None:
    sample = _build_fixture_samples(tmp_path)[0]
    expected = serialize_choice_input(goal=sample.goal, candidate_set_id=sample.candidate_set_id,
                                      candidates=sample.candidates)
    assert serialize_skill_choice_prompt(sample) == expected
    assert "Scene: unknown" in expected
    assert "human_review" not in expected and sample.session_id not in expected
    changed_label = replace(sample, label={"choice": "b"}, id="not_model_input")
    assert serialize_skill_choice_prompt(changed_label) == expected
    state_prompt = serialize_choice_input(goal=sample.goal, candidate_set_id=sample.candidate_set_id,
        candidates=sample.candidates, visible_state={"platform_id": "P0", "pos_norm": [0.2, 0.3]})
    assert 'VisibleState: {"platform_id": "P0", "pos_norm": [0.2, 0.3]}' in state_prompt
    with pytest.raises(DatasetValidationError):
        serialize_choice_input(goal=sample.goal, candidate_set_id=sample.candidate_set_id,
                               candidates=sample.candidates, visible_state=[])
    sample.candidates[0].args["future_result"] = "success"
    with pytest.raises(DatasetValidationError):
        to_vision_sft_record(sample, root_dir=tmp_path)


@pytest.mark.parametrize("text", ['{"a":1,"a":2}', '{"a":NaN}', '{"a":Infinity}', '{"a":1e9999}'])
def test_strict_json_rejects_ambiguous_or_nonfinite_values(text: str) -> None:
    with pytest.raises(ValueError):
        strict_json_loads(text)


def test_dedup_uses_pixels_and_semantics_not_filenames_snapshot_ids_or_order(tmp_path: Path) -> None:
    samples = _build_fixture_samples(tmp_path)
    original = samples[0]
    path = tmp_path / "images" / "same_pixels_with_metadata.png"
    data = (tmp_path / original.frame_ref).read_bytes()
    text = b"fixture\x00metadata, not new visual evidence"
    chunk = (struct.pack(">I", len(text)) + b"tEXt" + text
             + struct.pack(">I", zlib.crc32(b"tEXt" + text) & 0xFFFFFFFF))
    path.write_bytes(data[:-12] + chunk + data[-12:])
    renamed = tuple(replace(option, id="renamed_" + option.id) for option in reversed(original.candidates))
    duplicate = replace(original, id="alias", session_id="new_session_name", frame_ref="images/" + path.name,
                        candidate_set_id="another_snapshot", candidates=renamed, label={"choice": "renamed_a"})
    audit = validate_dataset([*samples, duplicate], root_dir=tmp_path)
    assert audit.duplicate_sample_ids == ("alias",)
    assert audit.image_hashes[original.frame_ref] != audit.image_hashes[duplicate.frame_ref]
    assert audit.image_pixel_hashes[original.frame_ref] == audit.image_pixel_hashes[duplicate.frame_ref]
    kept, removed = deduplicate_samples([*samples, duplicate], root_dir=tmp_path)
    assert len(kept) == 10 and removed == ["alias"]
    conflicting = replace(duplicate, label={"choice": "renamed_b"})
    with pytest.raises(DatasetValidationError, match="Conflicting labels"):
        deduplicate_samples([*samples, conflicting], root_dir=tmp_path)


def test_candidate_snapshot_and_executable_semantics_cannot_be_rewritten(tmp_path: Path) -> None:
    samples = _build_fixture_samples(tmp_path)
    other = replace(samples[1], candidate_set_id=samples[0].candidate_set_id,
                    candidates=(replace(samples[1].candidates[0], description="different"), *samples[1].candidates[1:]))
    with pytest.raises(DatasetValidationError, match="snapshot"):
        validate_dataset([samples[0], other], root_dir=tmp_path)
    redundant = replace(samples[0], candidates=(*samples[0].candidates,
        replace(samples[0].candidates[0], id="same_action_different_id", description="another name")))
    with pytest.raises(DatasetValidationError, match="Duplicate executable"):
        validate_dataset([redundant], root_dir=tmp_path)


def test_split_groups_sessions_original_sources_and_identical_images_together(tmp_path: Path) -> None:
    samples = _build_fixture_samples(tmp_path)
    # Different tasks using the same image are not deduped, but still cannot cross splits.
    samples[2] = replace(samples[2], frame_ref=samples[0].frame_ref, goal="Another contemporary goal")
    audit = validate_dataset(samples, root_dir=tmp_path)
    source_groups = {samples[4].id: "original_recording", samples[6].id: "original_recording"}
    splits = group_split_by_session(samples, image_hashes=audit.image_pixel_hashes, source_groups=source_groups)
    assert_zero_session_leakage(samples, splits, image_hashes=audit.image_pixel_hashes, source_groups=source_groups)
    membership = {sid: split for split, ids in splits.items() for sid in ids}
    assert membership[samples[0].id] == membership[samples[2].id]
    assert membership[samples[4].id] == membership[samples[6].id]
    assert all(splits.values())


@pytest.mark.parametrize("problem", ["missing", "unknown", "duplicate", "extra_split", "empty_split"])
def test_split_membership_is_an_exact_nonempty_partition(tmp_path: Path, problem: str) -> None:
    samples = _build_fixture_samples(tmp_path)
    splits = group_split_by_session(samples)
    if problem == "missing":
        splits["train"].pop()
    elif problem == "unknown":
        splits["train"].append("not_a_sample")
    elif problem == "duplicate":
        splits["train"].append(splits["train"][0])
    elif problem == "extra_split":
        splits["production"] = []
    else:
        splits["train"].extend(splits["validation"])
        splits["validation"] = []
    with pytest.raises(DatasetValidationError):
        assert_zero_session_leakage(samples, splits)


@pytest.mark.parametrize("ratios", [(float("nan"), 0.1, 0.1), (0.8, float("inf"), 0.1),
    (1, 0, 0), (True, 0.1, -0.1), (0.7, 0.1, 0.1)])
def test_split_ratios_must_be_finite_positive_fractions(tmp_path: Path, ratios) -> None:
    samples = _build_fixture_samples(tmp_path)
    with pytest.raises(DatasetValidationError):
        group_split_by_session(samples, train_ratio=ratios[0], val_ratio=ratios[1], test_ratio=ratios[2])


def test_frozen_bundle_is_self_contained_and_never_overwrites_a_version(tmp_path: Path) -> None:
    root, output = tmp_path / "raw", tmp_path / "frozen"
    samples = _build_fixture_samples(root)
    manifest = freeze_dataset_bundle(samples, root_dir=root, output_dir=output)
    manifest_hash = sha256_file(output / "manifest.json")
    assert manifest["provenance_status"] == "unverified_legacy"
    assert manifest["image_storage"] == "bundled"
    # The original working asset may later change; the frozen evidence does not.
    _write_tiny_png(root / samples[0].frame_ref, 0, 0, 0)
    loaded, splits, _ = verify_frozen_dataset_bundle(output, expected_manifest_sha256=manifest_hash)
    assert len(loaded) == 10 and sum(map(len, splits.values())) == 10
    with pytest.raises(DatasetValidationError, match="already exists"):
        freeze_dataset_bundle(samples, root_dir=output, output_dir=output, seed=123)
    assert sha256_file(output / "manifest.json") == manifest_hash
    with pytest.raises(DatasetValidationError, match="External image SHA256"):
        verify_frozen_dataset_bundle(output, image_root=root)


@pytest.mark.parametrize("tamper", ["image", "samples", "splits", "inventory", "counts", "extra_file", "manifest_pin"])
def test_frozen_bundle_detects_tampered_assets_and_metadata(tmp_path: Path, tamper: str) -> None:
    root, output = tmp_path / "raw", tmp_path / "frozen"
    samples = _build_fixture_samples(root)
    freeze_dataset_bundle(samples, root_dir=root, output_dir=output)
    manifest_path = output / "manifest.json"
    pinned = sha256_file(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if tamper == "image":
        _write_tiny_png(output / samples[0].frame_ref, 0, 0, 0)
    elif tamper == "samples":
        path = output / "samples.jsonl"
        path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    elif tamper == "splits":
        path = output / "splits.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["splits"]["train"].pop()
        path.write_text(json.dumps(data), encoding="utf-8")
        manifest["hashes"]["splits.json"] = sha256_file(path)
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    elif tamper == "inventory":
        manifest["hashes"]["images"].pop(samples[0].frame_ref)
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    elif tamper == "counts":
        manifest["total_samples"] += 1
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    elif tamper == "extra_file":
        (output / "unhashed_answer_notes.txt").write_text("not a frozen artifact", encoding="utf-8")
    else:
        manifest["metadata"]["changed"] = True
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(DatasetValidationError):
        verify_frozen_dataset_bundle(output, expected_manifest_sha256=pinned if tamper == "manifest_pin" else None)


@pytest.mark.parametrize("raw", [
    '```json\n{"choice":"a"}\n```', '{"choice":"a","choice":"b"}',
    '{"choice":" a "}', '{"choice":"a","reason":"because"}',
    '{"choice":NaN}', '[{"choice":"a"}]', '{"choice":"a"} trailing',
])
def test_choice_parser_does_not_repair_non_strict_answers(raw: str) -> None:
    assert parse_choice_json(raw) is None
    assert parse_choice_json(' \n {"choice":"a"}\n') == "a"


def test_missing_predictions_are_failures_not_zero_latency_measurements(tmp_path: Path) -> None:
    samples = _build_fixture_samples(tmp_path)[:3]
    summary = evaluate_predictions(samples, [PredictionRecord(samples[0].id, '{"choice":"a"}', 300)])
    assert summary.total == 3 and summary.correct == 1
    assert summary.missing_prediction_count == 2 and summary.invalid_output_count == 2
    assert summary.latency_p50_ms == summary.latency_p95_ms == 300
    assert [item.category for item in summary.outcomes] == ["ok", "missing_prediction", "missing_prediction"]


@pytest.mark.parametrize("latency", [-1, float("nan"), float("inf"), True, "100"])
def test_evaluation_rejects_unmeasured_or_invalid_latencies(tmp_path: Path, latency) -> None:
    sample = _build_fixture_samples(tmp_path)[0]
    with pytest.raises(DatasetValidationError, match="latency"):
        evaluate_predictions([sample], [PredictionRecord(sample.id, '{"choice":"a"}', latency)])


def test_evaluation_rejects_duplicate_unknown_and_unreviewed_records(tmp_path: Path) -> None:
    sample = _build_fixture_samples(tmp_path)[0]
    prediction = PredictionRecord(sample.id, '{"choice":"a"}', 100)
    for predictions in ([prediction, prediction], [replace(prediction, sample_id="unknown")],
                        [replace(prediction, timed_out=True, expired=True)]):
        with pytest.raises(DatasetValidationError):
            evaluate_predictions([sample], predictions)
    with pytest.raises(DatasetValidationError):
        evaluate_predictions([sample, sample], [prediction])
    unreviewed = replace(sample, review_status=ReviewStatus.PENDING, label_source=LabelSource.TEACHER_DRAFT)
    with pytest.raises(DatasetValidationError):
        evaluate_predictions([unreviewed], [prediction])
    with pytest.raises(DatasetValidationError):
        to_vision_sft_record(unreviewed, root_dir=tmp_path)
