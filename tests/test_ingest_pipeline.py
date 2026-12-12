"""End-to-end tests for raw screenshot ingestion, CSV annotation generation/import, and freezing."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from game_agent_harness.cli import main as cli_main
from game_agent_harness.contracts import ReviewStatus
from game_agent_harness.dataset import (
    DatasetValidationError, load_samples_jsonl, serialize_skill_choice_prompt,
    sha256_file, to_vision_sft_record, verify_frozen_dataset_bundle,
)
from game_agent_harness.ingest import (
    extract_frames_from_video, generate_annotation_csv, import_annotations_csv, ingest_image_folder,
)
from tests.test_dataset_and_evals import _write_tiny_png

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_full_collect_csv_review_import_and_freeze_pipeline(tmp_path: Path, capsys) -> None:
    work_dir = tmp_path / "work"
    csv_paths: list[str] = []

    # Simulate 3 independent sessions of user-collected screenshots
    for s_idx in range(1, 4):
        src_dir = tmp_path / f"raw_shots_s{s_idx}"
        for f_idx in range(1, 4):
            _write_tiny_png(src_dir / f"shot_{f_idx:02d}.png", s_idx * 40, f_idx * 50, 100)

        # Explicitly synthetic source-clock evidence, not inferred filename timing.
        clock_path = tmp_path / f"capture_clock_{s_idx}.json"
        clock_path.write_text(json.dumps({f"shot_{i:02d}.png": 1000 + i * 500 for i in range(1, 4)}), encoding="utf-8")
        assert cli_main([
            "dataset", "ingest-images",
            "--source-dir", str(src_dir),
            "--output-dir", str(work_dir),
            "--session-id", f"session_{s_idx:02d}",
            "--episode-id", "episode_001",
            "--capture-times-json", str(clock_path),
        ]) == 0
        capsys.readouterr()

        csv_out = tmp_path / f"session_{s_idx:02d}.csv"
        assert cli_main([
            "dataset", "make-csv",
            "--frame-index", str(work_dir / "frame_index.json"),
            "--output-csv", str(csv_out),
            "--scene-config", str(REPO_ROOT / "configs" / "scenes" / "ori2_room_a.yaml"),
            "--goal", "到达 P2 平台",
            "--id-prefix", f"s{s_idx:02d}_",
        ]) == 0
        capsys.readouterr()

        # Simulate human reviewing CSV in Excel: approve 2 rows, mark 1 row sensitive/risk
        rows = list(csv.DictReader(csv_out.open("r", encoding="utf-8-sig", newline="")))
        assert len(rows) == 3
        rows[0]["choice"] = "move_right"
        rows[0]["review_status"] = "approved"
        rows[1]["choice"] = "jump"
        rows[1]["review_status"] = "approved"
        for row in rows[:2]:
            row["candidate_review_status"] = "approved"
            row["is_risk_or_sensitive"] = "false"
        rows[2]["is_risk_or_sensitive"] = "true"
        with csv_out.open("w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        csv_paths.append(str(csv_out))

    # Import all 3 CSVs -> 6 approved samples, 3 risk/sensitive excluded
    raw_jsonl = work_dir / "raw_samples.jsonl"
    assert cli_main([
        "dataset", "import-csv",
        "--csv", *csv_paths,
        "--output-jsonl", str(raw_jsonl),
    ]) == 0
    imp_out = json.loads(capsys.readouterr().out)
    assert imp_out["imported_samples"] == 6
    assert imp_out["excluded_risk_or_sensitive"] == 3

    # Freeze into session-grouped splits
    curated_dir = tmp_path / "curated"
    assert cli_main([
        "dataset", "freeze",
        "--samples", str(raw_jsonl),
        "--root", str(work_dir),
        "--output", str(curated_dir),
    ]) == 0
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["total_samples"] == 6
    assert manifest["unique_sessions"] == 3
    assert sum(manifest["split_counts"].values()) == 6
    assert manifest["provenance_status"] == "recorded"
    loaded, splits, _ = verify_frozen_dataset_bundle(curated_dir)
    assert len(loaded.provenance) == 6
    assert all((curated_dir / sample.frame_ref).is_file() for sample in loaded)
    assert {sid for ids in splits.values() for sid in ids} == {sample.id for sample in loaded}
    assert len(list(work_dir.glob("frame_index.session_*.json"))) == 3


def _read_csv(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def _write_csv(path: Path, rows) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _reviewed_fixture_csv(tmp_path: Path):
    source, work = tmp_path / "source", tmp_path / "work"
    _write_tiny_png(source / "shot.png", 12, 34, 56)
    ingest_image_folder(source, work, session_id="fixture", capture_times_ms={"shot.png": 1000})
    csv_path = tmp_path / "review.csv"
    generate_annotation_csv(work / "frame_index.json", csv_path)
    rows = _read_csv(csv_path)
    rows[0].update({"choice": "move_right", "review_status": "approved",
                    "candidate_review_status": "approved", "is_risk_or_sensitive": "false"})
    _write_csv(csv_path, rows)
    return csv_path, rows, work


def test_screenshot_file_order_never_becomes_a_fabricated_capture_clock(tmp_path: Path) -> None:
    source, work = tmp_path / "source", tmp_path / "work"
    _write_tiny_png(source / "frame_1.png", 1, 2, 3)
    _write_tiny_png(source / "frame_10.png", 4, 5, 6)
    payload = ingest_image_folder(source, work, session_id="unknown_clock", step_ms=123, start_mono_ms=500)
    assert [entry["captured_mono_ms"] for entry in payload["frames"]] == [None, None]
    assert [entry["nominal_sequence_ms"] for entry in payload["frames"]] == [500, 623]
    assert all(entry["timestamp_basis"] == "unknown" for entry in payload["frames"])
    csv_path = tmp_path / "review.csv"
    generate_annotation_csv(work / "frame_index.json", csv_path)
    rows = _read_csv(csv_path)
    assert rows[0]["captured_mono_ms"] == "" and rows[0]["decision_mono_ms"] == ""
    assert rows[0]["candidate_review_status"] == "pending"
    assert rows[0]["is_risk_or_sensitive"] == ""
    rows[0].update({"choice": "wait", "review_status": "approved",
                    "candidate_review_status": "approved", "is_risk_or_sensitive": "false"})
    _write_csv(csv_path, rows)
    with pytest.raises(DatasetValidationError, match="captured_mono_ms"):
        import_annotations_csv([csv_path], work / "samples.jsonl")
    assert not (work / "samples.jsonl").exists()


def test_known_screenshot_times_are_sorted_chronologically_and_index_is_preserved(tmp_path: Path) -> None:
    source, work = tmp_path / "source", tmp_path / "work"
    for index in (1, 10, 2):
        _write_tiny_png(source / f"frame_{index}.png", index, 20, 30)
    times = {"frame_1.png": 100, "frame_10.png": 1000, "frame_2.png": 200}
    payload = ingest_image_folder(source, work, session_id="clock", capture_times_ms=times, source_group_id="original")
    assert [entry["source_file"] for entry in payload["frames"]] == ["frame_1.png", "frame_2.png", "frame_10.png"]
    assert [entry["captured_mono_ms"] for entry in payload["frames"]] == [100, 200, 1000]
    assert all(entry["source_group_id"] == "original" for entry in payload["frames"])
    before = sha256_file(work / "frame_index.clock.episode_001.json")
    with pytest.raises(DatasetValidationError, match="already ingested"):
        ingest_image_folder(source, work, session_id="clock", capture_times_ms=times)
    assert sha256_file(work / "frame_index.clock.episode_001.json") == before


@pytest.mark.parametrize("times", [{}, {"shot.png": True}, {"shot.png": -1}, {"shot.png": 1.1},
    {"shot.png": 10, "extra.png": 20}])
def test_screenshot_capture_mapping_requires_complete_known_integer_evidence(tmp_path: Path, times) -> None:
    source = tmp_path / "source"
    _write_tiny_png(source / "shot.png", 1, 2, 3)
    with pytest.raises(DatasetValidationError):
        ingest_image_folder(source, tmp_path / "work", session_id="fixture", capture_times_ms=times)


def test_duplicate_screenshot_timestamps_are_not_silently_ordered(tmp_path: Path) -> None:
    source = tmp_path / "source"
    for name in ("a.png", "b.png"):
        _write_tiny_png(source / name, 1, 2, 3)
    with pytest.raises(DatasetValidationError, match="distinct"):
        ingest_image_folder(source, tmp_path / "work", session_id="fixture", capture_times_ms={"a.png": 1, "b.png": 1})


@pytest.mark.parametrize("session", ["../outside", "C:drive", "CON", "a/b", "tail."])
def test_ingestion_identifiers_cannot_write_outside_output(tmp_path: Path, session: str) -> None:
    source = tmp_path / "source"
    _write_tiny_png(source / "shot.png", 1, 2, 3)
    with pytest.raises(DatasetValidationError):
        ingest_image_folder(source, tmp_path / "work", session_id=session)
    assert not (tmp_path / "work").exists()


@pytest.mark.parametrize("changes", [
    {"candidate_review_status": "pending"}, {"review_status": "appproved"},
    {"is_risk_or_sensitive": ""}, {"is_risk_or_sensitive": "flase"},
    {"label_source": "teacher_draft"}, {"captured_mono_ms": "1001", "decision_mono_ms": "1000"},
    {"timestamp_basis": "nominal"}, {"candidate_source": ""},
    {"frame_ref": "../outside.png"}, {"candidates_json": '[{"id":"x","skill":"wait","args":{"future_result":"good"},"description":"x"}]', "choice": "x"},
    {"visible_state_json": '{"nested":{"answer":"move_right"}}'},
    {"visible_state_json": '{"speed":NaN}'}, {"unknown_fields_json": '"not an array"'},
])
def test_csv_approval_does_not_bypass_candidate_source_time_or_safety_review(tmp_path: Path, changes) -> None:
    csv_path, rows, work = _reviewed_fixture_csv(tmp_path)
    rows[0].update(changes)
    _write_csv(csv_path, rows)
    with pytest.raises(DatasetValidationError):
        import_annotations_csv([csv_path], work / "samples.jsonl")
    assert not (work / "samples.jsonl").exists()
    assert not (work / "samples.provenance.json").exists()


def test_csv_state_and_source_evidence_survive_import_and_bind_reviewed_snapshot(tmp_path: Path) -> None:
    csv_path, rows, work = _reviewed_fixture_csv(tmp_path)
    rows[0].update({"scene_id": "visible_scene", "visible_state_json": '{"platform_id":"P0","pos_norm":[0.2,0.3]}',
                    "unknown_fields_json": '["velocity"]', "notes": "post-action observation, never model input"})
    _write_csv(csv_path, rows)
    path = work / "samples.jsonl"
    result = import_annotations_csv([csv_path], path)
    assert result["imported_samples"] == 1
    samples = load_samples_jsonl(path)
    assert samples[0].scene_id == "visible_scene"
    assert samples[0].unknown_fields == ("velocity",)
    assert samples[0].visible_state == {"platform_id": "P0", "pos_norm": [0.2, 0.3]}
    prompt = serialize_skill_choice_prompt(samples[0])
    assert "VisibleState:" in prompt and "UnknownFields: velocity" in prompt
    assert "post-action observation" not in prompt and "reviewed_sample_sha256" not in prompt
    evidence = samples.provenance[samples[0].id]
    assert evidence["annotation_csv_sha256"] == sha256_file(csv_path)
    assert evidence["frame_sha256"] == sha256_file(work / samples[0].frame_ref)
    # Hand-editing state/choice after review invalidates the independent evidence hash.
    data = samples[0].to_dict()
    data["visible_state"]["platform_id"] = "P9"
    path.write_text(json.dumps(data) + "\n", encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="changed after human"):
        load_samples_jsonl(path)


def test_csv_duplicate_records_and_review_overwrites_are_rejected(tmp_path: Path) -> None:
    csv_path, rows, work = _reviewed_fixture_csv(tmp_path)
    with pytest.raises(DatasetValidationError, match="already exists"):
        generate_annotation_csv(work / "frame_index.json", csv_path)
    with pytest.raises(DatasetValidationError, match="Duplicate sample id"):
        import_annotations_csv([csv_path, csv_path], work / "samples.jsonl")
    import_annotations_csv([csv_path], work / "samples.jsonl")
    before = sha256_file(work / "samples.jsonl")
    with pytest.raises(DatasetValidationError, match="already exists"):
        import_annotations_csv([csv_path], work / "samples.jsonl")
    assert sha256_file(work / "samples.jsonl") == before


def test_pending_and_teacher_drafts_are_not_promoted_to_human_ground_truth(tmp_path: Path) -> None:
    csv_path, rows, work = _reviewed_fixture_csv(tmp_path)
    rows[0].update({"label_source": "teacher_draft", "review_status": "pending", "candidate_review_status": "pending"})
    _write_csv(csv_path, rows)
    import_annotations_csv([csv_path], work / "drafts.jsonl", approved_only=False)
    samples = load_samples_jsonl(work / "drafts.jsonl")
    assert samples[0].review_status == ReviewStatus.PENDING
    with pytest.raises(DatasetValidationError, match="human-reviewed"):
        to_vision_sft_record(samples[0], root_dir=work)


def _fake_video_capture(monkeypatch, pts):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")

    class Capture:
        index = -1
        released = False

        def isOpened(self):
            return True

        def read(self):
            self.index += 1
            if self.index == len(pts):
                return False, None
            return True, np.full((3, 3, 3), self.index * 20, dtype=np.uint8)

        def get(self, prop):
            assert prop == cv2.CAP_PROP_POS_MSEC, "Extraction must not synthesize time from native FPS"
            return pts[self.index]

        def release(self):
            self.released = True

    capture = Capture()
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: capture)
    return capture


@pytest.mark.parametrize("offset", [None, 12345])
def test_video_sampling_preserves_decoder_pts_and_distinguishes_clock_mapping(tmp_path: Path, monkeypatch, offset) -> None:
    source = tmp_path / "synthetic_video_fixture.bin"
    source.write_bytes(b"Only a mocked-decoder fixture; not user footage")
    capture = _fake_video_capture(monkeypatch, [5000.25, 5040, 5100, 5501.5, 5520, 6502.75])
    payload = extract_frames_from_video(source, tmp_path / "work", session_id="video", sample_fps=2,
                                        pts_to_mono_offset_ms=offset)
    frames = payload["frames"]
    assert [f["video_pts_ms"] for f in frames] == [5000.25, 5501.5, 6502.75]
    assert [f["source_frame_index"] for f in frames] == [0, 3, 5]
    assert [f["captured_mono_ms"] for f in frames] == [5001 + (offset or 0), 5502 + (offset or 0), 6503 + (offset or 0)]
    assert payload["pts_aligned_to_input"] == (offset is not None)
    assert all(f["timestamp_basis"] == ("mapped_video_pts" if offset is not None else "video_pts") for f in frames)
    assert all(f["source_group_id"] == "video:" + sha256_file(source) for f in frames)
    assert capture.released


def test_missing_or_nonincreasing_video_pts_is_an_error_not_an_fps_estimate(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "synthetic_video_fixture.bin"
    source.write_bytes(b"Mocked decoder fixture")
    capture = _fake_video_capture(monkeypatch, [0, 0])
    with pytest.raises(DatasetValidationError, match="PTS"):
        extract_frames_from_video(source, tmp_path / "work", session_id="video")
    assert capture.released
    assert not (tmp_path / "work" / "frame_index.json").exists()


@pytest.mark.parametrize("kwargs", [{"sample_fps": float("nan")}, {"sample_fps": True}, {"sample_fps": 0},
    {"max_frames": -1}, {"max_frames": True}, {"pts_to_mono_offset_ms": 2.5}])
def test_video_extraction_rejects_invalid_sampling_and_clock_parameters(tmp_path: Path, kwargs) -> None:
    source = tmp_path / "synthetic_video_fixture.bin"
    source.write_bytes(b"Mocked decoder fixture")
    with pytest.raises(DatasetValidationError):
        extract_frames_from_video(source, tmp_path / "work", session_id="video", **kwargs)


@pytest.mark.parametrize("first_output_index", [1, 9999])
def test_ffmpeg_fallback_uses_original_showinfo_pts_not_output_frame_numbers(tmp_path: Path, monkeypatch, first_output_index) -> None:
    import game_agent_harness.ingest as ingest_module

    pytest.importorskip("PIL")
    source = tmp_path / "synthetic_video_fixture.bin"
    source.write_bytes(b"Mocked ffmpeg fixture")
    monkeypatch.setitem(sys.modules, "cv2", None)
    monkeypatch.setattr(ingest_module.shutil, "which", lambda _: "fixture_ffmpeg")

    def run(command, **kwargs):
        assert "-copyts" in command and "-n" in command and "-vsync" in command
        assert "showinfo" in command[command.index("-vf") + 1]
        assert "fps=" not in command[command.index("-vf") + 1]
        pattern = command[-1]
        for index in range(first_output_index, first_output_index + 2):
            _write_tiny_png(Path(pattern.replace("%04d", f"{index:04d}")), index % 255, 2, 3)
        return SimpleNamespace(stderr=(
            "[Parsed_showinfo_1] n: 0 pts: 9000 pts_time:9.0005 pos: 0\n"
            "[Parsed_showinfo_1] n: 1 pts: 10250 pts_time:10.2505 pos: 1\n"))

    monkeypatch.setattr(ingest_module.subprocess, "run", run)
    payload = extract_frames_from_video(source, tmp_path / "work", session_id="ffmpeg")
    assert [int(Path(frame["frame_ref"]).stem.rsplit("_", 1)[-1]) for frame in payload["frames"]] == [first_output_index, first_output_index + 1]
    assert [frame["video_pts_ms"] for frame in payload["frames"]] == [9000.5, 10250.5]
    assert [frame["captured_mono_ms"] for frame in payload["frames"]] == [9001, 10251]
    assert payload["pts_aligned_to_input"] is False
