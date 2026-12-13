"""Lawful offline ingestion and explicitly human-reviewed skill_choice_v1 CSV import.

Source evidence stays outside model inputs. File order is not a capture clock, scene
candidate templates are not automatically legal, and labels never approve themselves.
"""

from __future__ import annotations

import csv
import hashlib
import math
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Mapping, Optional, Sequence

from game_agent_harness.contracts import CandidateOption, ReviewStatus, SkillChoiceSample
from game_agent_harness.dataset import (
    DatasetValidationError,
    _json_text,
    _provenance_path,
    _read_json,
    _validate_provenance,
    _validate_sample,
    resolve_dataset_path,
    sha256_file,
    strict_json_loads,
    verify_image_file,
)
from game_agent_harness.perception import load_scene_spec_yaml

ANNOTATION_CSV_COLUMNS = (
    "id", "session_id", "episode_id", "frame_ref", "captured_mono_ms", "decision_mono_ms",
    "timestamp_basis", "video_pts_ms", "pts_to_mono_offset_ms", "source_kind", "source_file",
    "source_group_id", "source_sha256", "frame_sha256", "goal", "candidate_set_id",
    "candidates_json", "candidate_source", "candidate_review_status", "choice", "label_source",
    "review_status", "is_risk_or_sensitive", "notes", "scene_id", "unknown_fields_json", "visible_state_json",
)
_OPTIONAL_STATE_CSV_COLUMNS = {"scene_id", "unknown_fields_json", "visible_state_json"}


def _default_generic_candidates() -> list[dict[str, Any]]:
    return [
        CandidateOption("move_right", "move_short", {"key": "right"}, "短按右键向右移动").to_dict(),
        CandidateOption("move_left", "move_short", {"key": "left"}, "短按左键向左移动").to_dict(),
        CandidateOption("jump", "jump_short", {"key": "space"}, "短按空格跳跃").to_dict(),
        CandidateOption("wait", "wait_and_observe", {}, "松键并等待可靠新画面").to_dict(),
        CandidateOption("request_review", "request_review", {}, "报告路线问题").to_dict(),
    ]


def _load_candidates_from_scene(scene_config_path: Optional[Path]) -> list[dict[str, Any]]:
    if scene_config_path is None:
        return _default_generic_candidates()
    spec = load_scene_spec_yaml(scene_config_path)
    items: list[dict[str, Any]] = []
    if spec.default_skills:
        items.extend(opt.to_dict() for opt in spec.default_skills)
    elif spec.edges:
        for idx, edge in enumerate(spec.edges):
            items.append(CandidateOption(f"edge_{idx + 1}", edge.skill,
                {"edge_id": edge.edge_id, "key": edge.key}, edge.description).to_dict())
    else:
        return _default_generic_candidates()
    existing_ids = {item["id"] for item in items}
    if "wait" not in existing_ids:
        items.append(CandidateOption("wait", "wait_and_observe", {}, "松键并等待可靠新画面").to_dict())
    if "request_review" not in existing_ids:
        items.append(CandidateOption("request_review", "request_review", {}, "报告路线问题").to_dict())
    return items


def _safe_component(value: str, name: str) -> str:
    if (not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value)
            or value.endswith(".") or value.split(".")[0].upper() in {
                "CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                *(f"LPT{i}" for i in range(1, 10)),
            }):
        raise DatasetValidationError(f"{name} must be a safe filename component")
    return value


def _prepare_ingestion(output_dir: Path, session_id: str, episode_id: str) -> Path:
    _safe_component(session_id, "session_id")
    _safe_component(episode_id, "episode_id")
    if (output_dir / "manifest.json").exists():
        raise DatasetValidationError("Cannot ingest into a frozen dataset directory")
    archive = output_dir / f"frame_index.{session_id}.{episode_id}.json"
    if archive.exists():
        raise DatasetValidationError("This session/episode was already ingested; use a new source version")
    return archive


def _write_index(output_dir: Path, archive: Path, payload: dict[str, Any]) -> None:
    text = _json_text(payload) + "\n"
    with archive.open("x", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    # This is a *working* latest-index pointer, not a frozen dataset. Keep every
    # session's immutable index too, rather than losing the previous source record.
    (output_dir / "frame_index.json").write_text(text, encoding="utf-8")


def ingest_image_folder(
    source_dir: Path, output_dir: Path, *, session_id: str, episode_id: str = "episode_001",
    step_ms: int = 500, start_mono_ms: int = 0,
    capture_times_ms: Optional[Mapping[str, int]] = None,
    source_group_id: Optional[str] = None,
) -> dict[str, Any]:
    """Copy decodable images without inventing capture times from their filenames.

    capture_times_ms maps every source filename to its known original monotonic
    timestamp. Without it, nominal_sequence_ms is only a browsing aid; approval
    requires the human to supply genuine timing evidence in the CSV.
    """
    archive = _prepare_ingestion(output_dir, session_id, episode_id)
    if not source_dir.is_dir():
        raise DatasetValidationError(f"Source image directory not found: {source_dir}")
    if type(step_ms) is not int or step_ms <= 0 or type(start_mono_ms) is not int or start_mono_ms < 0:
        raise DatasetValidationError("step_ms must be positive and start_mono_ms non-negative integers")
    image_files = sorted(p for p in source_dir.iterdir()
                         if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    if not image_files:
        raise DatasetValidationError(f"No PNG/JPEG images found in {source_dir}")
    if capture_times_ms is not None:
        if not isinstance(capture_times_ms, Mapping) or set(capture_times_ms) != {p.name for p in image_files}:
            raise DatasetValidationError("capture_times_ms must cover exactly the source image filenames")
        if any(type(value) is not int or value < 0 for value in capture_times_ms.values()):
            raise DatasetValidationError("Capture timestamps must be non-negative integers")
        if len(set(capture_times_ms.values())) != len(capture_times_ms):
            raise DatasetValidationError("Capture timestamps must be distinct within one source episode")
        image_files.sort(key=lambda path: capture_times_ms[path.name])
    group = source_group_id if source_group_id is not None else f"session:{session_id}"
    if not isinstance(group, str) or not group.strip():
        raise DatasetValidationError("source_group_id must be non-empty")
    prepared = []
    for idx, src in enumerate(image_files, start=1):
        fmt, width, height = verify_image_file(src)
        ref = f"images/{session_id}_{episode_id}_{idx:04d}{src.suffix.lower()}"
        dst = resolve_dataset_path(output_dir, ref)
        if dst.exists():
            raise DatasetValidationError(f"Refusing to overwrite an ingested image: {ref}")
        prepared.append((src, ref, dst, fmt, width, height, sha256_file(src)))
    (output_dir / "images").mkdir(parents=True, exist_ok=True)
    entries = []
    for idx, (src, ref, dst, fmt, width, height, source_hash) in enumerate(prepared):
        with src.open("rb") as source, dst.open("xb") as target:
            shutil.copyfileobj(source, target)
        if sha256_file(dst) != source_hash:
            raise DatasetValidationError(f"Source image changed while importing: {src.name}")
        captured = capture_times_ms[src.name] if capture_times_ms is not None else None
        entries.append({
            "frame_ref": ref, "captured_mono_ms": captured, "decision_mono_ms": captured,
            "nominal_sequence_ms": start_mono_ms + idx * step_ms,
            "timestamp_basis": "source_monotonic" if captured is not None else "unknown",
            "source_kind": "image_folder", "source_file": src.name, "source_sha256": source_hash,
            "source_group_id": group, "frame_sha256": source_hash,
            "format": fmt, "width": width, "height": height,
            "session_id": session_id, "episode_id": episode_id,
        })
    payload = {
        "schema_version": "raw_frame_index_v2", "session_id": session_id, "episode_id": episode_id,
        "source_kind": "image_folder", "pts_aligned_to_input": False, "frames": entries,
    }
    _write_index(output_dir, archive, payload)
    return payload


def _timestamp_record(pts_ms: float, offset: Optional[int]) -> dict[str, Any]:
    if not math.isfinite(pts_ms) or pts_ms < 0:
        raise DatasetValidationError("Video decoder did not provide a finite non-negative source PTS")
    captured = math.ceil(pts_ms + (offset or 0))
    if captured < 0:
        raise DatasetValidationError("PTS-to-monotonic mapping produced a negative timestamp")
    return {
        "video_pts_ms": pts_ms, "captured_mono_ms": captured, "decision_mono_ms": captured,
        "pts_to_mono_offset_ms": offset,
        "timestamp_basis": "mapped_video_pts" if offset is not None else "video_pts",
    }


def _write_video_frame(output_dir: Path, ref: str, encoded: bytes) -> tuple[str, int, int]:
    path = resolve_dataset_path(output_dir, ref)
    with path.open("xb") as fh:
        fh.write(encoded)
    return verify_image_file(path)


def extract_frames_from_video(
    video_path: Path, output_dir: Path, *, session_id: str, episode_id: str = "episode_001",
    sample_fps: float = 1.0, max_frames: Optional[int] = None,
    pts_to_mono_offset_ms: Optional[int] = None, source_group_id: Optional[str] = None,
) -> dict[str, Any]:
    """Sample original decoded frames by actual PTS, never by a fabricated FPS clock.

    OpenCV's source POS_MSEC must advance. The ffmpeg fallback uses copyts +
    select + showinfo (not the fps filter, which duplicates/re-times frames).
    Without an explicit clock mapping, numeric sample times are in the *video*
    clock domain and no exact input-event alignment is asserted.
    """
    archive = _prepare_ingestion(output_dir, session_id, episode_id)
    if not video_path.is_file():
        raise DatasetValidationError(f"Video file not found: {video_path}")
    if (isinstance(sample_fps, bool) or not isinstance(sample_fps, (float, int))
            or not math.isfinite(sample_fps) or sample_fps <= 0):
        raise DatasetValidationError("sample_fps must be finite and > 0")
    if max_frames is not None and (type(max_frames) is not int or max_frames <= 0):
        raise DatasetValidationError("max_frames must be a positive integer")
    if pts_to_mono_offset_ms is not None and type(pts_to_mono_offset_ms) is not int:
        raise DatasetValidationError("pts_to_mono_offset_ms must be an integer clock offset")
    source_hash = sha256_file(video_path)
    group = source_group_id if source_group_id is not None else f"video:{source_hash}"
    if not isinstance(group, str) or not group.strip():
        raise DatasetValidationError("source_group_id must be non-empty")
    images_out = output_dir / "images"
    images_out.mkdir(parents=True, exist_ok=True)
    prefix = f"{session_id}_{episode_id}_"
    if any(p.name.startswith(prefix) for p in images_out.iterdir()):
        raise DatasetValidationError("Existing extracted frames would be overwritten; choose a new session/episode")
    entries: list[dict[str, Any]] = []

    def append_entry(ref, pts_ms, source_index=None):
        fmt, width, height = verify_image_file(resolve_dataset_path(output_dir, ref))
        entries.append({
            "frame_ref": ref, **_timestamp_record(pts_ms, pts_to_mono_offset_ms),
            "source_frame_index": source_index, "source_kind": "offline_video",
            "source_file": video_path.name, "source_sha256": source_hash,
            "source_group_id": group, "frame_sha256": sha256_file(resolve_dataset_path(output_dir, ref)),
            "format": fmt, "width": width, "height": height,
            "session_id": session_id, "episode_id": episode_id,
        })

    try:
        import cv2  # type: ignore[import-not-found]
    except ImportError:
        cv2 = None
    if cv2 is not None:
        cap = cv2.VideoCapture(str(video_path))
        previous_pts = None
        next_pts = None
        frame_index = 0
        try:
            if not cap.isOpened():
                raise DatasetValidationError(f"OpenCV failed to open video: {video_path}")
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                pts_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC))
                _timestamp_record(pts_ms, pts_to_mono_offset_ms)
                if previous_pts is not None and pts_ms <= previous_pts:
                    raise DatasetValidationError("Decoder PTS is missing/non-increasing; cannot invent it from FPS")
                previous_pts = pts_ms
                if next_pts is None or pts_ms + 1e-6 >= next_pts:
                    ref = f"images/{prefix}{len(entries) + 1:04d}.jpg"
                    encoded_ok, encoded = cv2.imencode(".jpg", frame)
                    if not encoded_ok:
                        raise DatasetValidationError("OpenCV failed to encode an extracted frame")
                    _write_video_frame(output_dir, ref, encoded.tobytes())
                    append_entry(ref, pts_ms, frame_index)
                    next_pts = pts_ms + 1000.0 / sample_fps
                    if max_frames is not None and len(entries) >= max_frames:
                        break
                frame_index += 1
        finally:
            cap.release()
    elif shutil.which("ffmpeg"):
        # showinfo reports the selected frame's original decoded PTS. -copyts
        # preserves nonzero source starts; -vsync 0 avoids generated duplicates.
        interval = 1.0 / sample_fps
        pattern = str(images_out / f"{prefix}%04d.jpg")
        command = ["ffmpeg", "-hide_banner", "-loglevel", "info", "-n", "-copyts", "-i", str(video_path),
                   "-map", "0:v:0", "-an", "-vf",
                   f"select='isnan(prev_selected_t)+gte(t-prev_selected_t,{interval:.12g})',showinfo",
                   "-vsync", "0", *(["-frames:v", str(max_frames)] if max_frames is not None else []), pattern]
        try:
            result = subprocess.run(command, check=True, capture_output=True, text=True, encoding="utf-8", errors="replace")
        except subprocess.CalledProcessError as exc:
            raise DatasetValidationError("ffmpeg failed to decode video (no source-clock substitution attempted)") from exc
        pts_values = [float(value) * 1000.0 for value in re.findall(
            r"\bn:\s*\d+\s+pts:\s*-?\d+\s+pts_time:([-+\d.eE]+)", result.stderr)]
        frames = [p for p in images_out.iterdir() if p.name.startswith(prefix) and p.suffix == ".jpg"]
        if any(not path.stem[len(prefix):].isdigit() for path in frames):
            raise DatasetValidationError("Unexpected filename in ffmpeg frame output")
        # %04d is a minimum width: lexicographic sorting corrupts PTS pairing after 9999.
        frames.sort(key=lambda path: int(path.stem[len(prefix):]))
        sequence = [int(path.stem[len(prefix):]) for path in frames]
        if sequence and sequence != list(range(sequence[0], sequence[0] + len(sequence))):
            raise DatasetValidationError("ffmpeg frame sequence is incomplete or ambiguous")
        if max_frames is not None:
            # ffmpeg may log one look-ahead frame that the output limiter does not write.
            pts_values = pts_values[:max_frames]
        if len(pts_values) != len(frames):
            raise DatasetValidationError("ffmpeg did not supply one auditable original PTS per written frame")
        for index, (path, pts) in enumerate(zip(frames, pts_values)):
            if index and pts <= pts_values[index - 1]:
                raise DatasetValidationError("Non-increasing original ffmpeg PTS")
            append_entry(f"images/{path.name}", pts)
    else:
        raise DatasetValidationError("Video extraction requires existing OpenCV or ffmpeg; no dependencies were installed")
    if not entries:
        raise DatasetValidationError("Video contained no decodable timestamped frames")
    if sha256_file(video_path) != source_hash:
        raise DatasetValidationError("Source video changed while extracting frames")
    payload = {
        "schema_version": "raw_frame_index_v2", "session_id": session_id, "episode_id": episode_id,
        "source_kind": "offline_video", "source_video": video_path.name, "source_sha256": source_hash,
        "sample_fps": sample_fps, "pts_aligned_to_input": pts_to_mono_offset_ms is not None,
        "pts_to_mono_offset_ms": pts_to_mono_offset_ms, "frames": entries,
    }
    _write_index(output_dir, archive, payload)
    return payload


class DecisionRecorder:
    """Opt-in local review of pre-input snapshots. Choices are left for a human."""

    def __init__(self, root: Path, session_id: str, task: str):
        self.directory = root / _safe_component(session_id, "session_id")
        self.directory.mkdir(parents=True, exist_ok=False)
        self.session_id = session_id
        self.group = "task:" + task
        self.csv = self.directory / "pending.csv"
        with self.csv.open("x", encoding="utf-8-sig", newline="") as stream:
            csv.DictWriter(stream, fieldnames=ANNOTATION_CSV_COLUMNS).writeheader()

    def append(self, image, captured_ms, snapshot, inputs):
        if snapshot.session_id != self.session_id or captured_ms > snapshot.created_mono_ms:
            raise DatasetValidationError("Decision provenance mismatch")
        key = _safe_component(snapshot.candidate_set_id, "candidate_set_id")
        path = self.directory / (key + ".jpg")
        with path.open("xb") as stream:
            stream.write(image)
        digest = hashlib.sha256(image).hexdigest()
        row = dict(
            id="decision_" + key, session_id=self.session_id, episode_id="window",
            frame_ref=path.name, captured_mono_ms=captured_ms, decision_mono_ms=snapshot.created_mono_ms,
            timestamp_basis="source_monotonic", source_kind="image_folder", source_file=path.name,
            source_group_id=self.group, source_sha256=digest, frame_sha256=digest,
            goal=inputs["goal"], candidate_set_id=key, scene_id=inputs["scene_id"],
            candidates_json=_json_text([o.to_dict() for o in snapshot.options]),
            candidate_source="runtime_snapshot", candidate_review_status="pending",
            label_source="human_review", review_status="pending",
            unknown_fields_json=_json_text(inputs["unknown_fields"]),
            visible_state_json=_json_text(inputs["visible_state"]),
        )
        with self.csv.open("a", encoding="utf-8", newline="") as stream:
            csv.DictWriter(stream, fieldnames=ANNOTATION_CSV_COLUMNS).writerow(row)


def generate_annotation_csv(
    frame_index_path: Path, csv_out_path: Path, *, scene_config_path: Optional[Path] = None,
    default_goal: str = "到达目标平台并站稳", id_prefix: str = "s", start_index: int = 1,
) -> int:
    """Generate *pending* template rows; never overwrite an existing human review."""
    index = _read_json(frame_index_path)
    if not isinstance(index, dict) or index.get("schema_version") != "raw_frame_index_v2":
        raise DatasetValidationError("Re-ingest sources with the provenance-aware frame-index format")
    frames = index.get("frames")
    if not isinstance(frames, list) or not frames:
        raise DatasetValidationError("frame_index.json contains no frames")
    if type(start_index) is not int or start_index <= 0 or not isinstance(default_goal, str) or not default_goal.strip():
        raise DatasetValidationError("A non-empty goal and positive start_index are required")
    _safe_component(id_prefix, "id_prefix")
    demo = index.get("demonstration") if scene_config_path is None else None
    candidates = demo["candidates"] if demo else _load_candidates_from_scene(scene_config_path)
    candidates_json = _json_text(candidates)
    rows = []
    for offset, frame in enumerate(frames):
        if not isinstance(frame, dict):
            raise DatasetValidationError("Invalid frame index entry")
        path = resolve_dataset_path(frame_index_path.parent, frame.get("frame_ref"))
        verify_image_file(path)
        if sha256_file(path) != frame.get("frame_sha256"):
            raise DatasetValidationError("Frame changed since source ingestion")
        number = start_index + offset
        row = {key: frame.get(key, "") for key in ANNOTATION_CSV_COLUMNS}
        row.update({
            "id": f"{id_prefix}{number:04d}", "goal": default_goal,
            "candidate_set_id": f"cs_{frame['session_id']}_{frame['episode_id']}_{number:04d}",
            "candidates_json": candidates_json, "candidate_source": "scene_template" if scene_config_path else "generic_template",
            "candidate_review_status": "pending", "choice": "", "label_source": "human_review",
            "review_status": "pending", "is_risk_or_sensitive": "", "notes": "",
            "scene_id": "", "unknown_fields_json": "[]", "visible_state_json": "{}",
        })
        if demo:
            # Timing and overlaps belong to the human review, never to the model prompt.
            proposal = frame["demonstration"]
            row.update(candidate_source="key_preset_template", scene_id=demo["scene_id"],
                       choice=proposal["suggestion"], notes="示范 " + _json_text(proposal["actions"]))
        rows.append(row)
    if csv_out_path.exists():
        raise DatasetValidationError("Annotation CSV already exists; refusing to erase human review")
    csv_out_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_out_path.open("x", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(ANNOTATION_CSV_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def _csv_int(value: str, field: str) -> int:
    if not re.fullmatch(r"\d+", value.strip()):
        raise DatasetValidationError(f"{field} requires a known non-negative integer timestamp")
    return int(value)


def _hash_value(value: str, field: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise DatasetValidationError(f"{field} must be a source SHA256 digest")
    return value


def import_annotations_csv(
    csv_paths: Sequence[Path], output_jsonl_path: Path, *, approved_only: bool = True,
) -> dict[str, Any]:
    """Import labels bound to independently approved candidates and source evidence.

    Risk rows are excluded; unknown safety/timing is not silently called safe.
    A paired provenance sidecar binds the reviewed answer, input snapshot and image
    hash, and survives JSONL loading, deduplication and freezing.
    """
    if not csv_paths:
        raise DatasetValidationError("At least one CSV path is required")
    provenance: dict[str, Any] = {}
    samples: list[SkillChoiceSample] = []
    skipped_unapproved = excluded_risk_or_sensitive = 0
    for csv_path in csv_paths:
        if not csv_path.is_file():
            raise DatasetValidationError(f"Annotation CSV not found: {csv_path}")
        csv_hash = sha256_file(csv_path)
        with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            headers = reader.fieldnames or []
            missing = (set(ANNOTATION_CSV_COLUMNS) - _OPTIONAL_STATE_CSV_COLUMNS) - set(headers)
            if missing or len(headers) != len(set(headers)):
                raise DatasetValidationError(f"Invalid annotation CSV headers; missing={sorted(missing)}")
            for row_number, row in enumerate(reader, start=2):
                try:
                    if None in row or any(value is None for value in row.values()):
                        raise DatasetValidationError("Malformed CSV row width")
                    row = {key: value.strip() for key, value in row.items()}
                    risk = row["is_risk_or_sensitive"].lower()
                    if risk in ("true", "1", "yes", "y"):
                        excluded_risk_or_sensitive += 1
                        continue
                    if risk not in ("", "false", "0", "no", "n"):
                        raise DatasetValidationError("Unrecognized is_risk_or_sensitive value")
                    status = row["review_status"].lower()
                    if status not in {value.value for value in ReviewStatus}:
                        raise DatasetValidationError("Unknown review_status")
                    if approved_only and status != "approved":
                        skipped_unapproved += 1
                        continue
                    if risk == "":
                        raise DatasetValidationError("Risk/sensitive status requires explicit human clearance")
                    candidate_status = row["candidate_review_status"].lower()
                    if candidate_status not in {value.value for value in ReviewStatus}:
                        raise DatasetValidationError("Unknown candidate_review_status")
                    if status == "approved" and (candidate_status != "approved" or row["label_source"] != "human_review"):
                        raise DatasetValidationError("Approved labels require human_review and separately approved candidates")
                    if not row["candidate_source"]:
                        raise DatasetValidationError("Candidate source must be recorded")
                    captured = _csv_int(row["captured_mono_ms"], "captured_mono_ms")
                    decision = _csv_int(row["decision_mono_ms"], "decision_mono_ms")
                    if captured > decision:
                        raise DatasetValidationError("Input frame is later than its decision point")
                    basis = row["timestamp_basis"]
                    if basis not in ("source_monotonic", "video_pts", "mapped_video_pts"):
                        raise DatasetValidationError("Unknown/synthetic timestamps cannot approve a sample")
                    source_kind = row["source_kind"]
                    if source_kind not in ("image_folder", "offline_video"):
                        raise DatasetValidationError("Unknown original source kind")
                    record = {key: row[key] for key in (
                        "source_kind", "source_file", "source_group_id", "source_sha256", "frame_sha256", "candidate_source",
                    )}
                    _hash_value(record["source_sha256"], "source_sha256")
                    _hash_value(record["frame_sha256"], "frame_sha256")
                    if not record["source_group_id"] or not record["source_file"]:
                        raise DatasetValidationError("Original source identity and group must be preserved")
                    if source_kind == "offline_video":
                        pts = float(row["video_pts_ms"])
                        offset = None
                        if basis == "mapped_video_pts":
                            if not re.fullmatch(r"-?\d+", row["pts_to_mono_offset_ms"]):
                                raise DatasetValidationError("Mapped video PTS requires its integer clock offset")
                            offset = int(row["pts_to_mono_offset_ms"])
                        elif basis != "video_pts" or row["pts_to_mono_offset_ms"]:
                            raise DatasetValidationError("Video clock domain and mapping are inconsistent")
                        computed = _timestamp_record(pts, offset)
                        if computed["captured_mono_ms"] != captured:
                            raise DatasetValidationError("Capture time does not match original video PTS/mapping")
                        record.update({"video_pts_ms": pts, "pts_to_mono_offset_ms": offset})
                    elif basis != "source_monotonic":
                        raise DatasetValidationError("Screenshots require their original capture timestamps")
                    sample = SkillChoiceSample.from_dict({
                        "schema_version": "skill_choice_v1", "id": row["id"], "session_id": row["session_id"],
                        "episode_id": row["episode_id"], "frame_ref": row["frame_ref"],
                        "captured_mono_ms": captured, "goal": row["goal"],
                        "candidate_set_id": row["candidate_set_id"], "candidates": strict_json_loads(row["candidates_json"]),
                        "label": {"choice": row["choice"]}, "label_source": row["label_source"], "review_status": status,
                        "scene_id": row.get("scene_id") or None,
                        "unknown_fields": strict_json_loads(row.get("unknown_fields_json") or "[]"),
                        "visible_state": strict_json_loads(row.get("visible_state_json") or "{}"),
                    })
                    _validate_sample(sample)
                    # Resolve without opening anything, rejecting absolute/traversal references early.
                    resolve_dataset_path(output_jsonl_path.parent, sample.frame_ref)
                    if sample.id in provenance:
                        raise DatasetValidationError(f"Duplicate sample id across annotation CSVs: {sample.id!r}")
                    record.update({
                        "captured_mono_ms": captured, "decision_mono_ms": decision, "timestamp_basis": basis,
                        "candidate_review_status": candidate_status, "is_risk_or_sensitive": False,
                        "reviewed_sample_sha256": hashlib.sha256(_json_text(sample.to_dict()).encode("utf-8")).hexdigest(),
                        "annotation_csv_sha256": csv_hash, "annotation_row_number": row_number,
                    })
                    provenance[sample.id] = record
                    samples.append(sample)
                except (ValueError, TypeError, KeyError) as exc:
                    raise DatasetValidationError(f"{csv_path.name} row {row_number}: {exc}") from exc
        if sha256_file(csv_path) != csv_hash:
            raise DatasetValidationError("Annotation CSV changed during import; no dataset was published")
    _validate_provenance(samples, provenance)
    sidecar = _provenance_path(output_jsonl_path)
    if output_jsonl_path.exists() or sidecar.exists():
        raise DatasetValidationError("Imported dataset/provenance already exists; use a new version")
    output_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    # Write evidence first, samples last. An interrupted pair fails closed on the next import/load.
    with sidecar.open("x", encoding="utf-8", newline="\n") as fh:
        fh.write(_json_text({"schema_version": "source_provenance_v1", "samples": provenance}) + "\n")
    with output_jsonl_path.open("x", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(_json_text(s.to_dict()) for s in samples) + ("\n" if samples else ""))
    return {"imported_samples": len(samples), "skipped_unapproved": skipped_unapproved,
            "excluded_risk_or_sensitive": excluded_risk_or_sensitive, "output_jsonl": str(output_jsonl_path),
            "source_provenance": str(sidecar)}
