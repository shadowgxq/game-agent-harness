"""Data ingestion & spreadsheet-friendly CSV annotation tools for skill_choice_v1.

Lets the user collect raw videos or screenshots, generate a pre-filled Excel/WPS CSV,
review choices, and import clean skill_choice_v1 JSONL with zero glue scripting.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil
import subprocess
from typing import Any, Optional, Sequence

from game_agent_harness.contracts import (
    CandidateOption,
    LabelSource,
    ReviewStatus,
    SkillChoiceSample,
)
from game_agent_harness.dataset import DatasetValidationError, verify_image_file
from game_agent_harness.perception import load_scene_spec_yaml

ANNOTATION_CSV_COLUMNS = (
    "id",
    "session_id",
    "episode_id",
    "frame_ref",
    "captured_mono_ms",
    "goal",
    "candidate_set_id",
    "candidates_json",
    "choice",
    "label_source",
    "review_status",
    "is_risk_or_sensitive",
    "notes",
)


def _default_generic_candidates() -> list[dict[str, Any]]:
    return [
        CandidateOption("move_right", "move_short", {"key": "right"}, "短按右键向右移动").to_dict(),
        CandidateOption("move_left", "move_short", {"key": "left"}, "短按左键向左移动").to_dict(),
        CandidateOption("jump", "jump_short", {"key": "space"}, "短按空格跳跃").to_dict(),
        CandidateOption("wait", "wait_and_observe", {}, "松键并等待可靠新画面").to_dict(),
        CandidateOption("ask", "request_review", {}, "请求复查当前路线").to_dict(),
    ]


def _load_candidates_from_scene(scene_config_path: Optional[Path]) -> list[dict[str, Any]]:
    if scene_config_path is None:
        return _default_generic_candidates()
    spec = load_scene_spec_yaml(scene_config_path)
    items: list[dict[str, Any]] = []
    if spec.default_skills:
        items.extend(opt.to_dict() for opt in spec.default_skills)
    elif spec.edges:
        for idx, edge in enumerate(spec.edges[:6]):
            items.append(
                CandidateOption(
                    id=chr(ord("a") + idx),
                    skill=edge.skill,
                    args={"edge_id": edge.edge_id, "key": edge.key},
                    description=edge.description,
                ).to_dict()
            )
    else:
        return _default_generic_candidates()

    existing_ids = {item["id"] for item in items}
    if "wait" not in existing_ids:
        items.append(CandidateOption("wait", "wait_and_observe", {}, "松键并等待可靠新画面").to_dict())
    if "ask" not in existing_ids:
        items.append(CandidateOption("ask", "request_review", {}, "请求复查当前路线").to_dict())
    return items


def ingest_image_folder(
    source_dir: Path,
    output_dir: Path,
    *,
    session_id: str,
    episode_id: str = "episode_001",
    step_ms: int = 500,
    start_mono_ms: int = 0,
) -> dict[str, Any]:
    """Copy verified PNG/JPEG screenshots into a raw session directory and write frame_index.json."""
    if not source_dir.is_dir():
        raise DatasetValidationError(f"Source image directory not found: {source_dir}")
    image_files = sorted(
        p for p in source_dir.iterdir()
        if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg")
    )
    if not image_files:
        raise DatasetValidationError(f"No PNG/JPEG images found in {source_dir}")

    images_out = output_dir / "images"
    images_out.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []
    for idx, src in enumerate(image_files, start=1):
        fmt, width, height = verify_image_file(src)
        dst_name = f"{session_id}_{episode_id}_{idx:04d}{src.suffix.lower()}"
        dst = images_out / dst_name
        shutil.copy2(src, dst)
        entries.append(
            {
                "frame_ref": f"images/{dst_name}",
                "captured_mono_ms": start_mono_ms + (idx - 1) * step_ms,
                "source_file": src.name,
                "format": fmt,
                "width": width,
                "height": height,
                "session_id": session_id,
                "episode_id": episode_id,
            }
        )

    index_payload = {
        "session_id": session_id,
        "episode_id": episode_id,
        "source_kind": "image_folder",
        "pts_aligned_to_input": False,
        "frames": entries,
    }
    index_path = output_dir / "frame_index.json"
    index_path.write_text(json.dumps(index_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return index_payload


def extract_frames_from_video(
    video_path: Path,
    output_dir: Path,
    *,
    session_id: str,
    episode_id: str = "episode_001",
    sample_fps: float = 1.0,
    max_frames: Optional[int] = None,
) -> dict[str, Any]:
    """Extract decision-candidate frames from a lawful offline video with real PTS timestamps.

    Uses OpenCV (cv2.VideoCapture) when installed, or falls back to ffmpeg CLI.
    """
    if not video_path.is_file():
        raise DatasetValidationError(f"Video file not found: {video_path}")
    if sample_fps <= 0:
        raise DatasetValidationError("sample_fps must be > 0")

    images_out = output_dir / "images"
    images_out.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []

    try:
        import cv2  # type: ignore[import-not-found]
    except ImportError:
        cv2 = None

    if cv2 is not None:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise DatasetValidationError(f"OpenCV failed to open video: {video_path}")
        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        stride = max(1, int(round(native_fps / sample_fps)))
        frame_idx = 0
        saved = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_idx % stride == 0:
                    pts_ms = int(round(cap.get(cv2.CAP_PROP_POS_MSEC)))
                    saved += 1
                    dst_name = f"{session_id}_{episode_id}_{saved:04d}.jpg"
                    dst_path = images_out / dst_name
                    cv2.imwrite(str(dst_path), frame)
                    h, w = frame.shape[:2]
                    entries.append(
                        {
                            "frame_ref": f"images/{dst_name}",
                            "captured_mono_ms": max(0, pts_ms),
                            "video_pts_ms": max(0, pts_ms),
                            "width": int(w),
                            "height": int(h),
                            "session_id": session_id,
                            "episode_id": episode_id,
                        }
                    )
                    if max_frames is not None and saved >= max_frames:
                        break
                frame_idx += 1
        finally:
            cap.release()
    elif shutil.which("ffmpeg"):
        pattern = str(images_out / f"{session_id}_{episode_id}_%04d.jpg")
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-vf",
            f"fps={sample_fps}",
            *(["-vframes", str(max_frames)] if max_frames is not None else []),
            pattern,
        ]
        subprocess.run(cmd, check=True)
        step_ms = int(round(1000.0 / sample_fps))
        for idx, img_path in enumerate(sorted(images_out.glob(f"{session_id}_{episode_id}_*.jpg")), start=1):
            fmt, w, h = verify_image_file(img_path)
            entries.append(
                {
                    "frame_ref": f"images/{img_path.name}",
                    "captured_mono_ms": (idx - 1) * step_ms,
                    "video_pts_ms": (idx - 1) * step_ms,
                    "format": fmt,
                    "width": w,
                    "height": h,
                    "session_id": session_id,
                    "episode_id": episode_id,
                }
            )
    else:
        raise DatasetValidationError(
            "Video extraction requires either opencv-python (cv2) or ffmpeg in PATH. "
            "Alternatively, extract screenshots and use `dataset ingest-images`."
        )

    index_payload = {
        "session_id": session_id,
        "episode_id": episode_id,
        "source_kind": "offline_video",
        "source_video": video_path.name,
        "sample_fps": sample_fps,
        "pts_aligned_to_input": False,
        "frames": entries,
    }
    index_path = output_dir / "frame_index.json"
    index_path.write_text(json.dumps(index_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return index_payload


def generate_annotation_csv(
    frame_index_path: Path,
    csv_out_path: Path,
    *,
    scene_config_path: Optional[Path] = None,
    default_goal: str = "到达目标平台并站稳",
    id_prefix: str = "s",
    start_index: int = 1,
) -> int:
    """Create a UTF-8 BOM CSV ready to open in Excel/WPS/Numbers for human review."""
    if not frame_index_path.is_file():
        raise DatasetValidationError(f"frame_index.json not found: {frame_index_path}")
    index = json.loads(frame_index_path.read_text(encoding="utf-8"))
    frames = index.get("frames", [])
    if not frames:
        raise DatasetValidationError("frame_index.json contains no frames")

    candidates = _load_candidates_from_scene(scene_config_path)
    candidates_json = json.dumps(candidates, ensure_ascii=False, separators=(",", ":"))

    csv_out_path.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig ensures Excel on Windows displays Chinese characters cleanly without mojibake.
    with csv_out_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(ANNOTATION_CSV_COLUMNS))
        writer.writeheader()
        for offset, fr in enumerate(frames):
            num = start_index + offset
            writer.writerow(
                {
                    "id": f"{id_prefix}{num:04d}",
                    "session_id": fr["session_id"],
                    "episode_id": fr["episode_id"],
                    "frame_ref": fr["frame_ref"],
                    "captured_mono_ms": fr["captured_mono_ms"],
                    "goal": default_goal,
                    "candidate_set_id": f"cs_{fr['session_id']}_{num:04d}",
                    "candidates_json": candidates_json,
                    "choice": "",
                    "label_source": LabelSource.HUMAN_REVIEW.value,
                    "review_status": ReviewStatus.PENDING.value,
                    "is_risk_or_sensitive": "false",
                    "notes": "",
                }
            )
    return len(frames)


def import_annotations_csv(
    csv_paths: Sequence[Path],
    output_jsonl_path: Path,
    *,
    approved_only: bool = True,
) -> dict[str, Any]:
    """Import one or more reviewed annotation CSV files into validated skill_choice_v1 JSONL.

    Automatically isolates/excludes rows marked is_risk_or_sensitive=true and skips
    pending/rejected rows when approved_only=True.
    """
    if not csv_paths:
        raise DatasetValidationError("At least one CSV path is required")

    samples: list[SkillChoiceSample] = []
    skipped_unapproved = 0
    excluded_risk_or_sensitive = 0

    for csv_path in csv_paths:
        if not csv_path.is_file():
            raise DatasetValidationError(f"Annotation CSV not found: {csv_path}")
        with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            for row_num, row in enumerate(reader, start=2):
                is_risk = str(row.get("is_risk_or_sensitive", "")).strip().lower() in ("true", "1", "yes", "y")
                if is_risk:
                    excluded_risk_or_sensitive += 1
                    continue

                status = str(row.get("review_status", "")).strip().lower()
                if approved_only and status != ReviewStatus.APPROVED.value:
                    skipped_unapproved += 1
                    continue

                choice_val = str(row.get("choice", "")).strip()
                if not choice_val:
                    raise DatasetValidationError(
                        f"{csv_path.name} row {row_num}: approved sample missing 'choice'"
                    )

                try:
                    raw_candidates = json.loads(row["candidates_json"])
                except Exception as exc:
                    raise DatasetValidationError(
                        f"{csv_path.name} row {row_num}: invalid candidates_json: {exc}"
                    ) from exc

                sample_dict = {
                    "schema_version": "skill_choice_v1",
                    "id": str(row["id"]).strip(),
                    "session_id": str(row["session_id"]).strip(),
                    "episode_id": str(row["episode_id"]).strip(),
                    "frame_ref": str(row["frame_ref"]).strip(),
                    "captured_mono_ms": int(str(row["captured_mono_ms"]).strip()),
                    "goal": str(row["goal"]).strip(),
                    "candidate_set_id": str(row["candidate_set_id"]).strip(),
                    "candidates": raw_candidates,
                    "label": {"choice": choice_val},
                    "label_source": str(row.get("label_source", "human_review")).strip(),
                    "review_status": status,
                }
                samples.append(SkillChoiceSample.from_dict(sample_dict))

    output_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    output_jsonl_path.write_text(
        "\n".join(json.dumps(s.to_dict(), ensure_ascii=False, sort_keys=True) for s in samples)
        + ("\n" if samples else ""),
        encoding="utf-8",
    )
    return {
        "imported_samples": len(samples),
        "skipped_unapproved": skipped_unapproved,
        "excluded_risk_or_sensitive": excluded_risk_or_sensitive,
        "output_jsonl": str(output_jsonl_path),
    }
