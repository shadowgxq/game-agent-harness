"""V3.0 skill_choice_v1 dataset validation, session-grouped splitting, freezing, and serialization."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import struct
from typing import Any, Mapping, Optional, Sequence

from game_agent_harness.contracts import (
    LabelSource,
    ReviewStatus,
    SkillChoiceSample,
)


class DatasetValidationError(ValueError):
    """Raised when skill_choice_v1 dataset validation or split invariants fail."""


@dataclass(frozen=True)
class DatasetAuditReport:
    """Summary of dataset integrity and coverage checks."""

    total_samples: int
    unique_sessions: int
    multichoice_count: int
    passive_label_count: int
    duplicate_sample_ids: tuple[str, ...]
    image_hashes: dict[str, str]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_image_file(path: Path) -> tuple[str, int, int]:
    """Verify an image file exists and has a valid PNG or JPEG header and positive dimensions."""
    if not path.is_file():
        raise DatasetValidationError(f"Image file not found: {path}")
    data = path.read_bytes()
    if len(data) < 24:
        raise DatasetValidationError(f"Image file too small / corrupted: {path}")

    # PNG signature + IHDR chunk
    if data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR":
        width, height = struct.unpack(">II", data[16:24])
        if width > 0 and height > 0:
            return "png", int(width), int(height)
        raise DatasetValidationError(f"Invalid PNG dimensions in {path}")

    # JPEG SOI marker + SOF scan
    if data[:2] == b"\xff\xd8":
        i = 2
        n = len(data)
        while i + 4 < n:
            if data[i] != 0xFF:
                break
            marker = data[i + 1]
            i += 2
            if marker in (0xD8, 0xD9):
                continue
            if i + 2 > n:
                break
            seg_len = struct.unpack(">H", data[i : i + 2])[0]
            if seg_len < 2 or i + seg_len > n:
                break
            if marker in (0xC0, 0xC1, 0xC2) and seg_len >= 7:
                height, width = struct.unpack(">HH", data[i + 3 : i + 7])
                if width > 0 and height > 0:
                    return "jpeg", int(width), int(height)
            i += seg_len
        raise DatasetValidationError(f"Could not parse JPEG dimensions in {path}")

    raise DatasetValidationError(f"Unsupported or unreadable image format: {path}")


def load_samples_jsonl(jsonl_path: Path) -> list[SkillChoiceSample]:
    """Load and contract-validate skill_choice_v1 samples from a JSONL file."""
    if not jsonl_path.is_file():
        raise DatasetValidationError(f"JSONL file not found: {jsonl_path}")
    samples: list[SkillChoiceSample] = []
    for line_no, raw_line in enumerate(jsonl_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetValidationError(f"Invalid JSON at line {line_no}: {exc}") from exc
        samples.append(SkillChoiceSample.from_dict(obj))
    return samples


def _dedup_signature(sample: SkillChoiceSample, image_hash: str) -> str:
    cand_sig = [(c.id, c.skill, c.args) for c in sample.candidates]
    payload = json.dumps(
        [image_hash, sample.goal, cand_sig],
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def validate_dataset(
    samples: Sequence[SkillChoiceSample],
    *,
    root_dir: Path,
    approved_only: bool = True,
    require_human_review: bool = True,
) -> DatasetAuditReport:
    """Validate sample ID uniqueness, image decodability, review status, and duplicates."""
    if not samples:
        raise DatasetValidationError("Dataset must contain at least one sample")

    seen_ids: set[str] = set()
    seen_sigs: set[str] = set()
    duplicate_ids: list[str] = []
    sessions: set[str] = set()
    image_hashes: dict[str, str] = {}
    multichoice_count = 0
    passive_label_count = 0
    passive_skills = {"wait_and_observe", "request_review", "stop"}

    for sample in samples:
        if sample.id in seen_ids:
            raise DatasetValidationError(f"Duplicate sample id: {sample.id!r}")
        seen_ids.add(sample.id)

        if approved_only and sample.review_status != ReviewStatus.APPROVED:
            raise DatasetValidationError(
                f"Sample {sample.id!r} is not approved (status={sample.review_status.value})"
            )
        if require_human_review and sample.label_source != LabelSource.HUMAN_REVIEW:
            raise DatasetValidationError(
                f"Sample {sample.id!r} label_source must be human_review, got {sample.label_source.value}"
            )

        img_path = root_dir / sample.frame_ref
        verify_image_file(img_path)
        img_hash = image_hashes.get(sample.frame_ref)
        if img_hash is None:
            img_hash = sha256_file(img_path)
            image_hashes[sample.frame_ref] = img_hash

        sig = _dedup_signature(sample, img_hash)
        if sig in seen_sigs:
            duplicate_ids.append(sample.id)
        else:
            seen_sigs.add(sig)

        sessions.add(sample.session_id)
        if sample.is_multichoice():
            multichoice_count += 1
        chosen = next(c for c in sample.candidates if c.id == sample.choice)
        if chosen.skill in passive_skills:
            passive_label_count += 1

    return DatasetAuditReport(
        total_samples=len(samples),
        unique_sessions=len(sessions),
        multichoice_count=multichoice_count,
        passive_label_count=passive_label_count,
        duplicate_sample_ids=tuple(duplicate_ids),
        image_hashes=image_hashes,
    )


def deduplicate_samples(
    samples: Sequence[SkillChoiceSample],
    *,
    root_dir: Path,
) -> tuple[list[SkillChoiceSample], list[str]]:
    """Remove exact duplicates by (image_sha256, goal, candidate_signature), preserving order."""
    kept: list[SkillChoiceSample] = []
    removed_ids: list[str] = []
    seen_sigs: set[str] = set()
    hash_cache: dict[str, str] = {}

    for sample in samples:
        img_hash = hash_cache.get(sample.frame_ref)
        if img_hash is None:
            img_path = root_dir / sample.frame_ref
            verify_image_file(img_path)
            img_hash = sha256_file(img_path)
            hash_cache[sample.frame_ref] = img_hash
        sig = _dedup_signature(sample, img_hash)
        if sig in seen_sigs:
            removed_ids.append(sample.id)
        else:
            seen_sigs.add(sig)
            kept.append(sample)

    return kept, removed_ids


def group_split_by_session(
    samples: Sequence[SkillChoiceSample],
    *,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 37,
) -> dict[str, list[str]]:
    """Split sample IDs into train/validation/test strictly grouped by session_id.

    Never splits a single session_id across multiple partitions.
    """
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise DatasetValidationError("Split ratios must sum to 1.0")

    by_session: dict[str, list[SkillChoiceSample]] = defaultdict(list)
    for sample in samples:
        by_session[sample.session_id].append(sample)

    session_ids = sorted(by_session.keys())
    if len(session_ids) < 3:
        raise DatasetValidationError(
            f"Need at least 3 distinct session_ids for train/validation/test split, got {len(session_ids)}"
        )

    rng = random.Random(seed)
    rng.shuffle(session_ids)

    total = len(samples)
    targets = {
        "train": total * train_ratio,
        "validation": total * val_ratio,
        "test": total * test_ratio,
    }
    split_sessions: dict[str, list[str]] = {"train": [], "validation": [], "test": []}
    split_counts: dict[str, int] = {"train": 0, "validation": 0, "test": 0}

    # Ensure each split receives at least one session first (assign smallest sessions to val/test).
    ordered_by_size = sorted(session_ids, key=lambda sid: (len(by_session[sid]), session_ids.index(sid)))
    seed_test = ordered_by_size[0]
    seed_val = ordered_by_size[1]
    remaining = [sid for sid in session_ids if sid not in (seed_test, seed_val)]

    split_sessions["test"].append(seed_test)
    split_counts["test"] += len(by_session[seed_test])
    split_sessions["validation"].append(seed_val)
    split_counts["validation"] += len(by_session[seed_val])

    # Assign remaining sessions greedily to whichever split has largest relative deficit.
    for sid in remaining:
        size = len(by_session[sid])
        best_split = max(
            ("train", "validation", "test"),
            key=lambda name: (targets[name] - split_counts[name]) / max(targets[name], 1.0),
        )
        split_sessions[best_split].append(sid)
        split_counts[best_split] += size

    result: dict[str, list[str]] = {"train": [], "validation": [], "test": []}
    for split_name, sids in split_sessions.items():
        for sid in sorted(sids):
            result[split_name].extend(s.id for s in by_session[sid])

    assert_zero_session_leakage(samples, result)
    return result


def assert_zero_session_leakage(
    samples: Sequence[SkillChoiceSample],
    splits: Mapping[str, Sequence[str]],
) -> None:
    """Verify no session_id appears in more than one split."""
    id_to_session = {s.id: s.session_id for s in samples}
    seen_sessions: dict[str, str] = {}
    for split_name, sample_ids in splits.items():
        for sid in sample_ids:
            sess = id_to_session[sid]
            prev = seen_sessions.get(sess)
            if prev is not None and prev != split_name:
                raise DatasetValidationError(
                    f"Session leakage detected: session_id={sess!r} appears in both {prev!r} and {split_name!r}"
                )
            seen_sessions[sess] = split_name


def freeze_dataset_bundle(
    samples: Sequence[SkillChoiceSample],
    *,
    root_dir: Path,
    output_dir: Path,
    seed: int = 37,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    metadata: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Validate, split by session, and write frozen samples.jsonl, splits.json, and manifest.json."""
    audit = validate_dataset(samples, root_dir=root_dir, approved_only=True, require_human_review=True)
    if audit.duplicate_sample_ids:
        raise DatasetValidationError(
            f"Duplicate samples must be removed before freezing: {audit.duplicate_sample_ids}"
        )

    splits = group_split_by_session(
        samples,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    samples_path = output_dir / "samples.jsonl"
    splits_path = output_dir / "splits.json"
    manifest_path = output_dir / "manifest.json"

    samples_lines = [
        json.dumps(s.to_dict(), ensure_ascii=False, sort_keys=True) for s in samples
    ]
    samples_path.write_text("\n".join(samples_lines) + "\n", encoding="utf-8")

    splits_payload = {
        "group_by": "session_id",
        "seed": seed,
        "frozen_test": True,
        "splits": splits,
    }
    splits_path.write_text(
        json.dumps(splits_payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    manifest = {
        "schema_version": "skill_choice_v1",
        "total_samples": audit.total_samples,
        "unique_sessions": audit.unique_sessions,
        "multichoice_count": audit.multichoice_count,
        "passive_label_count": audit.passive_label_count,
        "split_counts": {k: len(v) for k, v in splits.items()},
        "split_seed": seed,
        "hashes": {
            "samples.jsonl": sha256_file(samples_path),
            "splits.json": sha256_file(splits_path),
            "images": dict(sorted(audit.image_hashes.items())),
        },
        "metadata": dict(metadata or {}),
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def serialize_skill_choice_prompt(sample: SkillChoiceSample) -> str:
    """Canonical text prompt shared across offline eval, inference, and SFT export."""
    lines = [
        f"Goal: {sample.goal}",
        f"CandidateSet: {sample.candidate_set_id}",
        "Candidates:",
    ]
    for opt in sample.candidates:
        args_str = json.dumps(opt.args, ensure_ascii=False, sort_keys=True)
        lines.append(f"- {opt.id} | skill={opt.skill} | args={args_str} | {opt.description}")
    lines.append('Respond with strict JSON only: {"choice":"<candidate_id>"}')
    return "\n".join(lines)


def to_vision_sft_record(sample: SkillChoiceSample, *, root_dir: Path) -> dict[str, Any]:
    """Export one sample to the logical TRL vision SFT conversation structure."""
    img_path = str((root_dir / sample.frame_ref).resolve())
    return {
        "id": sample.id,
        "session_id": sample.session_id,
        "image_path": img_path,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": serialize_skill_choice_prompt(sample)},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps({"choice": sample.choice}, ensure_ascii=False, separators=(",", ":")),
                    }
                ],
            },
        ],
    }
