"""Validation, source-grouped splitting and immutable skill_choice_v1 dataset bundles."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path, PurePosixPath, PureWindowsPath
import random
import shutil
import struct
from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence
import zlib

from game_agent_harness.contracts import (
    CandidateOption,
    ContractError,
    LabelSource,
    ReviewStatus,
    SkillChoiceSample,
    validate_observable_payload,
)

if TYPE_CHECKING:
    from game_agent_harness.context_builder import ContextBuilder


class DatasetValidationError(ValueError):
    """A dataset, source record, or frozen artifact failed validation."""


class _SampleList(list):
    """A list compatible with existing callers, retaining non-model source evidence."""

    def __init__(self, samples=(), *, provenance=None):
        super().__init__(samples)
        self.provenance = dict(provenance or {})


@dataclass(frozen=True)
class DatasetAuditReport:
    total_samples: int
    unique_sessions: int
    multichoice_count: int
    passive_label_count: int
    duplicate_sample_ids: tuple[str, ...]
    image_hashes: dict[str, str]
    image_pixel_hashes: dict[str, str]


def strict_json_loads(text: str) -> Any:
    """Reject duplicate keys and non-JSON numeric constants, including nested ones."""
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key!r}")
            result[key] = value
        return result

    def constant(value):
        raise ValueError(f"Non-finite JSON number: {value}")

    def finite_float(value):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"Non-finite JSON number: {value}")
        return number

    return json.loads(text, object_pairs_hook=pairs, parse_constant=constant, parse_float=finite_float)


def _read_json(path: Path) -> Any:
    try:
        return strict_json_loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise DatasetValidationError(f"Cannot read valid JSON artifact {path}: {exc}") from exc


def _json_text(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise DatasetValidationError(f"Data must be finite JSON values: {exc}") from exc


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_dataset_path(root_dir: Path, frame_ref: str) -> Path:
    """Resolve a portable relative reference without allowing drive/UNC/symlink escapes."""
    if not isinstance(frame_ref, str) or not frame_ref.strip() or "\\" in frame_ref:
        raise DatasetValidationError("frame_ref must be a non-empty relative POSIX path")
    posix = PurePosixPath(frame_ref)
    windows = PureWindowsPath(frame_ref)
    parts = frame_ref.split("/")
    reserved = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                *(f"LPT{i}" for i in range(1, 10))}
    if (posix.is_absolute() or windows.drive or windows.root
            or any(part in ("", ".", "..") or part.endswith((" ", "."))
                   or part.split(".")[0].rstrip().upper() in reserved
                   or any(ch in '<>:"|?*' or ord(ch) < 32 for ch in part) for part in parts)):
        raise DatasetValidationError(f"Unsafe frame_ref: {frame_ref!r}")
    root = root_dir.resolve()
    path = (root / frame_ref).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise DatasetValidationError(f"frame_ref escapes dataset root: {frame_ref!r}") from exc
    return path


def _decode_image(path: Path) -> tuple[str, int, int, bytes]:
    """Actually decode pixels; a plausible header alone never proves decodability."""
    if not path.is_file():
        raise DatasetValidationError(f"Image file not found: {path}")
    data = path.read_bytes()
    fmt = ""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        fmt = "png"
        offset, has_idat, has_iend = 8, False, False
        while offset + 12 <= len(data):
            size = struct.unpack(">I", data[offset:offset + 4])[0]
            kind = data[offset + 4:offset + 8]
            end = offset + 12 + size
            if end > len(data):
                break
            payload = data[offset + 8:offset + 8 + size]
            crc = struct.unpack(">I", data[offset + 8 + size:end])[0]
            if zlib.crc32(kind + payload) & 0xFFFFFFFF != crc:
                raise DatasetValidationError(f"Corrupted PNG chunk CRC: {path}")
            if offset == 8 and (kind != b"IHDR" or size != 13):
                raise DatasetValidationError(f"Invalid PNG IHDR: {path}")
            has_idat |= kind == b"IDAT"
            offset = end
            if kind == b"IEND":
                has_iend = size == 0 and offset == len(data)
                break
        if not has_idat or not has_iend:
            raise DatasetValidationError(f"Incomplete PNG image: {path}")
    elif data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9"):
        fmt = "jpeg"
    if not fmt:
        raise DatasetValidationError(f"Unsupported or corrupted PNG/JPEG image: {path}")

    try:
        from PIL import Image  # type: ignore[import-not-found]
    except ImportError:
        Image = None
    try:
        if Image is not None:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                image.load()
                rgb = image.convert("RGB")
                width, height = rgb.size
                pixels = rgb.tobytes()
        else:
            try:
                import cv2  # type: ignore[import-not-found]
                import numpy as np  # type: ignore[import-not-found]
            except ImportError as exc:
                raise DatasetValidationError(
                    "Image validation requires existing Pillow or OpenCV; header-only validation is unsafe"
                ) from exc
            # imdecode supports Windows paths containing non-ASCII characters.
            image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise DatasetValidationError(f"Image cannot be decoded: {path}")
            height, width = image.shape[:2]
            pixels = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).tobytes()
        if width <= 0 or height <= 0:
            raise DatasetValidationError(f"Invalid image dimensions: {path}")
    except DatasetValidationError:
        raise
    except Exception as exc:
        raise DatasetValidationError(f"Image cannot be decoded: {path}") from exc
    return fmt, int(width), int(height), pixels


def verify_image_file(path: Path) -> tuple[str, int, int]:
    fmt, width, height, _ = _decode_image(path)
    return fmt, width, height


def _pixel_hash(path: Path) -> str:
    _, width, height, pixels = _decode_image(path)
    return hashlib.sha256(struct.pack(">II", width, height) + pixels).hexdigest()


def _validate_input_payload(value: Any, location: str = "model input") -> None:
    try:
        validate_observable_payload(value, location)
    except ContractError as exc:
        raise DatasetValidationError(str(exc)) from exc


def _validate_sample(sample: SkillChoiceSample) -> None:
    try:
        # Frozen dataclasses still contain mutable args/label dictionaries.
        if not isinstance(sample.label, dict) or set(sample.label) != {"choice"}:
            raise DatasetValidationError("Sample label must contain exactly choice")
        SkillChoiceSample.from_dict(sample.to_dict())
    except (ContractError, TypeError, KeyError, AttributeError, ValueError) as exc:
        raise DatasetValidationError(f"Invalid skill_choice_v1 sample: {exc}") from exc
    seen_actions: set[str] = set()
    for option in sample.candidates:
        _validate_input_payload(option.args, f"sample {sample.id!r} candidate args")
        action = _json_text([option.skill, option.args])
        if action in seen_actions:
            raise DatasetValidationError(f"Duplicate executable candidate semantics: {sample.id!r}")
        seen_actions.add(action)
    _json_text(sample.to_dict())


def _provenance_path(jsonl_path: Path) -> Path:
    return jsonl_path.with_suffix(".provenance.json")


def _validate_provenance(samples: Sequence[SkillChoiceSample], provenance: Mapping[str, Any]) -> None:
    if not provenance:
        return  # Legacy/in-memory records have no independent timing evidence; manifest says so.
    if set(provenance) != {s.id for s in samples}:
        raise DatasetValidationError("Source provenance must cover exactly the sample IDs")
    for sample in samples:
        record = provenance[sample.id]
        if not isinstance(record, Mapping):
            raise DatasetValidationError(f"Invalid source provenance for {sample.id!r}")
        captured = record.get("captured_mono_ms")
        decision = record.get("decision_mono_ms")
        if (type(captured) is not int or type(decision) is not int
                or captured < 0 or decision < captured or captured != sample.captured_mono_ms):
            raise DatasetValidationError(f"Future frame or inconsistent decision/capture time: {sample.id!r}")
        if record.get("timestamp_basis") not in ("source_monotonic", "video_pts", "mapped_video_pts"):
            raise DatasetValidationError(f"Unknown/synthetic capture time cannot be frozen: {sample.id!r}")
        if (sample.review_status == ReviewStatus.APPROVED
                and record.get("candidate_review_status") != "approved"):
            raise DatasetValidationError(f"Candidates lack human approval: {sample.id!r}")
        if record.get("is_risk_or_sensitive") is not False:
            raise DatasetValidationError(f"Risk/sensitive status must be explicitly cleared: {sample.id!r}")
        if not isinstance(record.get("source_group_id"), str) or not record["source_group_id"].strip():
            raise DatasetValidationError(f"Missing original source group: {sample.id!r}")
        expected = record.get("frame_sha256")
        if not isinstance(expected, str) or len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
            raise DatasetValidationError(f"Missing frame SHA256 evidence: {sample.id!r}")
        reviewed_hash = hashlib.sha256(_json_text(sample.to_dict()).encode("utf-8")).hexdigest()
        if record.get("reviewed_sample_sha256") != reviewed_hash:
            raise DatasetValidationError(f"Sample changed after human snapshot/label review: {sample.id!r}")
        if record.get("source_kind") == "offline_video":
            pts = record.get("video_pts_ms")
            offset = record.get("pts_to_mono_offset_ms")
            basis = record["timestamp_basis"]
            if (isinstance(pts, bool) or not isinstance(pts, (float, int)) or not math.isfinite(pts)
                    or pts < 0 or basis not in ("video_pts", "mapped_video_pts")
                    or (basis == "mapped_video_pts" and type(offset) is not int)
                    or (basis == "video_pts" and offset is not None)
                    or math.ceil(pts + (offset or 0)) != captured):
                raise DatasetValidationError(f"Video PTS/clock mapping is inconsistent: {sample.id!r}")


def load_samples_jsonl(jsonl_path: Path) -> list[SkillChoiceSample]:
    """Load strict JSONL and, when present, retain its hashed source-evidence sidecar."""
    if not jsonl_path.is_file():
        raise DatasetValidationError(f"JSONL file not found: {jsonl_path}")
    samples: list[SkillChoiceSample] = []
    try:
        lines = jsonl_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        raise DatasetValidationError(f"Cannot read samples JSONL: {jsonl_path}") from exc
    for line_no, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            sample = SkillChoiceSample.from_dict(strict_json_loads(line))
            _validate_sample(sample)
        except (ValueError, TypeError) as exc:
            raise DatasetValidationError(f"Invalid sample at line {line_no}: {exc}") from exc
        samples.append(sample)
    sidecar = _provenance_path(jsonl_path)
    provenance = {}
    if sidecar.exists():
        payload = _read_json(sidecar)
        if not isinstance(payload, dict) or payload.get("schema_version") != "source_provenance_v1":
            raise DatasetValidationError("Invalid source provenance schema")
        provenance = payload.get("samples")
        if not isinstance(provenance, dict) or set(provenance) != {s.id for s in samples}:
            raise DatasetValidationError("Source provenance must cover exactly the sample IDs")
        _validate_provenance(samples, provenance)
    return _SampleList(samples, provenance=provenance)


def _candidate_semantics(option: CandidateOption) -> str:
    return _json_text({"skill": option.skill, "args": option.args, "description": option.description})


def _dedup_signature(sample: SkillChoiceSample, image_hash: str) -> str:
    # IDs/order are snapshot-local. Renaming/shuffling them must not evade duplicate checks.
    payload = _json_text([image_hash, sample.goal, sample.scene_id or "unknown", sample.unknown_fields,
                          sample.visible_state, sorted(_candidate_semantics(c) for c in sample.candidates)])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _chosen_semantics(sample: SkillChoiceSample) -> str:
    return _candidate_semantics(next(c for c in sample.candidates if c.id == sample.choice))


def validate_dataset(
    samples: Sequence[SkillChoiceSample], *, root_dir: Path,
    approved_only: bool = True, require_human_review: bool = True,
) -> DatasetAuditReport:
    if not samples:
        raise DatasetValidationError("Dataset must contain at least one sample")
    provenance = getattr(samples, "provenance", {})
    _validate_provenance(samples, provenance)
    seen_ids: set[str] = set()
    seen_sigs: dict[str, str] = {}
    snapshots: dict[tuple[str, str], str] = {}
    duplicate_ids: list[str] = []
    image_hashes: dict[str, str] = {}
    pixel_hashes: dict[str, str] = {}
    path_refs: dict[Path, str] = {}
    multichoice_count = passive_label_count = 0
    for sample in samples:
        _validate_sample(sample)
        if sample.id in seen_ids:
            raise DatasetValidationError(f"Duplicate sample id: {sample.id!r}")
        seen_ids.add(sample.id)
        if approved_only and sample.review_status != ReviewStatus.APPROVED:
            raise DatasetValidationError(f"Sample {sample.id!r} is not approved")
        if require_human_review and sample.label_source != LabelSource.HUMAN_REVIEW:
            raise DatasetValidationError(f"Sample {sample.id!r} label_source must be human_review")
        snapshot_key = (sample.session_id, sample.candidate_set_id)
        snapshot = _json_text([c.to_dict() for c in sample.candidates])
        if snapshot_key in snapshots and snapshots[snapshot_key] != snapshot:
            raise DatasetValidationError(f"Candidate snapshot was rewritten: {snapshot_key!r}")
        snapshots[snapshot_key] = snapshot
        img_path = resolve_dataset_path(root_dir, sample.frame_ref)
        other_ref = path_refs.get(img_path)
        if other_ref is not None and other_ref != sample.frame_ref:
            raise DatasetValidationError("Different frame references alias the same file")
        path_refs[img_path] = sample.frame_ref
        if sample.frame_ref not in image_hashes:
            pixel_hashes[sample.frame_ref] = _pixel_hash(img_path)
            image_hashes[sample.frame_ref] = sha256_file(img_path)
        if provenance and provenance[sample.id]["frame_sha256"] != image_hashes[sample.frame_ref]:
            raise DatasetValidationError(f"Frame SHA256 mismatch against source evidence: {sample.id!r}")
        sig = _dedup_signature(sample, pixel_hashes[sample.frame_ref])
        chosen = _chosen_semantics(sample)
        if sig in seen_sigs:
            if seen_sigs[sig] != chosen:
                raise DatasetValidationError(f"Conflicting labels for duplicate model inputs: {sample.id!r}")
            duplicate_ids.append(sample.id)
        else:
            seen_sigs[sig] = chosen
        multichoice_count += sample.is_multichoice()
        passive_label_count += next(c for c in sample.candidates if c.id == sample.choice).skill in {
            "wait_and_observe", "request_review", "stop",
        }
    return DatasetAuditReport(
        len(samples), len({s.session_id for s in samples}), multichoice_count,
        passive_label_count, tuple(duplicate_ids), image_hashes, pixel_hashes,
    )


def deduplicate_samples(
    samples: Sequence[SkillChoiceSample], *, root_dir: Path,
) -> tuple[list[SkillChoiceSample], list[str]]:
    """Deduplicate decoded inputs, but never silently resolve conflicting human answers."""
    audit = validate_dataset(samples, root_dir=root_dir, approved_only=False, require_human_review=False)
    removed = set(audit.duplicate_sample_ids)
    provenance = getattr(samples, "provenance", {})
    kept = _SampleList(
        (s for s in samples if s.id not in removed),
        provenance={key: value for key, value in provenance.items() if key not in removed},
    )
    return kept, list(audit.duplicate_sample_ids)


def _source_groups(samples: Sequence[SkillChoiceSample]) -> dict[str, str]:
    return {key: value["source_group_id"] for key, value in getattr(samples, "provenance", {}).items()}


def _connected_groups(samples, source_groups, image_hashes):
    parents = {s.session_id: s.session_id for s in samples}

    def find(key):
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parents[max(a, b)] = min(a, b)

    owners = {}
    provenance = getattr(samples, "provenance", {})
    for sample in samples:
        tokens = []
        source = provenance.get(sample.id, {})
        if source.get("source_kind") == "offline_video" and source.get("source_sha256"):
            tokens.append(("original_video", source["source_sha256"]))
        if sample.id in source_groups:
            tokens.append(("source", source_groups[sample.id]))
        if sample.frame_ref in image_hashes:
            tokens.append(("image", image_hashes[sample.frame_ref]))
        for token in tokens:
            if token in owners:
                union(sample.session_id, owners[token])
            else:
                owners[token] = sample.session_id
    groups = {}
    for sample in samples:
        groups.setdefault(find(sample.session_id), []).append(sample)
    return groups


def group_split_by_session(
    samples: Sequence[SkillChoiceSample], *, train_ratio: float = 0.8,
    val_ratio: float = 0.1, test_ratio: float = 0.1, seed: int = 37,
    source_groups: Optional[Mapping[str, str]] = None,
    image_hashes: Optional[Mapping[str, str]] = None,
) -> dict[str, list[str]]:
    """Keep whole sessions, original sources and identical decoded frames together."""
    ratios = (train_ratio, val_ratio, test_ratio)
    if any(isinstance(r, bool) or not isinstance(r, (float, int)) or not math.isfinite(r)
           or r <= 0 or r >= 1 for r in ratios) or abs(sum(ratios) - 1.0) > 1e-6:
        raise DatasetValidationError("Split ratios must be finite, positive, and sum to 1.0")
    if len({s.id for s in samples}) != len(samples):
        raise DatasetValidationError("Duplicate sample id in split input")
    sources = _source_groups(samples) if source_groups is None else source_groups
    groups = _connected_groups(samples, sources, image_hashes or {})
    if len(groups) < 3:
        raise DatasetValidationError(f"Need at least 3 independent session/source groups, got {len(groups)}")
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    keys.sort(key=lambda key: len(groups[key]), reverse=True)
    names = ("train", "validation", "test")
    targets = dict(zip(names, (len(samples) * r for r in ratios)))
    result: dict[str, list[str]] = {name: [] for name in names}
    for index, key in enumerate(keys):
        empty = [name for name in names if not result[name]]
        choices = empty if len(keys) - index == len(empty) else names
        best = max(choices, key=lambda name: targets[name] - len(result[name]))
        result[best].extend(s.id for s in groups[key])
    assert_zero_session_leakage(samples, result, source_groups=sources, image_hashes=image_hashes)
    return result


def assert_zero_session_leakage(
    samples: Sequence[SkillChoiceSample], splits: Mapping[str, Sequence[str]], *,
    source_groups: Optional[Mapping[str, str]] = None,
    image_hashes: Optional[Mapping[str, str]] = None,
) -> None:
    """Check an exact partition, not merely the absence of session overlaps."""
    if not isinstance(splits, Mapping) or set(splits) != {"train", "validation", "test"}:
        raise DatasetValidationError("Splits must contain exactly train/validation/test")
    id_map = {s.id: s for s in samples}
    if len(id_map) != len(samples):
        raise DatasetValidationError("Duplicate sample id in split input")
    sources = _source_groups(samples) if source_groups is None else source_groups
    groups = _connected_groups(samples, sources, image_hashes or {})
    id_group = {s.id: group for group, items in groups.items() for s in items}
    seen_ids: set[str] = set()
    seen_groups: dict[str, str] = {}
    for name, ids in splits.items():
        if not isinstance(ids, (list, tuple)):
            raise DatasetValidationError(f"Split {name!r} must be a list of sample IDs")
        for sid in ids:
            if not isinstance(sid, str) or sid not in id_map:
                raise DatasetValidationError(f"Unknown sample id in split {name!r}: {sid!r}")
            if sid in seen_ids:
                raise DatasetValidationError(f"Repeated sample id in splits: {sid!r}")
            seen_ids.add(sid)
            group = id_group[sid]
            previous = seen_groups.get(group)
            if previous is not None and previous != name:
                raise DatasetValidationError(f"Session leakage/source leakage between {previous!r} and {name!r}")
            seen_groups[group] = name
    missing = set(id_map) - seen_ids
    if missing:
        raise DatasetValidationError(f"Samples missing from splits: {sorted(missing)}")
    if any(not ids for ids in splits.values()):
        raise DatasetValidationError("Each frozen split must be non-empty")


def freeze_dataset_bundle(
    samples: Sequence[SkillChoiceSample], *, root_dir: Path, output_dir: Path,
    seed: int = 37, train_ratio: float = 0.8, val_ratio: float = 0.1,
    test_ratio: float = 0.1, metadata: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Write a new self-contained bundle exclusively; publish its manifest last.

    An existing output path, including an incomplete previous attempt, is never rewritten.
    Use a new version directory to curate or freeze a different dataset.
    """
    if output_dir.exists():
        raise DatasetValidationError(f"Frozen output already exists; choose a new version: {output_dir}")
    audit = validate_dataset(samples, root_dir=root_dir)
    if audit.duplicate_sample_ids:
        raise DatasetValidationError(f"Duplicate samples must be removed before freezing: {audit.duplicate_sample_ids}")
    splits = group_split_by_session(
        samples, train_ratio=train_ratio, val_ratio=val_ratio, test_ratio=test_ratio,
        seed=seed, image_hashes=audit.image_pixel_hashes,
    )
    metadata_copy = strict_json_loads(_json_text(dict(metadata or {})))
    samples_text = "\n".join(_json_text(s.to_dict()) for s in samples) + "\n"
    splits_payload = {"group_by": "session_id+source_group+image_pixels", "seed": seed,
                      "frozen_test": True, "splits": splits}
    provenance = getattr(samples, "provenance", {})
    # Resolve every target before creating the directory, including artifact collisions.
    artifacts = {"samples.jsonl", "splits.json", "manifest.json", "samples.provenance.json"}
    for ref in audit.image_hashes:
        resolve_dataset_path(output_dir, ref)
        if ref.split("/")[0].lower() in artifacts:
            raise DatasetValidationError(f"Image reference collides with bundle artifact: {ref!r}")
    try:
        output_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise DatasetValidationError("Frozen output was concurrently created; refusing to overwrite") from exc
    for ref, expected in audit.image_hashes.items():
        destination = resolve_dataset_path(output_dir, ref)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with resolve_dataset_path(root_dir, ref).open("rb") as src, destination.open("xb") as dst:
            shutil.copyfileobj(src, dst)
        if sha256_file(destination) != expected:
            raise DatasetValidationError(f"Source image changed during freeze: {ref!r}")
    samples_path, splits_path = output_dir / "samples.jsonl", output_dir / "splits.json"
    with samples_path.open("x", encoding="utf-8", newline="\n") as fh:
        fh.write(samples_text)
    with splits_path.open("x", encoding="utf-8", newline="\n") as fh:
        fh.write(_json_text(splits_payload) + "\n")
    hashes = {"samples.jsonl": sha256_file(samples_path), "splits.json": sha256_file(splits_path),
              "images": dict(sorted(audit.image_hashes.items()))}
    if provenance:
        path = _provenance_path(samples_path)
        with path.open("x", encoding="utf-8", newline="\n") as fh:
            fh.write(_json_text({"schema_version": "source_provenance_v1", "samples": provenance}) + "\n")
        hashes[path.name] = sha256_file(path)
    manifest = {
        "schema_version": "skill_choice_v1", "bundle_version": 2, "frozen": True,
        "image_storage": "bundled", "provenance_status": "recorded" if provenance else "unverified_legacy",
        "total_samples": audit.total_samples, "unique_sessions": audit.unique_sessions,
        "multichoice_count": audit.multichoice_count, "passive_label_count": audit.passive_label_count,
        "split_counts": {k: len(v) for k, v in splits.items()}, "split_seed": seed,
        "hashes": hashes, "image_pixel_hashes": dict(sorted(audit.image_pixel_hashes.items())),
        "metadata": metadata_copy,
    }
    with (output_dir / "manifest.json").open("x", encoding="utf-8", newline="\n") as fh:
        fh.write(_json_text(manifest) + "\n")
    verify_frozen_dataset_bundle(output_dir)
    return manifest


def verify_frozen_dataset_bundle(
    curated_dir: Path, *, image_root: Optional[Path] = None,
    expected_manifest_sha256: Optional[str] = None,
) -> tuple[list[SkillChoiceSample], dict[str, list[str]], dict[str, Any]]:
    """Verify artifacts, all image bytes/pixels, exact partitions and source independence.

    SHA256 detects corruption, not an attacker replacing the entire unsigned manifest.
    Callers can pin expected_manifest_sha256 outside the bundle for that stronger check.
    An optional external image root must match the bundled copies, not replace their audit.
    """
    manifest_path = curated_dir / "manifest.json"
    if expected_manifest_sha256 is not None:
        if not manifest_path.is_file() or sha256_file(manifest_path) != expected_manifest_sha256:
            raise DatasetValidationError("manifest.json SHA256 mismatch against pinned hash")
    manifest = _read_json(manifest_path)
    if (not isinstance(manifest, dict) or manifest.get("schema_version") != "skill_choice_v1"
            or manifest.get("bundle_version") != 2 or manifest.get("frozen") is not True
            or manifest.get("image_storage") != "bundled"):
        raise DatasetValidationError("Unsupported or unfrozen dataset bundle")
    hashes = manifest.get("hashes")
    if not isinstance(hashes, dict) or not isinstance(hashes.get("images"), dict):
        raise DatasetValidationError("Missing frozen artifact/image hashes")
    required = {"samples.jsonl", "splits.json", "images"}
    sidecar = _provenance_path(curated_dir / "samples.jsonl")
    if manifest.get("provenance_status") == "recorded":
        required.add(sidecar.name)
    elif manifest.get("provenance_status") != "unverified_legacy" or sidecar.exists():
        raise DatasetValidationError("Inconsistent source provenance declaration")
    if set(hashes) != required:
        raise DatasetValidationError("Frozen artifact hash inventory is incomplete or unexpected")
    for name in required - {"images"}:
        path = curated_dir / name
        if not path.is_file() or sha256_file(path) != hashes[name]:
            raise DatasetValidationError(f"{name} SHA256 mismatch against manifest.json")
    samples = load_samples_jsonl(curated_dir / "samples.jsonl")
    if manifest.get("provenance_status") == "recorded" and not getattr(samples, "provenance", {}):
        raise DatasetValidationError("Source provenance cannot be empty")
    audit = validate_dataset(samples, root_dir=curated_dir)
    if audit.duplicate_sample_ids:
        raise DatasetValidationError("Frozen dataset contains duplicate model inputs")
    if audit.image_hashes != hashes["images"]:
        raise DatasetValidationError("Image SHA256 mismatch or incomplete image inventory")
    if audit.image_pixel_hashes != manifest.get("image_pixel_hashes"):
        raise DatasetValidationError("Decoded image hashes mismatch")
    expected_files = (required - {"images"}) | {"manifest.json"} | set(audit.image_hashes)
    actual_files: set[str] = set()
    for path in curated_dir.rglob("*"):
        if path.is_symlink():
            raise DatasetValidationError("Frozen bundle may not contain symlink aliases")
        if path.is_file():
            actual_files.add(path.relative_to(curated_dir).as_posix())
    if actual_files != expected_files:
        raise DatasetValidationError("Frozen directory contains missing or unhashed extra files")
    if image_root is not None and image_root.resolve() != curated_dir.resolve():
        for ref, expected in audit.image_hashes.items():
            path = resolve_dataset_path(image_root, ref)
            if not path.is_file() or sha256_file(path) != expected:
                raise DatasetValidationError(f"External image SHA256 mismatch: {ref!r}")
    payload = _read_json(curated_dir / "splits.json")
    if (not isinstance(payload, dict) or payload.get("frozen_test") is not True
            or payload.get("group_by") != "session_id+source_group+image_pixels"
            or payload.get("seed") != manifest.get("split_seed")):
        raise DatasetValidationError("Invalid frozen split declaration")
    splits = payload.get("splits")
    assert_zero_session_leakage(samples, splits, image_hashes=audit.image_pixel_hashes)
    counts = {"total_samples": audit.total_samples, "unique_sessions": audit.unique_sessions,
              "multichoice_count": audit.multichoice_count, "passive_label_count": audit.passive_label_count,
              "split_counts": {k: len(v) for k, v in splits.items()}}
    if any(manifest.get(key) != value for key, value in counts.items()):
        raise DatasetValidationError("Frozen manifest counts do not match its samples/splits")
    return samples, splits, manifest


def serialize_choice_input(
    *, goal: str, candidate_set_id: str, candidates: Sequence[CandidateOption],
    scene_id: Optional[str] = None, unknown_fields: Sequence[str] = (),
    visible_state: Optional[Mapping[str, Any]] = None,
    context_builder: Optional[ContextBuilder] = None,
) -> str:
    """Canonical pre-decision input, with optional separately labelled static knowledge."""
    if (not isinstance(goal, str) or not goal.strip() or not candidates
            or not isinstance(candidate_set_id, str) or not candidate_set_id.strip()):
        raise DatasetValidationError("Prompt requires a goal, candidate-set ID and candidates")
    if scene_id is not None and (not isinstance(scene_id, str) or not scene_id.strip()):
        raise DatasetValidationError("scene_id must be a non-empty string or None")
    if visible_state is not None and not isinstance(visible_state, Mapping):
        raise DatasetValidationError("visible_state must be a mapping")
    if isinstance(unknown_fields, (str, bytes)):
        raise DatasetValidationError("unknown_fields must be a sequence of field names")
    lines = [f"Goal: {goal}", f"Scene: {scene_id or 'unknown'}", f"CandidateSet: {candidate_set_id}"]
    if visible_state:
        _validate_input_payload(visible_state, "visible_state")
        lines.append(f"VisibleState: {_json_text(dict(visible_state))}")
    if unknown_fields:
        if (any(not isinstance(key, str) or not key.isidentifier() for key in unknown_fields)
                or len(set(unknown_fields)) != len(unknown_fields)):
            raise DatasetValidationError("unknown_fields must contain distinct identifier-like field names")
        _validate_input_payload(dict.fromkeys(unknown_fields), "unknown_fields")
        lines.append(f"UnknownFields: {', '.join(unknown_fields)}")
    lines.append("Candidates:")
    seen_ids: set[str] = set()
    for option in candidates:
        if not isinstance(option, CandidateOption) or option.id in seen_ids:
            raise DatasetValidationError("Prompt candidates must have distinct valid IDs")
        seen_ids.add(option.id)
        _validate_input_payload(option.args, "candidate args")
        if context_builder is not None and "key" in option.args:
            context_builder.check_candidate_key(option.id, option.skill, option.args["key"])
        lines.append(f"- {option.id} | skill={option.skill} | args={_json_text(option.args)} | {option.description}")
    if context_builder is not None:
        context = context_builder.build(
            "worker", scene_id=scene_id,
            candidate_skills=tuple(value for option in candidates for value in (option.id, option.skill)),
        )
        lines[:0] = ["GameKnowledge (static reference, not current visual state):", context.text,
                     "EndGameKnowledge"]
    lines.append('Respond with strict JSON only: {"choice":"<candidate_id>"}')
    return "\n".join(lines)


def serialize_skill_choice_prompt(
    sample: SkillChoiceSample, *, context_builder: Optional[ContextBuilder] = None,
) -> str:
    _validate_sample(sample)
    return serialize_choice_input(goal=sample.goal, candidate_set_id=sample.candidate_set_id,
                                  candidates=sample.candidates, scene_id=sample.scene_id,
                                  unknown_fields=sample.unknown_fields, visible_state=sample.visible_state,
                                  context_builder=context_builder)


def to_vision_sft_record(
    sample: SkillChoiceSample, *, root_dir: Path, context_builder: Optional[ContextBuilder] = None,
) -> dict[str, Any]:
    """Return a lazy image-path record; the training collator must decode its image."""
    _validate_sample(sample)
    if sample.review_status != ReviewStatus.APPROVED or sample.label_source != LabelSource.HUMAN_REVIEW:
        raise DatasetValidationError("SFT export requires approved human-reviewed labels")
    img_path = resolve_dataset_path(root_dir, sample.frame_ref)
    verify_image_file(img_path)
    record = {
        "id": sample.id, "session_id": sample.session_id, "image_path": str(img_path),
        "messages": [
            {"role": "user", "content": [{"type": "image"},
                {"type": "text", "text": serialize_skill_choice_prompt(sample, context_builder=context_builder)}]},
            {"role": "assistant", "content": [{"type": "text", "text": json.dumps(
                {"choice": sample.choice}, ensure_ascii=False, separators=(",", ":"))}]},
        ],
    }
    if context_builder is not None:
        record["game_knowledge"] = context_builder.build(
            "worker", scene_id=sample.scene_id,
            candidate_skills=tuple(value for option in sample.candidates for value in (option.id, option.skill)),
        ).metadata()
    return record
