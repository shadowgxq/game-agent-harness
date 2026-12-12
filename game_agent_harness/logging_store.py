"""Append-only JSONL event logger and best-effort async evidence store with secret scrubbing."""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
from typing import Any, Mapping, Optional

from game_agent_harness.clock import Clock
from game_agent_harness.risk_guard import RiskEvent

SECRET_KEY_SUBSTRINGS = (
    "api_key",
    "authorization",
    "secret",
    "token",
    "password",
    "credential",
)
SECRET_VALUE_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9_\-]{12,}"),
    re.compile(r"Bearer\s+[A-Za-z0-9_\-\.]{10,}", re.IGNORECASE),
    re.compile(r"data:image/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=]{16,}"),
)


def scrub_sensitive_data(obj: Any) -> Any:
    """Recursively redact credentials, Authorization headers, and base64 image payloads."""
    if isinstance(obj, Mapping):
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            key_lower = str(k).lower()
            if any(marker in key_lower for marker in SECRET_KEY_SUBSTRINGS):
                cleaned[str(k)] = "[REDACTED]"
            else:
                cleaned[str(k)] = scrub_sensitive_data(v)
        return cleaned
    if isinstance(obj, (list, tuple)):
        return [scrub_sensitive_data(item) for item in obj]
    if isinstance(obj, str):
        text = obj
        for pattern in SECRET_VALUE_PATTERNS:
            text = pattern.sub("[REDACTED]", text)
        return text
    return obj


class JsonlEventLogger:
    """Append-only JSONL event logger using monotonic ms and Asia/Shanghai display time."""

    def __init__(self, log_path: Path, clock: Clock) -> None:
        self._path = log_path
        self._clock = clock
        self._path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def path(self) -> Path:
        return self._path

    def log(self, event_type: str, payload: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
        record = {
            "mono_ms": self._clock.now_mono_ms(),
            "display_time": self._clock.format_display_time(),
            "event_type": event_type,
            "payload": scrub_sensitive_data(dict(payload or {})),
        }
        with self._path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        return record

    def read_all(self) -> list[dict[str, Any]]:
        if not self._path.is_file():
            return []
        return [
            json.loads(line)
            for line in self._path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]


class EvidenceStore:
    """Best-effort asynchronous evidence writer for RiskGuard stop events."""

    def __init__(self, evidence_dir: Path, logger: Optional[JsonlEventLogger] = None) -> None:
        self._dir = evidence_dir
        self._logger = logger

    def save_risk_event(self, event: RiskEvent, *, frame_root: Optional[Path] = None) -> Path:
        """Persist sanitized RiskEvent metadata and an independent frame copy if available."""
        self._dir.mkdir(parents=True, exist_ok=True)
        copied_frame: Optional[str] = None
        if event.frame_ref and frame_root is not None:
            src = frame_root / event.frame_ref
            if src.is_file():
                dst = self._dir / f"epoch_{event.guard_epoch}_{src.name}"
                shutil.copy2(src, dst)
                copied_frame = dst.name

        record = {
            "kind": event.kind,
            "detected_mono_ms": event.detected_mono_ms,
            "detected_display_time": event.detected_display_time,
            "observation_id": event.observation_id,
            "frame_ref": event.frame_ref,
            "copied_frame": copied_frame,
            "evidence_region": list(event.evidence_region) if event.evidence_region else None,
            "detector_version": event.detector_version,
            "guard_epoch": event.guard_epoch,
            "action": event.action,
            "release_status": event.release_status.value,
            "triggered_to_revoke_ms": event.triggered_to_revoke_ms,
            "triggered_to_release_ms": event.triggered_to_release_ms,
            "detail": event.detail,
            "post_stop_errors": list(event.post_stop_errors),
        }
        out_path = self._dir / f"risk_epoch_{event.guard_epoch}_{event.detected_mono_ms}.json"
        out_path.write_text(
            json.dumps(scrub_sensitive_data(record), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        if self._logger is not None:
            self._logger.log("risk_evidence_saved", {"path": str(out_path), "kind": event.kind})
        return out_path
