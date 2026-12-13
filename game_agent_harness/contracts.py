"""Core V3.0 domain contracts: Observation, Plan, Choice, SkillResult, and skill_choice_v1."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, Mapping, Optional, Sequence


class ContractError(ValueError):
    """Raised when a domain contract violates schema or safety invariants."""


class GuardState(str, Enum):
    """RiskGuard top-level operating state."""

    OBSERVE = "OBSERVE"
    ARMED = "ARMED"
    RUNNING = "RUNNING"
    PAUSED_RISK = "PAUSED_RISK"
    STOPPED = "STOPPED"


class ReleaseStatus(str, Enum):
    """Distinguishes OS/input API acceptance from ledger state and unconfirmed release."""

    REQUESTED = "requested"
    API_ACCEPTED = "api_accepted"
    PARTIAL_FAILURE = "partial_failure"
    FAILED = "failed"
    UNKNOWN = "unknown"


class SkillStatus(str, Enum):
    """Unique terminal status of an executed short skill."""

    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    ABORTED_RISK = "aborted_risk"
    EXPIRED = "expired"
    UNKNOWN = "unknown"


class LabelSource(str, Enum):
    """Origin of a skill_choice_v1 label."""

    HUMAN_REVIEW = "human_review"
    TEACHER_DRAFT = "teacher_draft"
    UNREVIEWED = "unreviewed"


class ReviewStatus(str, Enum):
    """Review status of a skill_choice_v1 sample."""

    APPROVED = "approved"
    PENDING = "pending"
    REJECTED = "rejected"


FORBIDDEN_FUTURE_SAMPLE_KEYS = frozenset(
    {
        "future_frame_ref",
        "future_frames",
        "next_frame_ref",
        "outcome",
        "post_action_result",
        "skill_result",
        "teacher_post_hoc_summary",
    }
)


_FORBIDDEN_MODEL_INPUT_KEYS = FORBIDDEN_FUTURE_SAMPLE_KEYS | {
    "label", "choice", "answer", "correct_choice", "expected_choice", "review_status",
    "label_source", "review_notes", "result", "results", "reward", "success", "outcomes",
    "answers", "labels", "review", "annotations", "annotation", "ground_truth", "post_hoc",
}


def validate_observable_payload(value: Any, field_name: str = "model input") -> None:
    """Require finite JSON and reject structured future/answer/review information.

    This validates structure, not the truth of arbitrary strings or human review.
    Temporal/source evidence and free-text review remain necessary separately.
    """
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ContractError(f"Non-string key in {field_name}")
            lower = key.lower()
            if lower in _FORBIDDEN_MODEL_INPUT_KEYS or lower.startswith((
                "future_", "teacher_post_hoc", "post_action_", "review_", "next_frame",
            )):
                raise ContractError(f"Forbidden future/answer/review field in {field_name}: {key!r}")
            validate_observable_payload(item, f"{field_name}.{key}")
    elif isinstance(value, (list, tuple)):
        for item in value:
            validate_observable_payload(item, field_name)
    elif value is None or isinstance(value, (str, bool, int)):
        return
    elif isinstance(value, float) and math.isfinite(value):
        return
    else:
        raise ContractError(f"Non-finite or non-JSON value in {field_name}")


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{field_name} must be a non-empty string")
    return value


def _require_non_negative_int(value: Any, field_name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ContractError(f"{field_name} must be a non-negative integer")
    return value


def _require_positive_int(value: Any, field_name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ContractError(f"{field_name} must be a positive integer")
    return value


@dataclass(frozen=True)
class CandidateOption:
    """Single legal candidate option within a CandidateSnapshot."""

    id: str
    skill: str
    args: dict[str, Any]
    description: str

    def __post_init__(self) -> None:
        _require_non_empty_str(self.id, "candidate.id")
        _require_non_empty_str(self.skill, "candidate.skill")
        if not isinstance(self.args, dict):
            raise ContractError("candidate.args must be a dict")
        _require_non_empty_str(self.description, "candidate.description")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "skill": self.skill,
            "args": dict(self.args),
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CandidateOption:
        if not isinstance(data, Mapping):
            raise ContractError("CandidateOption must be a mapping")
        allowed = {"id", "skill", "args", "description"}
        unknown = set(data.keys()) - allowed
        if unknown:
            raise ContractError(f"Unknown CandidateOption fields: {sorted(unknown)}")
        return cls(
            id=data.get("id", ""),  # type: ignore[arg-type]
            skill=data.get("skill", ""),  # type: ignore[arg-type]
            args=dict(data.get("args", {})) if isinstance(data.get("args"), Mapping) else data.get("args"),  # type: ignore[arg-type]
            description=data.get("description", ""),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class CandidateSnapshot:
    """Point-in-time snapshot of legal candidates; option IDs are valid only within this snapshot."""

    candidate_set_id: str
    session_id: str
    guard_epoch: int
    observation_id: str
    created_mono_ms: int
    options: tuple[CandidateOption, ...]
    max_candidate_options: int = 8

    def __post_init__(self) -> None:
        _require_non_empty_str(self.candidate_set_id, "candidate_set_id")
        _require_non_empty_str(self.session_id, "session_id")
        _require_non_negative_int(self.guard_epoch, "guard_epoch")
        _require_non_empty_str(self.observation_id, "observation_id")
        _require_non_negative_int(self.created_mono_ms, "created_mono_ms")
        _require_positive_int(self.max_candidate_options, "max_candidate_options")
        if not self.options:
            raise ContractError("CandidateSnapshot.options must not be empty")
        if len(self.options) > self.max_candidate_options:
            raise ContractError(
                f"CandidateSnapshot has {len(self.options)} options, exceeding max_candidate_options={self.max_candidate_options}"
            )
        seen: set[str] = set()
        for option in self.options:
            if not isinstance(option, CandidateOption):
                raise ContractError("All snapshot options must be CandidateOption instances")
            if option.id in seen:
                raise ContractError(f"Duplicate candidate option id: {option.id!r}")
            seen.add(option.id)

    def option_ids(self) -> tuple[str, ...]:
        return tuple(opt.id for opt in self.options)

    def get(self, option_id: str) -> Optional[CandidateOption]:
        for opt in self.options:
            if opt.id == option_id:
                return opt
        return None

    def resolve(self, option_id: str) -> CandidateOption:
        opt = self.get(option_id)
        if opt is None:
            raise ContractError(
                f"Choice {option_id!r} not found in candidate_set_id={self.candidate_set_id!r}"
            )
        return opt


@dataclass(frozen=True)
class Observation:
    """Visual observation produced solely from OS screen pixels or lawful offline frames."""

    observation_id: str
    session_id: str
    captured_mono_ms: int
    frame_ref: str
    source: str = "screen_pixels"
    scene_id: Optional[str] = None
    player_state: dict[str, Any] = field(default_factory=dict)
    unknown_fields: tuple[str, ...] = ()
    is_duplicate_frame: bool = False
    capture_backend_healthy: bool = True

    def __post_init__(self) -> None:
        _require_non_empty_str(self.observation_id, "observation_id")
        _require_non_empty_str(self.session_id, "session_id")
        _require_non_negative_int(self.captured_mono_ms, "captured_mono_ms")
        _require_non_empty_str(self.frame_ref, "frame_ref")
        if self.source != "screen_pixels":
            raise ContractError(
                f"Observation.source must be 'screen_pixels', got {self.source!r}"
            )
        if not isinstance(self.player_state, dict):
            raise ContractError("Observation.player_state must be a dict")
        if not isinstance(self.unknown_fields, tuple):
            raise ContractError("Observation.unknown_fields must be a tuple of field names")

    def age_ms(self, now_mono_ms: int) -> int:
        """Compute observation age relative to a monotonic timestamp."""
        _require_non_negative_int(now_mono_ms, "now_mono_ms")
        if now_mono_ms < self.captured_mono_ms:
            raise ContractError(
                f"now_mono_ms ({now_mono_ms}) < captured_mono_ms ({self.captured_mono_ms})"
            )
        return now_mono_ms - self.captured_mono_ms


@dataclass(frozen=True)
class Plan:
    """Stage-level plan produced by a pluggable Manager (default: fixture)."""

    plan_id: str
    session_id: str
    plan_generation: int
    guard_epoch: int
    goal: str
    created_mono_ms: int
    expires_mono_ms: int
    provider: str = "fixture"
    model: Optional[str] = None
    subgoals: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_non_empty_str(self.plan_id, "plan_id")
        _require_non_empty_str(self.session_id, "session_id")
        _require_positive_int(self.plan_generation, "plan_generation")
        _require_non_negative_int(self.guard_epoch, "guard_epoch")
        _require_non_empty_str(self.goal, "goal")
        _require_non_negative_int(self.created_mono_ms, "created_mono_ms")
        _require_non_negative_int(self.expires_mono_ms, "expires_mono_ms")
        if self.expires_mono_ms < self.created_mono_ms:
            raise ContractError("Plan.expires_mono_ms must be >= created_mono_ms")
        _require_non_empty_str(self.provider, "provider")

    def is_expired(self, now_mono_ms: int) -> bool:
        return now_mono_ms > self.expires_mono_ms


@dataclass(frozen=True)
class Choice:
    """Worker selection bound to a specific guard_epoch, plan_generation, and candidate_set_id."""

    choice_id: str
    session_id: str
    guard_epoch: int
    plan_generation: int
    candidate_set_id: str
    observation_id: str
    choice: str
    created_mono_ms: int
    expires_mono_ms: int
    source: str = "worker"

    def __post_init__(self) -> None:
        _require_non_empty_str(self.choice_id, "choice_id")
        _require_non_empty_str(self.session_id, "session_id")
        _require_non_negative_int(self.guard_epoch, "guard_epoch")
        _require_positive_int(self.plan_generation, "plan_generation")
        _require_non_empty_str(self.candidate_set_id, "candidate_set_id")
        _require_non_empty_str(self.observation_id, "observation_id")
        _require_non_empty_str(self.choice, "choice")
        _require_non_negative_int(self.created_mono_ms, "created_mono_ms")
        _require_non_negative_int(self.expires_mono_ms, "expires_mono_ms")
        if self.expires_mono_ms < self.created_mono_ms:
            raise ContractError("Choice.expires_mono_ms must be >= created_mono_ms")
        _require_non_empty_str(self.source, "source")

    def is_expired(self, now_mono_ms: int) -> bool:
        return now_mono_ms > self.expires_mono_ms


@dataclass(frozen=True)
class SkillResult:
    """Terminal result of executing a single short skill."""

    result_id: str
    session_id: str
    guard_epoch: int
    plan_generation: int
    candidate_set_id: str
    action_id: str
    skill: str
    status: SkillStatus
    started_mono_ms: int
    ended_mono_ms: int
    evidence: dict[str, Any] = field(default_factory=dict)
    release_status: Optional[ReleaseStatus] = None

    def __post_init__(self) -> None:
        _require_non_empty_str(self.result_id, "result_id")
        _require_non_empty_str(self.session_id, "session_id")
        _require_non_negative_int(self.guard_epoch, "guard_epoch")
        _require_positive_int(self.plan_generation, "plan_generation")
        _require_non_empty_str(self.candidate_set_id, "candidate_set_id")
        _require_non_empty_str(self.action_id, "action_id")
        _require_non_empty_str(self.skill, "skill")
        if not isinstance(self.status, SkillStatus):
            raise ContractError("SkillResult.status must be a SkillStatus")
        _require_non_negative_int(self.started_mono_ms, "started_mono_ms")
        _require_non_negative_int(self.ended_mono_ms, "ended_mono_ms")
        if self.ended_mono_ms < self.started_mono_ms:
            raise ContractError("SkillResult.ended_mono_ms must be >= started_mono_ms")
        if not isinstance(self.evidence, dict):
            raise ContractError("SkillResult.evidence must be a dict")
        if self.release_status is not None and not isinstance(
            self.release_status, ReleaseStatus
        ):
            raise ContractError("SkillResult.release_status must be a ReleaseStatus or None")


@dataclass(frozen=True)
class SkillChoiceSample:
    """Canonical V3.0 dataset record (schema_version='skill_choice_v1')."""

    schema_version: str
    id: str
    session_id: str
    episode_id: str
    frame_ref: str
    captured_mono_ms: int
    goal: str
    candidate_set_id: str
    candidates: tuple[CandidateOption, ...]
    label: dict[str, str]
    label_source: LabelSource
    review_status: ReviewStatus
    scene_id: Optional[str] = None
    unknown_fields: tuple[str, ...] = ()
    visible_state: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.schema_version != "skill_choice_v1":
            raise ContractError(
                f"SkillChoiceSample.schema_version must be 'skill_choice_v1', got {self.schema_version!r}"
            )
        _require_non_empty_str(self.id, "id")
        _require_non_empty_str(self.session_id, "session_id")
        _require_non_empty_str(self.episode_id, "episode_id")
        _require_non_empty_str(self.frame_ref, "frame_ref")
        _require_non_negative_int(self.captured_mono_ms, "captured_mono_ms")
        _require_non_empty_str(self.goal, "goal")
        _require_non_empty_str(self.candidate_set_id, "candidate_set_id")
        if not self.candidates:
            raise ContractError("SkillChoiceSample.candidates must not be empty")
        seen_ids: set[str] = set()
        for opt in self.candidates:
            if not isinstance(opt, CandidateOption):
                raise ContractError("All candidates must be CandidateOption instances")
            if opt.id in seen_ids:
                raise ContractError(f"Duplicate candidate id in sample {self.id!r}: {opt.id!r}")
            seen_ids.add(opt.id)

        if not isinstance(self.label, dict) or set(self.label.keys()) != {"choice"}:
            raise ContractError("SkillChoiceSample.label must be {'choice': '<candidate_id>'}")
        choice_id = _require_non_empty_str(self.label["choice"], "label.choice")
        if choice_id not in seen_ids:
            raise ContractError(
                f"label.choice {choice_id!r} is not in candidates {sorted(seen_ids)} for sample {self.id!r}"
            )
        if not isinstance(self.label_source, LabelSource):
            raise ContractError("label_source must be a LabelSource")
        if not isinstance(self.review_status, ReviewStatus):
            raise ContractError("review_status must be a ReviewStatus")
        if self.scene_id is not None:
            _require_non_empty_str(self.scene_id, "scene_id")
        if not isinstance(self.unknown_fields, tuple):
            raise ContractError("unknown_fields must be a tuple of distinct field names")
        if any(not isinstance(name, str) or not name.isidentifier() for name in self.unknown_fields):
            raise ContractError("unknown_fields must contain identifier-like visible field names")
        if len(set(self.unknown_fields)) != len(self.unknown_fields):
            raise ContractError("unknown_fields must not contain duplicates")
        validate_observable_payload(dict.fromkeys(self.unknown_fields), "unknown_fields")
        if not isinstance(self.visible_state, dict):
            raise ContractError("visible_state must be a dict")
        validate_observable_payload(self.visible_state, "visible_state")

    @property
    def choice(self) -> str:
        return self.label["choice"]

    def is_multichoice(self, passive_skills: Sequence[str] = ("wait_and_observe", "request_review", "stop")) -> bool:
        """True if at least two active (non-wait/request_review/stop) candidates are present."""
        passive = set(passive_skills)
        active_count = sum(1 for c in self.candidates if c.skill not in passive)
        return active_count >= 2

    def to_dict(self) -> dict[str, Any]:
        data = {
            "schema_version": self.schema_version,
            "id": self.id,
            "session_id": self.session_id,
            "episode_id": self.episode_id,
            "frame_ref": self.frame_ref,
            "captured_mono_ms": self.captured_mono_ms,
            "goal": self.goal,
            "candidate_set_id": self.candidate_set_id,
            "candidates": [c.to_dict() for c in self.candidates],
            "label": {"choice": self.label["choice"]},
            "label_source": self.label_source.value,
            "review_status": self.review_status.value,
        }
        # Omit empty additions so existing skill_choice_v1 JSONL keeps its shape.
        if self.scene_id is not None:
            data["scene_id"] = self.scene_id
        if self.unknown_fields:
            data["unknown_fields"] = list(self.unknown_fields)
        if self.visible_state:
            data["visible_state"] = self.visible_state
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SkillChoiceSample:
        if not isinstance(data, Mapping):
            raise ContractError("SkillChoiceSample must be a mapping")
        leaked = set(data.keys()) & FORBIDDEN_FUTURE_SAMPLE_KEYS
        if leaked:
            raise ContractError(
                f"Forbidden future/post-action fields present in sample: {sorted(leaked)}"
            )
        allowed = {
            "schema_version",
            "id",
            "session_id",
            "episode_id",
            "frame_ref",
            "captured_mono_ms",
            "goal",
            "candidate_set_id",
            "candidates",
            "label",
            "label_source",
            "review_status",
            "scene_id",
            "unknown_fields",
            "visible_state",
        }
        unknown = set(data.keys()) - allowed
        if unknown:
            raise ContractError(f"Unknown SkillChoiceSample fields: {sorted(unknown)}")

        raw_candidates = data.get("candidates")
        if not isinstance(raw_candidates, list):
            raise ContractError("candidates must be a list")
        candidates = tuple(CandidateOption.from_dict(item) for item in raw_candidates)

        try:
            label_source = LabelSource(data.get("label_source"))
        except ValueError as exc:
            raise ContractError(f"Invalid label_source: {data.get('label_source')!r}") from exc

        try:
            review_status = ReviewStatus(data.get("review_status"))
        except ValueError as exc:
            raise ContractError(f"Invalid review_status: {data.get('review_status')!r}") from exc

        raw_label = data.get("label")
        label = dict(raw_label) if isinstance(raw_label, Mapping) else raw_label
        raw_unknown = data.get("unknown_fields", [])
        if not isinstance(raw_unknown, list):
            raise ContractError("unknown_fields must be a JSON list")
        raw_state = data.get("visible_state", {})
        if not isinstance(raw_state, Mapping):
            raise ContractError("visible_state must be a mapping")

        return cls(
            schema_version=data.get("schema_version", ""),  # type: ignore[arg-type]
            id=data.get("id", ""),  # type: ignore[arg-type]
            session_id=data.get("session_id", ""),  # type: ignore[arg-type]
            episode_id=data.get("episode_id", ""),  # type: ignore[arg-type]
            frame_ref=data.get("frame_ref", ""),  # type: ignore[arg-type]
            captured_mono_ms=data.get("captured_mono_ms", -1),  # type: ignore[arg-type]
            goal=data.get("goal", ""),  # type: ignore[arg-type]
            candidate_set_id=data.get("candidate_set_id", ""),  # type: ignore[arg-type]
            candidates=candidates,
            label=label,  # type: ignore[arg-type]
            label_source=label_source,
            review_status=review_status,
            scene_id=data.get("scene_id"),
            unknown_fields=tuple(raw_unknown),
            visible_state=dict(raw_state),
        )
