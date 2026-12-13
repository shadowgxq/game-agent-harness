"""Layered YAML configuration loader and strict V3.0 safety/pure-vision validator."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import yaml

PathLike = Union[str, Path]


class ConfigError(ValueError):
    """Raised when configuration loading, schema checking, or safety validation fails."""


FORBIDDEN_CONFIG_KEYS = frozenset(
    {
        "allow_memory_read",
        "memory_read",
        "read_process_memory",
        "dll_inject",
        "process_hook",
        "graphics_hook",
        "packet_intercept",
        "packet_modify",
        "client_modify",
        "bypass_anticheat",
        "anticheat_evasion",
        "auto_solve_captcha",
        "auto_dismiss_penalty",
        "humanized_evasion",
        "fake_mistakes",
    }
)

ALLOWED_CAPTURE_BACKENDS = frozenset(
    {
        "dxcam_desktop_duplication",
        "windows_graphics_capture",
        "offline_video",
        "offline_screenshot",
        "fixture_frames",
    }
)

ALLOWED_CAPTURE_SOURCES = frozenset({"os_screen", "recorded_frames", "fixture"})
ALLOWED_MODES = frozenset({"observe", "replay", "live"})
ALLOWED_ENVIRONMENT_KINDS = frozenset({"single_player", "sandbox", "offline_recording", "maplestory_n_window"})
ALLOWED_INPUT_BACKENDS = frozenset({"fake", "sendinput_win32"})
ALLOWED_POLICY_DIVERSITY_MODES = frozenset({"deterministic", "seeded_sandbox"})

RUNTIME_SCHEMA: dict[str, Any] = {
    "schema_version": int,
    "profile": str,
    "mode": str,
    "live_input": bool,
    "environment": {
        "game_id": str,
        "kind": str,
        "authorization_reference": (str, type(None)),
        "gameplay_state_source": str,
    },
    "hardware": {
        "profile": str,
        "gpu_name": (str, type(None)),
        "vram_gb": int,
        "validation_status": str,
    },
    "capture": {
        "source": str,
        "backend": str,
        "client_size": list,
        "target_hz": int,
        "perception_hz": int,
        "video_mode": bool,
        "frame_queue_size": int,
        "keyframe_hz": int,
        "ring_seconds": int,
    },
    "perception": {
        "backend": str,
        "yolo_enabled": bool,
    },
    "runtime": {
        "control_hz": int,
        "rolling_window_ms": int,
        "max_observation_age_ms": int,
        "input_lease_ms": int,
        "max_active_skills": int,
        "max_pending_choices": int,
        "max_candidate_options": int,
        "landing_samples": int,
        "target_stable_ms": int,
        "max_same_edge_failures": int,
        "no_progress_skills": int,
        "max_failed_reviews": int,
        "prefetch_enabled": bool,
    },
    "input": {
        "backend": str,
    },
    "worker": {
        "url": str,
        "model": str,
        "profile": str,
        "enable_thinking": bool,
        "context_tokens": int,
        "image_size": list,
        "max_images": int,
        "max_tokens": int,
        "deadline_ms": int,
        "max_inflight": int,
        "checkpoint_manifest": (str, type(None)),
    },
    "manager": {
        "sol": str, "luna": str, "research": str,
        "review_check_s": int, "deadline_ms": int, "plan_ttl_s": int,
        "search_timeout_s": int, "search_queries": int,
        "search_cooldown_s": int, "search_sources": int,
    },
    "risk_guard": {
        "required": bool,
        "manual_rearm_required": bool,
        "auto_resume": bool,
        "visible_ui_backend": str,
        "on_unknown_modal": str,
        "on_stale_observation": str,
        "on_focus_lost": str,
        "evidence_write_async": bool,
        "release_failure_action": str,
        "allowed_live_environment_kinds": list,
    },
    "policy_diversity": {
        "enabled": bool,
        "mode": str,
        "seed": (int, type(None)),
        "allowed_scope": str,
    },
    "budget": {
        "max_session_usd": (int, float),
        "max_calls_rolling_hour": int,
    },
    "logging": {
        "timezone": str,
        "save_failure_clips": bool,
        "save_full_session": bool,
    },
}

DATASET_SCHEMA: dict[str, Any] = {
    "schema_version": str,
    "experiment_id": str,
    "status": str,
    "sources": {
        "allowed_kinds": list,
        "gameplay_state_source": str,
        "raw_root": str,
        "record_input_events": bool,
        "input_events_role": str,
    },
    "curation": {
        "target_samples": int,
        "approved_only": bool,
        "label_source": str,
        "require_candidate_snapshot": bool,
        "require_candidate_descriptions": bool,
        "require_multichoice_subset": bool,
        "exclude_risk_and_sensitive_scenes": bool,
        "output_root": str,
    },
    "split": {
        "group_by": str,
        "keep_related_episodes_together": bool,
        "ratios": {
            "train": (int, float),
            "validation": (int, float),
            "test": (int, float),
        },
        "seed": int,
        "exact_counts_required": bool,
        "freeze_test": bool,
    },
    "input": {
        "max_images": int,
        "image_size_candidate": list,
        "preserve_task_context": bool,
        "include_goal": bool,
        "include_candidate_descriptions": bool,
        "future_information_allowed": bool,
        "max_length": (int, type(None)),
        "validate_actual_image_tokens": bool,
    },
    "annotation_helpers": {
        "yolo_enabled": bool,
        "sam2_enabled": bool,
        "teacher_labels_require_human_review": bool,
    },
    "training": {
        "backend": str,
        "base_model": str,
        "base_revision": (str, type(None)),
        "resolve_and_record_revision_before_run": bool,
        "precision": str,
        "load_in_4bit": bool,
        "per_device_batch_size": int,
        "gradient_accumulation_steps": int,
        "gradient_checkpointing": bool,
        "freeze_vision": bool,
        "lora_target": str,
        "lora_rank": int,
        "lora_alpha": int,
        "learning_rate": (int, float),
        "epochs": int,
        "assistant_answer_loss_only": bool,
        "verify_supervised_tokens": bool,
        "seed": int,
        "output_root": str,
    },
    "smoke": {
        "optimizer_steps": int,
        "source_split": str,
        "include_backward_and_optimizer": bool,
        "verify_eval_save_reload": bool,
        "record_peak_vram": bool,
        "record_actual_samples_per_second": bool,
        "restart_from_clean_base_for_full_run": bool,
    },
    "evaluation": {
        "baseline_required": bool,
        "compare_same_base_size_and_revision": bool,
        "compare_same_precision_and_quantization": bool,
        "validation_selects_checkpoint": bool,
        "test_after_checkpoint_frozen": bool,
        "deployment_retest_required": bool,
        "automatic_deployment": bool,
    },
    "fallback": {
        "candidate_model": str,
        "automatic": bool,
        "require_matching_new_baseline": bool,
        "allow_automatic_paid_compute": bool,
    },
}


def deep_merge(base: Mapping[str, Any], overlay: Mapping[str, Any]) -> dict[str, Any]:
    """Deep-merge dictionaries; lists and scalars are replaced wholesale."""
    merged: dict[str, Any] = copy.deepcopy(dict(base))
    for key, value in overlay.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, Mapping)
        ):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _load_yaml_mapping(path: PathLike) -> dict[str, Any]:
    file_path = Path(path)
    if not file_path.is_file():
        raise ConfigError(f"Config file not found: {file_path}")
    try:
        raw = yaml.safe_load(file_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {file_path}: {exc}") from exc
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError(f"Config root in {file_path} must be a mapping")
    return raw


def _scan_forbidden_keys(data: Mapping[str, Any], prefix: str = "") -> None:
    for key, value in data.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if str(key).lower() in FORBIDDEN_CONFIG_KEYS:
            raise ConfigError(f"Forbidden pure-vision/safety config key detected: {path}")
        if isinstance(value, Mapping):
            _scan_forbidden_keys(value, path)


def _matches_type(value: Any, expected: Any) -> bool:
    if isinstance(expected, tuple):
        return any(_matches_type(value, item) for item in expected)
    if expected is int:
        return isinstance(value, int) and not isinstance(value, bool)
    if expected is float:
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return isinstance(value, expected)


def _validate_schema(
    data: Mapping[str, Any],
    schema: Mapping[str, Any],
    prefix: str = "",
) -> None:
    if not isinstance(data, Mapping):
        raise ConfigError(f"{prefix or 'root'} must be a mapping")

    unknown = sorted(set(data.keys()) - set(schema.keys()))
    if unknown:
        full_keys = [f"{prefix}.{k}" if prefix else k for k in unknown]
        raise ConfigError(f"Unknown config fields: {full_keys}")

    missing = sorted(set(schema.keys()) - set(data.keys()))
    if missing:
        full_keys = [f"{prefix}.{k}" if prefix else k for k in missing]
        raise ConfigError(f"Missing required config fields: {full_keys}")

    for key, spec in schema.items():
        path = f"{prefix}.{key}" if prefix else key
        value = data[key]
        if isinstance(spec, Mapping):
            if not isinstance(value, Mapping):
                raise ConfigError(f"Field {path} must be a mapping")
            _validate_schema(value, spec, path)
        else:
            if not _matches_type(value, spec):
                raise ConfigError(
                    f"Field {path} has invalid type {type(value).__name__}; expected {spec}"
                )


def _validate_positive_pair(pair: Sequence[Any], field_name: str) -> None:
    if len(pair) != 2 or not all(
        isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in pair
    ):
        raise ConfigError(f"{field_name} must be a [width, height] list of two positive ints")


@dataclass(frozen=True)
class RuntimeConfig:
    """Validated V3.0 runtime configuration."""

    raw: dict[str, Any]

    @property
    def schema_version(self) -> int:
        return self.raw["schema_version"]

    @property
    def profile(self) -> str:
        return self.raw["profile"]

    @property
    def mode(self) -> str:
        return self.raw["mode"]

    @property
    def live_input(self) -> bool:
        return self.raw["live_input"]

    @property
    def environment(self) -> dict[str, Any]:
        return self.raw["environment"]

    @property
    def hardware(self) -> dict[str, Any]:
        return self.raw["hardware"]

    @property
    def capture(self) -> dict[str, Any]:
        return self.raw["capture"]

    @property
    def perception(self) -> dict[str, Any]:
        return self.raw["perception"]

    @property
    def runtime(self) -> dict[str, Any]:
        return self.raw["runtime"]

    @property
    def input(self) -> dict[str, Any]:
        return self.raw["input"]

    @property
    def worker(self) -> dict[str, Any]:
        return self.raw["worker"]

    @property
    def manager(self) -> dict[str, Any]:
        return self.raw["manager"]

    @property
    def risk_guard(self) -> dict[str, Any]:
        return self.raw["risk_guard"]

    @property
    def policy_diversity(self) -> dict[str, Any]:
        return self.raw["policy_diversity"]

    @property
    def budget(self) -> dict[str, Any]:
        return self.raw["budget"]

    @property
    def logging(self) -> dict[str, Any]:
        return self.raw["logging"]


@dataclass(frozen=True)
class DatasetConfig:
    """Validated V3.0 500-sample dataset & LoRA experiment configuration."""

    raw: dict[str, Any]

    @property
    def schema_version(self) -> str:
        return self.raw["schema_version"]

    @property
    def experiment_id(self) -> str:
        return self.raw["experiment_id"]


def _validate_runtime_invariants(cfg: Mapping[str, Any]) -> None:
    if cfg["schema_version"] != 3:
        raise ConfigError(f"schema_version must be 3, got {cfg['schema_version']!r}")

    mode = cfg["mode"]
    if mode not in ALLOWED_MODES:
        raise ConfigError(f"Invalid mode {mode!r}; allowed: {sorted(ALLOWED_MODES)}")

    env = cfg["environment"]
    if env["gameplay_state_source"] != "screen_pixels":
        raise ConfigError(
            "Pure-vision constraint violated: environment.gameplay_state_source must be 'screen_pixels'"
        )
    if env["kind"] not in ALLOWED_ENVIRONMENT_KINDS:
        raise ConfigError(
            f"Invalid environment.kind {env['kind']!r}; allowed: {sorted(ALLOWED_ENVIRONMENT_KINDS)}"
        )

    capture = cfg["capture"]
    if capture["source"] not in ALLOWED_CAPTURE_SOURCES:
        raise ConfigError(f"Invalid capture.source: {capture['source']!r}")
    if capture["backend"] not in ALLOWED_CAPTURE_BACKENDS:
        raise ConfigError(
            f"Capture backend {capture['backend']!r} is not on the reviewed non-injecting allowlist "
            f"{sorted(ALLOWED_CAPTURE_BACKENDS)}"
        )
    _validate_positive_pair(capture["client_size"], "capture.client_size")
    _validate_positive_pair(cfg["worker"]["image_size"], "worker.image_size")

    guard = cfg["risk_guard"]
    if guard["required"] is not True:
        raise ConfigError("risk_guard.required cannot be disabled")
    if guard["manual_rearm_required"] is not True:
        raise ConfigError("risk_guard.manual_rearm_required must be true")
    if guard["auto_resume"] is not False:
        raise ConfigError("risk_guard.auto_resume must be false")

    allowed_live_kinds = set(guard["allowed_live_environment_kinds"])
    if "offline_recording" in allowed_live_kinds:
        raise ConfigError("offline_recording can never be in allowed_live_environment_kinds")

    input_backend = cfg["input"]["backend"]
    if input_backend not in ALLOWED_INPUT_BACKENDS:
        raise ConfigError(f"Invalid input.backend: {input_backend!r}")

    live_input = cfg["live_input"]

    # Hard offline / replay / observe protection: cannot be overridden by CLI or overlays.
    if mode == "replay" or env["kind"] == "offline_recording":
        if live_input:
            raise ConfigError(
                "live_input=true is forbidden when mode='replay' or environment.kind='offline_recording'"
            )
        if input_backend != "fake":
            raise ConfigError(
                "Real input backend is forbidden when mode='replay' or environment.kind='offline_recording'"
            )

    if mode == "observe" and live_input:
        raise ConfigError("live_input=true is forbidden when mode='observe'")

    if env["kind"] == "maplestory_n_window":
        if (cfg["profile"] != "maplestory_n_task" or env["game_id"] != "maplestory_n"
                or capture["source"] != "os_screen"
                or capture["backend"] != "dxcam_desktop_duplication"
                or (live_input and (mode != "live" or input_backend != "sendinput_win32"
                                    or not env["authorization_reference"]))
                or (not live_input and input_backend != "fake")):
            raise ConfigError("Invalid MapleStory N window session")

    if live_input:
        if env["kind"] != "maplestory_n_window" and "maplestory" in env["game_id"].casefold():
            raise ConfigError("MapleStory live input requires a dedicated window task session")
        if env["kind"] not in allowed_live_kinds:
            raise ConfigError(
                f"environment.kind={env['kind']!r} is not permitted for live_input"
            )
        if cfg["policy_diversity"]["enabled"]:
            raise ConfigError(
                "policy_diversity.enabled must be false when live_input=true"
            )

    policy_div = cfg["policy_diversity"]
    if policy_div["mode"] not in ALLOWED_POLICY_DIVERSITY_MODES:
        raise ConfigError(f"Invalid policy_diversity.mode: {policy_div['mode']!r}")
    if policy_div["allowed_scope"] != "offline_or_sandbox_fake_input":
        raise ConfigError(
            "policy_diversity.allowed_scope must be 'offline_or_sandbox_fake_input'"
        )
    if policy_div["enabled"] and policy_div["seed"] is None:
        raise ConfigError("policy_diversity.seed must be set when policy_diversity.enabled=true")

    rt = cfg["runtime"]
    if rt["max_active_skills"] != 1:
        raise ConfigError("runtime.max_active_skills must be 1 in V3.0")
    if rt["max_pending_choices"] < 1:
        raise ConfigError("runtime.max_pending_choices must be >= 1")
    if rt["max_candidate_options"] < 2:
        raise ConfigError("runtime.max_candidate_options must be >= 2")
    if rt["max_observation_age_ms"] <= 0 or rt["input_lease_ms"] <= 0:
        raise ConfigError("runtime.max_observation_age_ms and input_lease_ms must be > 0")

    mgr = cfg["manager"]
    for key, value in mgr.items():
        if (isinstance(value, str) and not value.strip()) or (type(value) is int and value < 1):
            raise ConfigError(f"Invalid manager.{key}")
    if mgr["plan_ttl_s"] * 1000 <= mgr["deadline_ms"]:
        raise ConfigError("Plan lifetime must exceed review deadline")

    budget = cfg["budget"]
    if budget["max_session_usd"] < 0 or budget["max_calls_rolling_hour"] < 0:
        raise ConfigError("budget limits must be non-negative")

    if cfg["logging"]["timezone"] != "Asia/Shanghai":
        raise ConfigError("logging.timezone must be 'Asia/Shanghai'")


def load_runtime_config(
    base_path: PathLike,
    *,
    hardware_overlay_path: Optional[PathLike] = None,
    game_overlay_path: Optional[PathLike] = None,
    cli_overrides: Optional[Mapping[str, Any]] = None,
) -> RuntimeConfig:
    """Load and validate V3.0 runtime config in canonical merge order.

    Order: base -> at most one hardware overlay -> optional game overlay -> CLI overrides.
    """
    merged = _load_yaml_mapping(base_path)
    _scan_forbidden_keys(merged)

    if hardware_overlay_path is not None:
        hw_overlay = _load_yaml_mapping(hardware_overlay_path)
        _scan_forbidden_keys(hw_overlay)
        merged = deep_merge(merged, hw_overlay)

    if game_overlay_path is not None:
        game_overlay = _load_yaml_mapping(game_overlay_path)
        _scan_forbidden_keys(game_overlay)
        merged = deep_merge(merged, game_overlay)

    if cli_overrides is not None:
        if not isinstance(cli_overrides, Mapping):
            raise ConfigError("cli_overrides must be a mapping")
        _scan_forbidden_keys(cli_overrides)
        merged = deep_merge(merged, cli_overrides)

    _validate_schema(merged, RUNTIME_SCHEMA)
    _validate_runtime_invariants(merged)
    return RuntimeConfig(raw=merged)


def _validate_dataset_invariants(cfg: Mapping[str, Any]) -> None:
    if cfg["schema_version"] != "skill_choice_v1":
        raise ConfigError(
            f"dataset schema_version must be 'skill_choice_v1', got {cfg['schema_version']!r}"
        )
    if cfg["sources"]["gameplay_state_source"] != "screen_pixels":
        raise ConfigError("sources.gameplay_state_source must be 'screen_pixels'")
    if cfg["curation"]["approved_only"] is not True:
        raise ConfigError("curation.approved_only must be true")
    if cfg["split"]["freeze_test"] is not True:
        raise ConfigError("split.freeze_test must be true")

    ratios = cfg["split"]["ratios"]
    total_ratio = float(ratios["train"]) + float(ratios["validation"]) + float(ratios["test"])
    if abs(total_ratio - 1.0) > 1e-6:
        raise ConfigError(f"split.ratios must sum to 1.0, got {total_ratio}")
    for name, val in ratios.items():
        if val <= 0:
            raise ConfigError(f"split.ratios.{name} must be > 0")

    if cfg["input"]["future_information_allowed"] is not False:
        raise ConfigError("input.future_information_allowed must be false")
    _validate_positive_pair(cfg["input"]["image_size_candidate"], "input.image_size_candidate")

    if cfg["evaluation"]["automatic_deployment"] is not False:
        raise ConfigError("evaluation.automatic_deployment must be false")
    if cfg["fallback"]["allow_automatic_paid_compute"] is not False:
        raise ConfigError("fallback.allow_automatic_paid_compute must be false")


def load_dataset_config(
    path: PathLike,
    *,
    cli_overrides: Optional[Mapping[str, Any]] = None,
) -> DatasetConfig:
    """Load and validate V3.0 500-sample experiment configuration."""
    merged = _load_yaml_mapping(path)
    _scan_forbidden_keys(merged)

    if cli_overrides is not None:
        if not isinstance(cli_overrides, Mapping):
            raise ConfigError("cli_overrides must be a mapping")
        _scan_forbidden_keys(cli_overrides)
        merged = deep_merge(merged, cli_overrides)

    _validate_schema(merged, DATASET_SCHEMA)
    _validate_dataset_invariants(merged)
    return DatasetConfig(raw=merged)
