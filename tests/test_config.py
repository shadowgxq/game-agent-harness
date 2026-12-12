"""Unit tests for layered YAML config loader and hard safety/pure-vision invariants."""

from __future__ import annotations

from pathlib import Path

import pytest

from game_agent_harness.config import (
    ConfigError,
    deep_merge,
    load_dataset_config,
    load_runtime_config,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = REPO_ROOT / "configs"


def test_deep_merge_replaces_lists_and_merges_dicts() -> None:
    base = {"a": {"x": 1, "y": 2}, "items": [1, 2, 3]}
    overlay = {"a": {"y": 20, "z": 30}, "items": [9]}
    merged = deep_merge(base, overlay)
    assert merged == {"a": {"x": 1, "y": 20, "z": 30}, "items": [9]}
    # Originals must not be mutated
    assert base["a"]["y"] == 2
    assert base["items"] == [1, 2, 3]


def test_load_repository_runtime_configs_and_overlays() -> None:
    cfg = load_runtime_config(CONFIGS_DIR / "ori2.yaml")
    assert cfg.schema_version == 3
    assert cfg.mode == "observe"
    assert cfg.live_input is False
    assert cfg.manager["provider"] == "fixture"
    assert cfg.input["backend"] == "fake"

    cfg_8gb = load_runtime_config(
        CONFIGS_DIR / "ori2.yaml",
        hardware_overlay_path=CONFIGS_DIR / "hardware" / "8gb.yaml",
    )
    assert cfg_8gb.hardware["vram_gb"] == 8
    assert cfg_8gb.worker["profile"] == "qwen35_2b_q6_k"

    cfg_maple = load_runtime_config(
        CONFIGS_DIR / "ori2.yaml",
        hardware_overlay_path=CONFIGS_DIR / "hardware" / "6gb.yaml",
        game_overlay_path=CONFIGS_DIR / "maplestory_offline.yaml",
    )
    assert cfg_maple.mode == "replay"
    assert cfg_maple.environment["kind"] == "offline_recording"
    assert cfg_maple.live_input is False
    assert cfg_maple.input["backend"] == "fake"

    cloud_maple = load_runtime_config(
        CONFIGS_DIR / "ori2.yaml",
        game_overlay_path=CONFIGS_DIR / "maplestory_offline_cloud.yaml",
    )
    assert cloud_maple.manager["provider"] == "openai"
    assert cloud_maple.environment["kind"] == "offline_recording"
    assert cloud_maple.live_input is False
    assert cloud_maple.input["backend"] == "fake"

    maple_observe = load_runtime_config(
        CONFIGS_DIR / "ori2.yaml", game_overlay_path=CONFIGS_DIR / "maplestory_window_observe.yaml",
    )
    assert maple_observe.mode == "observe"
    assert maple_observe.environment["game_id"] == "maplestory_n"
    assert maple_observe.input["backend"] == "fake"
    assert maple_observe.live_input is False


def test_offline_and_replay_configs_reject_live_input_even_with_cli_override() -> None:
    with pytest.raises(ConfigError, match="live_input=true is forbidden"):
        load_runtime_config(
            CONFIGS_DIR / "ori2.yaml",
            game_overlay_path=CONFIGS_DIR / "maplestory_offline.yaml",
            cli_overrides={"live_input": True},
        )

    with pytest.raises(ConfigError, match="Real input backend is forbidden"):
        load_runtime_config(
            CONFIGS_DIR / "ori2.yaml",
            game_overlay_path=CONFIGS_DIR / "maplestory_offline.yaml",
            cli_overrides={"input": {"backend": "sendinput_win32"}},
        )

    # Observe mode also rejects live_input=True
    with pytest.raises(ConfigError, match="mode='observe'"):
        load_runtime_config(
            CONFIGS_DIR / "ori2.yaml",
            cli_overrides={"live_input": True},
        )


def test_pure_vision_and_risk_guard_invariants_cannot_be_disabled() -> None:
    with pytest.raises(ConfigError, match="Forbidden pure-vision/safety config key"):
        load_runtime_config(
            CONFIGS_DIR / "ori2.yaml",
            cli_overrides={"environment": {"allow_memory_read": True}},
        )

    with pytest.raises(ConfigError, match="gameplay_state_source"):
        load_runtime_config(
            CONFIGS_DIR / "ori2.yaml",
            cli_overrides={"environment": {"gameplay_state_source": "process_memory"}},
        )

    with pytest.raises(ConfigError, match="allowlist"):
        load_runtime_config(
            CONFIGS_DIR / "ori2.yaml",
            cli_overrides={"capture": {"backend": "obs_game_capture"}},
        )

    with pytest.raises(ConfigError, match="risk_guard.required"):
        load_runtime_config(
            CONFIGS_DIR / "ori2.yaml",
            cli_overrides={"risk_guard": {"required": False}},
        )

    with pytest.raises(ConfigError, match="auto_resume"):
        load_runtime_config(
            CONFIGS_DIR / "ori2.yaml",
            cli_overrides={"risk_guard": {"auto_resume": True}},
        )

    with pytest.raises(ConfigError, match="policy_diversity.enabled"):
        load_runtime_config(
            CONFIGS_DIR / "ori2.yaml",
            cli_overrides={
                "mode": "live",
                "live_input": True,
                "policy_diversity": {"enabled": True, "seed": 42},
            },
        )


def test_unknown_config_fields_are_rejected() -> None:
    with pytest.raises(ConfigError, match="Unknown config fields"):
        load_runtime_config(
            CONFIGS_DIR / "ori2.yaml",
            cli_overrides={"unexpected_top_level": 123},
        )

    with pytest.raises(ConfigError, match="Unknown config fields"):
        load_runtime_config(
            CONFIGS_DIR / "ori2.yaml",
            cli_overrides={"worker": {"unsupported_param": True}},
        )


def test_load_repository_dataset_config_and_invariants() -> None:
    ds = load_dataset_config(CONFIGS_DIR / "dataset_500.yaml")
    assert ds.schema_version == "skill_choice_v1"
    assert ds.experiment_id == "skill_choice_500_v1"

    with pytest.raises(ConfigError, match="future_information_allowed"):
        load_dataset_config(
            CONFIGS_DIR / "dataset_500.yaml",
            cli_overrides={"input": {"future_information_allowed": True}},
        )

    with pytest.raises(ConfigError, match="freeze_test"):
        load_dataset_config(
            CONFIGS_DIR / "dataset_500.yaml",
            cli_overrides={"split": {"freeze_test": False}},
        )

    with pytest.raises(ConfigError, match="Unknown config fields"):
        load_dataset_config(
            CONFIGS_DIR / "dataset_500.yaml",
            cli_overrides={"training": {"magic_turbo": True}},
        )
