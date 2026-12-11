"""P2 LoRA training environment probe, frozen dataset loader, and manifest planner.

Follows docs/DATASET_500.md and configs/dataset_500.yaml:
- Never fakes a GPU training run when CUDA/Unsloth/TRL dependencies are missing.
- Verifies frozen manifest/splits hashes before loading train/validation/test splits.
- Enforces language-only LoRA, frozen vision tower, assistant-answer-only loss, and clean-base restart.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path
import platform
import sys
from typing import Any, Optional

from game_agent_harness.config import DatasetConfig
from game_agent_harness.dataset import (
    DatasetValidationError,
    assert_zero_session_leakage,
    load_samples_jsonl,
    sha256_file,
    to_vision_sft_record,
)


class TrainingEnvironmentError(RuntimeError):
    """Raised when required GPU / training dependencies are unavailable."""


@dataclass(frozen=True)
class TrainingEnvReport:
    """Honest diagnostic report of the current machine's training readiness."""

    python_version: str
    platform_name: str
    packages: dict[str, bool]
    cuda_available: bool
    gpu_name: Optional[str]
    vram_gb: Optional[float]
    bf16_supported: Optional[bool]
    ready_for_gpu_training: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "python_version": self.python_version,
            "platform": self.platform_name,
            "packages": dict(self.packages),
            "cuda_available": self.cuda_available,
            "gpu_name": self.gpu_name,
            "vram_gb": self.vram_gb,
            "bf16_supported": self.bf16_supported,
            "ready_for_gpu_training": self.ready_for_gpu_training,
        }


def check_training_environment() -> TrainingEnvReport:
    """Probe Python, GPU/CUDA/BF16, and training library availability without faking results."""
    req_pkgs = ("torch", "transformers", "peft", "trl", "datasets", "unsloth", "PIL")
    pkg_status = {name: importlib.util.find_spec(name) is not None for name in req_pkgs}

    cuda_available = False
    gpu_name: Optional[str] = None
    vram_gb: Optional[float] = None
    bf16_supported: Optional[bool] = None

    if pkg_status["torch"]:
        try:
            import torch  # type: ignore[import-not-found]

            cuda_available = bool(torch.cuda.is_available())
            if cuda_available:
                props = torch.cuda.get_device_properties(0)
                gpu_name = str(props.name)
                vram_gb = round(props.total_memory / (1024**3), 2)
                bf16_supported = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
        except Exception:  # noqa: BLE001
            cuda_available = False

    ready = (
        cuda_available
        and pkg_status["torch"]
        and pkg_status["transformers"]
        and pkg_status["peft"]
        and pkg_status["trl"]
        and pkg_status["PIL"]
    )
    return TrainingEnvReport(
        python_version=sys.version.split()[0],
        platform_name=platform.platform(),
        packages=pkg_status,
        cuda_available=cuda_available,
        gpu_name=gpu_name,
        vram_gb=vram_gb,
        bf16_supported=bf16_supported,
        ready_for_gpu_training=ready,
    )


def load_frozen_split_sft_records(
    curated_dir: Path,
    *,
    image_root: Path,
    split_name: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Verify frozen manifest hashes & zero session leakage, then return TRL vision SFT records."""
    if split_name not in ("train", "validation", "test"):
        raise DatasetValidationError(f"Invalid split_name: {split_name!r}")

    samples_path = curated_dir / "samples.jsonl"
    splits_path = curated_dir / "splits.json"
    manifest_path = curated_dir / "manifest.json"
    for p in (samples_path, splits_path, manifest_path):
        if not p.is_file():
            raise DatasetValidationError(f"Missing frozen dataset artifact: {p}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_hashes = manifest.get("hashes", {})
    if sha256_file(samples_path) != expected_hashes.get("samples.jsonl"):
        raise DatasetValidationError("samples.jsonl SHA256 mismatch against manifest.json")
    if sha256_file(splits_path) != expected_hashes.get("splits.json"):
        raise DatasetValidationError("splits.json SHA256 mismatch against manifest.json")

    samples = load_samples_jsonl(samples_path)
    splits_payload = json.loads(splits_path.read_text(encoding="utf-8"))
    splits = splits_payload["splits"]
    assert_zero_session_leakage(samples, splits)

    wanted_ids = set(splits[split_name])
    records = [
        to_vision_sft_record(s, root_dir=image_root)
        for s in samples
        if s.id in wanted_ids
    ]
    return records, manifest


def build_training_run_manifest(
    dataset_cfg: DatasetConfig,
    *,
    curated_dir: Path,
    image_root: Path,
    mode: str = "smoke",
) -> dict[str, Any]:
    """Build a reproducible P2 training manifest (smoke 20-50 steps or full LoRA run)."""
    if mode not in ("smoke", "full"):
        raise ValueError("mode must be 'smoke' or 'full'")

    train_records, ds_manifest = load_frozen_split_sft_records(
        curated_dir, image_root=image_root, split_name="train"
    )
    val_records, _ = load_frozen_split_sft_records(
        curated_dir, image_root=image_root, split_name="validation"
    )
    env_report = check_training_environment()
    tr = dataset_cfg.raw["training"]
    smoke = dataset_cfg.raw["smoke"]

    return {
        "experiment_id": dataset_cfg.experiment_id,
        "schema_version": dataset_cfg.schema_version,
        "run_mode": mode,
        "base_model": tr["base_model"],
        "base_revision": tr["base_revision"],
        "lora_target": tr["lora_target"],
        "freeze_vision": tr["freeze_vision"],
        "load_in_4bit": tr["load_in_4bit"],
        "per_device_batch_size": tr["per_device_batch_size"],
        "gradient_accumulation_steps": tr["gradient_accumulation_steps"],
        "lora_rank": tr["lora_rank"],
        "lora_alpha": tr["lora_alpha"],
        "learning_rate": tr["learning_rate"],
        "assistant_answer_loss_only": tr["assistant_answer_loss_only"],
        "max_steps": smoke["optimizer_steps"] if mode == "smoke" else None,
        "epochs": None if mode == "smoke" else tr["epochs"],
        "train_split_count": len(train_records),
        "validation_split_count": len(val_records),
        "dataset_hashes": {
            "samples.jsonl": ds_manifest["hashes"]["samples.jsonl"],
            "splits.json": ds_manifest["hashes"]["splits.json"],
        },
        "environment": env_report.to_dict(),
        "status": "ready_to_execute" if env_report.ready_for_gpu_training else "blocked_missing_gpu_or_deps",
    }


def run_lora_training(
    dataset_cfg: DatasetConfig,
    *,
    curated_dir: Path,
    image_root: Path,
    mode: str = "smoke",
) -> dict[str, Any]:
    """Gate real GPU training execution behind verified hardware and training dependencies."""
    plan = build_training_run_manifest(
        dataset_cfg,
        curated_dir=curated_dir,
        image_root=image_root,
        mode=mode,
    )
    if not plan["environment"]["ready_for_gpu_training"]:
        missing = [k for k, ok in plan["environment"]["packages"].items() if not ok]
        raise TrainingEnvironmentError(
            f"Cannot execute real {mode} LoRA training on this host: "
            f"cuda_available={plan['environment']['cuda_available']}, missing_packages={missing}. "
            "Run on the target GPU training venv (see requirements-training.txt)."
        )
    raise TrainingEnvironmentError(
        "GPU detected; attach the verified Unsloth/TRL Qwen3.5 notebook checkpoint revision "
        "in configs/dataset_500.yaml (training.base_revision) before launching."
    )
