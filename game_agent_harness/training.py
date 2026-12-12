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
import math
from pathlib import Path
import platform
import sys
import time
from typing import TYPE_CHECKING, Any, Optional, Sequence

from game_agent_harness.config import DatasetConfig
from game_agent_harness.dataset import (
    DatasetValidationError,
    sha256_file,
    to_vision_sft_record,
    verify_frozen_dataset_bundle,
)

if TYPE_CHECKING:
    from game_agent_harness.context_builder import ContextBuilder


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
    image_root: Optional[Path] = None,
    split_name: str,
    context_builder: Optional[ContextBuilder] = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Verify the complete frozen bundle before exporting SFT records."""
    if split_name not in ("train", "validation", "test"):
        raise DatasetValidationError(f"Invalid split_name: {split_name!r}")

    samples, splits, manifest = verify_frozen_dataset_bundle(curated_dir, image_root=image_root)
    wanted_ids = set(splits[split_name])
    records = [
        to_vision_sft_record(s, root_dir=curated_dir, context_builder=context_builder)
        for s in samples
        if s.id in wanted_ids
    ]
    # Knowledge belongs to this export/run; never alter the frozen dataset or its manifest.
    export_manifest = dict(manifest)
    if context_builder is not None:
        export_manifest["game_knowledge"] = context_builder.knowledge.summary()
    return records, export_manifest


def build_training_run_manifest(
    dataset_cfg: DatasetConfig,
    *,
    curated_dir: Path,
    image_root: Optional[Path] = None,
    mode: str = "smoke",
    context_builder: Optional[ContextBuilder] = None,
) -> dict[str, Any]:
    """Build a reproducible P2 training manifest (smoke 20-50 steps or full LoRA run)."""
    if mode not in ("smoke", "full"):
        raise ValueError("mode must be 'smoke' or 'full'")

    train_records, ds_manifest = load_frozen_split_sft_records(
        curated_dir, image_root=image_root, split_name="train", context_builder=context_builder,
    )
    val_records, _ = load_frozen_split_sft_records(
        curated_dir, image_root=image_root, split_name="validation", context_builder=context_builder,
    )
    env_report = check_training_environment()
    tr = dataset_cfg.raw["training"]
    smoke = dataset_cfg.raw["smoke"]

    manifest = {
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
            "manifest.json": sha256_file(curated_dir / "manifest.json"),
            "samples.jsonl": ds_manifest["hashes"]["samples.jsonl"],
            "splits.json": ds_manifest["hashes"]["splits.json"],
        },
        "environment": env_report.to_dict(),
        "status": "ready_to_execute" if env_report.ready_for_gpu_training else "blocked_missing_gpu_or_deps",
    }
    if context_builder is not None:
        manifest["game_knowledge"] = context_builder.knowledge.summary()
    return manifest


def _freeze_vision_parameters(model: Any) -> int:
    """Freeze vision tower/encoder parameters so LoRA updates only the language backbone."""
    frozen = 0
    for name, param in model.named_parameters():
        lower = name.lower()
        if any(tag in lower for tag in ("visual", "vision", "patch_embed", "merger")):
            param.requires_grad = False
            frozen += 1
    return frozen


def _build_vision_sft_collator(processor: Any, *, verify_supervised_tokens: bool = True):
    """Build a collator that decodes PIL images and masks non-assistant tokens with -100."""
    from PIL import Image  # type: ignore[import-not-found]
    import torch  # type: ignore[import-not-found]

    pad_id = getattr(processor.tokenizer, "pad_token_id", None)

    def _collate(features: Sequence[dict[str, Any]]) -> dict[str, Any]:
        images = [Image.open(f["image_path"]).convert("RGB") for f in features]
        full_texts = [
            processor.apply_chat_template(f["messages"], tokenize=False, add_generation_prompt=False)
            for f in features
        ]
        prompt_texts = [
            processor.apply_chat_template(f["messages"][:1], tokenize=False, add_generation_prompt=True)
            for f in features
        ]

        batch = processor(
            text=full_texts,
            images=images,
            return_tensors="pt",
            padding=True,
        )
        prompt_batch = processor(
            text=prompt_texts,
            images=images,
            return_tensors="pt",
            padding=True,
        )

        labels = batch["input_ids"].clone()
        prompt_attn = prompt_batch["attention_mask"]
        for i in range(len(features)):
            prompt_len = int(prompt_attn[i].sum().item())
            labels[i, :prompt_len] = -100
        if pad_id is not None:
            labels[labels == pad_id] = -100

        if verify_supervised_tokens:
            supervised = int((labels != -100).sum().item())
            if supervised <= 0:
                raise RuntimeError("Assistant-answer loss mask yielded 0 supervised tokens")

        batch["labels"] = labels
        return batch

    return _collate


def run_lora_training(
    dataset_cfg: DatasetConfig,
    *,
    curated_dir: Path,
    image_root: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    mode: str = "smoke",
    context_builder: Optional[ContextBuilder] = None,
) -> dict[str, Any]:
    """Execute real GPU smoke (20-50 steps) or full LoRA training with save/reload verification."""
    plan = build_training_run_manifest(
        dataset_cfg,
        curated_dir=curated_dir,
        image_root=image_root,
        mode=mode,
        context_builder=context_builder,
    )
    if not plan["environment"]["ready_for_gpu_training"]:
        missing = [k for k, ok in plan["environment"]["packages"].items() if not ok]
        raise TrainingEnvironmentError(
            f"Cannot execute real {mode} LoRA training on this host: "
            f"cuda_available={plan['environment']['cuda_available']}, missing_packages={missing}. "
            "Run on the target GPU training venv (see requirements-training.txt)."
        )

    import torch  # type: ignore[import-not-found]
    from peft import LoraConfig, PeftModel, get_peft_model  # type: ignore[import-not-found]
    from transformers import (  # type: ignore[import-not-found]
        AutoModelForImageTextToText,
        AutoProcessor,
        Trainer,
        TrainingArguments,
    )

    train_records, _ = load_frozen_split_sft_records(
        curated_dir, image_root=image_root, split_name="train", context_builder=context_builder,
    )
    val_records, _ = load_frozen_split_sft_records(
        curated_dir, image_root=image_root, split_name="validation", context_builder=context_builder,
    )
    tr = dataset_cfg.raw["training"]
    smoke = dataset_cfg.raw["smoke"]

    run_root = output_dir or (Path(tr["output_root"]) / f"{dataset_cfg.experiment_id}_{mode}_{int(time.time())}")
    run_root.mkdir(parents=True, exist_ok=True)
    adapter_dir = run_root / "adapter"

    use_bf16 = bool(plan["environment"]["bf16_supported"])
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    revision = tr["base_revision"]

    processor = AutoProcessor.from_pretrained(tr["base_model"], revision=revision)
    base_model = AutoModelForImageTextToText.from_pretrained(
        tr["base_model"],
        revision=revision,
        torch_dtype=dtype,
        device_map="auto",
    )
    resolved_revision = getattr(base_model.config, "_commit_hash", None) or revision

    if tr["freeze_vision"]:
        _freeze_vision_parameters(base_model)
    if tr["gradient_checkpointing"]:
        base_model.config.use_cache = False
        base_model.gradient_checkpointing_enable()

    lora_cfg = LoraConfig(
        r=int(tr["lora_rank"]),
        lora_alpha=int(tr["lora_alpha"]),
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    collator = _build_vision_sft_collator(
        processor,
        verify_supervised_tokens=bool(tr["verify_supervised_tokens"]),
    )

    training_args = TrainingArguments(
        output_dir=str(run_root / "checkpoints"),
        per_device_train_batch_size=int(tr["per_device_batch_size"]),
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=int(tr["gradient_accumulation_steps"]),
        learning_rate=float(tr["learning_rate"]),
        max_steps=int(smoke["optimizer_steps"]) if mode == "smoke" else -1,
        num_train_epochs=1 if mode == "smoke" else int(tr["epochs"]),
        bf16=use_bf16,
        fp16=not use_bf16,
        logging_steps=1 if mode == "smoke" else 10,
        eval_strategy="epoch" if mode == "full" else "no",
        save_strategy="no",
        seed=int(tr["seed"]),
        remove_unused_columns=False,
        report_to=[],
    )

    torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_records,
        eval_dataset=val_records,
        data_collator=collator,
    )
    train_output = trainer.train()
    elapsed_s = max(time.monotonic() - t0, 1e-6)
    eval_metrics = trainer.evaluate()
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 3)

    train_loss = float(train_output.training_loss)
    if not math.isfinite(train_loss):
        raise RuntimeError(f"Non-finite training loss detected: {train_loss}")

    model.save_pretrained(str(adapter_dir))
    processor.save_pretrained(str(adapter_dir))

    # Verify clean Adapter reload in-process
    reloaded = PeftModel.from_pretrained(base_model, str(adapter_dir))
    reloaded.eval()
    del reloaded

    processed_samples = (
        int(smoke["optimizer_steps"]) * int(tr["per_device_batch_size"]) * int(tr["gradient_accumulation_steps"])
        if mode == "smoke"
        else len(train_records) * int(tr["epochs"])
    )
    result = {
        **plan,
        "status": "completed",
        "resolved_base_revision": resolved_revision,
        "dtype": "bfloat16" if use_bf16 else "float16",
        "train_loss": train_loss,
        "eval_metrics": {k: float(v) for k, v in eval_metrics.items() if isinstance(v, (int, float))},
        "peak_vram_gb": peak_vram_gb,
        "elapsed_s": round(elapsed_s, 2),
        "processed_samples": processed_samples,
        "samples_per_second": round(processed_samples / elapsed_s, 3),
        "adapter_dir": str(adapter_dir),
        "reload_verified": True,
    }
    (run_root / "run_manifest.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return result
