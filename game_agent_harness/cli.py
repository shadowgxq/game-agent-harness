"""Unified CLI entry point for Game Agent Harness (V3.0).

Commands:
  doctor            Validate configs, pure-vision constraints, and local environment
  dataset           Validate, deduplicate, group-split, freeze, or export SFT records
  eval              Run offline evaluation and generate Markdown report
  train             Check training environment or build reproducible P2 manifest
  sim               Run INPUT_VARIATION locked vs bounded FakeInput simulation
  run               Run controlled offline/replay Runtime loop (FakeInput default)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import sys
from typing import Any, Optional, Sequence

from game_agent_harness.clock import FakeClock, SystemClock
from game_agent_harness.config import load_dataset_config, load_runtime_config
from game_agent_harness.contracts import CandidateOption, Observation
from game_agent_harness.dataset import (
    deduplicate_samples,
    freeze_dataset_bundle,
    load_samples_jsonl,
    validate_dataset,
)
from game_agent_harness.evals import (
    PredictionRecord,
    evaluate_predictions,
    render_eval_report_markdown,
)
from game_agent_harness.input_service import FakeInputService
from game_agent_harness.input_variation import (
    ActionEnvelope,
    KeyPulseSpec,
    MouseTrajectorySpec,
    Point2D,
    Rect2D,
    TimingVariationParams,
    VariationMode,
    generate_key_pulse_schedule,
    generate_mouse_trajectory,
)
from game_agent_harness.logging_store import JsonlEventLogger
from game_agent_harness.manager import build_manager_client
from game_agent_harness.perception import (
    OpenCVTemplateLocator,
    ScenePerception,
    load_scene_spec_yaml,
)
from game_agent_harness.risk_guard import RiskGuard
from game_agent_harness.runtime import AgentRuntime, RuleWorker, WorkerClient
from game_agent_harness.training import (
    build_training_run_manifest,
    check_training_environment,
    load_frozen_split_sft_records,
)
from game_agent_harness.worker import LlamaCppWorkerClient


def _cmd_doctor(args: argparse.Namespace) -> int:
    rt_cfg = load_runtime_config(
        args.config,
        hardware_overlay_path=args.hardware_overlay,
        game_overlay_path=args.game_overlay,
    )
    ds_cfg = load_dataset_config(args.dataset_config) if args.dataset_config else None
    train_env = check_training_environment()

    report: dict[str, Any] = {
        "status": "ok",
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "runtime_config": {
            "profile": rt_cfg.profile,
            "mode": rt_cfg.mode,
            "live_input": rt_cfg.live_input,
            "environment_kind": rt_cfg.environment["kind"],
            "gameplay_state_source": rt_cfg.environment["gameplay_state_source"],
            "capture_backend": rt_cfg.capture["backend"],
            "input_backend": rt_cfg.input["backend"],
            "manager_provider": rt_cfg.manager["provider"],
            "risk_guard_required": rt_cfg.risk_guard["required"],
        },
        "dataset_config": (
            {"experiment_id": ds_cfg.experiment_id, "schema_version": ds_cfg.schema_version}
            if ds_cfg
            else None
        ),
        "training_environment": train_env.to_dict(),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _cmd_dataset_validate(args: argparse.Namespace) -> int:
    samples = load_samples_jsonl(Path(args.samples))
    audit = validate_dataset(samples, root_dir=Path(args.root))
    print(
        json.dumps(
            {
                "total_samples": audit.total_samples,
                "unique_sessions": audit.unique_sessions,
                "multichoice_count": audit.multichoice_count,
                "passive_label_count": audit.passive_label_count,
                "duplicate_sample_ids": list(audit.duplicate_sample_ids),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _cmd_dataset_freeze(args: argparse.Namespace) -> int:
    samples = load_samples_jsonl(Path(args.samples))
    root = Path(args.root)
    deduped, removed = deduplicate_samples(samples, root_dir=root)
    manifest = freeze_dataset_bundle(
        deduped,
        root_dir=root,
        output_dir=Path(args.output),
        seed=args.seed,
        metadata={"removed_duplicates": removed},
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


def _cmd_dataset_export_sft(args: argparse.Namespace) -> int:
    records, _ = load_frozen_split_sft_records(
        Path(args.curated_dir),
        image_root=Path(args.image_root),
        split_name=args.split,
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"exported": len(records), "split": args.split, "output": str(out)}, indent=2))
    return 0


def _cmd_eval_offline(args: argparse.Namespace) -> int:
    samples = load_samples_jsonl(Path(args.samples))
    preds: list[PredictionRecord] = []
    for line in Path(args.predictions).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        preds.append(
            PredictionRecord(
                sample_id=obj["sample_id"],
                raw_output=obj.get("raw_output", ""),
                latency_ms=float(obj.get("latency_ms", 0.0)),
                timed_out=bool(obj.get("timed_out", False)),
                expired=bool(obj.get("expired", False)),
            )
        )
    summary = evaluate_predictions(samples, preds)
    md = render_eval_report_markdown(
        summary,
        run_id=args.run_id,
        model_label=args.model_label,
        split_name=args.split_name,
    )
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")
    print(md)
    return 0


def _cmd_train_check(_args: argparse.Namespace) -> int:
    print(json.dumps(check_training_environment().to_dict(), ensure_ascii=False, indent=2))
    return 0


def _cmd_train_plan(args: argparse.Namespace) -> int:
    ds_cfg = load_dataset_config(args.dataset_config)
    manifest = build_training_run_manifest(
        ds_cfg,
        curated_dir=Path(args.curated_dir),
        image_root=Path(args.image_root),
        mode=args.mode,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


def _cmd_sim_input_variation(args: argparse.Namespace) -> int:
    bounds = Rect2D(0.0, 0.0, 640.0, 360.0)
    env = ActionEnvelope(
        session_id="cli_sim",
        guard_epoch=1,
        plan_generation=1,
        candidate_set_id="cs_sim",
        observation_id="obs_sim",
        action_id="act_sim",
        expires_mono_ms=5000,
        master_seed=args.seed,
    )
    mouse_locked = generate_mouse_trajectory(
        env,
        MouseTrajectorySpec(Point2D(40.0, 180.0), Point2D(560.0, 180.0), bounds, 200, 10, VariationMode.LOCKED),
        start_mono_ms=1000,
    )
    mouse_bounded = generate_mouse_trajectory(
        env,
        MouseTrajectorySpec(
            Point2D(40.0, 180.0),
            Point2D(560.0, 180.0),
            bounds,
            200,
            10,
            VariationMode.BOUNDED,
            max_offset=40.0,
            offset_ratio=0.2,
        ),
        start_mono_ms=1000,
    )
    pulses = (
        KeyPulseSpec("right", 100, 150, 90, 110, 135, 165, VariationMode.BOUNDED),
        KeyPulseSpec("right", 100, 0, 90, 110, 0, 0, VariationMode.BOUNDED),
    )
    keys_bounded = generate_key_pulse_schedule(
        env,
        pulses,
        TimingVariationParams(rho=0.6, alpha_h=0.1, alpha_g=0.1),
        start_mono_ms=1000,
    )
    print(
        json.dumps(
            {
                "seed": args.seed,
                "mouse_locked_points": len(mouse_locked.events),
                "mouse_locked_hash": mouse_locked.events_hash,
                "mouse_bounded_points": len(mouse_bounded.events),
                "mouse_bounded_hash": mouse_bounded.events_hash,
                "key_bounded_events": len(keys_bounded.events),
                "key_bounded_hash": keys_bounded.events_hash,
            },
            indent=2,
        )
    )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = load_runtime_config(
        args.config,
        hardware_overlay_path=args.hardware_overlay,
        game_overlay_path=args.game_overlay,
    )
    clock = FakeClock(start_mono_ms=1000) if args.fake_clock else SystemClock()
    fake_input = FakeInputService(clock, lease_duration_ms=cfg.runtime["input_lease_ms"])
    guard = RiskGuard(clock, fake_input, max_observation_age_ms=cfg.runtime["max_observation_age_ms"])
    manager = build_manager_client(cfg, clock)

    worker: WorkerClient
    if args.worker == "llama-cpp":
        worker = LlamaCppWorkerClient(
            url=args.worker_url or cfg.worker["url"],
            model=args.worker_model or cfg.worker["model"],
            frame_root=Path(args.frame_root) if args.frame_root else None,
            enable_thinking=cfg.worker["enable_thinking"],
            max_tokens=cfg.worker["max_tokens"],
            deadline_ms=cfg.worker["deadline_ms"],
        )
    else:
        worker = RuleWorker()

    perception: Optional[ScenePerception] = None
    scene_id = "room_a"
    if args.scene_config:
        scene_spec = load_scene_spec_yaml(args.scene_config)
        scene_id = scene_spec.scene_id
        perception = ScenePerception(scene_spec, locator=OpenCVTemplateLocator())

    runtime = AgentRuntime(
        cfg,
        clock,
        guard,
        fake_input,
        manager=manager,
        worker=worker,
        session_id=args.session_id,
    )
    logger = JsonlEventLogger(Path(args.log_file), clock) if args.log_file else None

    obs0 = Observation("obs_0", args.session_id, clock.now_mono_ms(), "fixture://obs_0.png", scene_id=scene_id)
    guard.arm(obs0, environment_kind="sandbox", live_input=False, window_focused=True)
    plan = runtime.request_plan(obs0, goal_hint=args.goal)
    runtime.accept_plan(plan)

    default_options = (
        CandidateOption("a", "traverse_edge", {"edge_id": "E01", "key": "right"}, "P0->P1"),
        CandidateOption("wait", "wait_and_observe", {}, "等待新画面"),
    )
    for step_idx in range(args.ticks):
        if isinstance(clock, FakeClock) and step_idx > 0:
            clock.advance(40)
        obs = Observation(
            f"obs_{step_idx + 1}",
            args.session_id,
            clock.now_mono_ms(),
            f"fixture://obs_{step_idx + 1}.png",
            scene_id=scene_id,
        )
        options = (
            perception.build_candidates(obs, blocked_edges=tuple(runtime.blocked_edges))
            if perception is not None
            else default_options
        )
        ev = runtime.step(obs, candidate_options=options, skill_duration_ms=60)
        if logger is not None:
            logger.log(
                "runtime_tick",
                {"tick": step_idx, "guard_state": guard.state.value, "risk_event": ev.kind if ev else None},
            )
    # Clean stop at end of dry run
    guard.trigger_stop("session_complete", force_stop_session=True)
    print(
        json.dumps(
            {
                "session_id": args.session_id,
                "mode": cfg.mode,
                "live_input": cfg.live_input,
                "worker": args.worker,
                "scene_id": scene_id,
                "ticks": args.ticks,
                "guard_state": guard.state.value,
                "completed_skills": len(runtime.results),
                "held_controls_after_stop": list(fake_input.held_controls.keys()),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="game-agent-harness", description="Game Agent Harness V3.0 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Validate configs and inspect local environment")
    p_doc.add_argument("--config", default="configs/ori2.yaml")
    p_doc.add_argument("--hardware-overlay", default=None)
    p_doc.add_argument("--game-overlay", default=None)
    p_doc.add_argument("--dataset-config", default="configs/dataset_500.yaml")
    p_doc.set_defaults(func=_cmd_doctor)

    p_ds = sub.add_parser("dataset", help="skill_choice_v1 dataset tools")
    ds_sub = p_ds.add_subparsers(dest="dataset_cmd", required=True)

    p_ds_val = ds_sub.add_parser("validate", help="Validate samples JSONL and images")
    p_ds_val.add_argument("--samples", required=True)
    p_ds_val.add_argument("--root", required=True)
    p_ds_val.set_defaults(func=_cmd_dataset_validate)

    p_ds_frz = ds_sub.add_parser("freeze", help="Deduplicate, session-split, and freeze bundle")
    p_ds_frz.add_argument("--samples", required=True)
    p_ds_frz.add_argument("--root", required=True)
    p_ds_frz.add_argument("--output", required=True)
    p_ds_frz.add_argument("--seed", type=int, default=37)
    p_ds_frz.set_defaults(func=_cmd_dataset_freeze)

    p_ds_sft = ds_sub.add_parser("export-sft", help="Export frozen split to TRL vision SFT JSONL")
    p_ds_sft.add_argument("--curated-dir", required=True)
    p_ds_sft.add_argument("--image-root", required=True)
    p_ds_sft.add_argument("--split", choices=("train", "validation", "test"), default="train")
    p_ds_sft.add_argument("--output", required=True)
    p_ds_sft.set_defaults(func=_cmd_dataset_export_sft)

    p_eval = sub.add_parser("eval", help="Offline evaluation and report generation")
    eval_sub = p_eval.add_subparsers(dest="eval_cmd", required=True)
    p_ev_off = eval_sub.add_parser("offline", help="Evaluate predictions JSONL against samples JSONL")
    p_ev_off.add_argument("--samples", required=True)
    p_ev_off.add_argument("--predictions", required=True)
    p_ev_off.add_argument("--run-id", default="offline_eval")
    p_ev_off.add_argument("--model-label", default="baseline")
    p_ev_off.add_argument("--split-name", default="validation")
    p_ev_off.add_argument("--output", default=None)
    p_ev_off.set_defaults(func=_cmd_eval_offline)

    p_tr = sub.add_parser("train", help="P2 training environment check and manifest planning")
    tr_sub = p_tr.add_subparsers(dest="train_cmd", required=True)
    p_tr_chk = tr_sub.add_parser("check", help="Check GPU/CUDA/training library availability")
    p_tr_chk.set_defaults(func=_cmd_train_check)

    p_tr_plan = tr_sub.add_parser("plan", help="Build reproducible P2 smoke/full training manifest")
    p_tr_plan.add_argument("--dataset-config", default="configs/dataset_500.yaml")
    p_tr_plan.add_argument("--curated-dir", required=True)
    p_tr_plan.add_argument("--image-root", required=True)
    p_tr_plan.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    p_tr_plan.set_defaults(func=_cmd_train_plan)

    p_sim = sub.add_parser("sim", help="Offline FakeInput simulations")
    sim_sub = p_sim.add_subparsers(dest="sim_cmd", required=True)
    p_sim_iv = sim_sub.add_parser("input-variation", help="Compare locked vs bounded schedules")
    p_sim_iv.add_argument("--seed", type=int, default=37)
    p_sim_iv.set_defaults(func=_cmd_sim_input_variation)

    p_run = sub.add_parser("run", help="Run controlled offline/replay Runtime dry-run")
    p_run.add_argument("--config", default="configs/ori2.yaml")
    p_run.add_argument("--hardware-overlay", default=None)
    p_run.add_argument("--game-overlay", default=None)
    p_run.add_argument("--scene-config", default=None, help="Optional YAML scene calibration / generic skills config")
    p_run.add_argument("--worker", choices=("rule", "llama-cpp"), default="rule")
    p_run.add_argument("--worker-url", default=None)
    p_run.add_argument("--worker-model", default=None)
    p_run.add_argument("--frame-root", default=None)
    p_run.add_argument("--session-id", default="cli_session")
    p_run.add_argument("--goal", default="到达目标平台")
    p_run.add_argument("--ticks", type=int, default=4)
    p_run.add_argument("--fake-clock", action="store_true", default=True)
    p_run.add_argument("--log-file", default=None)
    p_run.set_defaults(func=_cmd_run)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
