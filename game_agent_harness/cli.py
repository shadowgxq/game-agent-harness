"""Unified CLI entry point for Game Agent Harness (V3.0).

Commands:
  doctor            Validate configs, pure-vision constraints, and local environment
  knowledge         Validate or preview a local game knowledge package (no model calls)
  dataset           Validate, deduplicate, group-split, freeze, or export SFT records
  eval              Run offline evaluation and generate Markdown report
  train             Check training environment or build reproducible P2 manifest
  sim               Run INPUT_VARIATION locked vs bounded FakeInput simulation
  input-check       Verify keyboard and mouse delivery in a dedicated Windows test window
  live-observe      Run live desktop vision planning with FakeInput only
  run               Run controlled offline/replay Runtime loop (FakeInput default)
"""

from __future__ import annotations

import argparse
import base64
import json
import platform
import sys
import threading
import time
from contextlib import closing, nullcontext
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from typing import Any, Optional, Sequence

from game_agent_harness.capture import (
    CapturedFrame,
    CaptureError,
    OfflineFrameEntry,
    OfflineFrameSource,
    WindowsDesktopCaptureSource,
)
from game_agent_harness.clock import FakeClock, SystemClock
from game_agent_harness.config import load_dataset_config, load_runtime_config
from game_agent_harness.context_builder import ContextBuilder
from game_agent_harness.contracts import (
    CandidateOption,
    CandidateSnapshot,
    GuardState,
    Observation,
    Plan,
)
from game_agent_harness.dataset import (
    deduplicate_samples,
    freeze_dataset_bundle,
    load_samples_jsonl,
    resolve_dataset_path,
    sha256_file,
    validate_dataset,
    verify_frozen_dataset_bundle,
    verify_image_file,
)
from game_agent_harness.evals import (
    PredictionRecord,
    evaluate_predictions,
    render_eval_report_markdown,
)
from game_agent_harness.ingest import (
    extract_frames_from_video,
    generate_annotation_csv,
    import_annotations_csv,
    ingest_image_folder,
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
from game_agent_harness.knowledge import load_game_knowledge
from game_agent_harness.logging_store import JsonlEventLogger
from game_agent_harness.manager import ManagerError
from game_agent_harness.observer_model import LocalObserverModel
from game_agent_harness.perception import (
    OpenCVTemplateLocator,
    ScenePerception,
    TemplateRiskDetector,
    load_scene_spec_yaml,
)
from game_agent_harness.risk_guard import RiskGuard
from game_agent_harness.runtime import (
    AgentRuntime,
    FixtureManager,
    RuleWorker,
    WorkerClient,
)
from game_agent_harness.training import (
    build_training_run_manifest,
    check_training_environment,
    load_frozen_split_sft_records,
    run_lora_training,
)
from game_agent_harness.window_capture import WindowCapture
from game_agent_harness.window_locator import (
    enable_per_monitor_dpi_awareness,
    list_visible_windows,
)
from game_agent_harness.worker import (
    LlamaCppWorkerClient,
    WorkerDeadlineError,
    WorkerError,
)


def _load_context_builder(
    args: argparse.Namespace, *, expected_game_id: Optional[str] = None,
) -> Optional[ContextBuilder]:
    profile = getattr(args, "game_profile", None)
    expected_hash = getattr(args, "knowledge_sha256", None)
    preset = getattr(args, "key_preset", None)
    if not profile:
        if preset is not None:
            raise ValueError("--key-preset requires --game-profile")
        if expected_hash:
            raise ValueError("--knowledge-sha256 requires --game-profile")
        return None
    knowledge = load_game_knowledge(profile, expected_game_id=expected_game_id, key_preset=preset)
    if expected_hash and expected_hash != knowledge.content_sha256:
        raise ValueError("Game knowledge SHA256 mismatch; use the same package for the comparison")
    return ContextBuilder(knowledge)


def _cmd_knowledge_validate(args: argparse.Namespace) -> int:
    builder = _load_context_builder(args)
    assert builder is not None
    # Validate the complete configured capability set, not just an empty Worker view.
    capabilities = tuple(builder.knowledge.keybindings) + tuple(skill["id"] for skill in builder.knowledge.skills)
    previews = {
        role: builder.build(role, scene_id=builder.knowledge.scene["scene_id"],
                            candidate_skills=capabilities).metadata()
        for role in ("manager", "worker")
    }
    print(json.dumps({"status": "ok", **builder.knowledge.summary(), "contexts": previews},
                     ensure_ascii=False, indent=2))
    return 0


def _cmd_knowledge_preview(args: argparse.Namespace) -> int:
    builder = _load_context_builder(args)
    assert builder is not None
    context = builder.build(args.role, scene_id=args.scene_id,
                            candidate_skills=tuple(args.candidate_skill or ()))
    print(json.dumps({"metadata": context.metadata(), "text": context.text},
                     ensure_ascii=False, indent=2))
    return 0


def _cmd_key_scan(args: argparse.Namespace) -> int:
    from game_agent_harness.key_scan import calibrate, compare, format_changes

    if args.knowledge_cmd == "calibrate-keys":
        result = calibrate(args.image, args.key_preset, args.reference)
    else:
        image = args.image
        if args.pick_image:
            from tkinter import TclError, filedialog
            try:
                selected = filedialog.askopenfilename(
                    title="选择快捷键设置截图", filetypes=[("键位截图", "*.png *.jpg *.jpeg")])
            except TclError as exc:
                raise ValueError("无法打开文件选择器，请使用 --image 指定本地截图") from exc
            if not selected:
                return 0
            image = Path(selected)
        result = compare(image, args.key_preset, args.reference)
        if args.summary:
            print(format_changes(result))
            return 0
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _cmd_key_feedback(args: argparse.Namespace) -> int:
    from game_agent_harness.key_feedback import feedback_hint, read_report

    result = feedback_hint([read_report(path) for path in args.report])
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    rt_cfg = load_runtime_config(
        args.config,
        hardware_overlay_path=args.hardware_overlay,
        game_overlay_path=args.game_overlay,
    )
    ds_cfg = load_dataset_config(args.dataset_config) if args.dataset_config else None
    context_builder = _load_context_builder(args, expected_game_id=rt_cfg.environment["game_id"])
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
            "managers": rt_cfg.manager,
            "risk_guard_required": rt_cfg.risk_guard["required"],
        },
        "dataset_config": (
            {"experiment_id": ds_cfg.experiment_id, "schema_version": ds_cfg.schema_version}
            if ds_cfg
            else None
        ),
        "training_environment": train_env.to_dict(),
    }
    if context_builder is not None:
        report["game_knowledge"] = context_builder.knowledge.summary()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _cmd_capture_check(args: argparse.Namespace) -> int:
    """Check two separate DXGI frames in memory; don't save or send desktop pixels."""
    if not 0 < args.timeout <= 30:
        raise ValueError("--timeout must be in (0, 30] seconds")
    clock = SystemClock()
    frames = []
    duplicates = 0
    deadline = time.perf_counter() + args.timeout
    try:
        with WindowsDesktopCaptureSource(
            clock, region=tuple(args.region), device_index=args.device_index,
            output_index=args.output_index,
        ) as source:
            while time.perf_counter() < deadline and len(frames) < 2:
                frame = source.next_frame()
                if frame is not None and frame.is_duplicate_frame:
                    duplicates += 1
                elif frame is not None:
                    frames.append({
                        "width": frame.width, "height": frame.height,
                        "captured_mono_ms": frame.captured_mono_ms,
                        "age_ms": clock.now_mono_ms() - frame.captured_mono_ms,
                        "png": bool(frame.raw_bytes and frame.raw_bytes.startswith(b"\x89PNG\r\n\x1a\n")),
                    })
                if len(frames) < 2:
                    time.sleep(0.01)
    except CaptureError as exc:
        print(json.dumps({"status": "unavailable", "error": str(exc)}, ensure_ascii=False))
        return 1
    valid = len(frames) == 2 and all(f["png"] for f in frames)
    print(json.dumps({
        "status": "ok" if valid else "insufficient_new_frames",
        "backend": "dxcam_desktop_duplication", "frames": frames,
        "duplicate_polls": duplicates, "pixels_saved_or_sent": False, "live_input": False,
    }, indent=2))
    return 0 if valid else 1


def _preview_png(frame: CapturedFrame) -> str:
    """Bound the preview sent over the local control pipe. Never add it to event logs."""
    from PIL import Image

    with Image.open(BytesIO(frame.raw_bytes)) as image:
        image.thumbnail((585, 400))
        out = BytesIO()
        image.save(out, format="PNG")
        return base64.b64encode(out.getvalue()).decode("ascii")


def _cmd_live_observe(args: argparse.Namespace) -> int:
    """Run the live desktop-to-model pipeline with FakeInput only."""
    base_cfg = load_runtime_config(
        args.config, hardware_overlay_path=args.hardware_overlay, game_overlay_path=args.game_overlay,
    )
    worker_budget_ms = base_cfg.worker["deadline_ms"] + 250
    cli_overrides = {
        "runtime": {
            "max_observation_age_ms": max(base_cfg.runtime["max_observation_age_ms"], worker_budget_ms),
            "input_lease_ms": max(base_cfg.runtime["input_lease_ms"], worker_budget_ms + 100),
        },
    }
    cfg = load_runtime_config(
        args.config, hardware_overlay_path=args.hardware_overlay, game_overlay_path=args.game_overlay,
        cli_overrides=cli_overrides,
    )
    if cfg.live_input or cfg.input["backend"] != "fake":
        raise ValueError("live-observe permits only FakeInput. Real input is never sent by this command")
    context_builder = _load_context_builder(args, expected_game_id=cfg.environment["game_id"])
    if args.ticks < 1 or args.interval_ms < 40 or args.duration_s <= 0 or args.capture_hz < 1:
        raise ValueError("ticks/duration/capture rate must be positive and interval must be >= 40ms")
    enable_per_monitor_dpi_awareness()
    windows = list_visible_windows()
    if args.window_title:
        windows = [window for window in windows if args.window_title.casefold() in window.title.casefold()]
    if args.window_hwnd is not None:
        windows = [window for window in windows if window.hwnd == args.window_hwnd]
    if args.window_pid is not None:
        windows = [w for w in windows if w.pid == args.window_pid]
    if args.exact_title is not None:
        windows = [w for w in windows if w.title == args.exact_title]
    if not windows:
        raise ValueError("No visible titled window matched. Refresh titles or specify --window-title")
    target = windows[0]
    if not args.select_window and len(windows) != 1:
        raise ValueError("Multiple matching windows. Use --select-window and specify --window-hwnd.")
    if args.select_window:
        print(json.dumps([{"title": w.title, "size": [w.width, w.height], "hwnd": w.hwnd} for w in windows], ensure_ascii=False, indent=2))
        return 0
    if not 0 < args.focus_timeout <= 120:
        raise ValueError("focus timeout must be in (0, 120]")
    if args.preview_only and not (args.preview_frames and args.progress):
        raise ValueError("--preview-only requires --preview-frames and --progress")
    template = load_scene_spec_yaml(args.scene_config) if args.scene_config else None
    scene = None
    clock = SystemClock()
    source = WindowCapture(target, clock, args.capture_hz)
    manager = FixtureManager()
    model_owner = worker = runtime = guard = fake_input = None
    logger = JsonlEventLogger(Path(args.log_file), clock) if args.log_file else None
    frame_count = generation = 0
    last_observation = last_state = None
    stop_reason = "session_complete"

    def progress(state, **extra):
        if args.progress:
            print(json.dumps({"type": "window", "state": state, **extra}, ensure_ascii=False), flush=True)

    stop_requested = threading.Event()
    if args.control_stdin:
        def read_control() -> None:
            for line in sys.stdin:
                if line.strip().casefold() == "stop":
                    break
            stop_requested.set()

        threading.Thread(target=read_control, name="live-observe-control", daemon=True).start()
    try:
        if not args.preview_only:
            worker_url = args.worker_url
            if not worker_url:
                progress("loading_model")
                model_owner = LocalObserverModel()
                model_owner.cancelled = stop_requested
                worker_url = model_owner.ensure_url()
            worker = LlamaCppWorkerClient(
                url=worker_url, model=args.worker_model or cfg.worker["model"],
                enable_thinking=cfg.worker["enable_thinking"], max_tokens=cfg.worker["max_tokens"],
                deadline_ms=cfg.worker["deadline_ms"], context_builder=context_builder,
            )
        source.waiting_since = time.monotonic()
        deadline = source.waiting_since + args.duration_s
        while frame_count < args.ticks and time.monotonic() < deadline:
            if stop_requested.is_set():
                stop_reason = "stop"
                break
            frame = source.poll()
            if last_state != (source.state, source.target):
                last_state = source.state, source.target
                progress(source.state, hwnd=source.target.hwnd, region=source.target.region,
                         error=source.error if source.state == "capture_error" else "")
            if runtime and (source.source is None or generation != source.generation):
                runtime.stop_session(kind="window_changed", observation=last_observation)
                fake_input.close()
                runtime = fake_input = last_observation = None
            if frame is None:
                age = time.monotonic() - source.waiting_since
                if source.state == "connected" and age * 1000 > cfg.runtime["max_observation_age_ms"]:
                    if args.preview_only:
                        source.restart()
                    else:
                        stop_reason = "stale_observation"
                        break
                if age >= args.focus_timeout:
                    stop_reason = source.state + "_timeout"
                    break
                stop_requested.wait(0.04 if source.source else 0.15)
                continue
            target = source.target
            frame_count += 1
            if args.preview_only:
                print(json.dumps({"type": "preview", "tick": frame_count, "window_title": target.title,
                                  "preview_png_base64": _preview_png(frame)}, ensure_ascii=False), flush=True)
                stop_requested.wait(args.interval_ms / 1000)
                continue
            focused = True  # WindowCapture checks focus before and after obtaining the frame.
            if runtime is None:
                generation = source.generation
                scene = replace(template, client_size=(target.width, target.height)) if template else None
                locator = OpenCVTemplateLocator()
                perception = ScenePerception(scene, locator=locator) if scene else None
                risk_detector = TemplateRiskDetector(scene.risk_templates, locator=locator) if scene else TemplateRiskDetector()
                options = (
                    CandidateOption("wait", "wait_and_observe", {}, "观察下一帧"),
                    CandidateOption("request_review", "request_review", {}, "当前没有已标定的游戏技能候选"),
                )
                fake_input = FakeInputService(clock, lease_duration_ms=cfg.runtime["input_lease_ms"])
                guard = RiskGuard(clock, fake_input, max_observation_age_ms=cfg.runtime["max_observation_age_ms"])
                runtime = AgentRuntime(cfg, clock, guard, fake_input, manager=manager, worker=worker,
                                       session_id=args.session_id)
            if perception is not None:
                observation = perception.estimate_observation(frame, session_id=args.session_id)
                options = perception.build_candidates(observation) or (
                    CandidateOption("wait", "wait_and_observe", {}, "没有可信的标定路线"),
                    CandidateOption("request_review", "request_review", {}, "报告当前画面中的阻碍"),
                )
                alerts = risk_detector.detect(frame)
            else:
                observation = Observation(
                    frame.frame_id, args.session_id, frame.captured_mono_ms, frame.frame_ref,
                    scene_id=None, unknown_fields=("scene", "player_pos", "velocity", "objective"),
                )
                alerts = ()
            last_observation = observation
            if guard.state == GuardState.OBSERVE:
                if alerts:
                    stop_reason = "verification_or_unknown_modal"
                    guard.trigger_stop("verification_or_unknown_modal", observation=observation,
                                       detail=alerts[0].detail, force_stop_session=True)
                    break
                guard.arm(observation, environment_kind="sandbox", live_input=False,
                          window_focused=focused)
                plan = runtime.request_plan(observation, goal_hint=args.goal, image_bytes=frame.raw_bytes)
                if not runtime.accept_plan(plan):
                    raise ManagerError("Manager plan was rejected: " + runtime.rejections[-1].reason)
                if args.progress:
                    print(json.dumps({"type": "armed", "window_title": target.title,
                                      "manager_provider": "fixture",
                                      "manager_model": plan.model, "plan_goal": plan.goal}, ensure_ascii=False), flush=True)
                continue
            runtime.step(observation, candidate_options=options, window_focused=focused,
                         visible_alerts=alerts, skill_duration_ms=min(80, cfg.runtime["rolling_window_ms"]),
                         image_bytes=frame.raw_bytes)
            if logger:
                logger.log("live_observe_tick", {
                    "tick": frame_count, "window_title": target.title,
                    "window_focused": focused, "frame_id": frame.frame_id,
                    "guard_state": guard.state.value,
                    "worker_choice": worker.audit_log[-1].get("choice") if worker.audit_log else None,
                })
            if args.progress:
                latest_worker = worker.audit_log[-1] if worker.audit_log else {}
                print(json.dumps({
                    "type": "tick", "tick": frame_count, "window_title": target.title,
                    "frame_id": frame.frame_id, "window_focused": focused,
                    "guard_state": guard.state.value,
                    "worker_choice": latest_worker.get("choice"),
                    "worker_status": latest_worker.get("status"),
                    **({"preview_png_base64": _preview_png(frame)}
                       if args.preview_frames and focused and not alerts and frame.raw_bytes else {}),
                }, ensure_ascii=False), flush=True)
            if guard.state not in (GuardState.RUNNING, GuardState.ARMED):
                stop_reason = guard.events[-1].kind if guard.events else "guard_stopped"
                break
            stop_requested.wait(args.interval_ms / 1000)
        if stop_reason == "session_complete" and (not frame_count or source.state != "connected"):
            stop_reason = source.state + "_timeout"
    finally:
        try:
            source.close()
        finally:
            try:
                if runtime:
                    runtime.stop_session(kind=stop_reason, observation=last_observation)
            finally:
                if fake_input:
                    fake_input.close()
                if model_owner is not None:
                    model_owner.close()
    success = bool(frame_count) and stop_reason in ("session_complete", "stop")
    print(json.dumps({
        "status": "ok" if success else "stopped" if stop_reason == "stop" else "failed",
        "window_title": target.title, "client_size": [target.width, target.height],
        "mode": "preview" if args.preview_only else "live_observe", "input_backend": "fake", "os_input_sent": False,
        "manager_provider": "fixture", "manager_model": getattr(manager, "model", None),
        "worker_model": (args.worker_model or cfg.worker["model"]) if worker else None, "frames_processed": frame_count,
        "guard_state": guard.state.value if guard else None, "stop_event": stop_reason,
        "worker_audit": list(worker.audit_log) if worker else [],
        "rejections": [r.reason for r in runtime.rejections] if runtime else [],
        "skill_results": len(runtime.results) if runtime else 0, "scene_id": scene.scene_id if scene else None,
        "scene_calibration_loaded": scene is not None,
        "game_knowledge": context_builder.knowledge.summary() if context_builder else None,
    }, ensure_ascii=False, indent=None if args.progress else 2))
    return 0 if success else 1


def _cmd_dataset_ingest_images(args: argparse.Namespace) -> int:
    payload = ingest_image_folder(
        Path(args.source_dir),
        Path(args.output_dir),
        session_id=args.session_id,
        episode_id=args.episode_id,
        step_ms=args.step_ms,
        capture_times_ms=json.loads(Path(args.capture_times_json).read_text(encoding="utf-8-sig"))
        if args.capture_times_json else None,
        source_group_id=args.source_group_id,
    )
    print(json.dumps({"session_id": payload["session_id"], "frames": len(payload["frames"]), "output_dir": args.output_dir}, ensure_ascii=False, indent=2))
    return 0


def _cmd_dataset_extract_video(args: argparse.Namespace) -> int:
    payload = extract_frames_from_video(
        Path(args.video),
        Path(args.output_dir),
        session_id=args.session_id,
        episode_id=args.episode_id,
        sample_fps=args.fps,
        max_frames=args.max_frames,
        pts_to_mono_offset_ms=args.pts_to_mono_offset_ms,
        source_group_id=args.source_group_id,
    )
    print(json.dumps({"session_id": payload["session_id"], "frames": len(payload["frames"]), "output_dir": args.output_dir}, ensure_ascii=False, indent=2))
    return 0


def _cmd_dataset_make_csv(args: argparse.Namespace) -> int:
    count = generate_annotation_csv(
        Path(args.frame_index),
        Path(args.output_csv),
        scene_config_path=Path(args.scene_config) if args.scene_config else None,
        default_goal=args.goal,
        id_prefix=args.id_prefix,
        start_index=args.start_index,
    )
    print(json.dumps({"rows_written": count, "output_csv": args.output_csv}, ensure_ascii=False, indent=2))
    return 0


def _cmd_dataset_import_csv(args: argparse.Namespace) -> int:
    summary = import_annotations_csv(
        [Path(p) for p in args.csv],
        Path(args.output_jsonl),
        approved_only=not args.include_unapproved,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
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


def _outside_frozen_bundle(output: Path, bundle: Path) -> Path:
    resolved = output.resolve()
    if resolved.is_relative_to(bundle.resolve()):
        raise ValueError("Write reports and exports outside the frozen dataset directory")
    return resolved


def _cmd_dataset_export_sft(args: argparse.Namespace) -> int:
    curated = Path(args.curated_dir)
    out = _outside_frozen_bundle(Path(args.output), curated)
    context_builder = _load_context_builder(args)
    metadata_path = None
    if context_builder is not None:
        metadata_path = _outside_frozen_bundle(out.with_name(out.name + ".manifest.json"), curated)
        if metadata_path == out:
            raise ValueError("SFT data and export manifest require distinct destinations")
    records, manifest = load_frozen_split_sft_records(
        curated,
        image_root=Path(args.image_root) if args.image_root else None,
        split_name=args.split,
        context_builder=context_builder,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )
    export_report: dict[str, Any] = {"exported": len(records), "split": args.split, "output": str(out)}
    if context_builder is not None:
        export_report["game_knowledge"] = manifest["game_knowledge"]
        export_report["dataset_manifest_sha256"] = sha256_file(curated / "manifest.json")
        assert metadata_path is not None
        metadata_path.write_text(json.dumps(export_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        export_report["export_manifest"] = str(metadata_path)
    print(json.dumps(export_report, ensure_ascii=False, indent=2))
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


def _cmd_eval_image(args: argparse.Namespace) -> int:
    """One unlabelled offline frame, without a desktop, input service or cloud Manager."""
    from PIL import Image

    builder = _load_context_builder(args)
    scene = load_scene_spec_yaml(args.scene_config)
    with Path(args.image).open("rb") as stream:
        raw = stream.read(16 * 1024 * 1024 + 1)
    if len(raw) > 16 * 1024 * 1024:
        raise ValueError("Worker image exceeds 16 MiB")
    with Image.open(BytesIO(raw), formats=("PNG", "JPEG")) as image:
        if image.size != scene.client_size:
            if scene.player_template_path or scene.platforms or scene.edges or scene.risk_templates:
                raise ValueError("Image size does not match the scene calibration client_size")
            scene = replace(scene, client_size=image.size)
        image.load()

    # Zero is the origin of this isolated sample, never a timestamp for live use.
    frame = CapturedFrame("still", "offline://still", 0, *scene.client_size, "offline_image", raw_bytes=raw)
    locator = OpenCVTemplateLocator()
    if TemplateRiskDetector(scene.risk_templates, locator=locator).detect(frame):
        raise ValueError("Registered risk template matched; review the image manually")
    perception = ScenePerception(scene, locator=locator)
    obs = perception.estimate_observation(frame, session_id="offline_image")
    plan = Plan("image_goal", obs.session_id, 1, 1, args.goal, 0, args.deadline_ms)
    snapshot = CandidateSnapshot("image_choices", obs.session_id, 1, obs.observation_id, 0,
                                 perception.build_candidates(obs))

    with closing(LocalObserverModel()) if args.worker_url is None else nullcontext() as owner:
        worker = LlamaCppWorkerClient(
            url=owner.ensure_url() if owner is not None else args.worker_url,
            deadline_ms=args.deadline_ms, context_builder=builder,
        )
        started = time.perf_counter()
        choice = worker.select_choice(observation=obs, plan=plan, snapshot=snapshot,
                                      now_mono_ms=0, image_bytes=raw)
        elapsed_ms = (time.perf_counter() - started) * 1000
    print(json.dumps({
        "mode": "offline_image", "live_input": False, "scene_id": obs.scene_id,
        "unknown_fields": obs.unknown_fields, "candidates": snapshot.option_ids(),
        "choice": choice.choice, "source": choice.source, "latency_ms": round(elapsed_ms, 2),
        "game_knowledge": worker.audit_log[-1].get("game_knowledge"),
        "calibration_status": builder.knowledge.summary()["calibration_status"] if builder else None,
    }, ensure_ascii=False, indent=2))
    return 0


def _cmd_eval_run_worker(args: argparse.Namespace) -> int:
    curated = Path(args.curated_dir)
    context_builder = _load_context_builder(args)
    image_root = Path(args.image_root) if args.image_root else curated
    report_path = _outside_frozen_bundle(Path(args.output), curated) if args.output else None
    predictions_path = _outside_frozen_bundle(Path(args.save_predictions), curated) if args.save_predictions else None
    if report_path is not None and report_path == predictions_path:
        raise ValueError("Worker report and predictions require distinct destinations")
    all_samples, splits, manifest = verify_frozen_dataset_bundle(
        curated, image_root=image_root, expected_manifest_sha256=args.manifest_sha256,
    )
    split_ids = set(splits[args.split])
    target_samples = [s for s in all_samples if s.id in split_ids]
    if not target_samples:
        raise ValueError("Selected frozen split is empty")
    if args.require_experiment_500:
        if (not args.manifest_sha256 or manifest["total_samples"] != 500
                or manifest["provenance_status"] != "recorded"):
            raise ValueError("The formal 500-row baseline requires a pinned manifest and exactly 500 provenance-verified rows")
        split_bounds = {"train": (380, 420), "validation": (40, 60), "test": (40, 60)}
        if any(not lower <= len(splits[split]) <= upper for split, (lower, upper) in split_bounds.items()):
            raise ValueError("The formal 500-row baseline requires grouped counts near 400/50/50 (380–420 / 40–60 / 40–60)")
        by_id = {sample.id: sample for sample in all_samples}
        if any(not any(by_id[sid].is_multichoice() for sid in ids) for ids in splits.values()):
            raise ValueError("The formal 500-row baseline requires a multi-choice subset in each split")

    worker = LlamaCppWorkerClient(
        url=args.worker_url,
        model=args.worker_model,
        frame_root=image_root,
        enable_thinking=False,
        max_tokens=32,
        deadline_ms=args.deadline_ms,
        expected_frame_hashes=manifest["hashes"]["images"],
        context_builder=context_builder,
    )
    manifest_hash = sha256_file(curated / "manifest.json")
    if args.manifest_sha256 and manifest_hash != args.manifest_sha256:
        raise ValueError("Pinned manifest changed during verification")
    preds: list[PredictionRecord] = []
    for sample in target_samples:
        obs = Observation(
            observation_id=sample.id,
            session_id=sample.session_id,
            captured_mono_ms=sample.captured_mono_ms,
            frame_ref=sample.frame_ref,
            scene_id=sample.scene_id,
            player_state=sample.visible_state,
            unknown_fields=sample.unknown_fields,
        )
        plan = Plan(
            plan_id=f"eval_plan_{sample.id}",
            session_id=sample.session_id,
            plan_generation=1,
            guard_epoch=1,
            goal=sample.goal,
            created_mono_ms=sample.captured_mono_ms,
            expires_mono_ms=sample.captured_mono_ms + 60_000,
        )
        snap = CandidateSnapshot(
            candidate_set_id=sample.candidate_set_id,
            session_id=sample.session_id,
            guard_epoch=1,
            observation_id=obs.observation_id,
            created_mono_ms=sample.captured_mono_ms,
            options=sample.candidates,
            max_candidate_options=max(8, len(sample.candidates)),
        )
        t0 = time.monotonic()
        try:
            ch = worker.select_choice(
                observation=obs,
                plan=plan,
                snapshot=snap,
                now_mono_ms=sample.captured_mono_ms,
            )
            dt_ms = (time.monotonic() - t0) * 1000.0
            preds.append(PredictionRecord(sample.id, json.dumps({"choice": ch.choice}), latency_ms=dt_ms))
        except WorkerError as exc:
            dt_ms = (time.monotonic() - t0) * 1000.0
            is_to = isinstance(exc, WorkerDeadlineError)
            preds.append(PredictionRecord(sample.id, "", latency_ms=dt_ms, timed_out=is_to))

    if predictions_path:
        predictions_path.parent.mkdir(parents=True, exist_ok=True)
        predictions_path.write_text(
            "\n".join(
                json.dumps(
                    {
                        "sample_id": p.sample_id,
                        "raw_output": p.raw_output,
                        "latency_ms": round(p.latency_ms, 2),
                        "timed_out": p.timed_out,
                        "expired": p.expired,
                        **({"game_knowledge": context_builder.knowledge.summary()} if context_builder else {}),
                    },
                    ensure_ascii=False,
                )
                for p in preds
            )
            + "\n",
            encoding="utf-8",
        )

    summary = evaluate_predictions(target_samples, preds)
    md = render_eval_report_markdown(
        summary,
        run_id=args.run_id,
        model_label=args.model_label,
        split_name=args.split,
        status_label=("500 条实验 · 本地模型离线评估" if args.require_experiment_500
                      else "本地模型离线诊断（非正式 500 条基线）"),
    )
    md += (f"\n- 冻结清单 SHA-256：`{manifest_hash}`\n"
           f"- 来源状态：`{manifest['provenance_status']}`\n"
           f"- Worker 限时：`{args.deadline_ms}` ms\n")
    if context_builder is not None:
        knowledge = context_builder.knowledge
        md += (f"- 游戏知识：`{knowledge.game_id}` / `{knowledge.version}`\n"
               f"- 知识包 SHA-256：`{knowledge.content_sha256}`\n"
               f"- 待校准字段数：{len(knowledge.unresolved_fields)}（不代表已通过真实游戏验收）\n")
    if report_path:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(md, encoding="utf-8")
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
        image_root=Path(args.image_root) if args.image_root else None,
        mode=args.mode,
        context_builder=_load_context_builder(args),
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


def _cmd_train_execute(args: argparse.Namespace) -> int:
    ds_cfg = load_dataset_config(args.dataset_config)
    result = run_lora_training(
        ds_cfg,
        curated_dir=Path(args.curated_dir),
        image_root=Path(args.image_root) if args.image_root else None,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        mode=args.mode,
        context_builder=_load_context_builder(args),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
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


def _load_replay_source(index_path: Path, root: Path, *, origin_mono_ms: int, limit: int) -> OfflineFrameSource:
    index = json.loads(index_path.read_text(encoding="utf-8-sig"))
    if not isinstance(index, dict) or index.get("schema_version") != "raw_frame_index_v2":
        raise ValueError("Replay requires a v2 frame index with source-time provenance")
    source_kind = index.get("source_kind")
    if source_kind not in ("offline_video", "image_folder") or not all(
        isinstance(index.get(key), str) and index[key] for key in ("session_id", "episode_id")
    ):
        raise ValueError("Invalid source kind or recording identity")
    records = index.get("frames")
    if not isinstance(records, list) or len(records) < 2:
        raise ValueError("Replay requires at least two frames")
    entries = []
    start_ms = None
    previous_ms = None
    basis = None
    allowed_basis = {"video_pts", "mapped_video_pts"} if source_kind == "offline_video" else {"source_monotonic"}
    for row in records[:limit]:
        if not isinstance(row, dict) or not isinstance(row.get("frame_ref"), str):
            raise ValueError("Invalid replay frame record")
        ref = row["frame_ref"]
        if (row.get("session_id") != index.get("session_id")
                or row.get("episode_id") != index.get("episode_id")
                or row.get("source_kind") != index.get("source_kind")):
            raise ValueError("Mixed recording identities in one replay index")
        row_basis = row.get("timestamp_basis")
        if not isinstance(row_basis, str) or row_basis not in allowed_basis or (basis and row_basis != basis):
            raise ValueError("Each replay must use one known source clock; nominal screenshot intervals are not accepted")
        basis = row_basis
        timestamp = row.get("captured_mono_ms")
        if type(timestamp) is not int or timestamp < 0 or (previous_ms is not None and timestamp <= previous_ms):
            raise ValueError("Replay frame timestamps must be nonnegative and strictly increasing")
        if start_ms is None:
            start_ms = timestamp
        previous_ms = timestamp
        image = resolve_dataset_path(root, ref)
        _, width, height = verify_image_file(image)
        if (width, height) != (row.get("width"), row.get("height")) or sha256_file(image) != row.get("frame_sha256"):
            raise ValueError("Replay image differs from its indexed dimensions or SHA256")
        entries.append(OfflineFrameEntry(ref, timestamp - start_ms, width, height,
                                         expected_sha256=row["frame_sha256"]))
    # Rebase one source clock for virtual replay only; this is not an input-event mapping.
    return OfflineFrameSource(entries, root_dir=root, origin_mono_ms=origin_mono_ms,
                              backend="offline_video" if index["source_kind"] == "offline_video" else "offline_screenshot")


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = load_runtime_config(
        args.config,
        hardware_overlay_path=args.hardware_overlay,
        game_overlay_path=args.game_overlay,
    )
    if cfg.live_input or cfg.input["backend"] != "fake":
        raise ValueError("run only supports FakeInput; live input is not available through this command")
    context_builder = _load_context_builder(args, expected_game_id=cfg.environment["game_id"])
    if args.ticks < 1:
        raise ValueError("--ticks must be positive")
    if args.worker == "llama-cpp" and not args.frame_index:
        raise ValueError("The vision Worker requires --frame-index; rule-only fixtures have no image pixels")
    if args.frame_root and not args.frame_index:
        raise ValueError("--frame-root requires --frame-index")
    clock = FakeClock(start_mono_ms=1000) if args.fake_clock else SystemClock()
    frame_source = None
    frame_root = None
    if args.frame_index:
        if not isinstance(clock, FakeClock):
            raise ValueError("Offline replay requires the deterministic fake clock")
        index_path = Path(args.frame_index)
        frame_root = (Path(args.frame_root) if args.frame_root else index_path.parent).resolve()
        frame_source = _load_replay_source(index_path, frame_root, origin_mono_ms=clock.now_mono_ms(), limit=args.ticks + 1)
    fake_input = FakeInputService(clock, lease_duration_ms=cfg.runtime["input_lease_ms"])
    guard = RiskGuard(clock, fake_input, max_observation_age_ms=cfg.runtime["max_observation_age_ms"])
    manager = FixtureManager()

    worker: WorkerClient
    if args.worker == "llama-cpp":
        worker = LlamaCppWorkerClient(
            url=args.worker_url or cfg.worker["url"],
            model=args.worker_model or cfg.worker["model"],
            frame_root=frame_root,
            enable_thinking=cfg.worker["enable_thinking"],
            max_tokens=cfg.worker["max_tokens"],
            deadline_ms=cfg.worker["deadline_ms"],
            context_builder=context_builder,
        )
    else:
        worker = RuleWorker()

    perception: Optional[ScenePerception] = None
    risk_detector = TemplateRiskDetector()
    scene_id = "fixture_room" if frame_source is None else None
    if args.scene_config:
        scene_spec = load_scene_spec_yaml(args.scene_config)
        scene_id = scene_spec.scene_id
        locator = OpenCVTemplateLocator()
        perception = ScenePerception(scene_spec, locator=locator)
        risk_detector = TemplateRiskDetector(scene_spec.risk_templates, locator=locator)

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

    default_options = (
        CandidateOption("a", "traverse_edge", {"edge_id": "E01", "key": "right"}, "Fixture route P0->P1"),
        CandidateOption("wait", "wait_and_observe", {}, "等待新画面"),
    )
    if frame_source is not None:
        default_options = (
            CandidateOption("wait", "wait_and_observe", {}, "未提供标定，不执行路线"),
            CandidateOption("request_review", "request_review", {}, "报告场景异常"),
        )
    processed = 0
    last_event = None
    try:
        for step_idx in range(args.ticks + 1):
            alerts = ()
            if frame_source is not None:
                frame = frame_source.next_frame()
                if frame is None:
                    break
                assert isinstance(clock, FakeClock)
                clock.set_mono_ms(frame.captured_mono_ms)
                if perception is not None:
                    if (frame.width, frame.height) != scene_spec.client_size:
                        raise ValueError("Replay frame size does not match the scene calibration client_size")
                    obs = perception.estimate_observation(frame, session_id=args.session_id)
                    alerts = risk_detector.detect(frame)
                else:
                    obs = Observation(frame.frame_id, args.session_id, frame.captured_mono_ms, frame.frame_ref,
                                      unknown_fields=("scene", "platform_id", "player_pos", "velocity"))
            else:
                if isinstance(clock, FakeClock) and step_idx > 0:
                    clock.advance(40)
                obs = Observation(f"obs_{step_idx}", args.session_id, clock.now_mono_ms(),
                                  f"fixture://obs_{step_idx}.png", scene_id=scene_id)
            if step_idx == 0:
                if alerts:
                    alert = alerts[0]
                    kind = "disconnect" if alert.kind == "disconnect" else "verification_or_unknown_modal"
                    last_event = guard.trigger_stop(kind, observation=obs, evidence_region=alert.evidence_region,
                                                    detector_version=alert.detector_version, detail=alert.detail,
                                                    force_stop_session=True)
                    break
                guard.arm(obs, environment_kind="sandbox", live_input=False, window_focused=True)
                runtime.accept_plan(runtime.request_plan(obs, goal_hint=args.goal))
                continue
            options = (perception.build_candidates(obs, blocked_edges=tuple(runtime.blocked_edges))
                       if perception is not None else default_options)
            ev = runtime.step(obs, candidate_options=options, visible_alerts=alerts, skill_duration_ms=40)
            processed += 1
            if logger is not None:
                logger.log("runtime_tick", {"tick": step_idx, "guard_state": guard.state.value,
                                           "risk_event": ev.kind if ev else None})
            if ev is not None:
                last_event = ev
                break  # No automatic rearm in unattended replay.
    finally:
        try:
            final_event = runtime.stop_session()
        finally:
            fake_input.close()
    results = runtime.results
    if logger is not None:
        for result in results:
            logger.log("skill_result", {
                "action_id": result.action_id, "skill": result.skill, "status": result.status.value,
                "guard_epoch": result.guard_epoch, "plan_generation": result.plan_generation,
                "candidate_set_id": result.candidate_set_id, "evidence": result.evidence,
                "release_status": result.release_status.value if result.release_status else None,
            })
        for event in guard.events:
            logger.log("guard_stop", {
                "kind": event.kind, "guard_epoch": event.guard_epoch, "action": event.action,
                "observation_id": event.observation_id, "evidence_region": event.evidence_region,
                "detected_mono_ms": event.detected_mono_ms, "detected_display_time": event.detected_display_time,
                "detector_version": event.detector_version, "release_status": event.release_status.value,
                "revoke_ms": event.triggered_to_revoke_ms, "release_ms": event.triggered_to_release_ms,
                "input_backend": "fake",
            })
    print(
        json.dumps(
            {
                "session_id": args.session_id,
                "mode": cfg.mode,
                "live_input": cfg.live_input,
                "real_input_backend_verified": False,
                "replay_can_establish_input_causality": False,
                "worker": args.worker,
                "worker_valid_choices": (
                    sum(entry["status"] == "ok" for entry in worker.audit_log)
                    if isinstance(worker, LlamaCppWorkerClient) else None
                ),
                "scene_id": scene_id,
                "frame_source": "offline_replay" if frame_source is not None else "synthetic_fixture",
                "ticks": processed,
                "guard_state": guard.state.value,
                "risk_event": last_event.kind if last_event else None,
                "release_status": (last_event or final_event).release_status.value,
                "skill_results": len(results),
                "input_sequences_completed": sum(
                    result.evidence.get("success_scope") == "input_sequence_only" for result in results
                ),
                "visible_game_outcomes_confirmed": sum(
                    result.evidence.get("game_outcome_confirmed") is True for result in results
                ),
                "held_controls_after_stop": list(fake_input.held_controls.keys()),
                "game_knowledge": context_builder.knowledge.summary() if context_builder else None,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _add_game_profile_options(parser: argparse.ArgumentParser, *, required: bool = False) -> None:
    parser.add_argument("--game-profile", required=required, default=None,
                        help="Local game knowledge profile.yaml (opt-in; never enables input)")
    parser.add_argument("--key-preset", help="Use this key layout YAML with --game-profile for this session")
    parser.add_argument("--knowledge-sha256", default=None,
                        help="Pin the knowledge hash recorded for a reproducible comparison")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="game-agent-harness", description="Game Agent Harness V3.0 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Validate configs and inspect local environment")
    p_doc.add_argument("--config", default="configs/ori2.yaml")
    p_doc.add_argument("--hardware-overlay", default=None)
    p_doc.add_argument("--game-overlay", default=None)
    p_doc.add_argument("--dataset-config", default="configs/dataset_500.yaml")
    _add_game_profile_options(p_doc)
    p_doc.set_defaults(func=_cmd_doctor)

    p_knowledge = sub.add_parser("knowledge", help="Validate and preview local game knowledge without a model")
    knowledge_sub = p_knowledge.add_subparsers(dest="knowledge_cmd", required=True)
    p_kn_validate = knowledge_sub.add_parser("validate", help="Check schema, references, budgets and calibration gaps")
    _add_game_profile_options(p_kn_validate, required=True)
    p_kn_validate.set_defaults(func=_cmd_knowledge_validate)
    p_kn_preview = knowledge_sub.add_parser("preview", help="Show the exact reference context sent to a role")
    _add_game_profile_options(p_kn_preview, required=True)
    p_kn_preview.add_argument("--role", choices=("manager", "worker"), default="manager")
    p_kn_preview.add_argument("--scene-id", default=None, help="Observed scene ID; unknown when omitted")
    p_kn_preview.add_argument("--candidate-skill", action="append", default=[],
                              help="Candidate action ID or skill; repeat for each relevant candidate")
    p_kn_preview.set_defaults(func=_cmd_knowledge_preview)

    for command, help_text in (
        ("calibrate-keys", "Learn key labels from a reviewed offline keyboard settings image"),
        ("diff-keys", "Compare a new offline keyboard settings image to the current preset"),
    ):
        key_scan = knowledge_sub.add_parser(command, help=help_text)
        source = key_scan.add_mutually_exclusive_group(required=True)
        source.add_argument("--image", type=Path)
        if command == "diff-keys":
            source.add_argument("--pick-image", action="store_true", help="Choose a local screenshot")
            key_scan.add_argument("--summary", action="store_true", help="Show a concise Chinese report")
        key_scan.add_argument("--key-preset", type=Path, default=Path("data/keybindings/current.yaml"))
        key_scan.add_argument("--reference", type=Path, default=Path("data/keybindings/reference.npz"))
        key_scan.set_defaults(func=_cmd_key_scan)
    feedback = knowledge_sub.add_parser("check-feedback", help="Review agent evidence offline")
    feedback.add_argument("--report", type=Path, required=True, nargs="+", help="Reports, oldest first")
    feedback.set_defaults(func=_cmd_key_feedback)

    p_capture = sub.add_parser("capture-check", help="Check a DXGI desktop crop in memory (no input or uploads)")
    p_capture.add_argument("--region", nargs=4, type=int, required=True, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    p_capture.add_argument("--device-index", type=int, default=0)
    p_capture.add_argument("--output-index", type=int, default=0)
    p_capture.add_argument("--timeout", type=float, default=3.0)
    p_capture.set_defaults(func=_cmd_capture_check)

    from game_agent_harness.desktop_input_check import run_check
    check = sub.add_parser("input-check", help="Verify actual keyboard and mouse delivery in a dedicated test window")
    check.add_argument("--live-input", action="store_true", help="Enable the one-shot desktop input test")
    check.set_defaults(func=run_check)

    from game_agent_harness.maple_task import add_task_arguments, run_task
    task = sub.add_parser("maple-task", help="Foreground MapleStory N task (observe only by default)")
    add_task_arguments(task)
    task.set_defaults(func=run_task)

    p_live = sub.add_parser("live-observe", help="Live window capture -> Manager -> Qwen -> FakeInput (no OS input)")
    p_live.add_argument("--config", default="configs/ori2.yaml")
    p_live.add_argument("--hardware-overlay", default=None)
    p_live.add_argument("--game-overlay", default=None)
    p_live.add_argument("--scene-config", default=None, help="Optional per-game calibration and allowed skill candidates")
    p_live.add_argument("--window-title", default=None, help="Optional case-insensitive title filter")
    p_live.add_argument("--window-hwnd", type=int, default=None, help="Use the exact selected window handle")
    p_live.add_argument("--window-pid", type=int, help="Verify the window owner")
    p_live.add_argument("--exact-title", help="Verify the selected title")
    p_live.add_argument("--focus-timeout", type=float, default=30)
    p_live.add_argument("--preview-only", action="store_true", help="Local thumbnails without inference")
    p_live.add_argument("--select-window", action="store_true", help="List matching windows and exit")
    p_live.add_argument("--worker-url", default=None)
    p_live.add_argument("--worker-model", default=None)
    p_live.add_argument("--session-id", default="live_observe")
    p_live.add_argument("--goal", default="根据当前可见画面判断下一步")
    p_live.add_argument("--ticks", type=int, default=30)
    p_live.add_argument("--duration-s", type=float, default=60)
    p_live.add_argument("--interval-ms", type=int, default=250)
    p_live.add_argument("--capture-hz", type=int, default=10)
    p_live.add_argument("--log-file", default=None)
    _add_game_profile_options(p_live)
    p_live.add_argument("--progress", action="store_true", help="Emit JSONL run status to stdout")
    p_live.add_argument("--preview-frames", action="store_true", help="Include thumbnails in --progress JSONL")
    p_live.add_argument("--control-stdin", action="store_true", help="Accept a stop line on stdin")
    p_live.set_defaults(func=_cmd_live_observe)

    p_ds = sub.add_parser("dataset", help="skill_choice_v1 dataset tools")
    ds_sub = p_ds.add_subparsers(dest="dataset_cmd", required=True)

    p_ds_img = ds_sub.add_parser("ingest-images", help="Import a folder of screenshots into a session")
    p_ds_img.add_argument("--source-dir", required=True)
    p_ds_img.add_argument("--output-dir", required=True)
    p_ds_img.add_argument("--session-id", required=True)
    p_ds_img.add_argument("--episode-id", default="episode_001")
    p_ds_img.add_argument("--step-ms", type=int, default=500, help="Nominal ordering interval only; never a capture timestamp")
    p_ds_img.add_argument("--capture-times-json", help="Mapping of source filename to actual monotonic capture time in ms")
    p_ds_img.add_argument("--source-group-id", help="Original recording session; reuse across clips from the same source")
    p_ds_img.set_defaults(func=_cmd_dataset_ingest_images)

    p_ds_vid = ds_sub.add_parser("extract-video", help="Extract frames with PTS from a lawful offline video")
    p_ds_vid.add_argument("--video", required=True)
    p_ds_vid.add_argument("--output-dir", required=True)
    p_ds_vid.add_argument("--session-id", required=True)
    p_ds_vid.add_argument("--episode-id", default="episode_001")
    p_ds_vid.add_argument("--fps", type=float, default=1.0)
    p_ds_vid.add_argument("--max-frames", type=int, default=None)
    p_ds_vid.add_argument("--pts-to-mono-offset-ms", type=int, help="Verified offset from source video PTS to input clock")
    p_ds_vid.add_argument("--source-group-id", help="Original recording session; reuse across clips from the same source")
    p_ds_vid.set_defaults(func=_cmd_dataset_extract_video)

    p_ds_csv = ds_sub.add_parser("make-csv", help="Generate pre-filled Excel/WPS annotation CSV")
    p_ds_csv.add_argument("--frame-index", required=True)
    p_ds_csv.add_argument("--output-csv", required=True)
    p_ds_csv.add_argument("--scene-config", default=None)
    p_ds_csv.add_argument("--goal", default="到达目标平台并站稳")
    p_ds_csv.add_argument("--id-prefix", default="s")
    p_ds_csv.add_argument("--start-index", type=int, default=1)
    p_ds_csv.set_defaults(func=_cmd_dataset_make_csv)

    p_ds_imp = ds_sub.add_parser("import-csv", help="Import reviewed annotation CSV(s) to skill_choice_v1 JSONL")
    p_ds_imp.add_argument("--csv", nargs="+", required=True)
    p_ds_imp.add_argument("--output-jsonl", required=True)
    p_ds_imp.add_argument("--include-unapproved", action="store_true", default=False)
    p_ds_imp.set_defaults(func=_cmd_dataset_import_csv)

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
    p_ds_sft.add_argument("--image-root", help="Optional byte-identical external image mirror")
    p_ds_sft.add_argument("--split", choices=("train", "validation", "test"), default="train")
    p_ds_sft.add_argument("--output", required=True)
    _add_game_profile_options(p_ds_sft)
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

    p_image = eval_sub.add_parser("image", help="Ask the local Worker about one offline PNG/JPEG; no input")
    p_image.add_argument("--image", required=True)
    p_image.add_argument("--scene-config", required=True, help="Scene YAML supplying candidate options")
    p_image.add_argument("--goal", required=True, help="Objective without the expected answer")
    p_image.add_argument("--worker-url", help="Reuse a loopback Worker instead of starting local Qwen")
    p_image.add_argument("--deadline-ms", type=int, default=3000)
    _add_game_profile_options(p_image)
    p_image.set_defaults(func=_cmd_eval_image)

    p_ev_wk = eval_sub.add_parser("run-worker", help="Evaluate local llama.cpp Worker directly on a frozen split")
    p_ev_wk.add_argument("--curated-dir", required=True)
    p_ev_wk.add_argument("--image-root", help="Optional byte-identical external image mirror; defaults to bundle")
    p_ev_wk.add_argument("--manifest-sha256", help="Expected manifest hash recorded independently at freeze")
    p_ev_wk.add_argument("--require-experiment-500", action="store_true", help="Require the formal 500-row provenance-verified experiment")
    p_ev_wk.add_argument("--split", choices=("validation", "test"), default="validation")
    p_ev_wk.add_argument("--worker-url", default="http://127.0.0.1:8080/v1/chat/completions")
    p_ev_wk.add_argument("--worker-model", default="game-worker")
    p_ev_wk.add_argument("--deadline-ms", type=int, default=900)
    p_ev_wk.add_argument("--run-id", default="worker_eval")
    p_ev_wk.add_argument("--model-label", default="qwen_baseline")
    p_ev_wk.add_argument("--save-predictions", default=None)
    p_ev_wk.add_argument("--output", default=None)
    _add_game_profile_options(p_ev_wk)
    p_ev_wk.set_defaults(func=_cmd_eval_run_worker)

    p_tr = sub.add_parser("train", help="P2 training environment check, manifest planning, and GPU LoRA")
    tr_sub = p_tr.add_subparsers(dest="train_cmd", required=True)
    p_tr_chk = tr_sub.add_parser("check", help="Check GPU/CUDA/training library availability")
    p_tr_chk.set_defaults(func=_cmd_train_check)

    p_tr_plan = tr_sub.add_parser("plan", help="Build reproducible P2 smoke/full training manifest")
    p_tr_plan.add_argument("--dataset-config", default="configs/dataset_500.yaml")
    p_tr_plan.add_argument("--curated-dir", required=True)
    p_tr_plan.add_argument("--image-root", help="Optional byte-identical external image mirror")
    p_tr_plan.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    _add_game_profile_options(p_tr_plan)
    p_tr_plan.set_defaults(func=_cmd_train_plan)

    p_tr_smoke = tr_sub.add_parser("smoke", help="Run 20-50 step GPU LoRA smoke probe (requires CUDA)")
    p_tr_smoke.add_argument("--dataset-config", default="configs/dataset_500.yaml")
    p_tr_smoke.add_argument("--curated-dir", required=True)
    p_tr_smoke.add_argument("--image-root", help="Optional byte-identical external image mirror")
    p_tr_smoke.add_argument("--output-dir", default=None)
    _add_game_profile_options(p_tr_smoke)
    p_tr_smoke.set_defaults(func=_cmd_train_execute, mode="smoke")

    p_tr_run = tr_sub.add_parser("run", help="Run full GPU LoRA training from clean base (requires CUDA)")
    p_tr_run.add_argument("--dataset-config", default="configs/dataset_500.yaml")
    p_tr_run.add_argument("--curated-dir", required=True)
    p_tr_run.add_argument("--image-root", help="Optional byte-identical external image mirror")
    p_tr_run.add_argument("--output-dir", default=None)
    _add_game_profile_options(p_tr_run)
    p_tr_run.set_defaults(func=_cmd_train_execute, mode="full")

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
    p_run.add_argument("--frame-index", help="Index of lawful offline frames with original capture timestamps or video PTS")
    p_run.add_argument("--frame-root", help="Root for indexed images; defaults to the directory containing the index")
    p_run.add_argument("--session-id", default="cli_session")
    p_run.add_argument("--goal", default="到达目标平台")
    p_run.add_argument("--ticks", type=int, default=4)
    p_run.add_argument("--fake-clock", action=argparse.BooleanOptionalAction, default=True)
    p_run.add_argument("--log-file", default=None)
    _add_game_profile_options(p_run)
    p_run.set_defaults(func=_cmd_run)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, OSError, CaptureError, WorkerError, ManagerError) as exc:
        print(f"{args.command}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
