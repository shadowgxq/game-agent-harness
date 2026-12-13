"""Compare warmed Qwen decisions on the same recorded frames. No window or input backend."""

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "bin/input-py313")]


def main():
    import cv2

    from game_agent_harness.agent_context import HUD_FIELDS
    from game_agent_harness.capture import CapturedFrame
    from game_agent_harness.contracts import CandidateSnapshot
    from game_agent_harness.decision import VisualWorker, compile_options
    from game_agent_harness.maple_actions import bind_windows
    from game_agent_harness.maple_realtime import VisualHistory, proposal_actions
    from game_agent_harness.maple_scene import TaskStop
    from game_agent_harness.maple_task import Profile, add_task_arguments, task_config
    from game_agent_harness.observer_model import LocalObserverModel
    from game_agent_harness.window_locator import WindowInfo

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Directory of 1024x768 <capture_ms>.png frames")
    parser.add_argument("--count", type=int, default=12, help="Measured frames after one warmup")
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--compare", action="store_true", help="Also run survey + choose on each frame")
    args = parser.parse_args()
    paths = sorted((p for p in args.folder.glob("*.png") if p.stem.isdecimal()), key=lambda p: int(p.stem))
    if args.count < 1 or args.stride < 1 or len(paths) < 1 + args.count * args.stride:
        parser.error("Insufficient timestamped frames for the requested count and stride")
    task = argparse.ArgumentParser()
    add_task_arguments(task)
    options = task.parse_args(["--instruction", "在当前地图练级", "--scope", "training"])
    profile = Profile(options, WindowInfo(1, "MapleStory N", (0, 0, 1024, 768)))
    cfg = task_config(False)
    plan = {
        "objective": options.instruction,
        "success": "仅依据新的可见结果",
        "interrupt": "当前目标已完成或没有可行操作",
        "operation_note": profile.operation_note,
        "state_fields": HUD_FIELDS,
    }
    history = VisualHistory()
    samples = []
    owner = LocalObserverModel()
    worker = None

    def snapshot(view, choices, *, realtime=False):
        compiled = compile_options(choices, view.xy, view.obs.player_state.get("walk_limits"))
        if realtime:
            compiled = bind_windows(compiled, profile, cfg.runtime["rolling_window_ms"])
        return CandidateSnapshot(
            "probe",
            "probe",
            1,
            view.obs.observation_id,
            view.obs.captured_mono_ms,
            compiled,
            cfg.runtime["max_candidate_options"],
        )

    try:
        worker = VisualWorker(owner.ensure_url(), cfg.worker["model"], 15000)
        for index, path in enumerate(paths):
            stamp = int(path.stem)
            pixels = cv2.imread(str(path))
            if pixels is None or pixels.shape[:2] != (768, 1024):
                parser.error(f"Invalid frame {path}")
            start = perf_counter()
            try:
                packed = profile.scene.pack(pixels)
                frame = CapturedFrame(
                    path.stem,
                    "capture",
                    stamp,
                    packed.shape[1],
                    packed.shape[0],
                    "screen",
                    raw_bytes=cv2.imencode(".bmp", packed)[1].tobytes(),
                )
                view = profile.scene.read(frame, "probe")
            except TaskStop as exc:
                print(json.dumps({"skipped": stamp, "reason": str(exc)}))
                history = VisualHistory()
                continue
            history.add(view)
            if index % args.stride:
                continue
            ready = perf_counter()
            choices = proposal_actions(view, profile.available(view))
            candidates = snapshot(view, choices, realtime=True)
            state = history.state(view, view.obs.player_state, HUD_FIELDS)
            choice, visual, metrics = worker.decide(
                view, history.recent(stamp), plan, state, candidates, None
            )
            end = perf_counter()
            valid = candidates.resolve(choice).skill in profile.available(view, visual=visual)
            record = {
                "frame": stamp,
                "history": metrics["history_frames"],
                "choice": choice,
                "chunk": metrics["chunk"],
                "visual": visual,
                "targets": list(view.targets),
                "eligible": valid,
                "warmup": not samples,
                "prepare_ms": round((ready - start) * 1000),
                "realtime_ms": round((end - ready) * 1000),
            }
            if args.compare:
                before = perf_counter()
                scene = worker.survey(
                    view.image,
                    player=view.player,
                    targets=view.targets,
                    tag_layer=view.tag_layer,
                    lateral_landings=view.obs.player_state.get("lateral_landings"),
                )
                scene["tag_layer"] = view.tag_layer
                state = dict(
                    view.obs.player_state, scene_id=view.obs.scene_id, visual=scene, walk_origin=view.xy
                )
                legacy = snapshot(view, profile.available(view, visual=scene))
                record["legacy_choice"], _ = worker.choose(view.image, plan, state, legacy, None)
                record["legacy_ms"] = round((perf_counter() - before) * 1000)
            print(json.dumps(record), flush=True)
            samples.append(record)
            if len(samples) == args.count + 1:
                break
    finally:
        if worker:
            worker.close()
        owner.close()
    if len(samples) <= 1:
        parser.error("No measured frames after warmup")
    rows = samples[1:]
    for key in ("prepare_ms", "realtime_ms", "legacy_ms"):
        values = sorted(row[key] for row in rows if key in row)
        if values:
            print(
                json.dumps(
                    {
                        "metric": key,
                        "count": len(values),
                        "mean": round(statistics.mean(values), 1),
                        "median": statistics.median(values),
                        "p95": values[math.ceil(len(values) * 0.95) - 1],
                    }
                )
            )


if __name__ == "__main__":
    main()
