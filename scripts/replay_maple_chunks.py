"""Exercise TaskSession on a timestamped clip with real local Qwen and a fake keyboard.

The simulator samples a prerecorded timeline every 22 ms. Repeated pictures are
synthetic samples. Recorded motion cannot respond to the selected controls.
"""

import argparse
import json
import random
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "bin/input-py313")]


class Replay:
    def __init__(self, clock, frames):
        self.clock = clock
        self.frames = frames
        self.index = 0
        self.last = None
        self.start = clock.now_mono_ms()

    def next_frame(self):
        from game_agent_harness.capture import CapturedFrame

        now = self.clock.now_mono_ms()
        if self.last is not None and now - self.last < 22:
            return None
        self.last = now
        elapsed = now - self.start
        while (
            self.index + 1 < len(self.frames)
            and self.frames[self.index + 1][0] <= elapsed
        ):
            self.index += 1
        _, image, shape = self.frames[self.index]
        return CapturedFrame(
            str(now), "simulation", now, shape[1], shape[0], "screen", raw_bytes=image
        )


def main():
    import cv2

    from game_agent_harness.agent_store import AgentStore
    from game_agent_harness.clock import SystemClock
    from game_agent_harness.coordinator import Coordinator
    from game_agent_harness.decision import VisualWorker
    from game_agent_harness.input_service import FakeInputService
    from game_agent_harness.maple_task import (
        Profile,
        TaskSession,
        add_task_arguments,
        task_config,
    )
    from game_agent_harness.observer_model import LocalObserverModel
    from game_agent_harness.window_locator import WindowInfo

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seconds", type=int, default=15, choices=range(1, 31))
    parser.add_argument("--repeat", type=int, default=1, choices=range(1, 11))
    parser.add_argument(
        "--static", action="store_true", help="Repeat one recorded frame as a control"
    )
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument("--intent-control", action="store_true", help="Track a single visual intent across frames")
    policy.add_argument(
        "--queue",
        action="store_true",
        help="Use up to five steps for stable positions and a single step otherwise",
    )
    policy.add_argument(
        "--always-queue",
        action="store_true",
        help="Request multiple steps even for unstable history",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--combat-only", action="store_true",
                        help="Isolate training decisions from rune interruptions in this fake replay")
    args = parser.parse_args()
    paths = sorted(
        (p for p in args.folder.glob("*.png") if p.stem.isdecimal()),
        key=lambda p: int(p.stem),
    )
    if not paths or int(paths[-1].stem) - int(paths[0].stem) < args.seconds * 1000:
        parser.error("Insufficient timestamped PNGs")
    task = argparse.ArgumentParser()
    add_task_arguments(task)
    opts = task.parse_args(["--instruction", "在当前地图练级", "--scope", "training"])
    target = WindowInfo(1, "MapleStory N", (0, 0, 1024, 768))
    profile = Profile(opts, target)
    frames = []
    for path in paths:
        stamp = int(path.stem) - int(paths[0].stem)
        if stamp > args.seconds * 1000:
            break
        raw = profile.scene.pack(cv2.imread(str(path)))
        frames.append((stamp, cv2.imencode(".bmp", raw)[1].tobytes(), raw.shape))
        if len(frames) > 500:
            parser.error("Use a 5 Hz demonstration clip")

    # Enter the execution branch but inject only the in-memory backend. Never use run_task.
    cfg = task_config(True)
    clock = SystemClock()
    owner = LocalObserverModel()
    worker = None
    try:
        worker = VisualWorker(
            owner.ensure_url(), cfg.worker["model"], cfg.worker["deadline_ms"]
        )
        for i in range(args.repeat + 1):
            profile = Profile(opts, target)
            events = []

            def emit(event, events=events):
                keys = (
                    "kind",
                    "chunk",
                    "sequence",
                    "queue_index",
                    "choice",
                    "choice_id",
                    "protocol",
                    "frame",
                    "cause",
                    "reason",
                    "effect",
                    "wait_ms",
                    "prefetched",
                    "decision_ms",
                    "combat",
                    "refill_ms",
                    "changed_fraction",
                )
                events.append({k: event[k] for k in keys if k in event})

            def check_window(_, warmup=i == 0, events=events):
                if warmup and sum(e["kind"] == "feedback" for e in events) >= 3:
                    return "stop"
                return None

            with tempfile.TemporaryDirectory() as tmp:
                store = AgentStore(
                    Path(tmp) / "db",
                    Path(tmp) / "docs",
                    profile.knowledge,
                    profile.public,
                )
                try:
                    manager = Coordinator(
                        store,
                        cfg.manager,
                        clock,
                        None,
                        "sim",
                        opts.instruction,
                        profile.identity,
                        profile.descriptions,
                        emit=emit,
                    )
                    backend = FakeInputService(clock)
                    source = Replay(
                        clock,
                        frames
                        if i and not args.static
                        else [frames[min(10, len(frames) - 1)]],
                    )
                    session = TaskSession(
                        cfg,
                        clock,
                        profile,
                        manager,
                        worker,
                        source,
                        backend,
                        "sim",
                        args.seconds,
                        window_check=check_window,
                        timing_rng=random.Random(args.seed + i),
                        queue_enabled=args.queue or args.always_queue,
                        adaptive_queue=args.queue,
                        intent_control=args.intent_control,
                    )
                    if args.combat_only:
                        session.rune_enabled = False
                    report = session.run()
                    # All keys have been released. Drain outstanding read-only
                    # inference before sharing the worker with the next trial.
                    session.pool.shutdown(wait=True, cancel_futures=True)
                finally:
                    store.close()
            reasons = Counter(e["cause"] for e in events if e.get("cause"))
            print(
                json.dumps(
                    {
                        "run": i,
                        "mode": ("static" if args.static else "moving")
                        if i
                        else "static_warmup",
                        "backend": "fake",
                        "combat_only": args.combat_only,
                        "queue": args.queue or args.always_queue,
                        "adaptive": args.queue,
                        "intent_control": args.intent_control,
                        "profile_version": profile.version,
                        "seconds": args.seconds,
                        "seed": args.seed + i,
                        "frames": report["frames"],
                        "intervals_ms": [
                            b["started_mono_ms"] - a["started_mono_ms"]
                            for a, b in zip(report["results"], report["results"][1:])
                        ],
                        "idle_ms": [
                            b["started_mono_ms"]
                            - a["started_mono_ms"]
                            - op["events"][-1]["ms"]
                            for a, b, op in zip(
                                report["results"],
                                report["results"][1:],
                                report["operations"],
                            )
                            if op["events"] and op["released"]
                        ],
                        "count": len(report["operations"]),
                        "discards": reasons,
                        "pipeline": report["pipeline"],
                        "training": report["training"],
                        "reason": report["reason"],
                        "released": report["released"],
                        "events": events,
                        "operations": report["operations"],
                    }
                ),
                flush=True,
            )
            if not report["released"] or report["reason"] not in ("stop", "time_limit"):
                return 1
    finally:
        if worker:
            worker.close()
        owner.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
