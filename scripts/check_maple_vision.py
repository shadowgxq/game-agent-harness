"""Probe the installed loopback model on three ordered captures. No input service."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from game_agent_harness.agent_context import HUD_FIELDS
from game_agent_harness.capture import CapturedFrame
from game_agent_harness.contracts import CandidateSnapshot
from game_agent_harness.decision import VisualWorker, compile_options
from game_agent_harness.maple_task import Profile, add_task_arguments, task_config
from game_agent_harness.observer_model import LocalObserverModel
from game_agent_harness.window_locator import WindowInfo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", nargs=3, type=Path)
    paths = parser.parse_args().frames
    task = argparse.ArgumentParser()
    add_task_arguments(task)
    args = task.parse_args(["--instruction", "在当前地图练级", "--scope", "training"])
    profile = Profile(args, WindowInfo(1, "MapleStory N", (0, 0, 1024, 768)))
    cfg = task_config(False)
    views = []
    for path in paths:
        # The local demonstration filenames are original monotonic capture times.
        packed = profile.scene.pack(cv2.imread(str(path)))
        frame = CapturedFrame(path.stem, "capture", int(path.stem), packed.shape[1], packed.shape[0],
                              "screen", raw_bytes=cv2.imencode(".png", packed)[1].tobytes())
        views.append(profile.scene.read(frame, "probe"))
    model = LocalObserverModel()
    worker = None
    try:
        worker = VisualWorker(model.ensure_url(), cfg.worker["model"], 15000)
        first, middle, last = views
        before = perf_counter()
        visual = worker.survey(first.image, player=first.player, targets=first.targets, tag_layer=first.tag_layer,
                               lateral_landings=first.obs.player_state.get("lateral_landings"))
        visual['tag_layer'] = first.tag_layer
        print(json.dumps(dict(scene=visual, tags=first.targets, elapsed_ms=round((perf_counter()-before)*1000))))
        choices = profile.available(first, visual=visual)
        snapshot = CandidateSnapshot("probe", "probe", 1, first.obs.observation_id,
                                     first.obs.captured_mono_ms, compile_options(choices, first.xy, first.obs.player_state.get('walk_limits')),
                                     cfg.runtime["max_candidate_options"])
        state = dict(first.obs.player_state, scene_id=first.obs.scene_id, visual=visual, walk_origin=first.xy)
        plan = dict(objective=args.instruction, success="仅依据新的可见结果", interrupt="当前目标已完成或没有可行操作",
                    operation_note=profile.operation_note, state_fields=HUD_FIELDS)
        choice, metrics = worker.choose(first.image, plan, state, snapshot, None)
        print(json.dumps(dict(choice=choice, candidates=snapshot.option_ids(), **metrics)))
        before = perf_counter()
        effects = worker.survey(last.image, before=first.image, during=middle.image)
        print(json.dumps(dict(effects=effects, elapsed_ms=round((perf_counter()-before)*1000),
                              runtime_limit_ms=cfg.worker["deadline_ms"])))
    finally:
        if worker:
            worker.close()
        model.close()


if __name__ == "__main__":
    main()
