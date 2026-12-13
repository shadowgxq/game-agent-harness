"""Foreground gameplay demonstrations. Record mapped actions, never a stream of text."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from uuid import uuid4

from .contracts import CandidateOption
from .ingest import _prepare_ingestion, _write_index, generate_annotation_csv
from .maple_profile import load_yaml
from .win32_input import WIN32_VK_MAP

CATALOG = Path(__file__).resolve().parents[1] / "games/maplestory_n/agent.yaml"
EPISODE = "episode_001"
# Input-only names never enter the SDK's allowlist for sending keys.
MOUSE_BUTTONS = {
    "mouse_left": (1, "鼠标左键"), "mouse_right": (2, "鼠标右键"), "mouse_middle": (4, "鼠标中键"),
    "mouse_x1": (5, "鼠标侧键 1"), "mouse_x2": (6, "鼠标侧键 2"),
}
DEMO_KEYS = {
    **WIN32_VK_MAP, **{f"f{i}": 0x6F + i for i in range(1, 12)},
    "tab": 0x09, "scrolllock": 0x91, "insert": 0x2D, "home": 0x24, "pageup": 0x21,
    "delete": 0x2E, "end": 0x23, "period": 0xBE, "comma": 0xBC, "rbracket": 0xDD,
    "semicolon": 0xBA, "apostrophe": 0xDE,
    **{name: vk for name, (vk, _) in MOUSE_BUTTONS.items()},
}


def gameplay_candidates(knowledge):
    """Use the verified preset parser, independently of permission to send inputs."""
    catalog = load_yaml(CATALOG)
    descriptions = {name: catalog["actions"][name]["description"] for name in catalog["scopes"]["training"]}
    descriptions.update(catalog["demonstration_actions"])
    for skill in knowledge.skills:
        name = skill["id"]
        if name in descriptions and skill["display_name"]:
            descriptions[name] += " · " + skill["display_name"]
    result = {}
    for name, description in descriptions.items():
        key = knowledge.keybindings.get(name)
        if not key:
            continue
        if key not in DEMO_KEYS or key in ("enter", "alt") or key in MOUSE_BUTTONS:
            raise ValueError(f"示范采集不支持 {name} 的键位 {key}")
        result[name] = CandidateOption(name, name, {"key": key}, description)
    if not result:
        raise ValueError("当前预设没有可采集的练级动作")
    for name, (_, description) in MOUSE_BUTTONS.items():
        result[name] = CandidateOption(name, name, {"key": name}, description)
    return result


class Demonstration:
    """One onset group per decision. Keep the last frame from a *prior* poll only."""

    def __init__(self, root, knowledge, goal):
        self.root = Path(root)
        self.session = "demo_" + uuid4().hex[:16]
        self.archive = _prepare_ingestion(self.root, self.session, EPISODE)
        self.events = self.root / f"{self.session}.events.jsonl"
        self.csv = self.root / f"{self.session}.csv"
        self.goal = goal
        self.candidates = gameplay_candidates(knowledge)
        self.metadata = dict(
            preset=knowledge.key_preset, knowledge_sha256=knowledge.content_sha256,
            scene_id=knowledge.scene["scene_id"], goal=goal,
            candidates=[option.to_dict() for option in self.candidates.values()],
        )
        self.frames = []
        self.presses = []
        self.active = {}
        self.previous = None
        self.frame = None
        self.last_poll = None
        self.max_gap_ms = 0
        self.screen_frames = 0
        self.counts = {}
        (self.root / "images").mkdir(parents=True, exist_ok=True)

    def _snapshot(self, now):
        frame = self.frame
        if not frame or not 0 <= now - frame.captured_mono_ms <= 150:
            return None
        if self.frames and self.frames[-1]["captured_mono_ms"] == frame.captured_mono_ms:
            # Multiple onsets before a new frame cannot be labelled as independent choices.
            return self.frames[-1]
        filename = f"{self.session}_{len(self.frames) + 1:06d}.png"
        ref = f"images/{filename}"
        with (self.root / ref).open("xb") as out:
            out.write(frame.raw_bytes)
        digest = frame.content_sha256 or hashlib.sha256(frame.raw_bytes).hexdigest()
        entry = dict(
            session_id=self.session, episode_id=EPISODE, frame_ref=ref, format="PNG",
            width=frame.width, height=frame.height, source_kind="image_folder", source_file=filename,
            source_group_id="session:" + self.session, source_sha256=digest, frame_sha256=digest,
            captured_mono_ms=frame.captured_mono_ms, decision_mono_ms=now, timestamp_basis="source_monotonic",
            demonstration=dict(suggestion="", actions=[]),
        )
        self.frames.append(entry)
        return entry

    def sample(self, now, pressed, frame, *, point=None):
        pressed = frozenset(pressed)
        if not pressed <= self.candidates.keys():
            raise ValueError("Unexpected gameplay action")
        if self.previous is not None:
            self.max_gap_ms = max(self.max_gap_ms, now - self.last_poll)
            for name in self.previous - pressed:
                item = self.active.pop(name, None)
                if item:
                    item.update(up_ms=now, duration_ms=now - item["down_ms"])
            new = pressed - self.previous
            if new:
                entry = self._snapshot(now)
                for name in sorted(new):
                    option = self.candidates[name]
                    item = dict(action=name, key=option.args["key"], description=option.description,
                                down_ms=now, up_ms=None, duration_ms=None, held=sorted(pressed - {name}),
                                frame_ref=entry["frame_ref"] if entry else None)
                    self.active[name] = item
                    if name in MOUSE_BUTTONS:
                        item["client_xy"] = point
                    self.counts[name] = self.counts.get(name, 0) + 1
                    self.presses.append(item)
                    if entry:
                        entry["demonstration"]["actions"].append(item)
        # Existing holds at startup have no observed onset. Never invent one.
        self.previous, self.last_poll = pressed, max(now, self.last_poll or 0)
        if frame and frame.backend_healthy and frame.raw_bytes and frame.captured_mono_ms <= now:
            self.frame = frame

    def finish(self, reason):
        with self.events.open("x", encoding="utf-8") as out:
            header = dict(kind="session", session=self.session, reason=reason, counts=self.counts,
                          max_poll_gap_ms=self.max_gap_ms, screen_frames=self.screen_frames, **self.metadata)
            print(json.dumps(header, ensure_ascii=False), file=out)
            for item in self.presses:
                print(json.dumps(dict(kind="action", **item), ensure_ascii=False), file=out)
        if self.frames:
            for frame in self.frames:
                demo = frame["demonstration"]
                actions = demo["actions"]
                if len(actions) == 1 and not actions[0]["held"] and actions[0]["up_ms"] is not None:
                    demo["suggestion"] = actions[0]["action"]
            _write_index(self.root, self.archive, dict(
                schema_version="raw_frame_index_v2", session_id=self.session, episode_id=EPISODE,
                source_kind="image_folder", pts_aligned_to_input=False, frames=self.frames,
                demonstration=self.metadata,
            ))
            generate_annotation_csv(self.archive, self.csv, default_goal=self.goal, id_prefix=self.session + "_")
        return dict(kind="demonstration", session=self.session, reason=reason, actions=len(self.presses),
                    counts=self.counts,
                    screen_frames=self.screen_frames,
                    frames=len(self.frames), unpaired=sum(p["frame_ref"] is None for p in self.presses),
                    events=str(self.events), csv=str(self.csv) if self.frames else None)


def collect(recorder, source, clock, seconds, check, pressed_actions, *, sleep=time.sleep, progress=None,
            events=None, cursor=None):
    """Discard a sample if the selected foreground window changes during polling."""
    start = clock.now_mono_ms()
    deadline = start + seconds * 1000
    last_progress = start
    buttons, ignored = set(), set()
    initial = True
    if events:
        recorder.sample(start, (), None)
        last_event = start
        held = frozenset()
    while True:
        if reason := check():
            return reason
        if clock.now_mono_ms() >= deadline:
            return "time_limit"
        frame = source.next_frame()
        if frame and frame.captured_mono_ms < start:
            frame = None
        now = clock.now_mono_ms()
        if now >= deadline:
            return "time_limit"
        if events:
            updates = events.drain(now)
            if events.stop_reason:
                return events.stop_reason
        pressed = pressed_actions() if not events or cursor else set()
        if "chat_open" in pressed:
            return "chat_open"
        # Only save a client-relative point for a newly pressed mouse button.
        # Dragging in from outside cannot manufacture a new click.
        raw_buttons = pressed & MOUSE_BUTTONS.keys()
        if initial:
            ignored.update(raw_buttons)
            initial = False
        ignored.intersection_update(raw_buttons)
        new = raw_buttons - buttons - ignored
        point = cursor() if new and cursor else None
        if point is None:
            ignored.update(new)
        next_buttons = raw_buttons - ignored
        if reason := check():
            return reason
        if frame and not frame.is_duplicate_frame:
            recorder.screen_frames += 1
        if events:
            for timestamp, held in updates:
                last_event = max(last_event, min(timestamp, now))
                recorder.sample(last_event, held | buttons, None)
        else:
            held = pressed - raw_buttons
        buttons = next_buttons
        recorder.sample(now, held | buttons, frame, point=point)
        if progress and now - last_progress >= 2000:
            progress(len(recorder.presses), len(recorder.frames))
            last_progress = now
        sleep(0.005)
