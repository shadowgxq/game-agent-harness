"""Resolve operator capabilities and visible evidence independently of model output."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import yaml

from .agent_store import fingerprint
from .button_timing import ButtonDefaults, ButtonTiming
from .knowledge import _UniqueKeyLoader, load_game_knowledge
from .maple_movement import DIRECTIONS
from .maple_scene import MapleScene, TaskStop
from .win32_input import WIN32_VK_MAP


def digest(paths):
    return fingerprint([hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None for p in paths])


def load_yaml(path):
    return yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)


class Profile:
    def __init__(self, args, target):
        profile, preset = Path(args.game_profile), Path(args.key_preset)
        vision = preset.with_suffix(".vision.yaml")
        catalog = Path(__file__).resolve().parents[1] / "games/maplestory_n/agent.yaml"
        self.paths = (profile, preset, vision, catalog)
        self.version = digest(self.paths)
        self.knowledge = k = load_game_knowledge(profile, expected_game_id="maplestory_n", key_preset=preset)
        self.manuals = tuple(profile.parent / doc.path for doc in k.documents)
        self.manual_version = digest(self.manuals)
        self.manual_stats = self._manual_stats()
        self.catalog = data = load_yaml(catalog)
        self.public = dict(data["public"], character_class=k.character["class_name"])
        self.public["stage"] = data.get("character_stage")
        contextual = set(self.public.get("class_topics", ()))
        if not self.public["character_class"] or not self.public["stage"]:
            self.public["topics"] = {t: q for t, q in self.public["topics"].items() if t not in contextual}
        self.scope = args.scope
        self.sequence = self.scope == "training"
        self.docs = profile.parent / "docs"
        self.resources = data["resources"] if self.scope in data["health_required"] else None
        self.character = args.character
        self.experience_scope = fingerprint(
            [args.character, self.scope, args.live_input, self.version, target.width, target.height]
        )
        self.identity = fingerprint(
            [
                args.character,
                self.scope,
                "operation_steps_v2" if self.sequence else "maple_choice_v2",
                self.version,
                k.content_sha256,
                args.instruction,
                args.live_input,
                args.cloud,
                args.web,
                target.width,
                target.height,
            ]
        )
        self.slots, self.bindings, self.descriptions = {}, {}, {}
        preference = (load_yaml(preset).get("primary_skill_evidence") or {}).get("key")
        self.unbound = set()
        evidence = load_yaml(vision) if vision.is_file() and self.resources else {}
        if (
            evidence.get("game_id") != k.game_id
            or evidence.get("preset_id") != k.key_preset
            or evidence.get("character_id") != args.character
            or evidence.get("client_size") != [target.width, target.height]
        ):
            evidence = {}
        self.operation_note = evidence.get("operation_note", "") if self.sequence else ""
        if not isinstance(self.operation_note, str):
            raise ValueError("Invalid operation note")
        self.skills = {
            s["id"]: {key: s[key] for key in ("display_name", "range_note", "mp_cost")}
            for s in k.skills
            if s["display_name"]
        }
        self.actions = {a: data["actions"][a] for a in data["scopes"][self.scope]}
        for name, spec in self.actions.items():
            if type(spec["settle"]) is not int or not 1 <= spec["settle"] <= 3000:
                raise ValueError("Invalid actuator timing")
            if name != "expand_tracker":
                key = k.keybindings.get(name)
                if spec.get("slot"):
                    slot = evidence.get("slots", {}).get(name)
                    if not slot:
                        continue
                    x, y, w, h = slot["roi"]
                    if not (
                        0 <= x < x + w <= target.width and 0 <= y < y + h <= target.height
                    ) or not re.fullmatch("[0-9a-f]{64}", slot["digest"]):
                        raise ValueError("Invalid slot calibration")
                    if key is None and slot["key"] not in k.keybindings.values():
                        if name == "primary_skill" and preference and preference != slot["key"]:
                            continue
                        self.unbound.add(name)
                        key = slot["key"]
                    if key != slot["key"]:
                        continue
                    self.slots[name] = slot
                if key not in WIN32_VK_MAP or key != key.lower() or key in {"enter", "esc", "alt", "shift"}:
                    continue
                if key in self.bindings.values():
                    raise ValueError("Ambiguous slot binding")
                self.bindings[name] = key
            self.descriptions[name] = spec["description"]
        # Hold-only controls are never standalone model choices. A gesture
        # inherits the tap's slot requirement and uses only preset bindings.
        self.gestures = {}
        for name, gesture in data.get("gestures", {}).get(self.scope, {}).items():
            tap, hold = gesture["tap"], gesture.get("hold")
            count, gap = gesture.get("repeat", 1), gesture.get("gap_ms", 0)
            if (name in self.actions or tap not in self.actions or tap == hold
                    or type(count) is not int or count not in (1, 2)
                    or type(gap) is not int or not (gap == 0 if count == 1 else 20 <= gap)):
                raise ValueError("Invalid gesture")
            if tap not in self.bindings:
                continue
            if hold and hold not in self.bindings:
                key = k.keybindings.get(hold)
                if (hold not in data["hold_controls"] or key not in {"up", "down", "left", "right"}
                        or key in self.bindings.values()):
                    continue
                self.bindings[hold] = key
            if hold in self.slots:
                raise ValueError("Gesture cannot hold a skill")
            base = self.actions[tap]
            self.actions[name] = dict(
                pulse=count * base["pulse"] + (count - 1) * gap,
                settle=base["settle"],
            )
            self.gestures[name] = gesture
            self.descriptions[name] = gesture["description"]
        self._configure_timing(data)
        self.scene = MapleScene(target, resources=self.resources, slots=self.slots)
        self.check()

    def _configure_timing(self, data):
        try:
            defaults = ButtonDefaults(**data.get("button_timing", {}))
        except TypeError as exc:
            raise ValueError("Invalid button_timing configuration") from exc
        limits = data["walk_limits"]
        self.walk_timeout_ms, self.stall_ms = limits["timeout_ms"], limits["stall_ms"]
        if (type(self.stall_ms) is not int or type(self.walk_timeout_ms) is not int
                or not 0 < self.stall_ms < self.walk_timeout_ms):
            raise ValueError("Invalid walk limits")
        self.timings = {}
        for name in self.actions:
            if name in DIRECTIONS:
                continue
            gesture = self.gestures.get(name, {})
            tap = gesture.get("tap", name)
            self.timings[name] = ButtonTiming.from_action(self.actions[tap], gesture, defaults)

    def _manual_stats(self):
        return [(st.st_mtime_ns, st.st_size) for st in (path.stat() for path in self.manuals)]

    def check(self):
        stats = self._manual_stats()
        if self.manual_stats != stats:
            if self.manual_version != digest(self.manuals):
                raise TaskStop("manual_changed")
            self.manual_stats = stats
        if self.version != digest(self.paths):
            raise TaskStop("preset_or_profile_changed")

    def available(self, view, plan=None):
        result = {}
        described = set()
        for name in self.descriptions if plan is None else plan["actions"]:
            if name not in self.descriptions:
                continue
            if name in DIRECTIONS and view.xy is None:
                continue
            if name == "expand_tracker" and view.tracker != "collapsed":
                continue
            description = self.descriptions[name]
            tap = self.gestures.get(name, {}).get("tap", name)
            if tap in self.slots:
                if tap not in view.obs.player_state["visible_slots"]:
                    continue
                skill = self.skills.get(tap)
                if skill and tap not in described:
                    description += " · " + skill["display_name"] + " " + (skill["range_note"] or "")
                    described.add(tap)
            result[name] = description
        return result

    def facts(self):
        return dict(
            operation_planning="qwen" if self.sequence else "manager",
            experience_scope=self.experience_scope,
            character_class=self.knowledge.character["class_name"],
            stage=self.public["stage"],
            skills=self.skills,
            requires_visible_slot=[
                name for name in self.descriptions
                if self.gestures.get(name, {}).get("tap", name) in self.slots
            ],
            unavailable=sorted(self.actions.keys() - self.descriptions.keys()),
        )
