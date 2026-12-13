"""Resolve operator capabilities and visible evidence independently of model output."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import yaml

from .agent_store import fingerprint
from .button_timing import ButtonDefaults, ButtonTiming
from .knowledge import _UniqueKeyLoader, load_game_knowledge
from .maple_markers import matching_targets
from .maple_movement import DIRECTIONS, available_distance
from .maple_progress import ATTACKS
from .maple_scene import MapleScene, TaskStop
from .maple_summons import SUMMON_KEYS
from .win32_input import WIN32_VK_MAP


def jump_offset(view, layer):
    """Nearest relevant tag in the calibrated 1024x768 client, relative to the player."""
    if not view.player or layer == "same":
        return None
    x, y = view.player
    offsets = [(u + 42 - x, v + 20 - y) for u, v in getattr(view, "tags", ())]
    if layer == "above":
        offsets = [(dx, dy) for dx, dy in offsets if dy < -85]
    elif layer == "below":
        offsets = [(dx, dy) for dx, dy in offsets if dy > 85]
    return min(offsets, key=lambda p: p[0]**2 + p[1]**2, default=None)


def preferred_skills(view, available, layer):
    if layer == "same":
        return {"attack_" + side for side in view.targets}
    offered = set(available)
    vertical = {"above": "wings", "below": "drop_through"}.get(layer)
    if layer == "above" and "wings" in offered and view.obs.player_state.get("takeoffs"):
        if view.obs.player_state.get("upper_landing"):
            return {"wings"}
    offset = jump_offset(view, layer)
    if offset:
        dx, dy = offset
        lateral = "jump_left" if dx < 0 else "jump_right"
        # Prefer crossing toward an offset platform, even with W available.
        # These distances rank proposals only. The model must see a landing.
        if abs(dx) >= 180 and lateral in offered:
            return {lateral}
        if layer == "above" and abs(dx) < 90 and abs(dy) <= 145 and "double_jump" in offered:
            return {"double_jump"}
    return {vertical} if vertical in offered else set()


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
        self.training = self.scope == "training"
        self.docs = profile.parent / "docs"
        self.character = args.character
        self.equipment_id = getattr(args, "equipment_id", "")
        self.experience_scope = fingerprint(
            [args.character, self.scope, args.live_input, self.version, target.width, target.height]
        )
        self.identity = fingerprint(
            [
                args.character,
                self.scope,
                "skill_choice_v1_visual_1",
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
        evidence = load_yaml(vision) if vision.is_file() and self.training else {}
        if (
            evidence.get("game_id") != k.game_id
            or evidence.get("preset_id") != k.key_preset
            or evidence.get("character_id") != args.character
            or evidence.get("client_size") != [target.width, target.height]
        ):
            evidence = {}
        self.operation_note = evidence.get("operation_note", "") if self.training else ""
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
                fixed_primary = (name == "primary_skill" and key and key == preference
                                 and evidence.get("fixed_primary_key") == key)
                if spec.get("slot") and not fixed_primary:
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
        self.rune_keys = frozenset()
        if self.training and data.get("rune_interaction") is True:
            required = dict(interact="f", move_left="left", move_right="right",
                            platform_down="down", platform_up="up")
            if all(k.keybindings.get(name) == key for name, key in required.items()):
                self.rune_keys = frozenset(required.values())
        self._configure_timing(data)
        self.sustain_primary = (evidence.get("sustain_primary") is True and
                                "primary_skill" in self.bindings and "primary_skill" not in self.slots)
        self.summon_keys = tuple(name for name, key in SUMMON_KEYS.items()
                                 if evidence.get("maintain_summons") is True and name in self.slots
                                 and self.bindings.get(name) == key)
        self.scene = MapleScene(target, resources=self.training, slots=self.slots)
        self.scene.summon_keys = self.summon_keys
        self.check()

    def _configure_timing(self, data):
        try:
            defaults = ButtonDefaults(**data.get("button_timing", {}))
        except TypeError as exc:
            raise ValueError("Invalid button_timing configuration") from exc
        limits = data["walk_limits"]
        self.walk_jitter_ms = defaults.pulse_jitter_ms
        self.walk_timeout_ms, self.stall_ms = limits["timeout_ms"], limits["stall_ms"]
        if (type(self.stall_ms) is not int or type(self.walk_timeout_ms) is not int
                or not 0 < self.stall_ms < self.walk_timeout_ms):
            raise ValueError("Invalid walk limits")
        # Only reuse demonstration timing for the calibrated skill, independent of its key.
        primary = self.skills.get("primary_skill")
        recorded = data.get("primary_hold", {})
        holds = ()
        if primary and recorded and all(primary[k] == recorded[k] for k in ("display_name", "mp_cost")):
            holds = tuple(recorded["holds_ms"])
            if not holds:
                raise ValueError("Missing recorded primary holds")
        self.timings = {}
        for name in self.actions:
            if name in DIRECTIONS:
                continue
            gesture = self.gestures.get(name, {})
            tap = gesture.get("tap", name)
            self.timings[name] = ButtonTiming.from_action(
                self.actions[tap], gesture, defaults, hold_samples_ms=holds if tap == "primary_skill" else ()
            )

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

    def available(self, view, plan=None, *, visual=None):
        result = {}
        described = set()
        for name in self.descriptions if plan is None else plan["actions"]:
            if name not in self.descriptions:
                continue
            if name in DIRECTIONS and (not view.xy or
                    available_distance(name, view.xy[0], view.obs.player_state.get("walk_limits")) < 4):
                continue
            if name in ("jump_left", "jump_right") and name[5:] not in view.obs.player_state.get(
                    "lateral_landings", ("left", "right")):
                continue
            if name == "wings" and view.obs.player_state.get("upper_landing") is False:
                continue
            if name == "drop_through" and view.obs.player_state.get("lower_landing") is False:
                continue
            if name == "expand_tracker" and view.tracker != "collapsed":
                continue
            if self.training and visual is not None:
                if visual.get("risk") != "clear" or visual.get("player") not in ("left", "center", "right"):
                    continue
                if visual.get("footing") != "standing" or not view.xy:
                    continue
                if name in DIRECTIONS and visual.get("path") not in ("both", name.removeprefix("move_")):
                    continue
                if name in ("jump_left", "jump_right"):
                    if visual.get("landing_horizontal") not in ("both", name[5:]):
                        continue
                if name in ("wings", "drop_through"):
                    layer = "above" if name == "wings" else "below"
                    if visual.get("landing_vertical") not in ("both", layer):
                        continue
                if name in ATTACKS:
                    if not matching_targets(view, visual, name):
                        continue
                    if visual.get("layer") != "same" or visual.get("target") not in ("left", "right", "both"):
                        continue
                    if visual.get("distance") != "near":
                        continue
                    if name.startswith("attack_") and visual["target"] not in ("both", name[7:]):
                        continue
                if name == "pickup" and visual.get("drop_visible") != "yes":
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
        if self.training:
            # Rank only physically available skills. Keep the full legal set for Qwen.
            layer = visual.get("tag_layer") if visual else view.tag_layer
            relevant = preferred_skills(view, result, layer)
            for name in result.keys() & relevant:
                result[name] += " · 方向与当前怪物定位点一致"
            return dict(sorted(result.items(), key=lambda pair: pair[0] not in relevant))
        return result

    def facts(self):
        return dict(
            operation_planning="qwen" if self.training else "manager",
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
