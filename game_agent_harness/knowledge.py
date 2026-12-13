"""Validated, immutable snapshots of a small, local game knowledge package.

Knowledge describes rules and configured capabilities. It is never an observation,
an action generator, or a permission to send input to the game.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
from types import MappingProxyType
from typing import Any, Mapping, Optional, Union
from urllib.parse import urlsplit

import yaml


class KnowledgeError(ValueError):
    """A knowledge package is missing, inconsistent, or exceeds its limits."""


class _UniqueKeyLoader(yaml.SafeLoader):
    """Reject duplicate YAML keys instead of silently accepting the last value."""


def _unique_mapping(loader: _UniqueKeyLoader, node: yaml.MappingNode) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=True)
        if not isinstance(key, str):
            raise KnowledgeError("Knowledge YAML keys must be strings")
        if key in result:
            raise KnowledgeError(f"Duplicate knowledge YAML key: {key}")
        result[key] = loader.construct_object(value_node, deep=True)
    return result


_UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping)

_REQUIRED_BINDINGS = {"move_left", "move_right", "jump", "basic_attack", "primary_skill"}


def _mapping(value: Any, fields: set[str], name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise KnowledgeError(f"{name} must be a mapping")
    unknown, missing = set(value) - fields, fields - set(value)
    if unknown or missing:
        raise KnowledgeError(f"{name}: unknown fields={sorted(unknown)}, missing fields={sorted(missing)}")
    return value


def _text(value: Any, name: str, *, nullable: bool = False, limit: int = 500) -> Optional[str]:
    if nullable and value is None:
        return None
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise KnowledgeError(f"{name} must be a non-empty string of at most {limit} characters")
    return value


def _integer(value: Any, name: str, *, minimum: int = 0, maximum: int = 1_000_000,
             nullable: bool = False) -> Optional[int]:
    if nullable and value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or not minimum <= value <= maximum:
        raise KnowledgeError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return value


def _strings(value: Any, name: str, *, minimum: int = 0, maximum: int = 32) -> tuple[str, ...]:
    if not isinstance(value, list) or not minimum <= len(value) <= maximum:
        raise KnowledgeError(f"{name} must be a list with {minimum} to {maximum} entries")
    for item in value:
        _text(item, name)
    if len(set(value)) != len(value):
        raise KnowledgeError(f"{name} contains duplicate entries")
    return tuple(value)


def _read_text(path: Path) -> str:
    try:
        with path.open("rb") as file:
            raw = file.read(64 * 1024 + 1)
        if len(raw) > 64 * 1024:
            raise KnowledgeError(f"Knowledge file exceeds 64 KiB: {path.name}")
        return raw.decode("utf-8")
    except (OSError, UnicodeError) as exc:
        raise KnowledgeError(f"Cannot read UTF-8 knowledge file: {path.name}") from exc


def _read_key_preset(text: str, game_id: str) -> tuple[str, dict[str, Optional[str]]]:
    name, bindings, _ = _parse_key_preset(text, game_id)
    return name, bindings


def _parse_key_preset(text: str, game_id: str):
    try:
        preset = yaml.load(text, Loader=_UniqueKeyLoader)
    except yaml.YAMLError as exc:
        raise KnowledgeError("Invalid key preset YAML") from exc
    if isinstance(preset, dict):
        preset.setdefault("shortcuts", {})
        evidence = preset.pop("primary_skill_evidence", None)
    _mapping(preset, {"game_id", "preset_id", "keybindings", "shortcuts"}, "key preset")
    if preset["game_id"] != game_id:
        raise KnowledgeError("Key preset game_id does not match the profile")
    name = _text(preset["preset_id"], "preset_id", limit=40)
    bindings = _mapping(preset["keybindings"], _REQUIRED_BINDINGS, "preset keybindings")
    shortcuts = preset["shortcuts"]
    if not isinstance(shortcuts, dict) or any(
        action in bindings or not re.fullmatch(r"[a-z][a-z0-9_]{0,39}", action) for action in shortcuts
    ):
        raise KnowledgeError("shortcuts must use distinct action names outside the core bindings")
    result: dict[str, Optional[str]] = {}
    for action, key in {**bindings, **shortcuts}.items():
        if key is not None:
            key = _text(key, f"keybindings.{action}", limit=40).strip().lower()
            if not re.fullmatch(r"[a-z0-9]+", key):
                raise KnowledgeError(f"keybindings.{action} requires a single key name")
            if key in result.values():
                raise KnowledgeError(f"Duplicate preset key: {key}")
        result[action] = key
    if evidence is not None:
        _mapping(evidence, {"key", "display_name", "mp_cost", "range_note", "source"}, "primary_skill_evidence")
        for field in ("key", "display_name", "range_note", "source"):
            _text(evidence[field], f"primary_skill_evidence.{field}", limit=120)
        _integer(evidence["mp_cost"], "primary_skill_evidence.mp_cost")
        if result["primary_skill"] not in (None, evidence["key"]):
            raise KnowledgeError("primary_skill_evidence conflicts with primary_skill")
    return name, result, evidence


def _document_path(root: Path, value: Any) -> tuple[str, Path]:
    _text(value, "document.path")
    relative = PurePosixPath(value)
    if (relative.is_absolute() or ".." in relative.parts or "\\" in value
            or ":" in value or relative.suffix != ".md"):
        raise KnowledgeError("Document path must be a relative Markdown path inside the package")
    resolved = (root / value).resolve()
    if not resolved.is_relative_to(root):
        raise KnowledgeError("Document path escapes the knowledge package")
    return relative.as_posix(), resolved


@dataclass(frozen=True)
class KnowledgeDocument:
    id: str
    path: str
    roles: tuple[str, ...]
    scene_id: Optional[str]
    source_ids: tuple[str, ...]
    text: str


@dataclass(frozen=True)
class GameKnowledge:
    """A fixed session snapshot; all nested containers are read-only."""

    game_id: str
    version: str
    language: str
    content_sha256: str
    character: Mapping[str, Any]
    scene: Mapping[str, Any]
    keybindings: Mapping[str, Optional[str]]
    skills: tuple[Mapping[str, Any], ...]
    documents: tuple[KnowledgeDocument, ...]
    sources: tuple[Mapping[str, str], ...]
    worker_rules: tuple[str, ...]
    budgets: Mapping[str, int]
    unresolved_fields: tuple[str, ...]
    key_preset: Optional[str] = None

    def summary(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "game_id": self.game_id,
            "version": self.version,
            "content_sha256": self.content_sha256,
            "key_preset": self.key_preset,
            "document_count": len(self.documents),
            "skill_slots": len(self.skills),
            "calibration_status": "incomplete" if self.unresolved_fields else "configured",
            "unresolved_fields": list(self.unresolved_fields),
            "gameplay_validation": "not_assessed",
            "budgets": dict(self.budgets),
        }


def load_game_knowledge(path: Union[str, Path], *, expected_game_id: Optional[str] = None,
                        key_preset: Optional[Union[str, Path]] = None) -> GameKnowledge:
    """Read a profile and its local documents once; never fetch URLs or read images.

    Null configuration is valid and reported as unresolved. A successfully loaded
    profile does not certify character, scene, combat, or detector readiness.
    """
    profile_path = Path(path).resolve()
    profile_text = _read_text(profile_path)
    try:
        raw = yaml.load(profile_text, Loader=_UniqueKeyLoader)
    except yaml.YAMLError as exc:
        raise KnowledgeError("Invalid knowledge profile YAML") from exc
    _mapping(raw, {"schema_version", "game_id", "version", "language", "character", "scene",
                   "keybindings", "skills", "documents", "sources", "worker_rules", "budgets"}, "profile")
    if raw["schema_version"] != "game_knowledge_v1":
        raise KnowledgeError("Unsupported knowledge schema_version")
    for name in ("game_id", "version", "language"):
        _text(raw[name], name, limit=100)
    if expected_game_id is not None and raw["game_id"] != expected_game_id:
        raise KnowledgeError(f"Knowledge game_id does not match {expected_game_id!r}")

    character = _mapping(raw["character"], {"class_name", "level"}, "character")
    _text(character["class_name"], "character.class_name", nullable=True)
    _integer(character["level"], "character.level", minimum=1, nullable=True)
    scene = dict(_mapping(raw["scene"], {"scene_id", "map_name", "monster_names"}, "scene"))
    _text(scene["scene_id"], "scene.scene_id", limit=100)
    _text(scene["map_name"], "scene.map_name", nullable=True)
    if scene["monster_names"] is not None:
        scene["monster_names"] = _strings(scene["monster_names"], "scene.monster_names", minimum=1, maximum=5)

    keybindings = _mapping(raw["keybindings"], _REQUIRED_BINDINGS, "keybindings")
    for name, key in keybindings.items():
        _text(key, f"keybindings.{name}", nullable=True, limit=40)

    skills: list[Mapping[str, Any]] = []
    skill_ids: set[str] = set()
    if not isinstance(raw["skills"], list) or not 1 <= len(raw["skills"]) <= 5:
        raise KnowledgeError("skills must contain 1 to 5 combat capability slots")
    for item in raw["skills"]:
        skill = _mapping(item, {"id", "display_name", "kind", "keybinding", "unlocked", "cooldown_ms", "mp_cost", "range_note"}, "skill")
        skill_id = _text(skill["id"], "skill.id", limit=100)
        if skill_id in skill_ids:
            raise KnowledgeError(f"Duplicate skill id: {skill_id}")
        skill_ids.add(skill_id)
        _text(skill["display_name"], "skill.display_name", nullable=True)
        _text(skill["range_note"], "skill.range_note", nullable=True)
        if skill["kind"] not in ("active", "passive", "buff", "toggle"):
            raise KnowledgeError("skill.kind must be active, passive, buff, or toggle")
        binding = skill["keybinding"]
        if binding is not None and (not isinstance(binding, str) or binding not in keybindings):
            raise KnowledgeError("skill.keybinding must reference a known keybinding or be null")
        if skill["kind"] == "passive" and binding is not None:
            raise KnowledgeError("Passive skills cannot have an action keybinding")
        if skill["unlocked"] is not None and not isinstance(skill["unlocked"], bool):
            raise KnowledgeError("skill.unlocked must be true, false, or null")
        for name in ("cooldown_ms", "mp_cost"):
            _integer(skill[name], f"skill.{name}", nullable=True)
        skills.append(MappingProxyType(dict(skill)))

    budgets = _mapping(raw["budgets"], {"manager_chars", "worker_chars"}, "budgets")
    for name, value in budgets.items():
        _integer(value, f"budgets.{name}", minimum=1, maximum=64_000)
    rules = _strings(raw["worker_rules"], "worker_rules", minimum=1, maximum=8)

    if not isinstance(raw["sources"], list) or not 1 <= len(raw["sources"]) <= 16:
        raise KnowledgeError("sources must contain 1 to 16 references")
    sources: list[Mapping[str, str]] = []
    source_ids: set[str] = set()
    for item in raw["sources"]:
        source = _mapping(item, {"id", "title", "url", "checked_on"}, "source")
        for name in source:
            _text(source[name], f"source.{name}")
        if source["id"] in source_ids:
            raise KnowledgeError(f"Duplicate source id: {source['id']}")
        source_ids.add(source["id"])
        parsed = urlsplit(source["url"])
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
            raise KnowledgeError("source.url must be an HTTPS URL without credentials")
        try:
            date.fromisoformat(source["checked_on"])
        except ValueError as exc:
            raise KnowledgeError("source.checked_on must be an ISO calendar date") from exc
        sources.append(MappingProxyType(dict(source)))

    if not isinstance(raw["documents"], list) or not 1 <= len(raw["documents"]) <= 16:
        raise KnowledgeError("documents must contain 1 to 16 entries")
    documents: list[KnowledgeDocument] = []
    document_ids: set[str] = set()
    document_paths: set[Path] = set()
    digest_files: list[tuple[str, str]] = [("profile.yaml", profile_text)]
    preset_id = None
    if key_preset is not None:
        # Replace the complete layout. A different preset must never inherit old keys.
        preset_text = _read_text(Path(key_preset))
        preset_id, keybindings, evidence = _parse_key_preset(preset_text, raw["game_id"])
        if evidence:
            for index, slot in enumerate(skills):
                if slot["id"] == slot["keybinding"] == "primary_skill" and slot["kind"] == "active":
                    skills[index] = MappingProxyType(dict(
                        slot, display_name=evidence["display_name"], mp_cost=evidence["mp_cost"],
                        range_note=evidence["range_note"], unlocked=True, source=evidence["source"]))
                    break
            else:
                raise KnowledgeError("Missing active primary_skill slot")
        digest_files.append(("key_preset.yaml", preset_text))
    for item in raw["documents"]:
        document = _mapping(item, {"id", "path", "roles", "scene_id", "source_ids"}, "document")
        _text(document["id"], "document.id", limit=100)
        if document["id"] in document_ids:
            raise KnowledgeError(f"Duplicate document id: {document['id']}")
        document_ids.add(document["id"])
        roles = _strings(document["roles"], "document.roles", minimum=1, maximum=2)
        if set(roles) - {"manager", "worker"}:
            raise KnowledgeError("document.roles must contain manager or worker")
        _text(document["scene_id"], "document.scene_id", nullable=True, limit=100)
        if document["scene_id"] not in (None, scene["scene_id"]):
            raise KnowledgeError("A scene document must match the package's single scene")
        references = _strings(document["source_ids"], "document.source_ids")
        if set(references) - source_ids:
            raise KnowledgeError("document.source_ids references an unknown source")
        relative, resolved = _document_path(profile_path.parent, document["path"])
        if resolved in document_paths:
            raise KnowledgeError("Duplicate document path")
        document_paths.add(resolved)
        content = _read_text(resolved)
        if not content.strip():
            raise KnowledgeError(f"Knowledge document is empty: {relative}")
        digest_files.append((relative, content))
        documents.append(KnowledgeDocument(document["id"], relative, roles, document["scene_id"], references, content))

    unresolved = [f"character.{name}" for name, value in character.items() if value is None]
    unresolved += [f"scene.{name}" for name, value in scene.items() if value is None]
    unresolved += [f"keybindings.{name}" for name, value in keybindings.items() if value is None]
    for skill in skills:
        unresolved += [f"skills.{skill['id']}.{name}" for name, value in skill.items()
                       if value is None and not (name == "keybinding" and skill["kind"] == "passive")]
    digest = hashlib.sha256(json.dumps(digest_files, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()
    return GameKnowledge(
        game_id=raw["game_id"], version=raw["version"], language=raw["language"], content_sha256=digest,
        character=MappingProxyType(dict(character)), scene=MappingProxyType(scene),
        keybindings=MappingProxyType(dict(keybindings)), skills=tuple(skills), documents=tuple(documents),
        sources=tuple(sources), worker_rules=rules, budgets=MappingProxyType(dict(budgets)),
        unresolved_fields=tuple(unresolved), key_preset=preset_id,
    )
