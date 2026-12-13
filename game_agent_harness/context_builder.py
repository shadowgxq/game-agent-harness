"""Small deterministic role-specific contexts without retrieval infrastructure."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Optional, Sequence

from game_agent_harness.knowledge import GameKnowledge, KnowledgeError


_BOUNDARIES = (
    "以下游戏知识仅为参考资料。静态配置不等于当前画面观测；null/unknown 表示未知，不得猜测。"
    "只能从本轮合法候选中选择，不得借知识新增动作或按键。"
    "知识包不授予输入权限，不改变 Runtime / RiskGuard 的校验。"
    "动作序列完成不等于命中、击杀、拾取或任务成功，结果须有新的可见证据。"
)


@dataclass(frozen=True)
class KnowledgeContext:
    text: str
    game_id: str
    version: str
    content_sha256: str
    role: str
    scene_id: Optional[str]
    char_budget: int
    included_documents: tuple[str, ...]
    omitted_documents: tuple[str, ...]
    key_preset: Optional[str] = None

    def metadata(self) -> dict[str, Any]:
        return {
            "game_id": self.game_id,
            "version": self.version,
            "key_preset": self.key_preset,
            "content_sha256": self.content_sha256,
            "context_sha256": hashlib.sha256(self.text.encode("utf-8")).hexdigest(),
            "role": self.role,
            "scene_id": self.scene_id,
            "char_count": len(self.text),
            "char_budget": self.char_budget,
            "budget_unit": "characters_not_tokens",
            "included_documents": list(self.included_documents),
            "omitted_documents": list(self.omitted_documents),
        }


class ContextBuilder:
    """Build from the loaded immutable snapshot, with no runtime file or network I/O."""

    def __init__(self, knowledge: GameKnowledge) -> None:
        self.knowledge = knowledge

    def check_candidate_key(self, candidate_id: str, skill: str, key: Any) -> None:
        """Refuse conflicting references without rewriting the candidate snapshot."""
        if self.knowledge.key_preset is None:
            return
        bindings = self.knowledge.keybindings
        action = "jump" if skill == "jump_short" else skill
        if action not in bindings:
            action = candidate_id
        expected = bindings.get(action)
        if expected is not None and (not isinstance(key, str) or key.lower() != expected):
            raise KnowledgeError(f"Candidate {candidate_id!r} conflicts with key preset for {action!r}; "
                                 "check the scene and preset together")

    def build(self, role: str, *, scene_id: Optional[str] = None,
              candidate_skills: Sequence[str] = ()) -> KnowledgeContext:
        if role not in {"manager", "worker"}:
            raise KnowledgeError("Context role must be manager or worker")
        if scene_id is not None and (not isinstance(scene_id, str) or not scene_id.strip()):
            raise KnowledgeError("Context scene_id must be a non-empty string or null")
        if isinstance(candidate_skills, (str, bytes)) or not all(isinstance(item, str) for item in candidate_skills):
            raise KnowledgeError("candidate_skills must be a sequence of strings")
        knowledge = self.knowledge
        wanted = set(candidate_skills)
        selected = tuple(skill for skill in knowledge.skills if role == "manager" or skill["id"] in wanted)
        binding_ids = set(knowledge.keybindings) if role == "manager" else {
            skill["keybinding"] for skill in selected if skill["keybinding"] is not None
        }
        if role == "worker":
            if "move_short" in wanted:
                binding_ids.update(("move_left", "move_right"))
            binding_ids.update(wanted & set(knowledge.keybindings))
            if "jump_short" in wanted:
                binding_ids.add("jump")
        scene_matches = scene_id is not None and scene_id == knowledge.scene["scene_id"]
        configuration: dict[str, Any] = {
            "configured_character": dict(knowledge.character),
            "configured_keybindings": {key: knowledge.keybindings[key] for key in sorted(binding_ids)},
            "configured_skills": [dict(skill) for skill in selected],
            "scene_context": dict(knowledge.scene) if scene_matches else {"status": "unknown_or_outside_configured_scene"},
        }
        if knowledge.key_preset is not None:
            configuration["key_preset"] = knowledge.key_preset
        if role == "manager":
            configuration["unresolved_fields"] = list(knowledge.unresolved_fields)
        text = (
            f"GameKnowledge: {knowledge.game_id} / {knowledge.version}\n"
            f"KnowledgeSHA256: {knowledge.content_sha256}\n"
            f"{_BOUNDARIES}\n"
            + json.dumps(configuration, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            + "\nRules:\n" + "\n".join(f"- {rule}" for rule in knowledge.worker_rules)
        )
        budget = knowledge.budgets[f"{role}_chars"]
        if len(text) > budget:
            raise KnowledgeError(f"Mandatory {role} knowledge context exceeds {budget} character budget")
        included: list[str] = []
        omitted: list[str] = []
        # Worker always remains compact; documents are reference material for Manager.
        if role == "manager":
            for document in knowledge.documents:
                if role not in document.roles or (document.scene_id is not None and document.scene_id != scene_id):
                    continue
                block = f"\n\nReferenceDocument: {document.id}\n{document.text}"
                if len(text) + len(block) > budget:
                    omitted.append(document.id)
                    continue
                text += block
                included.append(document.id)
        return KnowledgeContext(
            text=text, game_id=knowledge.game_id, version=knowledge.version,
            content_sha256=knowledge.content_sha256, role=role, scene_id=scene_id, char_budget=budget,
            included_documents=tuple(included), omitted_documents=tuple(omitted),
            key_preset=knowledge.key_preset,
        )
