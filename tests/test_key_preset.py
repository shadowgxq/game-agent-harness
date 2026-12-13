"""Offline key layouts are versioned knowledge, never a source of candidate actions."""
import json
from pathlib import Path

import pytest
import yaml

from game_agent_harness.cli import main
from game_agent_harness.context_builder import ContextBuilder
from game_agent_harness.contracts import CandidateOption
from game_agent_harness.dataset import serialize_choice_input
from game_agent_harness.knowledge import KnowledgeError, load_game_knowledge
from game_agent_harness.perception import load_scene_spec_yaml


ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "games/maplestory_n/profile.yaml"
SCENE = ROOT / "configs/scenes/maplestory_n_image.yaml"


def make_preset(path, **changes):
    layout = {
        "game_id": "maplestory_n", "preset_id": "test_layout",
        "keybindings": dict(move_left=None, move_right=None, jump="Space",
                            basic_attack=None, primary_skill=None),
        "shortcuts": {"inventory": "i"},
    }
    layout.update(changes)
    path.write_text(yaml.safe_dump(layout), encoding="utf-8")
    return layout


def test_new_analysis_reloads_only_the_current_preset(tmp_path, capsys):
    path = tmp_path / "current.yaml"
    layout = make_preset(path)
    first = load_game_knowledge(PROFILE, key_preset=path)
    assert first.keybindings["jump"] == "space"
    assert first.keybindings["move_left"] is None
    assert "keybindings.jump" not in first.unresolved_fields
    assert "keybindings.jump" in load_game_knowledge(PROFILE).unresolved_fields
    assert '"inventory":"i"' in ContextBuilder(first).build("manager").text
    cmd = ["knowledge", "preview", "--role", "worker", "--candidate-skill", "jump_short",
           "--game-profile", str(PROFILE), "--key-preset", str(path)]
    assert main(cmd) == 0
    preview = json.loads(capsys.readouterr().out)
    assert '"jump":"space"' in preview["text"] and "inventory" not in preview["text"]
    assert preview["metadata"]["key_preset"] == "test_layout"
    layout["keybindings"]["jump"] = "v"
    make_preset(path, **layout)
    assert main(cmd) == 0
    changed = json.loads(capsys.readouterr().out)
    assert '"jump":"v"' in changed["text"] and "space" not in changed["text"]
    assert changed["metadata"]["content_sha256"] != first.content_sha256
    assert first.keybindings["jump"] == "space"
    assert main(cmd + ["--knowledge-sha256", first.content_sha256]) == 2
    assert "SHA256 mismatch" in capsys.readouterr().err
    assert main(["run", "--key-preset", str(path)]) == 2
    assert "requires --game-profile" in capsys.readouterr().err


@pytest.mark.parametrize("changes", [
    {"game_id": "other"}, {"shortcuts": {"jump": "v"}}, {"shortcuts": {"pickup": "SPACE"}},
    {"shortcuts": {"pickup": "ctrl+z"}}, {"keybindings": {"jump": "z"}},
])
def test_invalid_or_ambiguous_layout_is_rejected(tmp_path, changes):
    path = tmp_path / "current.yaml"
    make_preset(path, **changes)
    with pytest.raises(KnowledgeError):
        load_game_knowledge(PROFILE, key_preset=path)


def test_semantic_scene_uses_preset_without_rewriting_snapshot(tmp_path):
    path = tmp_path / "current.yaml"
    layout = make_preset(path)
    layout["keybindings"]["jump"] = "v"
    make_preset(path, **layout)
    builder = ContextBuilder(load_game_knowledge(PROFILE, key_preset=path))
    scene = load_scene_spec_yaml(SCENE)
    options = scene.default_skills
    prompt = serialize_choice_input(goal="observe", candidate_set_id="offline",
                                    candidates=options, context_builder=builder)
    assert '"jump":"v"' in prompt and "inventory" not in prompt
    assert all("key" not in option.args for option in options)
    fixed = CandidateOption("a", "jump_short", {"key": "space"}, "fixture")
    with pytest.raises(KnowledgeError, match="conflicts"):
        serialize_choice_input(goal="observe", candidate_set_id="offline",
                               candidates=[fixed], context_builder=builder)
    assert fixed.args == {"key": "space"}
