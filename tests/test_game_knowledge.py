"""Knowledge provenance, isolation, unknown-state and bounded-context regressions."""

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from game_agent_harness.context_builder import ContextBuilder
from game_agent_harness.knowledge import KnowledgeError, load_game_knowledge


PACK = Path(__file__).resolve().parents[1] / "games" / "maplestory_n"


@pytest.fixture
def package(tmp_path):
    """Clearly synthetic document contents; never game screenshots or training data."""
    profile = tmp_path / "profile.yaml"
    profile.write_text((PACK / "profile.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    for filename in ("WORLD.md", "CONTROLS.md", "UI_GUIDE.md", "CHARACTER.md", "SCENE.md"):
        (tmp_path / filename).write_text(f"# Synthetic {filename}\nfixture-only reference", encoding="utf-8")
    return profile


def change_profile(profile, edit):
    raw = yaml.safe_load(profile.read_text(encoding="utf-8"))
    edit(raw)
    profile.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")


def test_shipped_package_loads_and_admits_missing_calibration():
    knowledge = load_game_knowledge(PACK / "profile.yaml", expected_game_id="maplestory_n")
    report = knowledge.summary()
    assert report["status"] == "ok"
    assert report["calibration_status"] == "incomplete"
    assert report["gameplay_validation"] == "not_assessed"
    assert "character.class_name" in knowledge.unresolved_fields
    assert "scene.map_name" in knowledge.unresolved_fields
    assert "keybindings.jump" in knowledge.unresolved_fields
    assert knowledge.keybindings["jump"] is None
    assert all(skill["unlocked"] is None for skill in knowledge.skills)


def test_load_relative_to_profile_without_changing_cwd(package, monkeypatch, tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert load_game_knowledge(package).documents[0].text.startswith("# Synthetic")


@pytest.mark.parametrize("document_path", ["../outside.md", "/tmp/outside.md", "C:\\outside.md", "https://example.com/file.md"])
def test_document_path_cannot_escape_package(package, document_path):
    change_profile(package, lambda raw: raw["documents"][0].update(path=document_path))
    with pytest.raises(KnowledgeError, match="relative Markdown"):
        load_game_knowledge(package)


def test_symlink_cannot_escape_package(package, tmp_path):
    outside = tmp_path.parent / f"{tmp_path.name}-outside.md"
    outside.write_text("external private text", encoding="utf-8")
    try:
        (tmp_path / "link.md").symlink_to(outside)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows account lacks permission to create symlinks")
        raise
    change_profile(package, lambda raw: raw["documents"][0].update(path="link.md"))
    with pytest.raises(KnowledgeError, match="escapes"):
        load_game_knowledge(package)


def test_rejects_game_mismatch_before_context_use(package):
    with pytest.raises(KnowledgeError, match="game_id"):
        load_game_knowledge(package, expected_game_id="ori2")


@pytest.mark.parametrize("edit,match", [
    (lambda raw: raw.update(world_state={"hp": 100}), "unknown fields"),
    (lambda raw: raw["character"].update(class_name=123), "class_name"),
    (lambda raw: raw["documents"].append(dict(raw["documents"][0])), "Duplicate document id"),
    (lambda raw: raw["skills"].append(dict(raw["skills"][0])), "Duplicate skill id"),
    (lambda raw: raw["documents"][0].update(source_ids=["missing"]), "unknown source"),
    (lambda raw: raw["documents"][0].update(scene_id="unrelated_map"), "single scene"),
    (lambda raw: raw["skills"][0].update(kind="passive"), "Passive skills"),
    (lambda raw: raw["skills"][0].update(unlocked="true"), "unlocked"),
    (lambda raw: raw["budgets"].update(worker_chars=True), "integer"),
])
def test_invalid_profiles_fail_explicitly(package, edit, match):
    change_profile(package, edit)
    with pytest.raises(KnowledgeError, match=match):
        load_game_knowledge(package)


def test_duplicate_yaml_keys_are_not_silently_overwritten(package):
    with package.open("a", encoding="utf-8") as file:
        file.write("\ngame_id: another_game\n")
    with pytest.raises(KnowledgeError, match="Duplicate knowledge YAML key"):
        load_game_knowledge(package)


def test_missing_document_and_bad_yaml_fail_with_domain_error(package):
    (package.parent / "WORLD.md").unlink()
    with pytest.raises(KnowledgeError, match="Cannot read"):
        load_game_knowledge(package)
    package.write_text("invalid: [", encoding="utf-8")
    with pytest.raises(KnowledgeError, match="Invalid knowledge profile YAML"):
        load_game_knowledge(package)


def test_scene_document_and_map_facts_are_only_loaded_for_matching_scene(package):
    change_profile(package, lambda raw: raw["scene"].update(map_name="Fixture Map", monster_names=["Fixture Mob"]))
    builder = ContextBuilder(load_game_knowledge(package))
    matching = builder.build("manager", scene_id="maplestory_n_generic")
    assert "scene" in matching.included_documents
    assert "Fixture Map" in matching.text
    for scene_id in (None, "different_map"):
        unrelated = builder.build("manager", scene_id=scene_id)
        assert "scene" not in unrelated.included_documents
        assert "Synthetic SCENE.md" not in unrelated.text
        assert "Fixture Map" not in unrelated.text
        assert "Fixture Mob" not in unrelated.text


def test_worker_gets_compact_candidate_specific_knowledge_and_preserves_unknown(package):
    builder = ContextBuilder(load_game_knowledge(package))
    context = builder.build("worker", scene_id="maplestory_n_generic", candidate_skills=("jump", "jump_short"))
    assert context.included_documents == ()
    assert "Synthetic" not in context.text
    assert '"jump":null' in context.text
    assert "primary_skill" not in context.text
    assert "静态配置不等于当前画面观测" in context.text
    assert "只能从本轮合法候选中选择" in context.text
    assert "动作序列完成不等于" in context.text
    assert context.metadata()["char_count"] <= context.metadata()["char_budget"]
    attack = builder.build("worker", candidate_skills=("basic_attack", "primary_skill"))
    assert '"unlocked":null' in attack.text
    assert '"cooldown_ms":null' in attack.text
    assert '"primary_skill":null' in attack.text


def test_budget_omits_whole_documents_and_never_slices_mandatory_knowledge(package):
    knowledge = load_game_knowledge(package)
    full = ContextBuilder(knowledge).build("manager")
    first_doc_start = full.text.index("\n\nReferenceDocument:")
    limits = dict(knowledge.budgets, manager_chars=first_doc_start + 1)
    small = ContextBuilder(replace(knowledge, budgets=limits)).build("manager")
    assert small.included_documents == ()
    assert set(small.omitted_documents) == {"world", "controls", "ui", "character"}
    assert "动作序列完成不等于" in small.text
    assert len(small.text) <= limits["manager_chars"]
    with pytest.raises(KnowledgeError, match="Mandatory worker"):
        ContextBuilder(replace(knowledge, budgets={"manager_chars": 12000, "worker_chars": 50})).build("worker")


def test_hash_tracks_documents_and_profile_and_session_snapshot_is_fixed(package):
    knowledge = load_game_knowledge(package)
    builder = ContextBuilder(knowledge)
    before = builder.build("manager")
    (package.parent / "WORLD.md").write_text("# Revised fixture", encoding="utf-8")
    assert builder.build("manager").text == before.text
    reloaded = load_game_knowledge(package)
    assert reloaded.content_sha256 != knowledge.content_sha256
    assert "# Revised fixture" in ContextBuilder(reloaded).build("manager").text
    change_profile(package, lambda raw: raw.update(version="0.1.1"))
    assert load_game_knowledge(package).content_sha256 != reloaded.content_sha256
    with pytest.raises(TypeError):
        knowledge.character["level"] = 100


def test_context_metadata_is_reproducible_and_role_specific(package):
    builder = ContextBuilder(load_game_knowledge(package))
    first = builder.build("worker", candidate_skills=("move_left", "move_short"))
    again = builder.build("worker", candidate_skills=("move_left", "move_short"))
    assert first.metadata() == again.metadata()
    assert first.metadata()["budget_unit"] == "characters_not_tokens"
    assert first.metadata()["content_sha256"] == builder.knowledge.content_sha256
    assert first.metadata()["context_sha256"] != builder.build("manager").metadata()["context_sha256"]
    with pytest.raises(KnowledgeError, match="role"):
        builder.build("executor")
