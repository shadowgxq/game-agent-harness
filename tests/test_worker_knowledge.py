"""Knowledge remains separate from observations and identical across SFT and inference."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import shutil

import pytest

from game_agent_harness.config import load_dataset_config
from game_agent_harness.context_builder import ContextBuilder
from game_agent_harness.contracts import CandidateOption, CandidateSnapshot, Observation, Plan
from game_agent_harness.dataset import (
    DatasetValidationError,
    freeze_dataset_bundle,
    serialize_choice_input,
    serialize_skill_choice_prompt,
    sha256_file,
    to_vision_sft_record,
)
from game_agent_harness.knowledge import load_game_knowledge
from game_agent_harness.training import build_training_run_manifest, load_frozen_split_sft_records
from game_agent_harness.worker import LlamaCppWorkerClient, WorkerError, serialize_runtime_choice_prompt
from tests.test_dataset_and_evals import _build_fixture_samples


REPO_ROOT = Path(__file__).resolve().parent.parent
GAME_PROFILE = REPO_ROOT / "games" / "maplestory_n" / "profile.yaml"


def _builder(profile=GAME_PROFILE):
    return ContextBuilder(load_game_knowledge(profile, expected_game_id="maplestory_n"))


def _fixture(tmp_path):
    sample = replace(
        _build_fixture_samples(tmp_path)[0],
        goal="合成离线测试：判断当前应攻击还是等待",
        scene_id="maplestory_n_generic",
        unknown_fields=("mp_ratio", "monster_distance"),
        visible_state={"hp_ratio": 0.4},
        candidates=(
            CandidateOption("attack", "basic_attack", {}, "已审核的合成攻击候选"),
            CandidateOption("wait", "wait_and_observe", {}, "等待可靠画面"),
        ),
        label={"choice": "wait"},
    )
    observation = Observation(
        "obs_test", sample.session_id, sample.captured_mono_ms, sample.frame_ref,
        scene_id=sample.scene_id, player_state=sample.visible_state,
        unknown_fields=sample.unknown_fields,
    )
    plan = Plan("plan_test", sample.session_id, 1, 1, sample.goal, 1000, 30_000)
    snapshot = CandidateSnapshot(
        sample.candidate_set_id, sample.session_id, 1, observation.observation_id,
        sample.captured_mono_ms, sample.candidates,
    )
    return sample, observation, plan, snapshot


def test_optional_knowledge_preserves_legacy_prompt_and_record(tmp_path):
    sample, observation, plan, snapshot = _fixture(tmp_path)
    prompt = serialize_runtime_choice_prompt(plan=plan, observation=observation, snapshot=snapshot)
    assert prompt == serialize_skill_choice_prompt(sample)
    assert prompt.startswith("Goal: ")
    assert "GameKnowledge" not in prompt
    assert prompt.endswith('Respond with strict JSON only: {"choice":"<candidate_id>"}')
    assert "game_knowledge" not in to_vision_sft_record(sample, root_dir=tmp_path)


def test_sft_and_runtime_share_static_knowledge_and_predecision_prompt(tmp_path):
    sample, observation, plan, snapshot = _fixture(tmp_path)
    builder = _builder()
    runtime_prompt = serialize_runtime_choice_prompt(
        plan=plan, observation=observation, snapshot=snapshot, context_builder=builder,
    )
    record = to_vision_sft_record(sample, root_dir=tmp_path, context_builder=builder)
    assert runtime_prompt == record["messages"][0]["content"][1]["text"]
    assert "GameKnowledge (static reference, not current visual state):" in runtime_prompt
    assert 'VisibleState: {"hp_ratio": 0.4}' in runtime_prompt
    assert "UnknownFields: mp_ratio, monster_distance" in runtime_prompt
    assert record["messages"][1]["content"][0]["text"] == '{"choice":"wait"}'
    assert record["game_knowledge"]["content_sha256"] == builder.knowledge.content_sha256
    # Static data is not silently inserted into the observable state or the canonical sample.
    assert observation.player_state == {"hp_ratio": 0.4}
    assert "game_knowledge" not in sample.to_dict()


def test_worker_sends_knowledge_keeps_choices_strict_and_audits_only_metadata(tmp_path):
    sample, observation, plan, snapshot = _fixture(tmp_path)
    builder = _builder()
    captured = []

    def transport(_url, _headers, payload, _timeout):
        captured.append(payload)
        return {"choices": [{"finish_reason": "stop", "message": {"content": '{"choice":"wait"}'}}]}

    worker = LlamaCppWorkerClient(
        frame_root=tmp_path, context_builder=builder, transport=transport,
    )
    choice = worker.select_choice(
        observation=observation, plan=plan, snapshot=snapshot, now_mono_ms=1000,
    )
    assert choice.choice == "wait"
    schema = captured[0]["response_format"]["json_schema"]["schema"]
    assert schema["additionalProperties"] is False
    assert schema["properties"]["choice"]["enum"] == ["attack", "wait"]
    prompt = captured[0]["messages"][0]["content"][1]["text"]
    assert prompt == serialize_skill_choice_prompt(sample, context_builder=builder)
    audit = worker.audit_log[-1]
    assert audit["game_knowledge"]["content_sha256"] == builder.knowledge.content_sha256
    assert audit["game_knowledge"]["role"] == "worker"
    assert "base64" not in json.dumps(audit)
    assert "GameKnowledge (static reference" not in json.dumps(audit)


def test_worker_rejects_invented_candidate_with_knowledge_enabled(tmp_path):
    _sample, observation, plan, snapshot = _fixture(tmp_path)
    worker = LlamaCppWorkerClient(
        frame_root=tmp_path, context_builder=_builder(),
        transport=lambda *_: {"choices": [{"finish_reason": "stop", "message": {"content": '{"choice":"primary_skill"}'}}]},
    )
    with pytest.raises(WorkerError, match="not in snapshot"):
        worker.select_choice(observation=observation, plan=plan, snapshot=snapshot, now_mono_ms=1000)


def test_knowledge_does_not_allow_postdecision_state(tmp_path):
    sample, _observation, _plan, _snapshot = _fixture(tmp_path)
    with pytest.raises(DatasetValidationError):
        serialize_choice_input(
            goal=sample.goal, candidate_set_id=sample.candidate_set_id, candidates=sample.candidates,
            visible_state={"future_frame_ref": "after.png"}, context_builder=_builder(),
        )


def test_exports_and_training_plan_record_knowledge_without_mutating_frozen_bundle(tmp_path):
    raw_root, frozen = tmp_path / "raw", tmp_path / "frozen"
    samples = [replace(s, scene_id="maplestory_n_generic") for s in _build_fixture_samples(raw_root)]
    freeze_dataset_bundle(samples, root_dir=raw_root, output_dir=frozen, seed=37)
    before = {p.relative_to(frozen).as_posix(): sha256_file(p) for p in frozen.rglob("*") if p.is_file()}
    builder = _builder()
    records, manifest = load_frozen_split_sft_records(
        frozen, split_name="train", context_builder=builder,
    )
    plan = build_training_run_manifest(
        load_dataset_config(REPO_ROOT / "configs" / "dataset_500.yaml"),
        curated_dir=frozen, context_builder=builder,
    )
    assert records
    assert manifest["game_knowledge"]["content_sha256"] == builder.knowledge.content_sha256
    assert plan["game_knowledge"] == manifest["game_knowledge"]
    assert all(r["game_knowledge"]["content_sha256"] == builder.knowledge.content_sha256 for r in records)
    assert before == {p.relative_to(frozen).as_posix(): sha256_file(p) for p in frozen.rglob("*") if p.is_file()}
    assert "game_knowledge" not in json.loads((frozen / "manifest.json").read_text())
    _, no_knowledge_manifest = load_frozen_split_sft_records(frozen, split_name="train")
    assert "game_knowledge" not in no_knowledge_manifest


def test_export_metadata_tracks_updated_knowledge_version(tmp_path):
    sample, _observation, _plan, _snapshot = _fixture(tmp_path / "frames")
    pack = tmp_path / "knowledge"
    shutil.copytree(GAME_PROFILE.parent, pack)
    first = _builder(pack / "profile.yaml")
    original = to_vision_sft_record(sample, root_dir=tmp_path / "frames", context_builder=first)
    world = pack / "WORLD.md"
    world.write_text(world.read_text(encoding="utf-8") + "\n合成测试修订说明。\n", encoding="utf-8")
    second = _builder(pack / "profile.yaml")
    updated = to_vision_sft_record(sample, root_dir=tmp_path / "frames", context_builder=second)
    assert original["game_knowledge"]["content_sha256"] != updated["game_knowledge"]["content_sha256"]
    # Existing clients hold their original snapshot until explicitly reloaded.
    assert original == to_vision_sft_record(sample, root_dir=tmp_path / "frames", context_builder=first)
