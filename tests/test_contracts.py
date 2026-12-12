"""Unit tests for V3.0 domain contracts and skill_choice_v1 schema."""

from __future__ import annotations

import pytest

from game_agent_harness.contracts import (
    CandidateOption,
    CandidateSnapshot,
    Choice,
    ContractError,
    GuardState,
    LabelSource,
    Observation,
    Plan,
    ReleaseStatus,
    ReviewStatus,
    SkillChoiceSample,
    SkillResult,
    SkillStatus,
)


def _sample_options() -> tuple[CandidateOption, ...]:
    return (
        CandidateOption(
            id="a",
            skill="traverse_edge",
            args={"edge_id": "E01"},
            description="从 P0 到 P1；已验证 P1 可继续到 P2",
        ),
        CandidateOption(
            id="b",
            skill="traverse_edge",
            args={"edge_id": "E03"},
            description="从 P0 到 P3；已验证 P3 可继续到 P2，路线较长",
        ),
        CandidateOption(
            id="wait",
            skill="wait_and_observe",
            args={},
            description="松键并等待可靠新画面",
        ),
    )


def test_observation_enforces_pure_vision_and_age() -> None:
    obs = Observation(
        observation_id="obs_1",
        session_id="sess_1",
        captured_mono_ms=1000,
        frame_ref="frames/obs_1.png",
    )
    assert obs.age_ms(1080) == 80

    with pytest.raises(ContractError):
        obs.age_ms(999)

    with pytest.raises(ContractError):
        Observation(
            observation_id="obs_2",
            session_id="sess_1",
            captured_mono_ms=1000,
            frame_ref="frames/obs_2.png",
            source="process_memory",
        )


def test_candidate_snapshot_uniqueness_and_limit() -> None:
    snap = CandidateSnapshot(
        candidate_set_id="c001",
        session_id="sess_1",
        guard_epoch=1,
        observation_id="obs_1",
        created_mono_ms=1000,
        options=_sample_options(),
        max_candidate_options=8,
    )
    assert snap.resolve("a").skill == "traverse_edge"
    with pytest.raises(ContractError):
        snap.resolve("missing")

    # Duplicate ID rejected
    dup = _sample_options()[0]
    with pytest.raises(ContractError):
        CandidateSnapshot(
            candidate_set_id="c002",
            session_id="sess_1",
            guard_epoch=1,
            observation_id="obs_1",
            created_mono_ms=1000,
            options=(dup, dup),
        )

    # Exceeding max_candidate_options rejected
    with pytest.raises(ContractError):
        CandidateSnapshot(
            candidate_set_id="c003",
            session_id="sess_1",
            guard_epoch=1,
            observation_id="obs_1",
            created_mono_ms=1000,
            options=_sample_options(),
            max_candidate_options=2,
        )


def test_plan_choice_and_skill_result_contracts() -> None:
    plan = Plan(
        plan_id="p1",
        session_id="sess_1",
        plan_generation=1,
        guard_epoch=2,
        goal="到达 P2 平台",
        created_mono_ms=1000,
        expires_mono_ms=5000,
    )
    assert not plan.is_expired(5000)
    assert plan.is_expired(5001)

    choice = Choice(
        choice_id="ch1",
        session_id="sess_1",
        guard_epoch=2,
        plan_generation=1,
        candidate_set_id="c001",
        observation_id="obs_1",
        choice="a",
        created_mono_ms=1020,
        expires_mono_ms=1920,
    )
    assert not choice.is_expired(1920)
    assert choice.is_expired(1921)

    result = SkillResult(
        result_id="res1",
        session_id="sess_1",
        guard_epoch=2,
        plan_generation=1,
        candidate_set_id="c001",
        action_id="act1",
        skill="traverse_edge",
        status=SkillStatus.SUCCEEDED,
        started_mono_ms=1030,
        ended_mono_ms=1400,
        release_status=ReleaseStatus.API_ACCEPTED,
    )
    assert result.status == SkillStatus.SUCCEEDED
    assert GuardState.OBSERVE.value == "OBSERVE"


def test_skill_choice_v1_roundtrip_and_leakage_rejection() -> None:
    raw = {
        "schema_version": "skill_choice_v1",
        "id": "s0001",
        "session_id": "session_01",
        "episode_id": "episode_003",
        "frame_ref": "images/s0001.jpg",
        "captured_mono_ms": 121000,
        "goal": "到达 P2 平台并站稳",
        "candidate_set_id": "c0091",
        "candidates": [opt.to_dict() for opt in _sample_options()],
        "label": {"choice": "a"},
        "label_source": "human_review",
        "review_status": "approved",
    }
    sample = SkillChoiceSample.from_dict(raw)
    assert sample.choice == "a"
    assert sample.label_source == LabelSource.HUMAN_REVIEW
    assert sample.review_status == ReviewStatus.APPROVED
    assert sample.is_multichoice() is True
    assert sample.to_dict() == raw

    # Label not in candidates -> rejected
    bad_label = dict(raw, label={"choice": "z"})
    with pytest.raises(ContractError):
        SkillChoiceSample.from_dict(bad_label)

    # Future information field -> rejected
    leaked = dict(raw, future_frame_ref="images/s0002.jpg")
    with pytest.raises(ContractError):
        SkillChoiceSample.from_dict(leaked)

    # Candidate without description -> rejected
    no_desc = dict(
        raw,
        candidates=[
            {"id": "a", "skill": "traverse_edge", "args": {}, "description": "  "}
        ],
    )
    with pytest.raises(ContractError):
        SkillChoiceSample.from_dict(no_desc)
