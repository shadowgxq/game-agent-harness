"""Manager and visual runtime contracts with fake roles and a monotonic test clock."""

import json
from threading import Event

import httpx
import pytest

from game_agent_harness.agent_context import aggregate
from game_agent_harness.coordinator import Halt
from game_agent_harness.manager import ManagerError, ManagerUnavailable, send
from game_agent_harness.maple_progress import action_outcome
from tests.test_agent import Roles, agent_env as agent_env, manager, plan, ready


TRAINING = {"operation_planning": "qwen"}


def stage(**kwargs):
    proposal = plan(**kwargs)
    del proposal["actions"]
    return proposal


def observed():
    return dict(minimap_xy=[90, 40], level_estimate="93", visible_slots=["primary_skill"],
                visual=dict(risk="clear", player="center", footing="standing"),
                available_actions=["move_left", "move_right"])


@pytest.mark.parametrize("status,retryable", [(401, False), (403, False), (429, True), (503, True)])
def test_only_transient_http_errors_allow_recovery(monkeypatch, status, retryable):
    def reject(self, url, **kwargs):
        return httpx.Response(status, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx.Client, "post", reject)
    with pytest.raises(ManagerError) as caught:
        send("https://example.invalid/responses", {}, {}, 1)
    assert isinstance(caught.value, ManagerUnavailable) == retryable


def test_local_goal_outlives_cloud_ttl_but_pause_and_resumption_expire(env):
    profile, clock, store = env
    m = manager(env, None)
    m.start("scene", {}, TRAINING)
    ticket = m.ticket()
    clock.advance(180_000)
    assert m.poll({}) and m.permits(ticket, 1000)
    assert m.close("pause", released=True, pause=True) == "paused"
    assert not m.permits(ticket)
    assert store.latest_paused(profile.identity) == m.task
    m = manager(env, None, resume=True)
    m.start("scene", {}, TRAINING)
    clock.advance(180_000)
    assert m.poll({})
    m.close("pause", released=True, pause=True)
    clock.advance(121_000)
    assert store.latest_paused(profile.identity) is None
    m = manager(env, None, resume=True)
    with pytest.raises(Halt, match="offline_plan_expired"):
        m.start("scene", {}, TRAINING)
    m.close("stop", released=True)


def test_pending_cloud_renewal_does_not_extend_input_permission(env):
    _, clock, _ = env
    m = manager(env, Roles(stage(), stage()))
    m.start("scene", {}, TRAINING)
    ready(m)
    ticket = m.ticket()
    clock.advance(91_000)
    assert m.poll({}) and m.pending and m.permits(ticket, 100)
    clock.advance(29_000)
    assert not m.permits(ticket)
    m.close("stop", released=False)


def test_legacy_discard_causes_exclude_administrative_events_and_unknown_latency():
    result = aggregate([
        dict(kind="discard", choice_id="private", cause="target_changed"),
        dict(kind="discard", cause="changed_before_input"),
        dict(kind="discard", cause="critical_evidence_changed", role="luna"),
        dict(kind="discard", cause="superseded_periodic"),
    ])
    assert result["discarded"] == dict(count=2, actions={}, causes={"target_changed": 1, "changed_before_input": 1})
    assert not result["actions"] and not result["evidence"]


def test_luna_reads_discarded_decisions_once_and_separately_from_unverified_inputs(env):
    roles = Roles(stage(), stage(), stage())
    m = manager(env, roles)
    m.start("scene", {}, TRAINING)
    ready(m)
    m.discard("target_changed", action="attack_right", decision_age_ms=500, anchor_tags="private")
    m.log("discard", dict(cause="stale_research"))
    m.discard("player_changed", action="attack_right", decision_age_ms=900, frame="private")
    before = dict(visual=dict(target="right", layer="same", private="private"))
    after = dict(visual=dict(target_bar="unknown"))
    outcome = action_outcome("attack_right", None, None, before, after)
    m.record(dict(outcome, action="attack_right", accepted=True, before=before, after=after, frame="private"))
    m.request_review("no_progress", "frame", {})
    ready(m)
    delta = roles.calls[-1][1]["delta"]
    assert delta["discarded"] == dict(count=2, actions={"attack_right": 2},
                                     causes={"target_changed": 1, "player_changed": 1},
                                     decision_age_ms=dict(samples=2, mean=700, maximum=900))
    assert delta["actions"]["attack_right"]["attempts"] == 1
    assert delta["actions"]["attack_right"]["unverified"] == {"target_bar_unverified": 1}
    assert delta["evidence"][0]["before_visual"]["target"] == "right"
    assert "private" not in json.dumps(delta)
    m.request_review("worker_review", "other", {})
    ready(m)
    assert "discarded" not in roles.calls[-1][1]["delta"]
    m.close("stop", released=True)
    assert roles.calls[-1][1]["outcome"]["discarded"] == delta["discarded"]


@pytest.mark.parametrize("case", ["transport", "timeout", "pause", "invalid", "position_changed"])
def test_cloud_recovery_keeps_existing_plan_and_only_for_transient_outage(env, case):
    _, clock, store = env
    release = Event()

    class Client(Roles):
        def plan(self, role, request):
            if role == "sol":
                return stage()
            if case == "pause":
                return stage(decision="pause")
            if case == "invalid":
                raise ManagerError("bad schema")
            if case == "timeout":
                release.wait(5)
            raise ManagerUnavailable("unreachable")

    m = manager(env, Client())
    try:
        m.start("scene", {}, TRAINING)
        original = ready(m)
        stamp = m.ticket()
        m.request_review("no_progress", "frame", observed(), allow_recovery=True)
        assert not m.permits(stamp)
        if case == "timeout":
            clock.advance(m.settings["deadline_ms"])
        else:
            m.pending[0].exception(timeout=2)
        if case in ("invalid", "pause", "position_changed"):
            state = observed()
            if case == "position_changed":
                state["minimap_xy"] = [110, 40]
            with pytest.raises(Halt if case == "pause" else ManagerError):
                m.poll(state)
            assert not store.since(m.task, kind="local_recovery")
            return
        assert m.poll(observed()) is None
        assert m.poll(observed()) == original and m.permits(m.ticket()) and not m.permits(stamp)
        assert len(store.since(m.task, kind="local_recovery")) == 1
        assert not m.permits(m.ticket(), m.RECOVERY_MS)
        clock.advance(m.RECOVERY_MS)
        with pytest.raises(Halt, match="local_recovery_expired"):
            m.poll(observed())
        assert not m.permits(m.ticket())
    finally:
        release.set()
        m.close("stop", released=False)


@pytest.mark.parametrize("bad", [dict(minimap_xy=None), dict(available_actions=[]),
                                  dict(visual=dict(risk="warning", player="center", footing="standing"))])
def test_missing_or_risky_visual_evidence_cannot_authorize_recovery(env, bad):
    m = manager(env, None)
    m.start("scene", {}, TRAINING)
    with pytest.raises(Halt, match="manager_required_offline"):
        m.request_review("no_progress", "frame", observed() | bad, allow_recovery=True)
    assert not m.permits(m.ticket())
    m.close("stop", released=True)


def test_review_alone_does_not_allow_recovery(env):
    m = manager(env, None)
    m.start("scene", {}, TRAINING)
    with pytest.raises(Halt, match="manager_required_offline"):
        m.request_review("no_progress", "frame", observed())
    assert not m.permits(m.ticket())
    m.close("stop", released=True)


def test_one_verified_local_recovery_cannot_repeat(env):
    m = manager(env, None)
    m.start("scene", {}, TRAINING)
    m.request_review("no_progress", "frame", observed(), allow_recovery=True)
    assert m.permits(m.ticket())
    m.record(dict(action="move_left", accepted=True, confirmed=True, before={}, after={},
                  effect="progress_left", frame="other"))
    assert m.poll(observed())
    with pytest.raises(Halt, match="manager_required_offline"):
        m.request_review("no_progress", "later", observed(), allow_recovery=True)
    m.close("stop", released=True)


def test_mixed_attacks_do_not_exclude_last_unconfirmed_action(env):
    m = manager(env, None)
    p = m.track_training(dict(no_progress_skills=3, max_failed_reviews=2))
    m.start("scene", observed(), TRAINING)
    for name in ("attack_left", "attack_right", "attack_left"):
        m.record(dict(action=name, accepted=True, confirmed=False, before=observed(), after=observed(),
                      effect="unknown", frame="same"))
    assert p.review_due() and m.recovery_exclusion("no_progress") is None
    m.close("stop", released=True)


def test_continuous_local_review_reselects_without_claiming_hits(env):
    m = manager(env, None)
    m.track_training(dict(no_progress_skills=3, max_failed_reviews=2))
    m.start("scene", {}, TRAINING)
    before = dict(observed(), exp_total=12000, exp_bp=1800)
    after = dict(before, exp_total=12080, exp_bp=1812)
    m.request_review("no_progress", "frame", before, allow_recovery=True)
    m.record(dict(action="move_left", accepted=True, confirmed=False, before=before, after=after,
                  effect="unknown", frame="other"))
    assert not m.last_action["confirmed"]
    m.request_review("no_progress", "later", after, allow_recovery=True)
    assert m.recovery_actions == {"move_right"}
    m.record(dict(action="move_right", accepted=True, confirmed=True, before=after, after=after,
                  effect="progress_right", frame="new"))
    m.request_review("no_progress", "again", after, allow_recovery=True)
    assert m.permits(m.ticket()) and m.recovery_until is None
    m.close("stop", released=True)


def test_live_cloud_retry_is_bound_to_original_plan_instead_of_five_seconds(env):
    _, clock, _ = env

    class Client(Roles):
        def plan(self, role, request):
            if role == "sol":
                return stage()
            raise ManagerUnavailable("unreachable")

    m = manager(env, Client())
    m.track_training(dict(no_progress_skills=3, max_failed_reviews=2))
    try:
        m.start("scene", {}, TRAINING)
        original = ready(m)
        expires = m.expires
        for i in range(2):
            ticket = m.ticket()
            m.request_review("no_progress", str(i), observed(), allow_recovery=True)
            m.pending[0].exception(timeout=2)
            assert m.poll(observed()) is None
            clock.advance(6000)
            assert m.poll(observed()) == original
            assert m.permits(m.ticket()) and not m.permits(ticket)
            assert m.expires == expires
            m.record(dict(action=("move_left", "move_right")[i], accepted=True, confirmed=False,
                          before=observed(), after=observed(), effect="unknown", frame=str(i)))
        clock.advance(120000)
        assert not m.permits(m.ticket())
    finally:
        m.close("stop", released=True)
