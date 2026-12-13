"""Regression cases for the actual model payloads, with no network or OS input."""

import json
import threading

from game_agent_harness.agent_context import aggregate, milestones
from game_agent_harness.decision import compose
from tests.test_agent import NOTE, Roles, feedback, manager, plan, ready
from tests.test_agent import agent_env as agent_env


def action(effect, *, confirmed=False):
    return dict(
        action="move_left",
        accepted=True,
        confirmed=confirmed,
        effect=effect,
        before={"hp": 0.9, "mp": 0.7, "exp_bar": 20, "visible_slots": ["other"]},
        after={"hp": 0.8, "mp": 0.6, "exp_bar": 23, "visible_slots": []},
        frame="private-frame",
        revision=1,
    )


def test_worker_keeps_only_requested_fields_and_important_conflicts():
    stage = plan(state_fields=["mp"], constraint="绑定存在冲突")
    prior = action("unknown") | {"motion": {"terrain_dx": -5, "minimap_dx": None}}
    state = dict(
        mp=0.6,
        hp=0.8,
        exp_bar=23,
        level_estimate="42",
        tracker="unknown",
        signals=["targets=left"],
        visible_slots=["other"],
        unconfirmed=["primary_skill"],
        frame="private-frame",
    )
    text = compose(stage, state, {"move_left": "短移"}, prior, compact=True)
    context = json.loads(text.split("\n", 1)[1])
    assert context["当前"] == {"mp": 0.6, "绑定或槽位未确认": ["primary_skill"]}
    assert context["上次"]["变化"] == {"mp": [0.7, 0.6]}
    assert "位移证据" in context["上次"] and "绑定存在冲突" in text
    assert all(key not in text for key in ("private-frame", "level_estimate", "tracker", "targets", "other"))
    assert set(context["候选"]) == {"move_left", "wait", "request_review"}


def test_sequence_manual_keeps_feedback_and_limits_examples_to_local_training():
    stage = plan(operation_note="本机示范", state_fields=["hp"])
    options = {"jump_left": "左连跳", "jump_right": "右连跳"}
    last = action("unknown") | {"executed": ("jump_left", "jump_right")}
    for compact in (False, True):
        prompt = compose(stage, {}, options, last, compact=compact, sequence=True)
        assert "本机示范" in prompt and "jump_left=左连跳，jump_right=右连跳" in prompt
        assert "已执行顺序" in prompt and "wait" in prompt and "request_review" in prompt
        assert stage["interrupt"] in prompt and stage["constraint"] in prompt
        assert "private-frame" not in prompt and "primary_skill" not in prompt
    assert "本机示范" not in compose(stage, {}, options, last)


def test_repeated_actions_keep_factual_span_without_prescribing_a_choice(env):
    stage = plan(state_fields=["mp", "exp_bar"], actions=["move_left", "move_right"])
    m = manager(env, Roles(stage))
    m.start("scene", {}, {})
    ready(m)
    for n in range(9):
        entry = action("unknown")
        entry["before"].update(mp=90 - n, exp_bar=995)
        entry["after"].update(mp=89 - n, exp_bar=995)
        m.record(entry)
    for compact in (False, True):
        raw = compose(stage, {}, {"move_left": "左移", "move_right": "右移"}, m.worker_feedback(), compact=compact)
        context = json.loads(raw.split("\n", 1)[1])
        assert context["上次"] == {
            "动作": "move_left", "效果": "unknown", "同动作次数": 9, "效果已确认次数": 0,
            "首尾读数": {"mp": [90, 81], "exp_bar": [995, 995]},
        }
        assert "private-frame" not in raw and "visible_slots" not in raw
        assert set(context["候选"]) == {"move_left", "move_right", "wait", "request_review"}
    m.record(dict(action("unknown"), action="move_right"))
    assert "span" not in m.worker_feedback()
    m.close("stop", released=True)


def test_worker_keeps_counterexample_through_wait_then_drops_old_stage(env):
    c = Roles(plan(), plan(objective="different", actions=["move_right"]))
    m = manager(env, c)
    m.start("scene", {}, {})
    ready(m)
    m.record(action("progress_left", confirmed=True))
    m.record(action("progress_right"))
    m.record(
        dict(action="wait", after={}, before={}, accepted=False, confirmed=False, effect="unknown", frame="f")
    )
    current = m.worker_feedback()
    assert current["action"] == "move_left"
    assert current["effect"] == "progress_right"
    assert {v["effect"] for v in current["contrasts"]} == {"progress_left"}
    m.request_review("unknown", "f", {})
    ready(m)
    assert m.worker_feedback() is None and m.feedback is None
    assert len(c.calls[-1][1]["delta"]["evidence"]) == 2
    m.close("stop", released=True)


def test_periodic_payload_excludes_unrelated_material_and_audit_data(env):
    _, clock, _ = env
    c = Roles(plan(), plan(decision="keep"))
    m = manager(env, c)
    m.start(
        "scene",
        {},
        {
            "skills": {
                "move_left": {"display_name": "needed"},
                "jump": {"display_name": "irrelevant"},
                "ungranted": {"display_name": "secret"},
            }
        },
    )
    ready(m)
    assert "secret" not in json.dumps(c.calls[0][1])
    for effect in ("progress_right", "unknown", "unknown"):
        m.record(action(effect))
    clock.advance(30000)
    ready(m)
    request = c.calls[-1][1]
    assert request["phase"] == "periodic" and "experience" not in request and "rules" not in request
    assert request["delta"]["actions"]["move_left"]["attempts"] == 3
    assert {e["effect"] for e in request["delta"]["evidence"]} == {"progress_right", "unknown"}
    text = json.dumps(request)
    assert "needed" in text and all(
        word not in text for word in ("private-frame", "irrelevant", "visible_slots")
    )
    m.close("stop", released=True)


def test_new_help_evidence_supersedes_inflight_answer_without_changing_original_request(env):
    gate = threading.Event()
    started = threading.Event()

    class Delayed(Roles):
        def plan(self, role, request):
            if role == "luna" and not started.is_set():
                started.set()
                gate.wait(2)
            return super().plan(role, request)

    c = Delayed(plan(), plan(objective="stale"), plan(objective="current"))
    m = manager(env, c)
    m.start("scene", {}, {})
    ready(m)
    m.request_review("unknown", "old", {"signals": ["warning"]})
    assert started.wait(1)
    m.request_review("unknown", "new", {"signals": ["curse"]})
    m.request_review("unknown", "duplicate", {"signals": ["curse"]})
    gate.set()
    assert ready(m)["objective"] == "current"
    assert [r["help"]["observed"]["signals"] for role, r in c.calls if role == "luna"] == [
        ["warning"],
        ["curse"],
    ]
    assert m.revision == 2
    m.close("stop", released=True)


def test_cached_answer_excludes_raw_evidence_and_expiry_invalidates_only_dependents(env):
    _, clock, store = env
    store.publish("runes", NOTE | {"evidence": "RAW-EVIDENCE-ONLY"})
    store.publish("skills", NOTE | {"claim": "unrelated"})
    c = Roles(plan(), plan(objective="recheck"))
    m = manager(env, c)
    m.start("scene", {"signals": ["signals=curse"]}, {})
    ready(m)
    initial = c.calls[0][1]
    assert list(initial["cached"]) == ["runes"]
    assert "RAW-EVIDENCE-ONLY" not in json.dumps(initial)
    store.publish("skills", NOTE | {"claim": "conflict"})
    assert m.poll({}) and not m.pending
    ticket = m.ticket()
    clock.advance(31 * 86400000)
    assert not m.poll({}) and not m.valid(ticket)
    assert ready(m)["objective"] == "recheck"
    assert not c.calls[-1][1]["cached"] and c.calls[-1][1]["stage"] is None
    m.close("stop", released=True)


def test_changed_document_during_pause_revokes_old_plan(env):
    _, _, store = env
    note = store.publish("runes", NOTE)
    c = Roles(plan(), plan(objective="fresh"))
    m = manager(env, c)
    m.start("scene", {"signals": ["runes"]}, {})
    ready(m)
    assert m.close("pause", released=True, pause=True) == "paused"
    path = store.docs / note["file"]
    path.write_text(path.read_text(encoding="utf-8").replace("rule", "inconsistent"), encoding="utf-8")
    m = manager(env, c, resume=True)
    m.start("scene", {}, {})
    assert ready(m)["objective"] == "fresh"
    assert c.calls[-1][1]["phase"] == "knowledge_changed"
    assert c.calls[-1][1]["stage"] is None
    assert "inconsistent" not in json.dumps(c.calls)
    m.close("stop", released=True)


def test_summary_and_experience_filtered_by_dependency_and_intent(env):
    _, _, store = env
    store.publish("runes", NOTE)
    m = manager(env, Roles(plan()))
    m.start("scene", {"signals": ["runes"]}, {})
    ready(m)
    feedback(m)
    m.close("stop", released=True)
    assert store.previous(m.scope, m.intent)
    assert store.previous(m.scope, "new intent") is None
    assert store.experience(m.scope)
    store.publish("skills", NOTE)
    assert store.previous(m.scope, m.intent)
    store.publish("runes", NOTE | {"claim": "different"})
    assert not store.previous(m.scope, m.intent)
    assert not store.experience(m.scope)


def test_summary_collapses_repeated_help_and_keeps_inspection_exceptions():
    rows = [
        dict(
            id=i,
            kind="help",
            reason="unknown",
            observed={"inspection": {"answer": "no"}},
            last_result=action("unknown"),
        )
        for i in range(100)
    ]
    rows.append(dict(id=100, kind="help", reason="unknown", observed={"inspection": {"answer": "yes"}}))
    changes = milestones(rows)
    assert len(changes) == 2 and changes[0]["count"] == 100
    assert "private-frame" not in json.dumps(changes)
    assert not aggregate(rows)["actions"]


def test_observation_whitelist_keeps_local_metadata_out_of_cloud_and_summary(env):
    c = Roles(plan(), plan())
    m = manager(env, c)
    state = dict(
        hp=0.9,
        private="not-for-cloud",
        frame_ref="not-for-cloud",
        inspection={"question": "ready?", "answer": "no", "local": "not-for-cloud"},
    )
    m.start("scene", state, {})
    ready(m)
    m.request_review("unknown", "not-for-cloud", state)
    ready(m)
    m.close("stop", released=True)
    assert c.calls[0][1]["observed"]["hp"] == 0.9
    assert "not-for-cloud" not in json.dumps(c.calls)


def test_no_positive_strategy_from_key_delivery_alone(env):
    _, _, store = env
    m = manager(env, Roles(plan()))
    m.start("scene", {}, {})
    ready(m)
    m.record(action("unknown"))
    m.close("stop", released=True)
    assert not store.experience(m.scope)
    assert next(row for row in store.since(m.task) if row["kind"] == "summary")["assessment"] == "uncertain"


def test_opposing_resource_trends_survive_unknown_effects():
    event = dict(kind="feedback", **action("unknown"))
    opposite = dict(event, after={"mp": 0.95, "hp": 0.8, "exp_bar": 23})
    result = aggregate([event, opposite, opposite])
    assert len(result["evidence"]) == 2
    assert result["actions"]["move_left"]["unknown"] == 3
