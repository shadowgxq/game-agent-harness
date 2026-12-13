"""Regression tests for the purely visual leveling loop, using FakeInput."""

from dataclasses import replace
import time

import numpy as np
import pytest

from game_agent_harness.input_service import FakeInputService
from game_agent_harness.maple_experience import Experience, read_experience
from game_agent_harness.maple_progress import TrainingProgress, evaluate_action, experience_gain
from game_agent_harness.maple_task import TaskSession, task_config
from tests.test_agent import agent_env as agent_env, manager, plan, Roles, ready, Halt
from tests.test_maple_operations import Observer, pack, setup_operation


def test_exp_text_ignores_bar_and_rejects_partial_glyphs():
    # White stroke columns transcribed from saved 7106145, 1,479,668 [45.07%].
    groups = [[2,127],[64,32],[24,20,18,127,16],[1,1,97,25,7],[38,73,73,73,62],[64,32],
              [62,73,73,73,50],[62,73,73,73,50],[54,73,73,73,54],[127,65],
              [24,20,18,127,16],[39,73,73,73,49],[64],[62,65,65,65,62],[1,1,97,25,7],
              [66,37,18,8,36,82,33],[65,127]]
    strip = np.zeros((8, 1024, 3), np.uint8)
    strip[:, :462] = [0, 240, 244]
    assert read_experience(strip) is None
    x = 454
    for group in groups:
        for value in group:
            for row in range(7):
                if value & (1 << row):
                    strip[row, x] = 255
            x += 1
        x += 2
    assert read_experience(strip) == (1479668, 4507)
    strip[:, 600:740] = [0, 245, 230]
    assert read_experience(strip) == (1479668, 4507)
    strip[:, 454:456] = 0
    assert read_experience(strip) is None


def test_stable_exp_requires_two_distinct_new_frames():
    exp = Experience()
    def read(t, n, bp, level="a"):
        state = dict(level_signature=level, exp_total=n, exp_bp=bp)
        exp.update(state, t)
        return state["exp_total"]
    assert read(1, 50, 100) is None
    assert read(20, 50, 100) == 50
    assert read(41, 49, 90) is None and read(61, 49, 90) is None
    assert read(81, None, None) is None
    assert read(100, 55, 100) is None and read(121, 55, 100) == 55
    assert read(140, 2, 1, "b") is None and read(160, 2, 1, "b") == 2
    assert read(160, 2, 1, "b") is None


def state(n):
    return dict(exp_total=n, exp_bp=4507, level_estimate="93")


def test_progress_does_not_infer_a_miss_or_force_a_direction():
    p = TrainingProgress(3, 2)
    event = dict(action="attack_right", confirmed=False, effect="unknown", before=state(100), after=state(100))
    for _ in range(3):
        p.record(dict(event, confirmed=True, effect="visible_hit"))
    assert not p.review_due()
    for n in [100, None, 99]:
        p.record(dict(event, after=state(n)))
    assert p.review_due() and not p.review_due()
    p.record(dict(event, after=state(110)))
    assert p.best_gain == 10 and p.reviews == 0
    assert experience_gain(state(100), dict(state(110), level_estimate="94")) is None


def test_motion_requires_arc_direction_and_stable_landing():
    points = [(0,(5,8)),(30,(6,4)),(80,(8,6)),(120,(9,8)),(270,(9,8)),(420,(9,8))]
    def evaluate(name, samples=points, **visual):
        return evaluate_action(name, (5,8), samples, visual, minimum=3, duration=300)[0]
    assert evaluate("jump_right") == "lateral_landing"
    assert evaluate("jump_left") is None
    assert evaluate("jump_right", points[:-1]) is None
    assert evaluate("jump_right", [(0,None), *points]) is None
    assert evaluate("attack_left", damage="yes", exp_notice="yes") is None
    signals = dict(damage="yes", attack_contact="yes", target_reaction="yes")
    assert evaluate("attack_left", **signals) is None
    assert evaluate("attack_left", target_bar="decreased", **signals) == "visible_hit"
    assert evaluate("scurvy_summons", new_summon="yes") == "summon_visible"
    assert evaluate("pickup", pickup_notice="yes") == "pickup_visible"


@pytest.mark.parametrize("goal,gain,expected", [
    ("在当前地图练级", 0, False), ("在当前地图练级", 12, False),
    ("经验增长", 0, False), ("经验增长", 12, True),
])
def test_goal_bound_evidence(env, goal, gain, expected):
    p, _, original = setup_operation(env)
    original.close("stop", released=True)
    _, clock, store = env
    proposal = plan()
    del proposal["actions"]
    roles = Roles(proposal, proposal)
    m = manager((p, clock, store), roles, task="goal")
    m.instruction = goal
    m.start("scene", state(100), p.facts())
    ready(m)
    m.record(dict(action="move_left", accepted=True, confirmed=True, effect="progress_left",
                  revision=m.revision, frame="after", before=state(100), after=state(100+gain)))
    m.poll(state(100+gain))
    try:
        if expected:
            with pytest.raises(Halt, match="completed"):
                m._accept(dict(proposal, decision="complete"), "luna", m.ticket())
        else:
            m._accept(dict(proposal, decision="complete"), "luna", m.ticket())
            assert store.since(m.task, kind="replan")[-1]["cause"] == "completion_unverified"
    finally:
        m.close("stop", released=True)


def test_goal_and_progress_restart_from_first_valid_reading_after_level_change(env):
    profile, _, manager = setup_operation(env)
    manager.instruction = "确认经验增长"
    progress = manager.track_training(task_config(True).runtime)
    manager.start("scene", state(100), profile.facts())
    try:
        for reading in (dict(state(None), level_estimate="94"), dict(state(3), level_estimate="94")):
            manager.poll(reading)
        assert progress.best_gain is None
        gained = dict(state(15), level_estimate="94")
        with pytest.raises(Halt, match="completed"):
            manager.poll(gained)
        assert progress.best_gain == 12
    finally:
        manager.close("stop", released=True)


@pytest.mark.parametrize("realtime", [False, True])
def test_static_screen_no_attack_loop_or_forced_movement(env, realtime):
    _, clock, store = env
    p, pixels, m = setup_operation(env)
    frame = pack(p, pixels, 0)
    backend = FakeInputService(clock)

    class Source:
        def next_frame(self):
            time.sleep(.001)
            now = clock.advance(20)
            return replace(frame, frame_id=str(now), captured_mono_ms=now)

    class Worker(Observer):
        def choose(self, image, plan, state, snapshot, feedback):
            assert "primary_skill" in snapshot.option_ids()
            return "primary_skill", {}

    decisions = []

    class Realtime(Observer):
        def decide(self, view, history, plan, state, snapshot, feedback):
            decisions.append(state.get("recent_result"))
            action = "attack_right" if "attack_right" in snapshot.option_ids() else "jump"
            return action, self.survey(None), {"decision_ms": 20}

    cfg = task_config(True)
    cfg.runtime["prefetch_enabled"] = False
    result = TaskSession(cfg, clock, p, m, Realtime() if realtime else Worker(), Source(), backend, "s", 15,
                         window_check=lambda w: None).run()
    assert result["released"] and not backend.held_controls
    actions = [r["action"] for r in result["operations"]]
    if realtime:
        assert actions == ["attack_right"] * 3 + ["jump"], result["reason"]
        assert result["reason"] == "time_limit"
        assert store.since(m.task, kind="local_recovery")[0]["excluded"] == "attack_right"
        assert len(store.since(m.task, kind="recovery_result")) == 1
        assert m.progress.since_gain == 1
        assert result["training"]["reviews_before_decision"] == 1
        assert result["training"]["executed"] == len(decisions) == 4
        assert decisions[:3] == [None] * 3 and "attack_right" in decisions[-1]
    else:
        assert actions == ["primary_skill"] * 3
        assert result["reason"] == "manager_required_offline"
    assert store.since(m.task, kind="help")[0]["reason"] == "no_progress"
    assert all(r["status"] == "unknown" for r in result["results"])
