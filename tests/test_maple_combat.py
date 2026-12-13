"""Deterministic HUD timelines and an isolated SQLite store. No game or model required."""

from types import SimpleNamespace

import numpy as np
import pytest

from game_agent_harness.maple_combat import CombatAssessment, combat_scope
from game_agent_harness.maple_metrics import TrainingMetrics
from game_agent_harness.maple_realtime import domains, prompt_for
from game_agent_harness.maple_scene import View
from game_agent_harness.maple_task import task_config
from tests.test_agent import agent_env as agent_env  # noqa: PLC0414
from tests.test_agent import manager
from tests.test_maple_queue import make_sequence


def frame(ms, exp, width=None, count=1, x=60):
    obs = SimpleNamespace(
        captured_mono_ms=ms, player_state={"minimap_xy": [x, 50], "exp_total": exp}
    )
    tags = tuple((500 + 60 * i, 410) for i in range(count))
    return View(
        obs,
        b"",
        player=(400, 440),
        tags=tags,
        bars=((550, 295, width),) if width else (),
    )


def feed(combat, metrics, view):
    metrics.sample(view.obs.captured_mono_ms, view.obs.player_state["exp_total"])
    combat.sample(view, metrics)


def train(combat, drops=2):
    metrics = TrainingMetrics()
    for n in range(3):
        start = n * 2000
        feed(combat, metrics, frame(start, n))
        for i in range(1, drops + 1):
            feed(combat, metrics, frame(start + 200 * i, n, 46 - 8 * i))
            feed(combat, metrics, frame(start + 200 * i + 100, n, 46 - 8 * i))
        for i in range(3):
            feed(combat, metrics, frame(start + 200 * (drops + i + 1), n + 1, count=0))


@pytest.mark.parametrize(
    "drops,mode", [(1, "sweep"), (2, "sustain"), (3, "sustain"), (4, "focus")]
)
def test_combat_learns_from_distinct_bar_changes(drops, mode):
    combat = CombatAssessment(None)
    train(combat, drops)
    report = combat.report()
    assert report["strategy"] == mode
    assert report["sample_size"] == 3
    assert report["mean_visible_drops"] == drops
    assert report["mean_damage_to_loss_ms"] == drops * 200


@pytest.mark.parametrize(
    "issue",
    ["occluded", "multiple", "movement", "no_exp", "no_damage", "gap", "unreadable"],
)
def test_ambiguous_completion_does_not_train_strategy(issue):
    combat, metrics = CombatAssessment(None), TrainingMetrics()
    feed(combat, metrics, frame(0, 5))
    feed(
        combat,
        metrics,
        frame(
            200,
            5,
            None if issue == "no_damage" else 30,
            count=2 if issue == "multiple" else 1,
            x=65 if issue == "movement" else 60,
        ),
    )
    for ms in range(400 if issue != "gap" else 800, 1600, 200):
        exp = None if issue == "unreadable" else 5 if issue == "no_exp" else 6
        feed(
            combat,
            metrics,
            frame(ms, exp, count=int(issue == "occluded" and ms >= 600)),
        )
    assert not combat.samples
    assert combat.strategy == "observe"


def test_density_and_low_rate_change_prompt_only_with_readable_exp():
    combat, metrics = CombatAssessment(None), TrainingMetrics()
    for ms in range(0, 30001, 200):
        feed(combat, metrics, frame(ms, min(ms, 15000), count=3))
    assert combat.route == "reassess" and combat.crowding == "dense"
    snap, view, _ = make_sequence()
    plan = {
        "combat": combat.advice(),
        "objective": "练级",
        "success": "升级",
        "interrupt": "停止",
    }
    for sequence in (True, False):
        text = prompt_for(
            plan, {}, snap, None, domains(snap, view.targets), view, sequence=sequence
        )
        assert "近敌密集" in text and "巡回路线" in text
    for ms in range(30200, 45001, 200):
        feed(combat, metrics, frame(ms, None, count=0))
    assert combat.crowding == "sparse"
    assert combat.route == "normal" and combat.rate is None


def test_sqlite_history_partition_and_release(env):
    profile, _, store = env
    profile.scene.title_reference = np.zeros((28, 118), dtype=bool)
    profile.scene.title_reference[:10, :60] = True

    def scope(level="92", simulated=True):
        return combat_scope(profile, "maplestory_n_generic", level, simulated)

    key = scope()
    assert key and scope("unknown") is None
    assert key != scope("93") and key != scope(simulated=False)
    profile.equipment_id = "second"
    assert key != scope()
    profile.equipment_id = ""
    profile.scene.title_reference[0, :] = False
    assert key != scope()
    profile.scene.title_reference[:] = False
    profile.scene.title_reference[0] = True
    assert scope() is None
    profile.scene.forest_layout = True
    assert scope() and scope() != key
    for n, released in enumerate([False, True, True]):
        m = manager(env, None, task=f"map_{n}")
        p = m.track_training(task_config(True).runtime)
        m.start_combat(key)
        if n < 2:
            assert not p.combat.samples
            train(p.combat)
        else:
            assert p.combat.strategy == "sustain"
            assert p.summary({})["combat"]["new_samples"] == 0
        m.close("stop", released=released)
    assert store.combat_samples(key) == [(2, 400)] * 3
    assert not store.combat_samples("elsewhere")
    store.save_combat_samples(key, [(1, 150)] * 25)
    assert store.combat_samples(key) == [(1, 150)] * 24


def test_crowded_map_prioritizes_partial_bar_without_counting_kills(env):
    combat, metrics = CombatAssessment("forest"), TrainingMetrics()
    for ms in range(0, 15001, 200):
        feed(combat, metrics, frame(ms, ms, 20 if ms % 3000 <= 200 else None, count=3))
    assert not combat.samples
    assert combat.strategy == "finish"
    assert combat.advice()["wounded_side"] == "right"
    snap, view, _ = make_sequence()
    plan = {
        "combat": combat.advice(),
        "objective": "练级",
        "success": "升级",
        "interrupt": "停止",
    }
    assert "右侧受伤近敌" in prompt_for(
        plan, {}, snap, None, domains(snap, view.targets), view
    )
    feed(combat, metrics, frame(15200, 15200, count=0))
    assert combat.advice()["wounded_side"] is None
    _, _, store = env
    store.save_combat_samples("forest", [], combat.window_record)
    m = manager(env, None)
    p = m.track_training(task_config(True).runtime)
    m.start_combat("forest")
    assert p.combat.advice() == combat.advice()
    assert p.combat.report()["history_loaded"] and p.combat.rate is None
    m.close("stop", released=True)


def test_single_visible_drop_over_a_long_encounter_does_not_imply_fast_kill():
    combat = CombatAssessment("forest", [(1, 920), (1, 830), (1, 665)])
    assert combat.strategy == "sustain"


def test_missing_label_with_remaining_bar_is_not_a_completed_encounter():
    combat, metrics = CombatAssessment(None), TrainingMetrics()
    feed(combat, metrics, frame(0, 100))
    feed(combat, metrics, frame(200, 100, 25))
    for t in range(400, 1200, 200):
        feed(combat, metrics, frame(t, 101, 25, count=0))
    assert not combat.samples
