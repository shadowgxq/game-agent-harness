"""Evidence for an individual action and for the longer training objective."""

from collections import deque
from dataclasses import dataclass, field

from .maple_combat import CombatAssessment
from .maple_metrics import TrainingMetrics


ATTACKS = {"primary_skill", "attack_left", "attack_right"}
JUMPS = {"jump", "jump_left", "jump_right", "double_jump", "wings", "drop_through"}
SUMMONS = {"siege_bomber", "scurvy_summons", "roll_of_the_dice"}


def experience_gain(before, after):
    """Only compare corroborated numeric readings for the same level."""
    level = before.get("level_estimate")
    if not level or level == "unknown" or level != after.get("level_estimate"):
        return None
    a, b = before.get("exp_total"), after.get("exp_total")
    x, y = before.get("exp_bp"), after.get("exp_bp")
    if None in (a, b, x, y) or b < a or y < x or (a == b and x != y):
        return None
    return b - a


def experience_origin(previous, state):
    """Keep the first valid pair of EXP readings for the current level."""
    if previous and previous["level_estimate"] == state.get("level_estimate"):
        return previous
    if experience_gain(state, state) is None:
        return previous
    return {key: state[key] for key in ("level_estimate", "exp_total", "exp_bp")}


def stable_position(samples, minimum, duration):
    """Require a continuous, stationary tail of distinct minimap observations."""
    if not samples or not samples[-1][1]:
        return None
    end, (x, y) = samples[-1]
    count, previous = 0, end + 1
    for instant, xy in reversed(samples):
        if (not xy or instant >= previous or abs(xy[0] - x) > 1 or abs(xy[1] - y) > 1):
            break
        count += 1
        previous = instant
        if count >= minimum and end - instant >= duration:
            return x, y
    return None


def evaluate_action(action, origin, samples, visual, *, minimum, duration):
    """Corroborate an event. A resource change alone never identifies its cause."""
    motion = None
    effect = None
    if action in JUMPS and origin:
        landing = stable_position(samples, minimum, duration)
        if landing:
            dx, dy = landing[0] - origin[0], landing[1] - origin[1]
            motion = dict(source="minimap_delta", minimap_dx=dx, minimap_dy=dy)
            # Track a continuous arc to avoid mistaking an unrelated marker for a jump.
            points = [origin] + [p for _, p in samples]
            continuous = all(a and b and max(abs(a[0]-b[0]), abs(a[1]-b[1])) <= 10
                             for a, b in zip(points, points[1:]))
            if continuous:
                rise = origin[1] - min(p[1] for p in points)
                motion["rise"] = rise
                if action == "drop_through" and dy > 2:
                    effect = "lower_landing"
                elif action in ("jump_left", "jump_right"):
                    if rise > 2 and (dx if action == "jump_right" else -dx) > 1:
                        effect = "lateral_landing"
                elif rise > 2 and (action != "wings" or dy < -2):
                    effect = "jump_landing"
    elif action in ATTACKS:
        if (visual.get("target_bar") in ("appeared", "decreased")
                and visual.get("attack_contact") == "yes"
                and visual.get("damage") == "yes" and visual.get("target_reaction") == "yes"):
            effect = "visible_hit"
    elif action in SUMMONS and visual.get("new_summon") == "yes":
        effect = "summon_visible"
    elif action == "pickup" and visual.get("pickup_notice") == "yes":
        effect = "pickup_visible"
    return effect, motion


def action_outcome(action, effect, motion, before, after):
    """One result for Runtime, progress counters and Manager evidence."""
    result = dict(confirmed=bool(effect), effect=effect or "unknown", exp_gain=experience_gain(before, after))
    if effect:
        return result
    stop = (motion or {}).get("stop_reason")
    if stop:
        reason = "unstable_landing" if stop == "reached" else stop
    elif action in JUMPS:
        reason = "unverified_trajectory" if motion else "unverified_landing"
    elif action in ATTACKS:
        bar = after.get("visual", {}).get("target_bar")
        reason = "incomplete_hit_evidence" if bar in ("appeared", "decreased") else "target_bar_unverified"
    else:
        reason = "effect_unverified"
    return dict(result, unverified_reason=reason)


@dataclass(kw_only=True)
class ExperienceProgress:
    """Shared by the frame reader, goal checks and Manager reports."""

    baseline: dict | None = None

    def observe(self, state):
        self.baseline = experience_origin(self.baseline, state)

    def gain_at(self, state):
        return experience_gain(self.baseline or {}, state)

    def record(self, feedback):
        self.observe(feedback["before"])
        self.observe(feedback["after"])


@dataclass
class TrainingProgress(ExperienceProgress):
    """Bound unsuccessful observations without prescribing the next move."""

    limit: int
    review_limit: int
    unresolved: int = 0
    reviews: int = 0
    visited: deque = field(init=False)
    actions_since_gain: int = 0
    best_gain: int | None = None
    since_gain: int = 0
    last_recorded_gain: int = 0
    metrics: TrainingMetrics = field(default_factory=TrainingMetrics)
    combat: CombatAssessment | None = None
    recent: deque = field(init=False)

    def __post_init__(self):
        self.recent = deque(maxlen=2 * self.limit)
        self.visited = deque(maxlen=2 * self.limit)

    def reset_streak(self):
        self.actions_since_gain = self.since_gain = self.unresolved = self.reviews = 0
        self.visited.clear()
        self.recent.clear()

    def sample(self, state, captured_ms):
        if self.metrics.frames and captured_ms <= self.metrics.frames[-1][0]:
            return
        self.observe(state)
        self.metrics.sample(captured_ms, self.gain_at(state))

    def observe(self, state):
        previous = self.baseline
        super().observe(state)
        if self.baseline != previous:
            self.reset_streak()
            if previous is not None:
                self.metrics.new_level()
            self.best_gain = None
            self.last_recorded_gain = 0
            return
        gain = self.gain_at(state)
        if gain is None:
            return
        if self.best_gain is None:
            self.best_gain = 0
        if gain > self.best_gain:
            self.best_gain = gain
            self.reset_streak()

    def begin_input(self):
        self.metrics.input_started = True
        # Progress during idle/prediction already cleared the previous streak.
        self.last_recorded_gain = self.best_gain or 0

    def record(self, feedback):
        # Live feedback can arrive after more recent frames, including a level-up.
        if not self.metrics.frames:
            super().record(feedback)
        action = feedback.get("action")
        if not feedback.get("accepted", True) or action == "wait":
            return
        self.metrics.totals["executed"] += 1
        motion = feedback.get("motion")
        if motion or action in JUMPS:
            self.metrics.movement(feedback.get("duration_ms", 0),
                                  stalled=(motion or {}).get("stop_reason") in ("stalled", "reversed", "walk_timeout"),
                                  unverified=not feedback["confirmed"])
        if self.best_gain and self.best_gain > self.last_recorded_gain:
            self.last_recorded_gain = self.best_gain
            return
        if (self.baseline and feedback["before"].get("level_estimate")
                and feedback["before"]["level_estimate"] != self.baseline["level_estimate"]):
            return
        self.since_gain += 1
        self.actions_since_gain += 1
        xy = tuple(feedback["after"].get("minimap_xy") or ())
        fresh = xy and not any(self.near(xy, point) for point in self.visited)
        if feedback["confirmed"] and feedback["effect"] == "visible_hit":
            cause = "visible_hit"
        elif action in SUMMONS and feedback["confirmed"] and feedback["effect"] == "summon_visible":
            # Upkeep is neither an unresolved attack nor experience progress.
            # Keep the longer no-gain counter running across successful casts.
            self.recent.append((action, xy, "summon_visible"))
            return
        elif feedback["confirmed"] and motion:
            cause = "new_position" if fresh else "revisited_position"
        elif action in ATTACKS:
            cause = feedback.get("stop_reason") or feedback.get("unverified_reason") or "attack_unverified"
            if (cause in ("attack_unverified", "target_bar_unverified") and not feedback.get("unchanged_scene")
                    and experience_gain(feedback["before"], feedback["after"]) is None):
                cause = "exp_unreadable"
        else:
            cause = feedback.get("unverified_reason") or "effect_unverified"
        if cause in ("visible_hit", "new_position"):
            if xy:
                self.visited.append(xy)
            self.unresolved = 0
        else:
            self.unresolved += 1
        self.recent.append((action, xy, cause))

    @staticmethod
    def near(a, b):
        return bool(a and b and abs(a[0]-b[0]) <= 2 and abs(a[1]-b[1]) <= 2)

    def repeated_attack(self, position):
        tail = list(self.recent)[-self.limit:]
        if len(tail) < self.limit or tail[-1][0] not in ATTACKS:
            return None
        action = tail[-1][0]
        if all(name == action and self.near(xy, position)
               and cause in ("target_bar_unverified", "attack_unverified")
               for name, xy, cause in tail):
            return action
        return None

    def hint(self, position):
        if not self.recent or not self.near(self.recent[-1][1], position):
            return None
        if self.recent[-1][2] == "revisited_position":
            return "最近移动回到已到过的位置，请核对新目标和可见落点。"
        repeated = self.repeated_attack(position)
        if repeated:
            return f"此处连续{self.limit}次{repeated}效果未确认，请重新核对目标位置。"
        return None

    def diagnosis(self, state):
        visual = state.get("visual", {})
        if self.gain_at(state) is None:
            return "exp_unreadable"
        if state.get("mp") == 0:
            return "mp_bar_empty"
        if visual.get("layer") in ("above", "below"):
            return "different_platform"
        if visual.get("target") == "none":
            return "no_visible_target"
        if self.repeated_attack(state.get("minimap_xy")):
            return "repeated_unverified_attack"
        if self.recent:
            return self.recent[-1][2]
        return "observing"

    def summary(self, state):
        return dict(self.metrics.report(), diagnosis=self.diagnosis(state),
                    **({"combat": self.combat.report()} if self.combat else {}),
                    actions_since_gain=self.actions_since_gain,
                    recent=[dict(action=name, result=cause) for name, _, cause in self.recent])

    def needs_review(self):
        return self.unresolved >= self.limit or self.since_gain >= self.limit * 2

    def review_due(self):
        # Even confirmed hits or an endless walk must eventually produce a gain.
        if not self.needs_review():
            return False
        self.unresolved = self.since_gain = 0
        self.reviews += 1
        return True
