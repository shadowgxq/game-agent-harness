"""Local training strategy from visible monster bars, tags and corroborated HUD readings."""

from collections import deque
from dataclasses import dataclass
from statistics import mean, median

from .agent_store import fingerprint
from .maple_markers import target_widths


def combat_scope(profile, scene, level, simulated):
    # Several unrelated maps share the generic scene label. Never key on that alone.
    mask = profile.scene.title_reference
    if mask is None or level in (None, "unknown"):
        return None
    # A collapsed minimap can contain only a horizontal border in the title ROI.
    rows = mask.sum(axis=1)
    if profile.scene.forest_layout:
        layout = "compact_forest"
    elif ((rows > 2) & (rows < mask.shape[1] - 2)).sum() >= 6 and mask.sum() >= 50:
        layout = mask.tobytes().hex()
    else:
        return None
    return fingerprint(
        [
            "combat_v1",
            simulated,
            profile.experience_scope,
            getattr(profile, "equipment_id", ""),
            scene,
            layout,
            str(level),
        ]
    )


@dataclass
class Encounter:
    position: tuple
    player: tuple
    xy: tuple
    width: int | None
    initial_exp: int
    first_damage: int | None = None
    missing_since: int | None = None
    drops: int = 0
    gain_at: int | None = None


class CombatAssessment:
    """Track one unambiguous target. Counts visible damage events, never keyboard taps."""

    def __init__(self, scope, prior=(), previous_window=None):
        self.scope = scope
        self.samples = deque(prior, maxlen=24)
        self.new_samples = 0
        self.density = deque()
        self.target = None
        self.last = self.started = self.assessed = None
        self.strategy = "observe"
        self.crowding = "unknown"
        self.route = "normal"
        self.rate = None
        self.wounded_sides = ()
        self.last_wounded = None
        self.wounded_groups = deque()
        self.window_record = None
        self.history_loaded = bool(prior or previous_window)
        self.peak_rate = previous_window[0] if previous_window else None
        if previous_window:
            self.crowding = previous_window[1]
            if previous_window[2]:
                self.strategy = "finish"
        self.revisions = 0
        self._classify()

    def _classify(self):
        if len(self.samples) >= 3:
            hits = median(pair[0] for pair in self.samples)
            duration = median(pair[1] for pair in self.samples)
            if hits >= 4:
                self.strategy = "focus"
            elif hits >= 2 or duration > 500:
                self.strategy = "sustain"
            else:
                self.strategy = "sweep"

    def sample(self, view, metrics):
        now = view.obs.captured_mono_ms
        if self.last is not None:
            if now <= self.last:
                return
            if now - self.last > 300:
                self.target = None
        else:
            self.started = now
        self.last = now
        while self.density and self.density[0][0] < now - 15000:
            self.density.popleft()
        valid = view.player and view.xy
        groups = view.targets if valid else {}
        tags = [p for group in groups.values() for p in group]
        self.wounded_sides = (
            tuple(
                side
                for side, points in groups.items()
                if any(
                    len(widths := target_widths(view, *point)) == 1 and widths[0] < 46
                    for point in points
                )
            )
            if view.bars
            else ()
        )
        while self.wounded_groups and self.wounded_groups[0] < now - 15000:
            self.wounded_groups.popleft()
        if self.wounded_sides:
            # A group is an interval of visible partial bars, never a kill count.
            if self.last_wounded is None or now - self.last_wounded >= 1000:
                self.wounded_groups.append(now)
            self.last_wounded = now
        if valid and (not self.density or now - self.density[-1][0] >= 200):
            self.density.append((now, len(tags)))
        prior = self.new_samples
        if not valid or len(tags) > 1 or len(view.tags) > len(tags):
            self.target = None
        else:
            self._track(now, view, tags)
        if self.assessed is None or now - self.assessed >= 15000:
            self.assessed = now
            self._assess(metrics)
        elif self.new_samples != prior and len(self.samples) >= 3:
            self._classify()
            self.revisions += 1

    def _track(self, now, view, tags):
        exp = view.obs.player_state.get("exp_total")
        t = self.target
        if t and (
            any(abs(a - b) > 1 for a, b in zip(view.xy, t.xy))
            or any(abs(a - b) > 25 for a, b in zip(view.player, t.player))
            or (exp is not None and exp < t.initial_exp)
        ):
            self.target = None
            return
        if t and exp is not None and exp > t.initial_exp and t.gain_at is None:
            t.gain_at = now
        if not tags:
            # A hidden label over a still-visible bar cannot establish disappearance.
            if not t or not t.drops or view.bars:
                self.target = None
                return
            if t.missing_since is None:
                t.missing_since = now
            elapsed = now - t.missing_since
            if elapsed > 900:
                self.target = None
            elif (
                elapsed >= 300
                and t.gain_at is not None
                and t.gain_at >= t.missing_since - 300
            ):
                self.samples.append((t.drops, t.missing_since - t.first_damage))
                self.new_samples += 1
                self.target = None
            return
        x, y = tags[0]
        widths = target_widths(view, x, y)
        if len(widths) > 1:
            self.target = None
            return
        width = widths[0] if widths else None
        if not t:
            if exp is not None and width in (None, 46):
                self.target = Encounter((x, y), view.player, view.xy, width, exp)
            return
        if (
            abs(t.position[0] - x) > 35
            or abs(t.position[1] - y) > 20
            or (t.gain_at is not None and now - t.gain_at > 300)
            or (t.missing_since is not None and now - t.missing_since >= 300)
            or (width and t.width and width > t.width)
        ):
            self.target = None
            return
        t.position, t.missing_since = (x, y), None
        if width is not None and width < (t.width or 46):
            t.drops += 1
            if t.first_damage is None:
                t.first_damage = now
        if width is not None:
            t.width = width

    def _assess(self, metrics):
        self._classify()
        self.revisions += 1
        if self.last - self.started < 15000:
            return
        self.crowding = "unknown"
        if len(self.density) >= 20:
            average = mean(n for _, n in self.density)
            self.crowding = (
                "dense" if average >= 3 else "sparse" if average < 1 else "normal"
            )
        if len(self.samples) < 3:
            self.strategy = "finish" if len(self.wounded_groups) >= 3 else "observe"
        window = metrics.window(15)
        self.rate = None
        self.route = "normal"
        if window["observed_ms"] >= 12000 and window["readable_fraction"] >= 0.65:
            self.rate = round(window["exp_gain"] * 60000 / window["observed_ms"])
            self.peak_rate = max(self.peak_rate or 0, self.rate)
            if self.crowding != "unknown":
                self.window_record = (
                    self.rate,
                    self.crowding,
                    len(self.wounded_groups) >= 3,
                )
            if self.last - self.started >= 30000 and (
                not self.rate or self.rate < self.peak_rate / 2
            ):
                self.route = "reassess"

    def advice(self):
        return {
            "strategy": self.strategy,
            "density": self.crowding,
            "route": self.route,
            "wounded_side": self.wounded_sides[0]
            if len(self.wounded_sides) == 1
            else None,
        }

    def report(self):
        return dict(
            **self.advice(),
            assessments=self.revisions,
            sample_size=len(self.samples),
            history_loaded=self.history_loaded,
            history_scoped=bool(self.scope),
            new_samples=self.new_samples,
            exp_per_minute=self.rate,
            wounded_intervals=len(self.wounded_groups),
            mean_visible_drops=round(mean(s[0] for s in self.samples), 2)
            if self.samples
            else None,
            mean_damage_to_loss_ms=round(mean(s[1] for s in self.samples))
            if self.samples
            else None,
        )


def combat_hint(advice):
    parts = []
    mode = advice["strategy"]
    if advice.get("wounded_side"):
        side = "左" if advice["wounded_side"] == "left" else "右"
        parts.append(f"优先核对{side}侧受伤近敌，仍在范围内可补攻")
    elif mode == "finish":
        parts.append("近期多次看到受伤目标，优先清理仍在范围内的近敌")
    if mode == "sweep":
        parts.append("近期清怪快，打完复看，及时转向下一目标")
    elif mode == "sustain":
        parts.append("近期需要多次伤害，同层近敌仍在时保持同向主攻")
    elif mode == "focus":
        parts.append("近期目标耐打，集中输出，减少无效跳跃和换向")
    if advice["density"] == "dense":
        parts.append("近敌密集，可优先可用的范围或召唤技能")
    if advice["density"] == "sparse":
        parts.append("近敌稀疏，清空后沿可走平台扩大搜索")
    if advice["route"] == "reassess":
        parts.append("经验效率偏低，复核所在平台和巡回路线")
    return "。".join(parts)
