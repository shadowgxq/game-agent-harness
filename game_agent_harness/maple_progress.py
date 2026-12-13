"""Keep a short record of training results across model decisions."""

from dataclasses import dataclass

LAYERS = ("上层", "同层", "下层", "不清楚")
LAYER_QUESTION = "看平台高度。站在金色姓名牌上方的是玩家。最近的一群怪物在玩家上方、同层、还是下方？只选上层、同层、下层、不清楚。"


@dataclass
class TrainingProgress:
    limit: int
    baseline: tuple | None = None
    attacks: int = 0
    last_side: str | None = None
    avoid_side: str | None = None
    last_move: str | None = None

    @property
    def reposition(self):
        return self.attacks >= self.limit

    def observe(self, state):
        # A bar change can arrive between operations. It is evidence to
        # reassess the scene, not proof that a particular attack hit.
        value = state.get("exp_bar")
        if value is None:
            return
        reading = (state.get("level_signature"), value)
        if reading != self.baseline:
            self.baseline = reading
            self.attacks = 0
            self.last_side = self.avoid_side = self.last_move = None

    def record(self, action, state):
        if self.reposition:
            self.last_move = action
            self.attacks = 0
            self.last_side = None
        elif action in ("attack_left", "attack_right", "primary_skill"):
            if action != "primary_skill":
                self.last_side = action.removeprefix("attack_")
            self.attacks += 1
            if self.reposition:
                self.avoid_side = self.last_side
        self.observe(state)

    def recovery_plan(self, plan, layer):
        return dict(
            plan,
            objective=(
                f"主攻{self.attacks}次经验条未变。最近的一群怪物相对玩家在{layer}。"
                "wings 向上高跳，drop_through 向下跳。根据怪物所在平台选择一次换位。"
            ),
            success="换位后重新看图核对角色与怪物的位置",
            interrupt="没有可行的换位动作时回报",
        )

    def candidates(self, available, layer=None):
        # Always intersect the current authorization, including slot visibility.
        options = dict(available)
        if self.avoid_side:
            for verb in ("move", "jump", "attack"):
                options.pop(f"{verb}_{self.avoid_side}", None)
        if not self.reposition:
            return options
        moves = {
            "move_left",
            "move_right",
            "jump_left",
            "jump_right",
            "wings",
            "double_jump",
            "jump",
            "drop_through",
        }
        alternatives = {a: desc for a, desc in options.items() if a in moves}
        # Do not force a change of platform based on a failed attack alone.
        if layer == "上层":
            alternatives.pop("drop_through", None)
        elif layer == "下层":
            alternatives.pop("wings", None)
        elif layer == "同层":
            alternatives.pop("drop_through", None)
            alternatives.pop("wings", None)
        if len(alternatives) > 1:
            alternatives.pop(self.last_move, None)
        return alternatives
