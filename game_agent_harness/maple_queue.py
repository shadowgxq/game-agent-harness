"""Short, snapshot-bound Qwen sequences. No key codes or timings from the model."""

from collections import deque
from dataclasses import dataclass

from .maple_realtime import domains, skill_id, unpack
from .worker import WorkerError

MAX_STEPS = 5
HORIZON_MS = 1200
REFILL_MS = 700
PASSIVE = ("stop", "request_review", "wait")


def sequence_schema(fields):
    ids = [skill_id(code) for code in fields["chunk"]]
    return {
        "risk": {"type": "string", "enum": list(fields["risk"])},
        "footing": {"type": "string", "enum": list(fields["footing"])},
        "steps": {
            "type": "array",
            "minItems": 3,
            "maxItems": MAX_STEPS,
            "items": {"type": "string", "enum": [*ids, "end"]},
        },
    }


def decode_sequence(values, fields, view):
    if not isinstance(values, dict) or values.keys() != {"risk", "footing", "steps"}:
        raise WorkerError("invalid_visual_sequence")
    steps = values["steps"]
    options = {skill_id(code): code for code in fields["chunk"]}
    if (
        not isinstance(steps, list)
        or not 3 <= len(steps) <= MAX_STEPS
        or any(
            not isinstance(i, str) or (i != "end" and i not in options) for i in steps
        )
    ):
        raise WorkerError("invalid_visual_sequence")
    # A stop or escalation always supersedes a speculative prefix.
    codes = []
    for step in steps:
        if step in ("wait", "end"):
            break
        codes.append(options[step])
    if "stop" in steps:
        codes = ["stop"]
    elif "request_review" in steps:
        codes = ["request_review"]
    elif not codes:
        codes = ["wait"]
    choice, visual = unpack(
        {"risk": values["risk"], "footing": values["footing"], "chunk": codes[0]},
        fields,
        view.player,
    )
    return choice, visual, codes


@dataclass(frozen=True)
class QueuedStep:
    option_id: str
    visual: dict
    code: str
    index: int


class ActionBuffer:
    """One sequence at a time. A pending refill is not part of the executable queue."""

    def __init__(self):
        self.steps = deque()
        self.origin = None
        self.until = 0
        self.deadline = 0
        self.repeat_until = 0

    @staticmethod
    def stable_origin(view, history):
        if not view.xy or not view.player:
            return False
        for stamp, _, xy in reversed(history):
            if not xy or max(abs(a - b) for a, b in zip(view.xy, xy)) > 1:
                return False
            if view.obs.captured_mono_ms - stamp >= REFILL_MS:
                return True
        return False

    def clear(self):
        count = len(self.steps)
        self.steps.clear()
        self.origin = None
        return count

    def load(self, origin, first, visual, codes, now, deadline):
        self.clear()
        if (
            first in PASSIVE
            or visual.get("risk") != "clear"
            or visual.get("footing") != "standing"
        ):
            return
        anchor, snapshot, ticket = origin
        fields = domains(snapshot, anchor.targets)
        self.deadline = deadline
        self.until = self.repeat_until = min(now + HORIZON_MS, deadline)
        self.origin = anchor, snapshot, ticket
        for index, code in enumerate(codes):
            selected, evidence = unpack(
                {"risk": "clear", "footing": "standing", "chunk": code},
                fields,
                anchor.player,
            )
            if (not index and selected != first) or selected in PASSIVE:
                raise WorkerError("invalid_visual_sequence")
            evidence["tag_layer"] = anchor.tag_layer
            if index:
                self.steps.append(QueuedStep(selected, evidence, code, index))

    def valid(self, now, ticket, epoch, *, repeat=False):
        if not self.origin or now >= (self.repeat_until if repeat else self.until):
            return False
        _, snapshot, original = self.origin
        # Feedback advances the evidence cursor without changing plan authority.
        return (
            epoch == snapshot.guard_epoch
            and ticket.task == original.task
            and ticket.revision == original.revision
            and ticket.generation == original.generation
        )

    def take(self, current, plan, ticket, session):
        """Drop only invalid entries. Input will still require a second, newer frame."""
        if not self.valid(session.now(), ticket, session.guard.guard_epoch):
            session.pipeline["queue_dropped"] += self.clear()
            return None
        anchor, snapshot, _ = self.origin
        while self.steps:
            step = self.steps.popleft()
            name = snapshot.resolve(step.option_id).skill
            if name not in session._choices(current, plan, step.visual):
                session.pipeline["queue_dropped"] += 1
                continue
            return (
                anchor,
                snapshot,
                step.option_id,
                step.visual,
                {
                    "protocol": "maple_queue_v1",
                    "chunk": step.code,
                    "queue_index": step.index,
                    "wait_ms": 0,
                    "prefetched": False,
                },
            )
        return None

    def extend_walk(self, session, name, ticket, plan, view, before, distance):
        """Chain adjacent same-direction waypoints without resetting the walk watchdog."""
        from .maple_movement import available_distance

        if not self.steps or not self.valid(
            session.now(), ticket, session.guard.guard_epoch
        ):
            return 0
        anchor, snapshot, _ = self.origin
        step = self.steps[0]
        option = snapshot.resolve(step.option_id)
        if (
            option.skill != name
            or not view.player
            or not view.xy
            or anchor.xy != before.xy
        ):
            return 0
        extra = option.args["distance_px"]
        # The whole route must be visible both at planning and at the waypoint.
        if (
            name not in session._choices(view, plan, step.visual)
            or any("walk_limits" not in v.obs.player_state for v in (anchor, view))
            or distance + extra
            > available_distance(
                name, anchor.xy[0], anchor.obs.player_state["walk_limits"]
            )
            or extra
            > available_distance(name, view.xy[0], view.obs.player_state["walk_limits"])
        ):
            return 0
        session.profile.check()
        self.steps.popleft()
        return extra

    def prune(self, cause, name, visual):
        """Invalid aim is local. Invalid plan, origin or scene invalidates the whole forecast."""
        if cause in (
            "action_unavailable",
            "target_changed",
            "target_lost",
            "slot_changed",
            "outside_minimap",
        ):
            old = len(self.steps)
            if cause in ("target_changed", "target_lost"):
                self.steps = deque(
                    s
                    for s in self.steps
                    if not (
                        s.visual.get("target")
                        and s.visual["target"] == visual.get("target")
                    )
                )
            else:
                self.steps = deque(s for s in self.steps if s.option_id != name)
            return old - len(self.steps)
        return self.clear()

    def attack_train(self, session, ticket, name, timing):
        """Bind repeated directional taps with one shared direction and a release tick."""
        from .button_timing import ButtonPlan

        if name not in ("attack_left", "attack_right") or not self.valid(
            session.now(), ticket, session.guard.guard_epoch
        ):
            return timing
        gap = round(1000 / session.control_hz)
        combined = timing
        while self.steps and self.steps[0].option_id == name:
            start = combined.duration_ms + gap
            # Only a contiguous, already selected attack may bridge the soft horizon.
            # Its next press still needs a fresh target and the original hard deadline.
            next_press = session.now() + start
            if next_press >= self.deadline:
                break
            hold = session.profile.timings[name].sample_hold(session.timing_rng)
            candidate = ButtonPlan(
                combined.holds_ms + (hold,), combined.gaps_ms + (gap,), timing.lead_ms
            )
            if (
                session.now() + candidate.duration_ms >= session.deadline
                or not session.manager.permits(ticket, candidate.duration_ms + 60)
            ):
                break
            self.repeat_until = min(
                self.deadline, max(self.repeat_until, next_press + session.window_ms)
            )
            combined = candidate
            self.steps.popleft()
        return combined
