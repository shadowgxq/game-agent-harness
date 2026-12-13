"""Session-local training measurements. Only the capture loop samples the HUD."""

from collections import Counter, deque
from dataclasses import dataclass, field


@dataclass
class TrainingMetrics:
    frames: deque = field(default_factory=deque)
    totals: Counter = field(default_factory=Counter)
    discards: Counter = field(default_factory=Counter)
    last_read_ms: int | None = None
    unchanged_since: int | None = None
    last_gain: int | None = None
    input_started: bool = False
    before_input_gain: int | None = None

    def new_level(self):
        self.frames.clear()
        self.last_read_ms = self.unchanged_since = self.last_gain = None
        self.before_input_gain = None

    def sample(self, ms, gain):
        if self.frames and ms <= self.frames[-1][0]:
            return
        if gain is not None and self.last_gain is not None and gain < self.last_gain:
            gain = None
        if gain is not None:
            # A long blind interval cannot establish continuous stagnation.
            if gain != self.last_gain or ms - self.last_read_ms > 300:
                self.unchanged_since = ms
            self.last_read_ms, self.last_gain = ms, gain
            if not self.input_started:
                self.before_input_gain = gain
        self.frames.append((ms, gain))
        while self.frames[0][0] < ms - 60_000:
            self.frames.popleft()

    def window(self, seconds):
        start = self.frames[-1][0] - seconds * 1000
        count = valid = 0
        first = last = None
        for ts, gain in reversed(self.frames):
            if ts < start:
                break
            count += 1
            if gain is not None:
                valid += 1
                first = (ts, gain)
                if last is None:
                    last = first
        elapsed = last[0] - first[0] if valid else 0
        return dict(exp_gain=last[1] - first[1] if elapsed else None,
                    observed_ms=elapsed, readable_fraction=round(valid / count, 3))

    def discard(self, cause, wait_ms):
        self.discards[cause] += 1
        self.totals["discarded_wait_ms"] += wait_ms

    def movement(self, duration, *, stalled, unverified):
        if stalled:
            self.totals["stalled_movement_ms"] += duration
        elif unverified:
            self.totals["unverified_movement_ms"] += duration

    def report(self):
        discarded = sum(self.discards.values())
        decisions = self.totals["executed"] + discarded
        result = {key: self.totals[key] for key in (
            "executed", "decision_wait_ms", "discarded_wait_ms", "manager_wait_ms",
            "stalled_movement_ms", "unverified_movement_ms", "reviews_before_decision",
        )}
        result.update(input_started=self.input_started, exp_before_first_input=self.before_input_gain,
                      discarded=discarded, discard_causes=dict(self.discards),
                      discard_fraction=round(discarded / decisions, 3) if decisions else None)
        if self.frames:
            ms, gain = self.frames[-1]
            result.update(last_15s=self.window(15), last_60s=self.window(60),
                          no_gain_ms=ms - self.unchanged_since if gain is not None else None)
        return result
