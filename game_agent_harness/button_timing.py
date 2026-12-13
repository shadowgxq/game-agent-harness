"""Assign one duration per press when an action is about to execute."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, floor, isfinite
from random import Random

DEFAULT_JITTER_MS = 20


def _bounds(center, jitter):
    if not jitter:
        return round(center), round(center)
    return max(1, ceil(center - jitter)), floor(center + jitter)


def sample_hold_ms(rng: Random, center_ms, jitter_ms=DEFAULT_JITTER_MS, *, ceiling_ms=None):
    """Weight integer durations toward the requested center, within the available budget."""
    if not isfinite(center_ms) or center_ms <= 0 or jitter_ms < 0:
        raise ValueError("Invalid hold duration or jitter")
    low, high = _bounds(center_ms, jitter_ms)
    if ceiling_ms is not None:
        high = min(high, ceiling_ms)
    if not 1 <= low <= high:
        raise ValueError("No positive button duration within budget")
    if low == high:
        return low
    # Put the peak in the middle of the nominal millisecond's bin.
    return int(rng.triangular(low, high + 1, min(center_ms, high) + 0.5))


@dataclass(frozen=True)
class ButtonPlan:
    holds_ms: tuple[int, ...]
    gaps_ms: tuple[int, ...]
    lead_ms: int

    @property
    def duration_ms(self) -> int:
        return self.lead_ms + sum(self.holds_ms) + sum(self.gaps_ms)


@dataclass(frozen=True)
class ButtonTiming:
    pulse: int | float
    repeat: int = 1
    gap: int = 0
    pulse_jitter_ms: int = 0
    gap_jitter_ms: int = 0
    lead_max_ms: int = 0
    hold_samples_ms: tuple[int, ...] = ()
    pair_samples_ms: tuple[tuple[int, int, int], ...] = ()

    def __post_init__(self):
        if any(type(x) is not int for x in (self.repeat, self.gap, self.pulse_jitter_ms,
                                             self.gap_jitter_ms, self.lead_max_ms)):
            raise ValueError("Button offsets and repeat count must be integers")
        if type(self.pulse) not in (int, float) or not isfinite(self.pulse) or self.pulse % 1 not in (0, 0.5):
            raise ValueError("Button hold center must be a finite whole or half millisecond")
        if not isinstance(self.hold_samples_ms, tuple) or any(
            type(ms) is not int or ms <= 0 for ms in self.hold_samples_ms
        ):
            raise ValueError("Invalid recorded hold duration")
        if self.hold_samples_ms and (self.repeat != 1 or self.pulse_jitter_ms):
            raise ValueError("Recorded holds cannot be repeated or jittered")
        if not isinstance(self.pair_samples_ms, tuple) or any(
            not isinstance(row, tuple) or len(row) != 3
            or any(type(ms) is not int or ms <= 0 for ms in row) or row[1] < 20
            for row in self.pair_samples_ms
        ):
            raise ValueError("Invalid recorded button pair")
        if self.pair_samples_ms and (self.repeat != 2 or self.pulse_jitter_ms or self.gap_jitter_ms):
            raise ValueError("Recorded pairs require two taps without extra jitter")
        if self.repeat not in (1, 2):
            raise ValueError("Invalid button repeat")
        if self.pulse_jitter_ms < 0 or self.pulse - self.pulse_jitter_ms < 1:
            raise ValueError("Button hold range must remain positive")
        if self.repeat == 1:
            if self.gap or self.gap_jitter_ms:
                raise ValueError("Single tap cannot have a repeat gap")
        elif self.gap_jitter_ms < 0 or self.gap - self.gap_jitter_ms < 20:
            raise ValueError("Button gap must be at least 20 ms")
        if not 0 <= self.lead_max_ms <= 20:
            raise ValueError("Chord lead must stay within 0..20 ms")

    @classmethod
    def from_action(cls, spec, gesture, defaults, *, hold_samples_ms=()):
        repeat = gesture.get("repeat", 1)
        pairs = tuple(tuple(row) for row in spec.get("pair_samples_ms", ())) if repeat == 2 else ()
        holds = hold_samples_ms or tuple(spec.get("hold_samples_ms", ()))
        return cls(
            pulse=spec["pulse"],
            hold_samples_ms=holds,
            pair_samples_ms=pairs,
            repeat=repeat,
            gap=gesture.get("gap_ms", 0),
            pulse_jitter_ms=0 if holds or pairs else gesture.get(
                "pulse_jitter_ms", spec.get("pulse_jitter_ms", defaults.pulse_jitter_ms)
            ),
            gap_jitter_ms=0 if pairs else gesture.get("gap_jitter_ms", defaults.gap_jitter_ms if repeat > 1 else 0),
            lead_max_ms=gesture.get("lead_max_ms", defaults.lead_max_ms) if gesture.get("hold") else 0,
        )

    @property
    def hold_bounds(self) -> tuple[int, int]:
        if self.pair_samples_ms:
            holds = [ms for first, _, second in self.pair_samples_ms for ms in (first, second)]
            return min(holds), max(holds)
        if self.hold_samples_ms:
            return min(self.hold_samples_ms), max(self.hold_samples_ms)
        return _bounds(self.pulse, self.pulse_jitter_ms)

    @property
    def max_duration_ms(self) -> int:
        if self.pair_samples_ms:
            return self.lead_max_ms + max(map(sum, self.pair_samples_ms))
        return (
            self.lead_max_ms
            + self.repeat * self.hold_bounds[1]
            + (self.repeat - 1) * (self.gap + self.gap_jitter_ms)
        )

    def sample_hold(self, rng: Random) -> int:
        if self.hold_samples_ms:
            return rng.choice(self.hold_samples_ms)
        return sample_hold_ms(rng, self.pulse, self.pulse_jitter_ms)

    def sample(self, rng: Random) -> ButtonPlan:
        def draw(low, high):
            return rng.randint(low, high) if low != high else low

        if self.pair_samples_ms:
            # One ticket per observation preserves frequencies and within-pair correlation.
            first, gap, second = rng.choice(self.pair_samples_ms)
            return ButtonPlan((first, second), (gap,), draw(0, self.lead_max_ms))
        return ButtonPlan(
            holds_ms=tuple(self.sample_hold(rng) for _ in range(self.repeat)),
            gaps_ms=tuple(
                draw(self.gap - self.gap_jitter_ms, self.gap + self.gap_jitter_ms)
                for _ in range(self.repeat - 1)
            ),
            lead_ms=draw(0, self.lead_max_ms),
        )


@dataclass(frozen=True)
class ButtonDefaults:
    pulse_jitter_ms: int = DEFAULT_JITTER_MS
    gap_jitter_ms: int = 0
    lead_max_ms: int = 0

    def __post_init__(self):
        if any(type(x) is not int or not 0 <= x <= 20 for x in vars(self).values()):
            raise ValueError("Default button timing offsets must be integers within 0..20 ms")
