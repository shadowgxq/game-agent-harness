"""Bounded button timings, sampled once per action before any input is acquired."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, floor, isfinite
from random import Random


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

    def __post_init__(self):
        if any(type(x) is not int for k, x in vars(self).items() if k != "pulse"):
            raise ValueError("Button offsets and repeat count must be integers")
        if type(self.pulse) not in (int, float) or not isfinite(self.pulse) or self.pulse % 1 not in (0, 0.5):
            raise ValueError("Button hold center must be a finite whole or half millisecond")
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
    def from_action(cls, spec, gesture, defaults):
        repeat = gesture.get("repeat", 1)
        return cls(
            pulse=spec["pulse"],
            repeat=repeat,
            gap=gesture.get("gap_ms", 0),
            pulse_jitter_ms=gesture.get(
                "pulse_jitter_ms", spec.get("pulse_jitter_ms", defaults.pulse_jitter_ms)
            ),
            gap_jitter_ms=gesture.get("gap_jitter_ms", defaults.gap_jitter_ms if repeat > 1 else 0),
            lead_max_ms=gesture.get("lead_max_ms", defaults.lead_max_ms) if gesture.get("hold") else 0,
        )

    @property
    def hold_bounds(self) -> tuple[int, int]:
        # Preserve a half-ms demonstration median on an integer clock.
        if not self.pulse_jitter_ms:
            return round(self.pulse), round(self.pulse)
        return ceil(self.pulse - self.pulse_jitter_ms), floor(self.pulse + self.pulse_jitter_ms)

    @property
    def max_duration_ms(self) -> int:
        return (
            self.lead_max_ms
            + self.repeat * self.hold_bounds[1]
            + (self.repeat - 1) * (self.gap + self.gap_jitter_ms)
        )

    def sample(self, rng: Random) -> ButtonPlan:
        def draw(low, high):
            return rng.randint(low, high) if low != high else low

        lo, hi = self.hold_bounds
        return ButtonPlan(
            holds_ms=tuple(draw(lo, hi) for _ in range(self.repeat)),
            gaps_ms=tuple(
                draw(self.gap - self.gap_jitter_ms, self.gap + self.gap_jitter_ms)
                for _ in range(self.repeat - 1)
            ),
            lead_ms=rng.randint(0, self.lead_max_ms) if self.lead_max_ms else 0,
        )


@dataclass(frozen=True)
class ButtonDefaults:
    pulse_jitter_ms: int = 0
    gap_jitter_ms: int = 0
    lead_max_ms: int = 0

    def __post_init__(self):
        if any(type(x) is not int or not 0 <= x <= 20 for x in vars(self).values()):
            raise ValueError("Default button timing offsets must be integers within 0..20 ms")
