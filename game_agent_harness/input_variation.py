"""Offline bounded mouse trajectory & keyboard timing simulation (docs/INPUT_VARIATION.md).

Pure math & deterministic FakeInput scheduling. Default mode is 'locked' (zero variation).
Never touches OS input devices.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib
import json
import math
import random
from typing import Any, Optional, Sequence

from game_agent_harness.clock import Clock
from game_agent_harness.contracts import GuardState, Observation
from game_agent_harness.input_service import FakeInputService, InputRejectedError
from game_agent_harness.risk_guard import RiskEvent, RiskGuard, VisibleAlert

GENERATOR_VERSION = "input_variation_v1"


class VariationError(ValueError):
    """Raised when variation parameters, bounds, geometry, or deadlines are invalid."""


class VariationMode(str, Enum):
    """Per-skill variation permission."""

    LOCKED = "locked"
    BOUNDED = "bounded"


@dataclass(frozen=True)
class Point2D:
    x: float
    y: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.x) and math.isfinite(self.y)):
            raise VariationError(f"Point2D coordinates must be finite: ({self.x}, {self.y})")


@dataclass(frozen=True)
class Rect2D:
    """Convex bounding rectangle R for mouse trajectories."""

    x_min: float
    y_min: float
    x_max: float
    y_max: float

    def __post_init__(self) -> None:
        vals = (self.x_min, self.y_min, self.x_max, self.y_max)
        if not all(math.isfinite(v) for v in vals):
            raise VariationError("Rect2D bounds must be finite")
        if self.x_min > self.x_max or self.y_min > self.y_max:
            raise VariationError("Rect2D requires x_min <= x_max and y_min <= y_max")

    def contains(self, p: Point2D, eps: float = 1e-9) -> bool:
        return (
            self.x_min - eps <= p.x <= self.x_max + eps
            and self.y_min - eps <= p.y <= self.y_max + eps
        )


@dataclass(frozen=True)
class ActionEnvelope:
    """Versioned execution envelope shared with Runtime and RiskGuard."""

    session_id: str
    guard_epoch: int
    plan_generation: int
    candidate_set_id: str
    observation_id: str
    action_id: str
    expires_mono_ms: int
    profile_id: str = "default_locked"
    generator_version: str = GENERATOR_VERSION
    master_seed: Optional[int] = None


@dataclass(frozen=True)
class MouseTrajectorySpec:
    p0: Point2D
    p3: Point2D
    bounds: Rect2D
    duration_ms: int
    dt_ms: int = 10
    mode: VariationMode = VariationMode.LOCKED
    max_offset: float = 0.0
    offset_ratio: float = 0.0
    max_samples: int = 500
    max_speed_px_per_ms: Optional[float] = None
    max_accel_px_per_ms2: Optional[float] = None


@dataclass(frozen=True)
class KeyPulseSpec:
    """Contract for a single non-overlapping key pulse."""

    key: str
    h_base_ms: int
    g_base_ms: int
    h_min_ms: int
    h_max_ms: int
    g_min_ms: int
    g_max_ms: int
    mode: VariationMode = VariationMode.LOCKED


@dataclass(frozen=True)
class TimingVariationParams:
    rho: float = 0.0
    alpha_h: float = 0.0
    alpha_g: float = 0.0

    def __post_init__(self) -> None:
        if not (0.0 <= self.rho < 1.0):
            raise VariationError(f"rho must be in [0, 1), got {self.rho}")
        if not (0.0 <= self.alpha_h < 1.0):
            raise VariationError(f"alpha_h must be in [0, 1), got {self.alpha_h}")
        if not (0.0 <= self.alpha_g < 1.0):
            raise VariationError(f"alpha_g must be in [0, 1), got {self.alpha_g}")


@dataclass(frozen=True)
class SimEvent:
    """Single immutable scheduled input event for FakeInput simulation."""

    scheduled_mono_ms: int
    seq: int
    kind: str  # "mouse_move", "keydown", "keyup"
    control_id: Optional[str] = None
    press_id: Optional[str] = None
    x: Optional[float] = None
    y: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "scheduled_mono_ms": self.scheduled_mono_ms,
            "seq": self.seq,
            "kind": self.kind,
            "control_id": self.control_id,
            "press_id": self.press_id,
            "x": None if self.x is None else round(self.x, 9),
            "y": None if self.y is None else round(self.y, 9),
        }


@dataclass(frozen=True)
class ScheduledPlan:
    """Immutable validated event table with reproducible SHA256 digest."""

    envelope: ActionEnvelope
    events: tuple[SimEvent, ...]
    events_hash: str
    control_points: Optional[tuple[Point2D, Point2D, Point2D, Point2D]] = None


def derive_stream_rng(envelope: ActionEnvelope, channel: str) -> random.Random:
    """Derive a reproducible independent PRNG stream via SHA256(canonical_json(...))."""
    if envelope.master_seed is None:
        raise VariationError("master_seed is required when mode is 'bounded'")
    canonical = json.dumps(
        [
            envelope.master_seed,
            envelope.generator_version,
            envelope.session_id,
            envelope.plan_generation,
            envelope.action_id,
            channel,
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(canonical).digest()
    seed_int = int.from_bytes(digest, "big")
    return random.Random(seed_int)


def _events_hash(events: Sequence[SimEvent]) -> str:
    payload = json.dumps(
        [ev.to_dict() for ev in events],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _solve_normal_interval(
    base: Point2D,
    normal: Point2D,
    max_abs: float,
    bounds: Rect2D,
) -> tuple[float, float]:
    """Solve I = [-max_abs, max_abs] ∩ {a : base + a*normal ∈ bounds} exactly."""
    lo = -max_abs
    hi = max_abs

    for coord, n_comp, c_min, c_max in (
        (base.x, normal.x, bounds.x_min, bounds.x_max),
        (base.y, normal.y, bounds.y_min, bounds.y_max),
    ):
        if abs(n_comp) <= 1e-15:
            if coord < c_min - 1e-12 or coord > c_max + 1e-12:
                raise VariationError("Base point lies outside convex bounds R")
            continue
        t1 = (c_min - coord) / n_comp
        t2 = (c_max - coord) / n_comp
        c_lo, c_hi = (t1, t2) if t1 <= t2 else (t2, t1)
        lo = max(lo, c_lo)
        hi = min(hi, c_hi)

    if lo > hi + 1e-12:
        raise VariationError(f"Empty feasible normal offset interval: [{lo}, {hi}]")
    if lo > hi:
        mid = 0.5 * (lo + hi)
        lo = hi = mid
    return lo, hi


def quintic_time_map(u: float) -> float:
    """s(u) = 10u^3 - 15u^4 + 6u^5 with s(0)=0, s(1)=1, s'(0)=s'(1)=s''(0)=s''(1)=0."""
    return (10.0 * u**3) - (15.0 * u**4) + (6.0 * u**5)


def eval_cubic_bezier(p0: Point2D, p1: Point2D, p2: Point2D, p3: Point2D, s: float) -> Point2D:
    mt = 1.0 - s
    c0 = mt**3
    c1 = 3.0 * (mt**2) * s
    c2 = 3.0 * mt * (s**2)
    c3 = s**3
    return Point2D(
        x=c0 * p0.x + c1 * p1.x + c2 * p2.x + c3 * p3.x,
        y=c0 * p0.y + c1 * p1.y + c2 * p2.y + c3 * p3.y,
    )


def _check_kinematic_envelope(
    p0: Point2D,
    p1: Point2D,
    p2: Point2D,
    p3: Point2D,
    duration_ms: int,
    max_speed: Optional[float],
    max_accel: Optional[float],
) -> None:
    """Conservative continuous upper-bound check for speed and acceleration."""
    if max_speed is None and max_accel is None:
        return
    # ||B'(s)|| <= 3 * max(||P1-P0||, ||P2-P1||, ||P3-P2||)
    seg_max = max(
        math.hypot(p1.x - p0.x, p1.y - p0.y),
        math.hypot(p2.x - p1.x, p2.y - p1.y),
        math.hypot(p3.x - p2.x, p3.y - p2.y),
    )
    b1_bound = 3.0 * seg_max
    # max |s'(u)| = 15/8 = 1.875 at u=0.5
    speed_bound = b1_bound * 1.875 / float(duration_ms)
    if max_speed is not None and speed_bound > max_speed:
        raise VariationError(
            f"Trajectory speed upper bound {speed_bound:.4f} exceeds max_speed {max_speed:.4f}"
        )

    if max_accel is not None:
        # ||B''(s)|| <= 6 * max(||P2 - 2P1 + P0||, ||P3 - 2P2 + P1||)
        d2_a = math.hypot(p2.x - 2.0 * p1.x + p0.x, p2.y - 2.0 * p1.y + p0.y)
        d2_b = math.hypot(p3.x - 2.0 * p2.x + p1.x, p3.y - 2.0 * p2.y + p1.y)
        b2_bound = 6.0 * max(d2_a, d2_b)
        # max |s''(u)| = 10 / sqrt(3) ≈ 5.77350269
        s2_max = 10.0 / math.sqrt(3.0)
        accel_bound = (b2_bound * (1.875**2) + b1_bound * s2_max) / float(duration_ms**2)
        if accel_bound > max_accel:
            raise VariationError(
                f"Trajectory accel upper bound {accel_bound:.4f} exceeds max_accel {max_accel:.4f}"
            )


def generate_mouse_trajectory(
    envelope: ActionEnvelope,
    spec: MouseTrajectorySpec,
    *,
    start_mono_ms: int,
    deadline_margin_ms: int = 1,
) -> ScheduledPlan:
    """Generate bounded cubic Bézier + quintic-timed mouse move events."""
    if spec.duration_ms <= 0 or spec.dt_ms <= 0:
        raise VariationError("duration_ms and dt_ms must be > 0")
    if spec.max_offset < 0 or spec.offset_ratio < 0:
        raise VariationError("max_offset and offset_ratio must be >= 0")
    if not spec.bounds.contains(spec.p0) or not spec.bounds.contains(spec.p3):
        raise VariationError("Endpoints P0 and P3 must lie inside convex bounds R")
    if start_mono_ms + spec.duration_ms >= envelope.expires_mono_ms - deadline_margin_ms + 1:
        raise VariationError("Mouse trajectory exceeds action expires_mono_ms deadline")

    dx = spec.p3.x - spec.p0.x
    dy = spec.p3.y - spec.p0.y
    dist = math.hypot(dx, dy)
    if dist == 0.0:
        # Zero distance -> 0 move events, no in-place jitter
        return ScheduledPlan(
            envelope=envelope,
            events=(),
            events_hash=_events_hash(()),
            control_points=(spec.p0, spec.p0, spec.p3, spec.p3),
        )

    n_steps = max(1, math.ceil(spec.duration_ms / spec.dt_ms))
    if n_steps > spec.max_samples:
        raise VariationError(f"Sample count {n_steps} exceeds max_samples={spec.max_samples}")

    normal = Point2D(-dy / dist, dx / dist)
    b1 = Point2D(spec.p0.x + dx / 3.0, spec.p0.y + dy / 3.0)
    b2 = Point2D(spec.p0.x + 2.0 * dx / 3.0, spec.p0.y + 2.0 * dy / 3.0)
    amplitude = min(spec.max_offset, spec.offset_ratio * dist)

    if spec.mode == VariationMode.LOCKED or amplitude == 0.0:
        a1 = 0.0
        a2 = 0.0
    else:
        rng = derive_stream_rng(envelope, "mouse_shape")
        lo1, hi1 = _solve_normal_interval(b1, normal, amplitude, spec.bounds)
        lo2, hi2 = _solve_normal_interval(b2, normal, amplitude, spec.bounds)
        a1 = rng.uniform(lo1, hi1)
        a2 = rng.uniform(lo2, hi2)

    p1 = Point2D(b1.x + a1 * normal.x, b1.y + a1 * normal.y)
    p2 = Point2D(b2.x + a2 * normal.x, b2.y + a2 * normal.y)

    if not spec.bounds.contains(p1) or not spec.bounds.contains(p2):
        raise VariationError("Generated control points fell outside convex bounds R")

    _check_kinematic_envelope(
        spec.p0,
        p1,
        p2,
        spec.p3,
        spec.duration_ms,
        spec.max_speed_px_per_ms,
        spec.max_accel_px_per_ms2,
    )

    events: list[SimEvent] = []
    for k in range(n_steps + 1):
        u = k / float(n_steps)
        t_ms = start_mono_ms + int(round(spec.duration_ms * u))
        if k == 0:
            pt = spec.p0
            t_ms = start_mono_ms
        elif k == n_steps:
            pt = spec.p3
            t_ms = start_mono_ms + spec.duration_ms
        else:
            pt = eval_cubic_bezier(spec.p0, p1, p2, spec.p3, quintic_time_map(u))
        events.append(
            SimEvent(
                scheduled_mono_ms=t_ms,
                seq=k,
                kind="mouse_move",
                x=pt.x,
                y=pt.y,
            )
        )

    ev_tuple = tuple(events)
    return ScheduledPlan(
        envelope=envelope,
        events=ev_tuple,
        events_hash=_events_hash(ev_tuple),
        control_points=(spec.p0, p1, p2, spec.p3),
    )


def generate_key_pulse_schedule(
    envelope: ActionEnvelope,
    pulses: Sequence[KeyPulseSpec],
    params: TimingVariationParams = TimingVariationParams(),
    *,
    start_mono_ms: int,
    deadline_margin_ms: int = 1,
) -> ScheduledPlan:
    """Generate non-overlapping single-key pulse schedule with bounded correlated timing."""
    if not pulses:
        raise VariationError("pulses must not be empty")

    any_bounded = any(p.mode == VariationMode.BOUNDED for p in pulses)
    hold_rng = derive_stream_rng(envelope, "key_hold") if any_bounded else None
    gap_rng = derive_stream_rng(envelope, "key_gap") if any_bounded else None

    z_hold = 0.0
    z_gap = 0.0
    cursor_ms = int(start_mono_ms)
    events: list[SimEvent] = []
    seq = 0

    for idx, pulse in enumerate(pulses):
        if not pulse.key.strip():
            raise VariationError("KeyPulseSpec.key must be non-empty")
        if pulse.h_base_ms <= 0 or pulse.g_base_ms < 0:
            raise VariationError("Require h_base_ms > 0 and g_base_ms >= 0")
        if pulse.h_min_ms <= 0 or pulse.h_min_ms > pulse.h_max_ms:
            raise VariationError("Invalid hold bounds [h_min_ms, h_max_ms]")
        if pulse.g_min_ms < 0 or pulse.g_min_ms > pulse.g_max_ms:
            raise VariationError("Invalid gap bounds [g_min_ms, g_max_ms]")

        if pulse.mode == VariationMode.LOCKED:
            h_ms = pulse.h_base_ms
            g_ms = pulse.g_base_ms
            if not (pulse.h_min_ms <= h_ms <= pulse.h_max_ms):
                raise VariationError(f"Locked h_base_ms={h_ms} outside [{pulse.h_min_ms}, {pulse.h_max_ms}]")
            if not (pulse.g_min_ms <= g_ms <= pulse.g_max_ms):
                raise VariationError(f"Locked g_base_ms={g_ms} outside [{pulse.g_min_ms}, {pulse.g_max_ms}]")
        else:
            # Verify entire possible continuous interval is contained in skill bounds BEFORE sampling.
            h_lo = pulse.h_base_ms * (1.0 - params.alpha_h)
            h_hi = pulse.h_base_ms * (1.0 + params.alpha_h)
            if h_lo < pulse.h_min_ms - 1e-9 or h_hi > pulse.h_max_ms + 1e-9:
                raise VariationError(
                    f"Hold variation range [{h_lo:.2f}, {h_hi:.2f}] exceeds skill bounds "
                    f"[{pulse.h_min_ms}, {pulse.h_max_ms}]"
                )
            g_lo = pulse.g_base_ms * (1.0 - params.alpha_g)
            g_hi = pulse.g_base_ms * (1.0 + params.alpha_g)
            if g_lo < pulse.g_min_ms - 1e-9 or g_hi > pulse.g_max_ms + 1e-9:
                raise VariationError(
                    f"Gap variation range [{g_lo:.2f}, {g_hi:.2f}] exceeds skill bounds "
                    f"[{pulse.g_min_ms}, {pulse.g_max_ms}]"
                )

            assert hold_rng is not None and gap_rng is not None
            eps_h = hold_rng.uniform(-1.0, 1.0)
            z_hold = params.rho * z_hold + (1.0 - params.rho) * eps_h
            h_ms = int(round(pulse.h_base_ms * (1.0 + params.alpha_h * z_hold)))

            if pulse.g_base_ms == 0:
                g_ms = 0
            else:
                eps_g = gap_rng.uniform(-1.0, 1.0)
                z_gap = params.rho * z_gap + (1.0 - params.rho) * eps_g
                g_ms = int(round(pulse.g_base_ms * (1.0 + params.alpha_g * z_gap)))

            # Post-quantization validation: hold must be strictly > 0 and within bounds.
            if h_ms <= 0 or not (pulse.h_min_ms <= h_ms <= pulse.h_max_ms):
                raise VariationError(f"Quantized hold {h_ms}ms invalid for bounds [{pulse.h_min_ms}, {pulse.h_max_ms}]")
            if not (pulse.g_min_ms <= g_ms <= pulse.g_max_ms):
                raise VariationError(f"Quantized gap {g_ms}ms invalid for bounds [{pulse.g_min_ms}, {pulse.g_max_ms}]")

        t_down = cursor_ms
        t_up = t_down + h_ms
        press_id = f"{envelope.action_id}_p{idx}"

        events.append(
            SimEvent(
                scheduled_mono_ms=t_down,
                seq=seq,
                kind="keydown",
                control_id=pulse.key,
                press_id=press_id,
            )
        )
        seq += 1
        events.append(
            SimEvent(
                scheduled_mono_ms=t_up,
                seq=seq,
                kind="keyup",
                control_id=pulse.key,
                press_id=press_id,
            )
        )
        seq += 1
        cursor_ms = t_up + g_ms

    # Total deadline check: last event strictly before expires_mono_ms - margin
    last_event_ms = events[-1].scheduled_mono_ms
    if last_event_ms >= envelope.expires_mono_ms - deadline_margin_ms + 1:
        raise VariationError(
            f"Key pulse schedule ends at {last_event_ms}ms, violating deadline {envelope.expires_mono_ms}ms"
        )

    # Deterministic ordering: time, then keyup before keydown, then seq
    kind_priority = {"keyup": 0, "mouse_move": 1, "keydown": 2}
    ordered = tuple(
        sorted(events, key=lambda e: (e.scheduled_mono_ms, kind_priority.get(e.kind, 9), e.seq))
    )
    return ScheduledPlan(
        envelope=envelope,
        events=ordered,
        events_hash=_events_hash(ordered),
    )


class SimulationScheduler:
    """FakeClock + FakeInput simulation scheduler enforcing Guard preemption & dispatch tolerance."""

    def __init__(
        self,
        clock: Clock,
        guard: RiskGuard,
        fake_input: FakeInputService,
        *,
        dispatch_tolerance_ms: int = 20,
    ) -> None:
        if not isinstance(fake_input, FakeInputService):
            raise TypeError("SimulationScheduler only accepts FakeInputService (never OS input)")
        if dispatch_tolerance_ms < 0:
            raise ValueError("dispatch_tolerance_ms must be >= 0")
        self._clock = clock
        self._guard = guard
        self._input = fake_input
        self._dispatch_tolerance_ms = dispatch_tolerance_ms

        self._active_plan: Optional[ScheduledPlan] = None
        self._cursor_index: int = 0
        self._last_status: str = "idle"  # "idle", "running", "completed", "interrupted"

    @property
    def last_status(self) -> str:
        return self._last_status

    @property
    def pending_count(self) -> int:
        if self._active_plan is None:
            return 0
        return len(self._active_plan.events) - self._cursor_index

    def load(self, plan: ScheduledPlan) -> None:
        if self._guard.state != GuardState.RUNNING or not self._guard.permission_granted:
            raise VariationError("Cannot load simulation plan unless RiskGuard is RUNNING")
        if plan.envelope.guard_epoch != self._guard.guard_epoch:
            raise VariationError("Plan guard_epoch does not match active RiskGuard epoch")
        self._active_plan = plan
        self._cursor_index = 0
        self._last_status = "running"

    def _clear_interrupted(self) -> None:
        if self._active_plan is not None:
            self._active_plan = None
            self._cursor_index = 0
            self._last_status = "interrupted"

    def tick(
        self,
        observation: Observation,
        *,
        window_focused: bool = True,
        emergency_stop: bool = False,
        visible_alerts: Sequence[VisibleAlert] = (),
    ) -> Optional[RiskEvent]:
        """Advance scheduler at current clock time; stop/expiry always wins over ordinary events."""
        now = self._clock.now_mono_ms()

        risk_ev = self._guard.evaluate_tick(
            observation,
            window_focused=window_focused,
            emergency_stop=emergency_stop,
            visible_alerts=visible_alerts,
            cancel_callback=self._clear_interrupted,
        )
        if risk_ev is not None:
            self._clear_interrupted()
            return risk_ev

        if self._active_plan is None:
            return None

        env = self._active_plan.envelope
        if (
            self._guard.state != GuardState.RUNNING
            or not self._guard.permission_granted
            or env.guard_epoch != self._guard.guard_epoch
            or now >= env.expires_mono_ms
        ):
            self._clear_interrupted()
            return self._guard.trigger_stop(
                "envelope_invalid_or_expired",
                observation=observation,
                cancel_callback=self._clear_interrupted,
            )

        events = self._active_plan.events
        while self._cursor_index < len(events):
            ev = events[self._cursor_index]
            if ev.scheduled_mono_ms > now:
                break

            # Dispatch lateness check: never burst to catch up
            if now - ev.scheduled_mono_ms > self._dispatch_tolerance_ms:
                self._clear_interrupted()
                return self._guard.trigger_stop(
                    "dispatch_tolerance_exceeded",
                    observation=observation,
                    detail=f"Event late by {now - ev.scheduled_mono_ms}ms > {self._dispatch_tolerance_ms}ms",
                )

            try:
                if ev.kind == "mouse_move":
                    assert ev.x is not None and ev.y is not None
                    self._input.move_cursor(
                        ev.x,
                        ev.y,
                        session_id=env.session_id,
                        guard_epoch=env.guard_epoch,
                        expires_mono_ms=env.expires_mono_ms,
                    )
                elif ev.kind == "keydown":
                    assert ev.control_id is not None and ev.press_id is not None
                    self._input.press(
                        ev.control_id,
                        kind="key",
                        press_id=ev.press_id,
                        session_id=env.session_id,
                        guard_epoch=env.guard_epoch,
                        expires_mono_ms=env.expires_mono_ms,
                    )
                elif ev.kind == "keyup":
                    assert ev.control_id is not None and ev.press_id is not None
                    self._input.release(
                        ev.control_id,
                        press_id=ev.press_id,
                        session_id=env.session_id,
                        guard_epoch=env.guard_epoch,
                    )
            except InputRejectedError as exc:
                self._clear_interrupted()
                return self._guard.trigger_stop(
                    "sim_input_rejected",
                    observation=observation,
                    detail=str(exc),
                )

            self._cursor_index += 1

        if self._active_plan is not None and self._cursor_index >= len(self._active_plan.events):
            self._active_plan = None
            self._cursor_index = 0
            self._last_status = "completed"
        return None
