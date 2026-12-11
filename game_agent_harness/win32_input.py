"""Windows independent SendInput backend with lease watchdog and foreground checks.

Refuses execution on non-Windows hosts unless an explicit test shim is provided.
Strictly separates SendInput API acceptance from game-side confirmation (docs/RISK_GUARD.md §4).
"""

from __future__ import annotations

import ctypes
import sys
import threading
from typing import Optional, Protocol, runtime_checkable

from game_agent_harness.clock import Clock
from game_agent_harness.contracts import Observation, ReleaseStatus
from game_agent_harness.input_service import (
    HeldControl,
    InputLease,
    InputRejectedError,
    InputSafetyEnforcer,
    InputSafetyLimits,
    ReleaseReport,
)

# Minimal Win32 virtual key map for calibrated single-player / sandbox skills.
WIN32_VK_MAP: dict[str, int] = {
    "left": 0x25,
    "up": 0x26,
    "right": 0x27,
    "down": 0x28,
    "space": 0x20,
    "shift": 0x10,
    "ctrl": 0x11,
    "alt": 0x12,
    "enter": 0x0D,
    "esc": 0x1B,
    **{chr(c): c for c in range(ord("A"), ord("Z") + 1)},
    **{chr(c).lower(): c for c in range(ord("A"), ord("Z") + 1)},
    **{str(d): ord(str(d)) for d in range(10)},
}


@runtime_checkable
class Win32ApiShim(Protocol):
    """Low-level Win32 input & foreground window API abstraction (ctypes on Windows; mock in tests)."""

    def get_foreground_window(self) -> int: ...

    def send_key_event(self, vk_code: int, *, is_key_up: bool) -> int:
        """Return number of events inserted into OS input stream (1 = accepted, 0 = failed)."""
        ...

    def send_mouse_move(self, x: float, y: float) -> int: ...


class _RealWin32Api:
    """Real Win32 user32.dll SendInput / GetForegroundWindow bridge (Windows only)."""

    INPUT_KEYBOARD = 1
    KEYEVENTF_KEYUP = 0x0002

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise RuntimeError("Real Win32 SendInput is only available on Windows (win32)")
        self._user32 = ctypes.windll.user32  # type: ignore[attr-defined]

    def get_foreground_window(self) -> int:
        return int(self._user32.GetForegroundWindow())

    def send_key_event(self, vk_code: int, *, is_key_up: bool) -> int:
        class KEYBDINPUT(ctypes.Structure):
            _fields_ = [
                ("wVk", ctypes.c_ushort),
                ("wScan", ctypes.c_ushort),
                ("dwFlags", ctypes.c_ulong),
                ("time", ctypes.c_ulong),
                ("dwExtraInfo", ctypes.c_void_p),
            ]

        class _INPUT_UNION(ctypes.Union):
            _fields_ = [("ki", KEYBDINPUT)]

        class INPUT(ctypes.Structure):
            _fields_ = [("type", ctypes.c_ulong), ("union", _INPUT_UNION)]

        flags = self.KEYEVENTF_KEYUP if is_key_up else 0
        inp = INPUT(
            type=self.INPUT_KEYBOARD,
            union=_INPUT_UNION(
                ki=KEYBDINPUT(wVk=vk_code, wScan=0, dwFlags=flags, time=0, dwExtraInfo=None)
            ),
        )
        return int(self._user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT)))

    def send_mouse_move(self, x: float, y: float) -> int:
        return int(self._user32.SetCursorPos(int(round(x)), int(round(y))))


class Win32SendInputService:
    """Independent Win32 SendInput service implementing InputBackend.

    - Requires explicit live_input=True and allowed environment_kind ('single_player' or 'sandbox').
    - Refuses 'offline_recording' unconditionally.
    - Runs an optional background lease watchdog thread so stalled callers still trigger release.
    """

    def __init__(
        self,
        clock: Clock,
        *,
        target_hwnd: int,
        environment_kind: str,
        live_input: bool,
        lease_duration_ms: int = 150,
        safety_limits: Optional[InputSafetyLimits] = None,
        api_shim: Optional[Win32ApiShim] = None,
        start_watchdog: bool = False,
        watchdog_poll_s: float = 0.01,
    ) -> None:
        if not live_input:
            raise PermissionError("Win32SendInputService requires explicit live_input=True")
        if environment_kind not in ("single_player", "sandbox"):
            raise PermissionError(
                f"Win32SendInputService refused for environment_kind={environment_kind!r}"
            )
        if lease_duration_ms <= 0:
            raise ValueError("lease_duration_ms must be > 0")

        self._clock = clock
        self._target_hwnd = int(target_hwnd)
        self._lease_duration_ms = lease_duration_ms
        self._safety = InputSafetyEnforcer(safety_limits)
        self._api: Win32ApiShim = api_shim if api_shim is not None else _RealWin32Api()
        self._lock = threading.Lock()
        self._min_valid_guard_epoch = 0
        self._active_lease: Optional[InputLease] = None
        self._held: dict[str, HeldControl] = {}
        self._stop_watchdog = threading.Event()
        self._watchdog_thread: Optional[threading.Thread] = None

        if start_watchdog:
            self._watchdog_thread = threading.Thread(
                target=self._watchdog_loop,
                args=(watchdog_poll_s,),
                daemon=True,
                name="win32-input-lease-watchdog",
            )
            self._watchdog_thread.start()

    def _watchdog_loop(self, poll_s: float) -> None:
        while not self._stop_watchdog.wait(poll_s):
            self.check_lease_expiry()

    def close(self) -> ReleaseReport:
        self._stop_watchdog.set()
        if self._watchdog_thread is not None:
            self._watchdog_thread.join(timeout=0.5)
        return self.release_owned_controls(reason="service_close")

    @property
    def held_controls(self) -> dict[str, HeldControl]:
        with self._lock:
            return dict(self._held)

    def _is_target_focused(self) -> bool:
        return self._api.get_foreground_window() == self._target_hwnd

    def grant_or_renew_lease(
        self,
        *,
        session_id: str,
        guard_epoch: int,
        observation: Observation,
        max_observation_age_ms: int,
    ) -> InputLease:
        with self._lock:
            now = self._clock.now_mono_ms()
            if not self._is_target_focused():
                raise InputRejectedError("Target window is not in foreground")
            if guard_epoch < self._min_valid_guard_epoch:
                raise InputRejectedError("Stale guard_epoch")
            if not observation.capture_backend_healthy:
                raise InputRejectedError("Capture backend unhealthy")
            if observation.age_ms(now) > max_observation_age_ms:
                raise InputRejectedError("Observation too old for lease renewal")

            lease = InputLease(
                session_id=session_id,
                guard_epoch=guard_epoch,
                granted_mono_ms=now,
                expires_mono_ms=now + self._lease_duration_ms,
                observation_id=observation.observation_id,
                observation_captured_mono_ms=observation.captured_mono_ms,
                revoked=False,
            )
            self._active_lease = lease
            return lease

    def revoke_lease(self, new_guard_epoch: int) -> None:
        with self._lock:
            if new_guard_epoch > self._min_valid_guard_epoch:
                self._min_valid_guard_epoch = new_guard_epoch
            if self._active_lease is not None:
                self._active_lease.revoked = True

    def press(
        self,
        control_id: str,
        *,
        kind: str = "key",
        press_id: str,
        session_id: str,
        guard_epoch: int,
        expires_mono_ms: int,
    ) -> None:
        if kind != "key":
            raise InputRejectedError("Win32SendInputService V3.0 initial version supports keyboard keys only")
        vk = WIN32_VK_MAP.get(control_id)
        if vk is None:
            raise InputRejectedError(f"Control {control_id!r} not in allowed WIN32_VK_MAP")

        with self._lock:
            now = self._clock.now_mono_ms()
            if not self._is_target_focused():
                raise InputRejectedError("Target window lost focus")
            if self._active_lease is None or not self._active_lease.is_active(now):
                raise InputRejectedError("No active input lease")
            if self._active_lease.session_id != session_id or guard_epoch != self._active_lease.guard_epoch:
                raise InputRejectedError("Lease session/epoch mismatch")
            if now >= expires_mono_ms:
                raise InputRejectedError("Action expired")
            if control_id in self._held:
                raise InputRejectedError(f"Key {control_id!r} already held")

            limit_reason = self._safety.check_and_record_press(control_id, now)
            if limit_reason is not None:
                raise InputRejectedError(f"Input safety limit triggered: {limit_reason}")

            inserted = self._api.send_key_event(vk, is_key_up=False)
            if inserted != 1:
                raise InputRejectedError(f"SendInput keydown returned {inserted} for {control_id!r}")

            self._held[control_id] = HeldControl(
                control_id=control_id,
                kind=kind,
                press_id=press_id,
                session_id=session_id,
                guard_epoch=guard_epoch,
                acquired_mono_ms=now,
                expires_mono_ms=expires_mono_ms,
            )

    def release(
        self,
        control_id: str,
        *,
        press_id: str,
        session_id: str,
        guard_epoch: int,
    ) -> None:
        vk = WIN32_VK_MAP.get(control_id)
        if vk is None:
            raise InputRejectedError(f"Control {control_id!r} not in WIN32_VK_MAP")
        with self._lock:
            held = self._held.get(control_id)
            if held is None:
                raise InputRejectedError(f"Key {control_id!r} is not held")
            if (
                held.session_id != session_id
                or held.guard_epoch != guard_epoch
                or held.press_id != press_id
            ):
                raise InputRejectedError("Ordinary release ownership mismatch")
            inserted = self._api.send_key_event(vk, is_key_up=True)
            if inserted != 1:
                raise InputRejectedError(f"SendInput keyup returned {inserted} for {control_id!r}")
            del self._held[control_id]

    def move_cursor(
        self,
        x: float,
        y: float,
        *,
        session_id: str,
        guard_epoch: int,
        expires_mono_ms: int,
    ) -> None:
        with self._lock:
            now = self._clock.now_mono_ms()
            if not self._is_target_focused():
                raise InputRejectedError("Target window lost focus")
            if self._active_lease is None or not self._active_lease.is_active(now):
                raise InputRejectedError("No active input lease")
            if self._active_lease.session_id != session_id or guard_epoch != self._active_lease.guard_epoch:
                raise InputRejectedError("Lease session/epoch mismatch")
            if now >= expires_mono_ms:
                raise InputRejectedError("Action expired")
            limit_reason = self._safety.check_and_record_cursor_move(float(x), float(y), now)
            if limit_reason is not None:
                raise InputRejectedError(f"Input safety limit triggered: {limit_reason}")
            self._api.send_mouse_move(x, y)

    def release_owned_controls(self, reason: str = "guard_stop") -> ReleaseReport:
        """Trusted safety release: never blocked by revoked lease, old epoch, or focus loss."""
        with self._lock:
            now = self._clock.now_mono_ms()
            requested = tuple(sorted(self._held.keys()))
            if not requested:
                return ReleaseReport(
                    reason=reason,
                    requested_controls=(),
                    api_accepted_controls=(),
                    failed_controls=(),
                    remaining_ledger_controls=(),
                    status=ReleaseStatus.API_ACCEPTED,
                    completed_mono_ms=now,
                    visible_evidence=None,
                )

            accepted: list[str] = []
            failed: list[str] = []
            for ctrl in requested:
                vk = WIN32_VK_MAP[ctrl]
                try:
                    inserted = self._api.send_key_event(vk, is_key_up=True)
                except Exception:  # noqa: BLE001
                    inserted = 0
                if inserted == 1:
                    del self._held[ctrl]
                    accepted.append(ctrl)
                else:
                    failed.append(ctrl)

            remaining = tuple(sorted(self._held.keys()))
            if not failed:
                status = ReleaseStatus.API_ACCEPTED
            elif accepted:
                status = ReleaseStatus.PARTIAL_FAILURE
            else:
                status = ReleaseStatus.FAILED

            return ReleaseReport(
                reason=reason,
                requested_controls=requested,
                api_accepted_controls=tuple(accepted),
                failed_controls=tuple(failed),
                remaining_ledger_controls=remaining,
                status=status,
                completed_mono_ms=now,
                visible_evidence=None,
            )

    def check_lease_expiry(self) -> Optional[ReleaseReport]:
        with self._lock:
            now = self._clock.now_mono_ms()
            lease_expired = (
                self._active_lease is not None
                and not self._active_lease.revoked
                and now >= self._active_lease.expires_mono_ms
            )
            any_hold_expired = any(now >= h.expires_mono_ms for h in self._held.values())
            if not (lease_expired or any_hold_expired):
                return None
            if self._active_lease is not None:
                self._active_lease.revoked = True
        return self.release_owned_controls(reason="lease_expired")
