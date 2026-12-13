"""Track summon uptime independently of the hotbar's reuse countdown."""

import cv2
import numpy as np

SUMMON_KEYS = {"siege_bomber": "q", "scurvy_summons": "r", "roll_of_the_dice": "e"}


def buff_visible(screen, slot):
    """Match the uncovered strip of a ready 30px hotbar icon in the 32px buff row."""
    if slot.shape != (30, 30, 3):
        return False
    strip = slot[2:8, 11:27]
    # Grid slots move as effects expire. Avoid the key label and timer digits.
    row = screen[4:10, 512:1024]
    scores = cv2.matchTemplate(row, strip, cv2.TM_CCOEFF_NORMED)[0]
    for x in range(477, 0, -32):
        if scores[x + 12] < 0.72:
            continue
        patch = row[:, x + 12 : x + 28]
        if cv2.absdiff(patch, strip).mean() < 51 and np.std(patch) > 12:
            return True
    return False


class SummonRotation:
    """Wait for an active or cooling observation before rearming a successful press."""

    def __init__(self, names):
        self.names = tuple(names)
        self.ready_since = {}
        self.deferred_until = {}
        self.last_press = {}
        self.attempts = {}
        self.seen_active = set()
        self.log = []

    def observe(self, state, ms):
        for name in self.names:
            if name in state.get("active_summons", ()):
                if name not in self.seen_active:
                    self.log.append((ms, name, "visible"))
                self.seen_active.add(name)
                self.attempts[name] = 0
                self.ready_since.pop(name, None)
            elif name not in state.get("visible_slots", ()):
                self.ready_since.pop(name, None)
            else:
                if name in self.seen_active:
                    self.log.append((ms, name, "expired"))
                    self.seen_active.remove(name)
                self.ready_since.setdefault(name, ms)

    def retry_after(self, name):
        # A failed cast while airborne must not disable the skill for the rest
        # of the session. Back off until the next opportunity on stable ground.
        failures = self.attempts.get(name, 0)
        return 5000 if failures < 2 else 15000 if failures == 2 else 30000

    def due(self, available, ms, *, nearby=True):
        choices = [
            name
            for name in self.names
            if name in available
            and name in self.ready_since
            and ms - self.ready_since[name] >= 300
            and ms >= self.deferred_until.get(name, 0)
            and (
                name not in self.last_press
                or ms - self.last_press[name] >= self.retry_after(name)
            )
        ]
        # On a tie establish a fixed summon near enemies, a mobile one while travelling.
        preferred = "siege_bomber" if nearby else "scurvy_summons"
        return min(choices, key=lambda name: (self.last_press.get(name, -1), name != preferred), default=None)

    def defer(self, name, ms):
        # No input was sent. Give combat a turn before asking for this cast again.
        self.deferred_until[name] = ms + 1800
        self.log.append((ms, name, "deferred"))

    def pressed(self, name, ms):
        self.ready_since.pop(name, None)
        self.last_press[name] = ms
        self.attempts[name] = self.attempts.get(name, 0) + 1
        self.log.append((ms, name, "pressed"))
