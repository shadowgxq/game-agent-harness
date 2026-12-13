"""Read the visible EXP text on the calibrated 1024x768 HUD."""

import re
from dataclasses import dataclass

import numpy as np

# Seven rows of the white font. Top pixel in the low bit. No nearest-match guesses.
_GLYPHS = {
    (62, 65, 65, 65, 62): "0",
    (2, 127): "1",
    (66, 97, 81, 73, 70): "2",
    (34, 65, 73, 73, 54): "3",
    (24, 20, 18, 127, 16): "4",
    (39, 73, 73, 73, 49): "5",
    (62, 73, 73, 73, 50): "6",
    (1, 1, 97, 25, 7): "7",
    (54, 73, 73, 73, 54): "8",
    (38, 73, 73, 73, 62): "9",
    (64, 32): ",",
    (64,): ".",
    (127, 65): "[",
    (65, 127): "]",
    (66, 37, 18, 8, 36, 82, 33): "%",
}
_FORMAT = re.compile(r"(0|[1-9][0-9]{0,2}(?:,[0-9]{3})*)\[([0-9]{1,3})\.([0-9]{2})%\]")


def read_experience(strip: np.ndarray) -> tuple[int, int] | None:
    """Return visible total and hundredths of a percent, or None for unreadable."""
    if strip.shape != (8, 1024, 3):
        return None
    white = strip[:7, 410:610].min(axis=2) > 219
    columns = np.packbits(white, axis=0, bitorder="little")[0]
    ink = np.flatnonzero(columns)
    if not ink.size:
        return None
    groups = np.split(ink, np.flatnonzero(np.diff(ink) > 1) + 1)
    text = "".join(_GLYPHS.get(tuple(columns[g]), "?") for g in groups)
    match = _FORMAT.fullmatch(text)
    if not match:
        return None
    total, whole, fraction = match.groups()
    amount = int(total.replace(",", ""))
    bp = int(whole) * 100 + int(fraction)
    if bp > 10000 or (not amount and bp):
        return None
    return amount, bp


@dataclass
class Experience:
    """Require corroboration in distinct frames. Never reuse missing data."""

    previous: tuple | None = None
    previous_ms: int = -1
    accepted: tuple | None = None

    def update(self, state, now):
        reading = (state["level_signature"], state["exp_total"], state["exp_bp"])
        valid = None not in reading and now > self.previous_ms
        if valid and self.accepted and self.accepted[0] == reading[0]:
            _, amount, percent = self.accepted
            valid = (reading[1] >= amount and reading[2] >= percent
                     and (reading[1] != amount or reading[2] == percent))
        if valid and reading == self.previous and now - self.previous_ms <= 300:
            self.accepted = reading
        else:
            state["exp_total"] = state["exp_bp"] = None
        self.previous = reading if valid else None
        self.previous_ms = now
