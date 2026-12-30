"""Typewritten pages: every letter takes the same width there, so the blanks between two words can be counted."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

LEAST = 12  # words of two letters and more that it takes to tell
MISFIT = 0.16  # how far, in letters, a typewritten word's width may be from one width per letter (the middle word); print is off by 0.2 and more
BLANK: ContextVar[float] = ContextVar("blank", default=0.0)


def one_blank(lines: list) -> float:
    """The widest gap that one blank leaves between two words of typewritten lines, in pixels, halfway to that of two blanks; 0 for printed ones."""
    sizes = np.array([(len(w.text), w.box[2] - w.box[0]) for line in lines for w in line.words if len(w.text) > 1], float).reshape(-1, 2)
    if len(sizes) < LEAST:
        return 0.0
    letters, wide = sizes.T
    good = np.ones(len(sizes), bool)
    for _ in range(3):
        if np.ptp(letters[good]) < 2:
            return 0.0
        step, edge = np.polyfit(letters[good], wide[good], 1)
        off = np.abs(wide - step * letters - edge)
        good = off <= max(3 * float(np.median(off)), 0.05 * step)
    return float(1.5 * step - edge) if edge < 0 and np.median(off) < MISFIT * step else 0.0  # a letter's ink is narrower than its place


@contextmanager
def typed(lines: list) -> Iterator[None]:
    """While a page is laid out: words that one blank parts on it stay together, however wide a typewriter's blank is (`BLANK`)."""
    token = BLANK.set(one_blank(lines))
    try:
        yield
    finally:
        BLANK.reset(token)
