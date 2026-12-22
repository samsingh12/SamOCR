"""Word boxes: where each word of a line lies, from the recognizer's letter places and the ink of the line image."""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

import numpy as np

REACH = 1.5
BAND = (0.17, 0.83)
INK_SHARE = 0.45
LEAST_CONTRAST = 0.15


@dataclass
class Glyphs:
    """What the recognizer saw in one line image, in columns of that image as it read it: the text, each character's centre and
    probability, which columns hold ink, and how many columns of the cut line each of these columns stands for."""

    text: str
    centers: np.ndarray
    probs: np.ndarray
    ink: np.ndarray
    scale: float = 1.0


def ink_columns(image: np.ndarray) -> np.ndarray:
    """Columns of a line image (ink near 1, paper near 0) that hold ink in the band of the line itself, above and below left out."""
    h = image.shape[0]
    band = image[int(BAND[0] * h):max(int(BAND[0] * h) + 1, int(BAND[1] * h))]
    if band.size == 0:
        return np.zeros(image.shape[1], bool)
    paper, ink = float(np.median(band)), float(np.percentile(band, 99))
    if ink - paper < LEAST_CONTRAST:
        return np.zeros(image.shape[1], bool)
    return band.max(0) > paper + INK_SHARE * (ink - paper)


def letter_map(read: str, text: str) -> list[int | None]:
    """For each character of `text`, the character of `read` it stands for, or None for one added after reading (a tick-box sign)."""
    out: list[int | None] = [None] * len(text)
    for op, a0, a1, b0, b1 in difflib.SequenceMatcher(None, read, text, autojunk=False).get_opcodes():
        if op == "equal" or (op == "replace" and a1 - a0 == b1 - b0):
            for k in range(b1 - b0):
                out[b0 + k] = a0 + k
    return out


def spacing(glyphs: Glyphs) -> float:
    """The usual distance between neighbouring letters of a word."""
    steps = [glyphs.centers[k + 1] - glyphs.centers[k] for k in range(len(glyphs.text) - 1)
             if not glyphs.text[k].isspace() and not glyphs.text[k + 1].isspace()]
    return float(np.median(steps)) if steps else 13.0


def ink_runs(ink: np.ndarray) -> list[tuple[int, int]]:
    """Start and end of each run of ink columns."""
    cols = np.flatnonzero(ink)
    if not cols.size:
        return []
    cuts = np.flatnonzero(np.diff(cols) > 1)
    return list(zip(np.r_[cols[0], cols[cuts + 1]].tolist(), (np.r_[cols[cuts], cols[-1]] + 1).tolist()))


def extents(glyphs: Glyphs, groups: list[list[int]], step: float) -> list[tuple[float, float]]:
    """Left and right edge of each group of letters (the words in reading order). Each run of ink goes to the group with most letter
    centres in it (the nearer one if even), is cut halfway when two groups have two or more letters in it (touching words), and an ink run
    without a centre goes to the nearest group within REACH letters. A group with no ink keeps half a letter around its centres."""
    centers = [glyphs.centers[g] for g in groups]
    lo, hi = [float(c.min()) for c in centers], [float(c.max()) for c in centers]
    got = [[np.inf, -np.inf] for _ in groups]

    def take(j: int, a: float, b: float) -> None:
        got[j][0], got[j][1] = min(got[j][0], a), max(got[j][1], b)

    for s, e in ink_runs(glyphs.ink):
        inside = {j: int(((c >= s) & (c < e)).sum()) for j, c in enumerate(centers)}
        inside = {j: n for j, n in inside.items() if n}
        if sum(n >= 2 for n in inside.values()) >= 2:
            js = sorted(inside)
            cuts = [s] + [(hi[a] + lo[b]) / 2 for a, b in zip(js, js[1:])] + [e]
            for j, a, b in zip(js, cuts, cuts[1:]):
                take(j, a, b)
        elif inside:
            mid = (s + e) / 2
            take(max(inside, key=lambda j: (inside[j], -float(np.abs(centers[j] - mid).min()))), s, e)
        elif groups:
            gap = [max(lo[j] - e, s - hi[j], 0.0) for j in range(len(groups))]
            j = int(np.argmin(gap))
            if gap[j] <= REACH * step:
                take(j, s, e)
    return [(a, b) if a < b else (max(0.0, lo[j] - step / 2), hi[j] + step / 2) for j, (a, b) in enumerate(got)]


def spans(glyphs: Glyphs, text: str) -> list[tuple[int, int, float | None, float | None, float | None]]:
    """Each word of `text`, a line's final text, as (start, end, left, right, confidence): left and right in columns of the cut line,
    confidence the mean probability of its letters. A word with no letter the recognizer read (a tick-box sign) gets None for the last
    three."""
    places = letter_map(glyphs.text, text)
    found = []
    for m in re.finditer(r"\S+", text):
        found.append((m.start(), m.end(), [k for k in places[m.start():m.end()] if k is not None and not glyphs.text[k].isspace()]))
    edges = iter(extents(glyphs, [read for _, _, read in found if read], spacing(glyphs)))
    out = []
    for start, end, read in found:
        if not read:
            out.append((start, end, None, None, None))
            continue
        left, right = next(edges)
        out.append((start, end, left * glyphs.scale, right * glyphs.scale, float(np.mean(glyphs.probs[read]))))
    return out
