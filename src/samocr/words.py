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
    text: str
    centers: np.ndarray
    probs: np.ndarray
    ink: np.ndarray
    scale: float = 1.0


def ink_columns(image: np.ndarray) -> np.ndarray:
    h = image.shape[0]
    band = image[int(BAND[0] * h):max(int(BAND[0] * h) + 1, int(BAND[1] * h))]
    if band.size == 0:
        return np.zeros(image.shape[1], bool)
    paper, ink = float(np.median(band)), float(np.percentile(band, 99))
    if ink - paper < LEAST_CONTRAST:
        return np.zeros(image.shape[1], bool)
    return band.max(0) > paper + INK_SHARE * (ink - paper)


def letter_map(read: str, text: str) -> list[int | None]:
    out: list[int | None] = [None] * len(text)
    for op, a0, a1, b0, b1 in difflib.SequenceMatcher(None, read, text, autojunk=False).get_opcodes():
        if op == "equal" or (op == "replace" and a1 - a0 == b1 - b0):
            for k in range(b1 - b0):
                out[b0 + k] = a0 + k
    return out


def spacing(glyphs: Glyphs) -> float:
    steps = [glyphs.centers[k + 1] - glyphs.centers[k] for k in range(len(glyphs.text) - 1)
             if not glyphs.text[k].isspace() and not glyphs.text[k + 1].isspace()]
    return float(np.median(steps)) if steps else 13.0


def ink_runs(ink: np.ndarray) -> list[tuple[int, int]]:
    cols = np.flatnonzero(ink)
    if not cols.size:
        return []
    cuts = np.flatnonzero(np.diff(cols) > 1)
    return list(zip(np.r_[cols[0], cols[cuts + 1]].tolist(), (np.r_[cols[cuts], cols[-1]] + 1).tolist()))


def extents(glyphs: Glyphs, groups: list[list[int]], step: float) -> list[tuple[float, float]]:
    centers = [glyphs.centers[g] for g in groups]
    lo, hi = [float(c.min()) for c in centers], [float(c.max()) for c in centers]
    got = [[np.inf, -np.inf] for _ in groups]

    def take(j: int, a: float, b: float) -> None:
        got[j][0], got[j][1] = min(got[j][0], a), max(got[j][1], b)

    # the letters of all words in one sorted array: each ink run finds the letters inside it by two binary searches instead of a
    # pass over every word (the same counts, in the same word order, as testing each word's letters)
    flat = np.concatenate(centers) if centers else np.zeros(0)
    owner = np.repeat(np.arange(len(centers)), [len(c) for c in centers])
    order = np.argsort(flat, kind="stable")
    flat, owner = flat[order], owner[order]
    lo_a, hi_a = np.array(lo, float), np.array(hi, float)
    for s, e in ink_runs(glyphs.ink):
        i0, i1 = int(np.searchsorted(flat, s, "left")), int(np.searchsorted(flat, e, "left"))
        if i1 > i0:
            js, ns = np.unique(owner[i0:i1], return_counts=True)
            inside = dict(zip(js.tolist(), ns.tolist()))
        else:
            inside = {}
        if sum(n >= 2 for n in inside.values()) >= 2:
            js = sorted(inside)
            cuts = [s] + [(hi[a] + lo[b]) / 2 for a, b in zip(js, js[1:])] + [e]
            for j, a, b in zip(js, cuts, cuts[1:]):
                take(j, a, b)
        elif inside:
            mid = (s + e) / 2
            take(max(inside, key=lambda j: (inside[j], -float(np.abs(centers[j] - mid).min()))), s, e)
        elif groups:
            gap = np.maximum(np.maximum(lo_a - e, s - hi_a), 0.0)
            j = int(np.argmin(gap))
            if gap[j] <= REACH * step:
                take(j, s, e)
    out = [(a, b) if a < b else (max(0.0, lo[j] - step / 2), hi[j] + step / 2) for j, (a, b) in enumerate(got)]
    for j in range(len(out) - 1):
        (a, b), (c, d) = out[j], out[j + 1]
        if b > c:
            cut = (hi[j] + lo[j + 1]) / 2
            out[j], out[j + 1] = (c if c <= lo[j] else a, cut), (cut, b if b >= hi[j + 1] else d)
    return out


def spans(glyphs: Glyphs, text: str) -> list[tuple[int, int, float | None, float | None, float | None]]:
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
