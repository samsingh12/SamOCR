"""Lone dashes in tables, which the line finder passes over: short flat strokes in the ink left between the words."""
from __future__ import annotations

import numpy as np

from samocr.detector import Box
from samocr.pipeline import Line, Word
from samocr.table_net import lean

SHORTEST = 0.17
WINDOW = 0.3
THICKNESSES = (0.06, 0.1, 0.16)
FAINTEST = 12.0
STANDS_OUT = 0.3
EVEN = 0.4
CLEAR = 0.35
AROUND = 0.3
LONELY = 1.0
DOT = 0.4
BESIDE = 4.5
LEVEL = (0.3, 0.75)
LONGEST = 1.7
FLAT = 1.5
GOES_ON = 0.45
UNDER = 0.3
EM = 0.62
EN = 0.42
DOTS_HEIGHT = 0.25
DASHES = {"-", "–", "—", "―", "--", "−", "_", "�"}


def darkness(gray: np.ndarray, step: int) -> np.ndarray:
    """How much darker than the paper around it each pixel is, whatever the shade of that part of the table."""
    h, w = gray.shape
    rows, cols = max(1, round(h / step)), max(1, round(w / step))
    ys, xs = np.linspace(0, h, rows + 1).astype(int), np.linspace(0, w, cols + 1).astype(int)
    paper = np.array([[np.median(gray[a:b, c:d]) for c, d in zip(xs, xs[1:])] for a, b in zip(ys, ys[1:])], np.float32)
    return np.repeat(np.repeat(paper, np.diff(ys), 0), np.diff(xs), 1) - gray


def kind(length: float, body: float) -> str:
    return "—" if length >= EM * body else "–" if length >= EN * body else "-"


def goes_on(dark: np.ndarray, y: int, a: int, b: int, thick: int, body: float) -> bool:
    """Whether a stroke runs on to one side, as a piece of a ruled line does."""
    top, near, far = max(0, y - thick - 1), int(0.12 * body) + 1, int(1.1 * body)
    own = float(dark[max(0, y - thick):y + thick + 1, a:b].mean(1).max())
    sides = (dark[top:y + thick + 2, max(0, a - far):max(0, a - near)], dark[top:y + thick + 2, b + near:b + far])
    return any(side.shape[1] > 3 and float(side.mean(1).max()) > GOES_ON * own for side in sides)


def in_a_row(mask: np.ndarray, y: int, a: int, b: int, thick: int, body: float) -> bool:
    """Whether a stroke is one of a row of dots that leads the eye to a number."""
    level = mask[max(0, y - thick):y + thick + 1].any(0)
    count = lambda part: int((np.diff(np.concatenate([[0], part.astype(np.int8)])) == 1).sum())
    left, right = count(level[max(0, int(a - 1.7 * body)):max(0, a - 1)]), count(level[b + 1:int(b + 1.7 * body)])
    return max(left, right) > 1 or min(left, right) > 0


def only_dots(gray: np.ndarray, box: Box) -> bool:
    """Whether the ink where a word was read is a row of dots or a thin line low in its box, not letters."""
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    part = gray[max(0, y0):y1 + 1, max(0, x0):x1 + 1].astype(np.float32)
    if part.size < 20:
        return False
    paper, dark = np.percentile(part, 80), np.percentile(part, 1)
    ink = (part < (paper + dark) / 2).sum(1)
    if paper - dark < 25 or ink.sum() < 4:
        return False
    level = np.cumsum(ink) / ink.sum()
    top, bottom = int(np.searchsorted(level, 0.08)), int(np.searchsorted(level, 0.92))
    return bottom - top + 1 <= DOTS_HEIGHT * len(ink) and top + bottom >= len(ink)


def regions(mask: np.ndarray) -> list[list[int]]:
    """Boxes (x0, y0, x1, y1) of the connected parts of a mask."""
    runs: list[tuple[int, int, int]] = []
    parent: list[int] = []
    prev: list[int] = []

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for y in range(mask.shape[0]):
        edges = np.flatnonzero(np.diff(np.concatenate(([0], mask[y].astype(np.int8), [0]))))
        cur = []
        for x0, x1 in zip(edges[::2].tolist(), edges[1::2].tolist()):
            k = len(runs)
            runs.append((y, x0, x1))
            parent.append(k)
            for p in prev:
                if runs[p][1] < x1 and x0 < runs[p][2]:
                    a, b = root(k), root(p)
                    if a != b:
                        parent[a] = b
            cur.append(k)
        prev = cur
    found: dict[int, list[int]] = {}
    for k, (y, x0, x1) in enumerate(runs):
        g = found.setdefault(root(k), [x0, y, x1, y + 1])
        g[0], g[1], g[2], g[3] = min(g[0], x0), min(g[1], y), max(g[2], x1), max(g[3], y + 1)
    return list(found.values())


class BoxMeans:
    """Means over boxes up to `most` pixels wide around each pixel, all from one table of sums."""

    def __init__(self, values: np.ndarray, most: int):
        self.shape, self.pad = values.shape, most // 2 + 1
        self.total = np.cumsum(np.cumsum(np.pad(values, self.pad), 0, dtype=np.float64), 1)

    def __call__(self, tall: int, wide: int) -> np.ndarray:
        (h, w), top, left = self.shape, self.pad - tall // 2 - 1, self.pad - wide // 2 - 1
        a, b, c, d = (self.total[r:r + h, c:c + w] for r in (top, top + tall) for c in (left, left + wide))
        out = d - b
        out -= c
        out += a
        out /= tall * wide
        return out.astype(np.float32)


def flat_strokes(dark: np.ndarray, ink: float, body: float) -> list[tuple[int, int, int, int]]:
    """Short flat strokes (row, first and last column, thickness) that stand out from what is right above and below them, seen
    through the grain of a scan because whole pieces of a stroke are weighed, not pixels."""
    wide, best, thick = max(5, int(WINDOW * body)), None, None
    side = max(2, round(0.12 * body))
    heights = sorted({max(2, round(share * body)) for share in THICKNESSES})
    means = BoxMeans(dark, max(wide, side, *heights))
    beside = means(side, wide)
    for tall in heights:
        mean, off = means(tall, wide), tall // 2 + 1 + side // 2
        over, under = np.zeros_like(mean), np.zeros_like(mean)
        over[off:], under[:-off] = beside[:-off], beside[off:]
        gain = mean - np.maximum(np.maximum(over, under), 0)
        if best is None:
            best, thick = gain, np.full(gain.shape, tall, np.int32)
        else:
            thick, best = np.where(gain > best * 1.05, tall, thick), np.maximum(best, gain)
    strong = best >= max(FAINTEST, STANDS_OUT * ink)
    out = []
    for x0, y0, x1, y1 in regions(strong):
        part = best[y0:y1, x0:x1]
        y, x = np.unravel_index(int(np.argmax(part)), part.shape)
        y, x = int(y) + y0, int(x) + x0
        tall = int(thick[y, x])
        rows = slice(max(0, y - tall // 2), y - tall // 2 + tall)
        level = np.convolve(dark[rows].mean(0), np.ones(3) / 3, "same")
        least = 0.45 * float(level[max(0, x - wide // 3):x + wide // 3 + 1].mean())
        a, b = x, x
        while a > 0 and level[a - 1] >= least:
            a -= 1
        while b + 1 < len(level) and level[b + 1] >= least:
            b += 1
        out.append((y, a, b + 1, tall))
    return out


def end_of(dark: np.ndarray, y: int, x: int, step: int, tall: int, least: float, most: int) -> int:
    """How far a stroke runs from x to one side, followed a row up or down where the page leans."""
    top = max(0, y - tall // 2)
    for _ in range(most // 3 + 1):
        a, b = (x + 1, x + 4) if step > 0 else (x - 3, x)
        if a < 0 or b > dark.shape[1]:
            break
        tries = [(float(dark[t:t + tall, a:b].mean()), -abs(t - top), t) for t in (top - 1, top, top + 1) if 0 <= t <= dark.shape[0] - tall]
        level, _, best = max(tries)
        if level < least:
            break
        top, x = best, x + 3 * step
    return x


def dashes(gray: np.ndarray, lines: list[Line], slope: float = 0.0) -> list[Line]:
    """The dashes standing alone in the rows of a table whose text is `lines` and whose rows sink by `slope` to the right."""
    words = [w for line in lines for w in (line.words or [line])]
    text = [w for w in words if w.text.strip() not in DASHES]
    if len(text) < 4:
        return []
    body = float(np.median([w.box[3] - w.box[1] for w in text]))
    x0, y0 = max(0, int(min(w.box[0] for w in words) - body)), max(0, int(min(w.box[1] for w in words)))
    x1, y1 = int(max(w.box[2] for w in words) + body) + 1, int(max(w.box[3] for w in words)) + 1
    part = gray[y0:y1, x0:x1]
    if body < 6 or min(part.shape) < 8:
        return []
    dark = darkness(part, max(8, int(1.5 * body)))
    held = [w for line in lines if len(line.words or []) > 1 for w in line.words]
    boxes = [(max(0, int(w.box[1] - y0 - 0.1 * body)), max(0, int(w.box[3] - y0 + 0.1 * body)),
              max(0, int(w.box[0] - x0 - 0.15 * body)), max(0, int(w.box[2] - x0 + 0.15 * body))) for w in {id(w): w for w in text + held}.values()]
    ink = float(np.median([np.percentile(dark[a:b, c:d], 92) for a, b, c, d in boxes if b > a and d > c and dark[a:b, c:d].size]))
    clear = dark.copy()
    for a, b, c, d in boxes:
        clear[a:b, c:d] = 0
    found = []
    for y, a, b, tall in flat_strokes(clear, ink, body):
        rows = slice(max(0, y - tall // 2), y - tall // 2 + tall)
        level = float(clear[rows, a:b].mean())
        solid = np.flatnonzero(clear[rows, a:b].mean(0) > 0.5 * level)
        if not len(solid):
            continue
        a, b = a + int(solid[0]), a + int(solid[-1]) + 1
        long, profile = b - a, clear[rows, a:b].mean(0)
        level = float(profile.mean())
        if not max(4, SHORTEST * body) <= long <= LONGEST * body or long < FLAT * tall:
            continue
        if float(np.convolve(profile, np.ones(3) / 3, "valid").min()) < EVEN * level:
            continue
        most = int(LONGEST * body)
        if end_of(dark, y, b - 1, 1, tall, 0.5 * level, most) - end_of(dark, y, a, -1, tall, 0.5 * level, most) > most:
            continue
        reach = max(3, int(AROUND * body))
        up, left = max(0, rows.start - reach), max(0, a - reach)
        around = clear[up:rows.stop + reach, left:b + reach].clip(0)
        own = clear[max(0, rows.start - 1):rows.stop + 1, a:b].clip(0)
        noise = float(np.median(around)) * around.size
        if float(around.sum()) - noise > (1 + LONELY) * float(own.sum()):
            continue
        near = max(2, tall)
        over, under = clear[max(0, rows.start - near - reach):max(0, rows.start - near), a:b], clear[rows.stop + near:rows.stop + near + reach, a:b]
        if any(side.size and float(side.mean()) > CLEAR * level for side in (over, under)):
            continue
        if goes_on(clear, y, a, b, tall, body) or long < DOT * body and in_a_row(clear > 0.5 * level, y, a, b, tall, body):
            continue
        found.append((y + y0, a + x0, b + x0))
    flat = lambda y, x: y - slope * x
    places, lost, last = [], 0, max(flat((w.box[1] + w.box[3]) / 2, (w.box[0] + w.box[2]) / 2) for w in text)
    for y, a, b in found:
        at, short = flat(y, (a + b) / 2), b - a < DOT * body
        level = [w for w in text if LEVEL[0] <= (at - flat(w.box[1], (w.box[0] + w.box[2]) / 2)) / max(1.0, w.box[3] - w.box[1]) <= LEVEL[1]]
        row = sum(abs(at - flat(other, (c + d) / 2)) < 0.25 * body for other, c, d in found)
        over = [w for w in text if w.box[0] < b and w.box[2] > a]
        gap = (0.5 if short else 0.3) * body
        rows = [abs(y - (w.box[1] + w.box[3]) / 2) for w in over] + [abs(y - other) for other, c, d in found if other != y and c < b and d > a]
        if (not level and (row < 3 or at > last) or any(w.box[0] - gap < b and w.box[2] + gap > a for w in level)
                or not over or any(-0.3 * body < y - w.box[3] < UNDER * body for w in over) or short and min(rows) > BESIDE * body):
            lost += short
            continue
        places.append((y, a, b, short))
    if lost >= sum(short for *_, short in places):
        places = [p for p in places if not p[3]]
    out = []
    for y, a, b, _ in places:
        box = (float(a), float(y - 0.35 * body), float(b), float(y + 0.35 * body))
        out.append(Line(kind(b - a, body), box, 0.9, words=[Word(kind(b - a, body), box, 0.9)]))
    return out


def with_dashes(gray: np.ndarray, lines: list[Line]) -> list[Line]:
    """The table's lines with every lone dash on the page in place of those that were read."""
    found = dashes(gray, lines, lean([line for line in lines if line.text.strip() not in DASHES]))
    near = lambda a, b: a[0] < b[2] + 4 and a[2] > b[0] - 4 and a[1] < b[3] and a[3] > b[1]
    kept = [line for line in lines if line.text.strip() not in DASHES or not any(near(line.box, f.box) for f in found)]
    return kept + found
