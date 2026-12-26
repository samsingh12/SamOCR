"""The header of a table: which columns a heading covers and which rows a label fills, from the network's votes and the page."""
from __future__ import annotations

import math

import numpy as np

Place = tuple[int, int, int, int]
LEVEL = 0.3
RULE_BELOW = 1.2
RULE_GAP = 0.5
EDGE = 0.5
CENTRE = 6.0
FILL = 0.3
BARE = 1.0
LEAN = 0.0
LONE = 1.0
RULED = 2.0
STUB = 0.12


def above(a: np.ndarray, b: np.ndarray) -> bool:
    """a stands above b."""
    return b[1] >= a[3] - LEVEL * min(a[3] - a[1], b[3] - b[1])


def odds(p: float) -> float:
    p = min(max(p, 0.01), 0.99)
    return math.log(p / (1 - p))


def columns(place: list[Place], spots: np.ndarray, rest: list[int], heads: list[int], n: int) -> list[tuple[float, float]] | None:
    """Left and right edge of every column's text, from the body where it has some."""
    out = []
    for c in range(n):
        own = [k for k in rest if place[k][2:] == (c, c + 1)] or [k for k in heads if place[k][2:] == (c, c + 1)]
        if not own:
            return None
        out.append((float(spots[own, 0].min()), float(spots[own, 2].max())))
    return out if all(b[0] + b[1] > a[0] + a[1] for a, b in zip(out, out[1:])) else None


def likely(like: np.ndarray, x: float, mids: list[float]) -> tuple[int, int]:
    """The columns the votes give a heading, or the one it stands over."""
    best = int(like.argmax())
    if like[best] < 0.5:
        best = min(range(len(mids)), key=lambda c: abs(mids[c] - x))
    a, b = best, best + 1
    while a and like[a - 1] > 0.5:
        a -= 1
    while b < len(like) and like[b] > 0.5:
        b += 1
    return a, b


def levels(spots: np.ndarray, place: list[Place], heads: list[int]) -> list[float]:
    """The fewest lines across that part every two labels standing one above the other."""
    gaps = sorted((max(float(spots[a, 3]), float(spots[b, 1])), min(float(spots[a, 3]), float(spots[b, 1]))) for a in heads for b in heads
                  if a != b and above(spots[a], spots[b]) and max(place[a][2], place[b][2]) < min(place[a][3], place[b][3]))
    cuts = []
    while gaps:
        end = gaps[0][0]
        cuts.append((max(low for _, low in gaps if low <= end) + end) / 2)
        gaps = [g for g in gaps if g[1] > end]
    return cuts


def underlined(spot: np.ndarray, beside: np.ndarray, rules: list, cols: list[tuple[float, float]], body: float) -> list[float] | None:
    """How much of each column the rule drawn right under a heading covers; None without one that is this heading's alone."""
    runs: list[list[float]] = []
    for a, b in sorted((a, b) for y, a, b in rules if -LEVEL * body < y - spot[3] < RULE_BELOW * body):
        if runs and a - runs[-1][1] <= RULE_GAP * body:
            runs[-1][1] = max(runs[-1][1], b)
        else:
            runs.append([a, b])
    under = [r for r in runs if min(r[1], spot[2]) - max(r[0], spot[0]) > 0.5 * (spot[2] - spot[0])]
    if not under or any(under[0][0] < x < under[0][1] for x in (beside[:, 0] + beside[:, 2]) / 2):
        return None
    share = [min(1.0, max(0.0, min(under[0][1], b) - max(under[0][0], a)) / max(1.0, b - a)) for a, b in cols]
    return share if min(share) < 0.5 else None


def lay(scores: list[np.ndarray], free: list[bool]) -> list[tuple[int, int]] | None:
    """Runs of free columns for a row's headings, in order and apart, with the best sum of scores[heading][first, last + 1]."""
    n = len(free)
    front: list[tuple[float, list[tuple[int, int]]] | None] = [(0.0, [])] * (n + 1)
    for score in scores:
        ends: list[tuple[float, list[tuple[int, int]]] | None] = [None] * (n + 1)
        for i in range(n):
            if front[i] is None:
                continue
            for j in range(i + 1, n + 1):
                if not free[j - 1]:
                    break
                total = front[i][0] + score[i, j]
                if ends[j] is None or total > ends[j][0]:
                    ends[j] = (total, front[i][1] + [(i, j)])
        for j in range(1, n + 1):
            if ends[j - 1] is not None and (ends[j] is None or ends[j - 1][0] > ends[j][0]):
                ends[j] = ends[j - 1]
        front = ends
    return front[n][1] if front[n] else None


def shape_head(place: list[Place], spots: np.ndarray, is_head: list[bool], rules: list, body: float, tall: np.ndarray, wide: np.ndarray
               ) -> tuple[list[Place], dict[tuple[int, int], int]]:
    """Each cell's rows and columns with the header set right, and the empty places of the header as {(row, column): rows}.
    `tall` and `wide` are the chances that two cells share a row and a column."""
    rest = [k for k, h in enumerate(is_head) if not h]
    n = max(p[3] for p in place)
    first = min((place[k][0] for k in rest), default=0)
    heads = [k for k, p in enumerate(place) if is_head[k] and p[0] < first]
    cols = columns(place, spots, rest, heads, n) if n > 1 and len(heads) > 1 else None
    if cols is None:
        return place, {}
    like = np.stack([wide[:, [j for j in rest if place[j][2:] == (c, c + 1)] or [j for j in heads if place[j][2:] == (c, c + 1)]].mean(1) for c in range(n)], 1)
    old, place = place, list(place)
    middle, mids = (spots[:, 0] + spots[:, 2]) / 2, [(a + b) / 2 for a, b in cols]
    pitch = float(np.median(np.diff(mids)))
    for k in heads:
        place[k] = (*place[k][:2], *likely(like[k], middle[k], mids))
    cuts = levels(spots, place, heads)
    rows, at = len(cuts) + 1, {}
    for k in heads:
        top, bottom = spots[k, 1], spots[k, 3]
        at[k] = (sum(c < top + LEVEL * (bottom - top) for c in cuts), sum(c < bottom - LEVEL * (bottom - top) for c in cuts) + 1)
    for level in reversed(range(rows)):
        todo = sorted((k for k in heads if at[k][1] == level + 1), key=lambda k: middle[k])
        held = {c for k in heads if at[k][0] <= level < at[k][1] - 1 for c in range(*place[k][2:])}
        near: dict[int, int] = {}
        for m in heads:
            if m not in todo:
                for c in range(*place[m][2:]):
                    near[c] = min(near.get(c, m), m, key=lambda q: max(at[q][0] - level, level - at[q][1]))
        scores = []
        for k in todo:
            beside = [m for m in heads if m != k and at[m][0] < at[k][1] and at[m][1] > at[k][0]]
            drawn = underlined(spots[k], spots[beside], rules, cols, body)
            lean = LEAN if any(place[m][3] > 1 for m in beside) else LONE
            vote = [odds(like[k, c]) - (FILL * odds(tall[near[c], k]) if c in near else BARE) + (RULED * (2 * drawn[c] - 1) if drawn else 0.0) + lean for c in range(n)]
            score = np.full((n + 1, n + 1), -math.inf)
            for i in range(n):
                start = min(cols[i][0], spots[near[i], 0]) if i in near else cols[i][0]
                for j in range(i + 1, n + 1):
                    off = 0.0 if abs(spots[k, 0] - start) < EDGE * body else ((cols[i][0] + cols[j - 1][1]) / 2 - middle[k]) / pitch
                    score[i, j] = sum(vote[i:j]) - CENTRE * off * off
            scores.append(score)
        spans = lay(scores, [c not in held for c in range(n)])
        if spans is None:
            return old, {}
        for k, span in zip(todo, spans):
            place[k] = (*place[k][:2], *span)
    filled = {(r, c): k for k in heads for r in range(*at[k]) for c in range(*place[k][2:])}
    if len(filled) != sum((at[k][1] - at[k][0]) * (place[k][3] - place[k][2]) for k in heads):
        return old, {}
    for step in (1, -1):
        for k in sorted(heads, key=lambda k: -step * at[k][0]):
            r0, r1 = at[k]
            while 0 <= (r := r1 if step > 0 else r0 - 1) < rows and all((r, c) not in filled for c in range(*place[k][2:])):
                r0, r1 = min(r0, r), max(r1, r + 1)
                filled.update({(r, c): k for c in range(*place[k][2:])})
            at[k] = (r0, r1)
    for k, (r0, r1, c0, c1) in enumerate(place):
        place[k] = (*at[k], c0, c1) if k in at else (r0 - first + rows, r1 - first + rows, c0, c1)
    return place, {(0, c): rows for c in range(n) if rows > 1 and all((r, c) not in filled for r in range(rows))}


def stub_rows(place: list[Place], is_head: list[bool], tall: np.ndarray) -> list[Place]:
    """A label in the first column covers the empty places below it that the votes give it."""
    place = list(place)
    held = {r for r0, r1, c0, _ in place if c0 == 0 for r in range(r0, r1)}
    last = max(p[1] for p in place)
    for k, (r0, r1, c0, c1) in enumerate(place):
        if c0 or c1 > 1 or is_head[k]:
            continue
        while r1 < last and r1 not in held:
            beside = [j for j, p in enumerate(place) if p[0] <= r1 < p[1]]
            if not beside or tall[k, beside].mean() <= STUB:
                break
            r1 += 1
        place[k] = (r0, r1, c0, c1)
    return place
