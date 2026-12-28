"""Cell text fixes that a table's columns make safe: a decimal point the reader dropped."""
from __future__ import annotations

import re

NUMBER = re.compile(r"^(?P<lead>[($\-\s]*)(?P<num>\d[\d,]*(?:\.\d+)?)(?P<tail>\s*%?\)?%?)$")
SPACED = re.compile(r"^(?P<lead>[($\-\s]*)(?P<int>\d[\d,]*) (?P<frac>\d+)(?P<tail>\s*%?\)?%?)$")
POINT_SHARE = 0.6
POINT_LEAST = 3
JOIN_DIGITS = False  # also put a point into a number read without gap or point (lost more on article tables than it won)


def decimals(text: str) -> int | None:
    """How many digits stand after the point of a number cell; None when the cell is no number."""
    m = NUMBER.match(text.strip())
    if not m:
        return None
    num = m["num"]
    return len(num.split(".")[1]) if "." in num else 0


def decimal_points(grid: list[list[str]], heads: int) -> list[list[str]]:
    """In a column whose numbers nearly all have the same count of digits after a point, a number without one gets it back:
    "26 4" (a gap where the point was) or "194" (no gap, digits enough) becomes "26.4" or "19.4"."""
    if not grid:
        return grid
    out = [list(row) for row in grid]
    for c in range(len(grid[0])):
        cells = [(r, grid[r][c].strip()) for r in range(heads, len(grid)) if c < len(grid[r])]
        counts = [decimals(t) for _, t in cells]
        known = [k for k in counts if k is not None]
        if len(known) < POINT_LEAST:
            continue
        pointed = [n for n in known if n]
        k = max(set(pointed), key=pointed.count) if pointed else 0
        if k == 0 or pointed.count(k) < POINT_LEAST or pointed.count(k) < len(pointed) or pointed.count(k) < POINT_SHARE * len(known):
            continue
        for (r, t), n in zip(cells, counts):
            spaced = SPACED.match(t)
            if spaced and len(spaced["frac"]) == k:
                out[r][c] = f"{spaced['lead']}{spaced['int']}.{spaced['frac']}{spaced['tail']}"
                continue
            m = NUMBER.match(t)
            if JOIN_DIGITS and n == 0 and m and "," not in m["num"] and len(m["num"]) > k:
                num = m["num"]
                out[r][c] = f"{m['lead']}{num[:-k]}.{num[-k:]}{m['tail']}"
    return out


DARK = 140
DASH_THIN = 0.3
DASH_WIDE = (0.35, 2.5)


def lone_stroke(region: "np.ndarray") -> bool:
    """One short level stroke of ink in the middle band of a cell and nothing else: a printed dash the line finder passed over.
    A rule running through the cell (ink at both sides), several marks or a tall mark are no dash."""
    import numpy as np
    ink = region < DARK
    h, w = ink.shape
    if h < 6 or w < 6 or not ink.any():
        return False
    if ink[:, 0].any() and ink[:, -1].any():
        return False
    cols = np.flatnonzero(ink.any(0))
    runs = np.split(cols, np.flatnonzero(np.diff(cols) > 2) + 1)
    big = [r for r in runs if ink[:, r].sum() >= 4]
    if len(big) != 1:
        return False
    run = big[0]
    rows = np.flatnonzero(ink[:, run].any(1))
    tall, wide = rows[-1] - rows[0] + 1, run[-1] - run[0] + 1
    middle = (rows[0] + rows[-1]) / 2 / h
    solid = ink[rows[0]:rows[-1] + 1, run[0]:run[-1] + 1].mean()
    return tall <= max(3, DASH_THIN * h) and DASH_WIDE[0] * h <= wide <= DASH_WIDE[1] * h and 0.25 <= middle <= 0.85 and solid >= 0.5


def ink_dashes(gray, grid: list[list[str]], spans: dict, boxes: dict, columns: list, heads: int) -> list[list[str]]:
    """Empty body cells of figure columns whose ink is one printed dash read "—"."""
    import numpy as np
    if gray is None or not grid or len(columns) != len(grid[0]):
        return grid
    hidden = {(r + i, c + j) for (r, c), (h, w) in spans.items() for i in range(h) for j in range(w)}
    out = [list(row) for row in grid]
    for r in range(heads, len(grid)):
        known = [boxes[(r, c)] for c in range(len(grid[r])) if (r, c) in boxes and grid[r][c].strip()]
        if not known:
            continue
        y0, y1 = float(np.median([b[1] for b in known])), float(np.median([b[3] for b in known]))
        for c in range(1, len(grid[r])):
            if grid[r][c].strip() or (r, c) in hidden or columns[c] is None:
                continue
            x0, x1 = columns[c]
            region = gray[max(0, int(y0)):int(y1) + 1, max(0, int(x0)):int(x1) + 1]
            if lone_stroke(region):
                out[r][c] = "—"
    return out
