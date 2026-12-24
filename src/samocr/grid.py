"""Tables drawn with ruled lines: their grid, merged cells and the words in each cell."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass

import numpy as np

from samocr.detector import Box
from samocr.pipeline import Line

INK_BELOW_PAPER = 50
LOCAL = 1
SIDE = 2.5
UPRIGHT = 1.5
COVER = 0.6
THIN = 0.5
FULL = 0.9
UNDER = 0.75
FULL_LINES = 0.7
OPEN_ROWS = 2


@dataclass
class Grid:
    box: Box
    ys: list[float]
    xs: list[float]
    across: list[tuple[float, float, float]]
    down: list[tuple[float, float, float]]


def runs(mask: np.ndarray, length: int) -> list[tuple[int, int, int]]:
    """Runs of ink along each row at least `length` long, as (row, start, end)."""
    padded = np.zeros((mask.shape[0], mask.shape[1] + 2), np.int8)
    padded[:, 1:-1] = mask
    d = np.diff(padded, axis=1)
    rows, starts = np.nonzero(d == 1)
    _, ends = np.nonzero(d == -1)
    keep = ends - starts >= length
    return list(zip(rows[keep].tolist(), starts[keep].tolist(), ends[keep].tolist()))


def strokes(mask: np.ndarray, length: int, thick: float, gap: int = 3) -> list[tuple[float, float, float]]:
    """Long runs on neighbouring rows that overlap, merged into ruled lines no thicker than `thick`: (position, start, end)."""
    groups: list[list[float]] = []
    for row, start, end in sorted(runs(mask, length)):
        joined = False
        for g in reversed(groups):
            if row - g[4] > gap:
                break
            if start < g[3] and end > g[2]:
                g[0] += row
                g[1] += 1
                g[2], g[3], g[4] = min(g[2], start), max(g[3], end), row
                joined = True
                break
        if not joined:
            groups.append([row, 1, start, end, row, row])
        groups.sort(key=lambda g: g[4])
    return [(g[0] / g[1], g[2], g[3]) for g in groups if g[4] - g[5] + 1 <= thick]


def merged_positions(values: list[float], tol: float) -> list[float]:
    out: list[list[float]] = []
    for v in sorted(values):
        if out and v - out[-1][-1] <= tol:
            out[-1].append(v)
        else:
            out.append([v])
    return [float(np.mean(g)) for g in out]


def thinned(edges: list[float], least: float) -> list[float]:
    keep = [edges[0]]
    for e in edges[1:-1]:
        if e - keep[-1] >= least:
            keep.append(e)
    if len(edges) > 1:
        if keep[-1] != edges[0] and edges[-1] - keep[-1] < least:
            keep.pop()
        keep.append(edges[-1])
    return keep


def window(a: np.ndarray, size: int, op) -> np.ndarray:
    """np.maximum or np.minimum over a centred run of `size` pixels along each row."""
    b = np.pad(a, ((0, 0), (size // 2, size - 1 - size // 2)), constant_values=0 if op is np.maximum else 255)
    span = 1
    while span * 2 <= size:
        b = op(b[:, :-span], b[:, span:])
        span *= 2
    return op(b[:, :a.shape[1]], b[:, size - span:size - span + a.shape[1]])


def background(gray: np.ndarray, size: int) -> np.ndarray:
    """The page with its thin dark marks closed over: lines and letters go, filled bands and pictures stay."""
    g = np.ascontiguousarray(gray, dtype=np.uint8)
    for op in (np.maximum, np.minimum):
        g = window(g, size, op)
        g = np.ascontiguousarray(window(np.ascontiguousarray(g.T), size, op).T)
    return g


def grids(gray: np.ndarray, body: float, boxes: list[Box] | None = None) -> list[Grid]:
    """The ruled grids on a page picture: groups of drawn lines across and down that meet, with two or more of each."""
    thick = max(6.0, 0.4 * body)
    if LOCAL:
        ink = gray.astype(np.int16) < background(gray, 2 * int(thick) + 1).astype(np.int16) - INK_BELOW_PAPER
    else:
        ink = gray < float(np.percentile(gray, 90)) - INK_BELOW_PAPER
    wide, tall = ink.copy(), ink.copy()
    wide[1:] |= ink[:-1]
    wide[:-1] |= ink[1:]
    tall[:, 1:] |= ink[:, :-1]
    tall[:, :-1] |= ink[:, 1:]
    across = strokes(wide, max(12, int(SIDE * body)), thick)
    down = strokes(np.ascontiguousarray(tall.T), max(12, int(UPRIGHT * body)), thick)
    tol = max(3.0, 0.5 * body)
    lines = [("a", *s) for s in across] + [("d", *s) for s in down]
    parent = list(range(len(lines)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, (_, y, x0, x1) in enumerate(lines[:len(across)]):
        for j in range(len(across), len(lines)):
            _, x, y0, y1 = lines[j]
            if x0 - tol <= x <= x1 + tol and y0 - tol <= y <= y1 + tol:
                parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(len(lines)):
        groups.setdefault(find(i), []).append(i)
    out = []
    for members in groups.values():
        a = [lines[i][1:] for i in members if lines[i][0] == "a"]
        d = [lines[i][1:] for i in members if lines[i][0] == "d"]
        columns = merged_positions([x for x, _, _ in d], tol)
        a = [s for s in a if not stray(s, columns, tol, boxes or [], body)]
        if len(a) < 2 or len(d) < 2:
            continue
        ys = thinned(merged_positions([y for y, _, _ in a], tol), THIN * body)
        xs = thinned(merged_positions([x for x, _, _ in d], tol), THIN * body)
        if len(ys) < 3 or len(xs) < 3:
            continue
        box = (min(xs[0], min(x0 for _, x0, _ in a)), min(ys[0], min(y0 for _, y0, _ in d)),
               max(xs[-1], max(x1 for _, _, x1 in a)), max(ys[-1], max(y1 for _, _, y1 in d)))
        if (box[2] - box[0]) * (box[3] - box[1]) > 0.95 * gray.shape[0] * gray.shape[1]:
            continue
        out.append(Grid(box, ys, xs, a, d))
    return out


def stray(line: tuple[float, float, float], columns: list[float], tol: float, boxes: list[Box], body: float) -> bool:
    """A line across that crosses no column line and covers little of its column or lies under words, such as an underline."""
    at, start, end = line
    if any(start + tol < x < end - tol for x in columns):
        return False
    left = [x for x in columns if x <= start + tol]
    right = [x for x in columns if x >= end - tol]
    if not left or not right or end - start < FULL * (min(right) - max(left)):
        return True
    above = sorted((max(start, b[0]), min(end, b[2])) for b in boxes
                   if at - 0.5 * body <= b[3] <= at + 0.2 * body and min(end, b[2]) > max(start, b[0]))
    total, reach = 0.0, start
    for s0, s1 in above:
        if s1 > reach:
            total += s1 - max(s0, reach)
            reach = s1
    return total >= UNDER * (end - start)


def implied(grid: Grid, lines: list[Line], body: float) -> set[float]:
    """Row edges a table leaves undrawn: in a grid that rules no rows below its header, where most lines of text in the tall
    row fill every column, an edge before each such line."""
    cols, extra = len(grid.xs) - 1, set()
    if len(grid.ys) - 1 > OPEN_ROWS:
        return extra
    for r in range(len(grid.ys) - 1):
        places = [((w.box[1] + w.box[3]) / 2, bisect_right(grid.xs, (w.box[0] + w.box[2]) / 2) - 1) for line in lines
                  for w in (line.words or [line]) if grid.ys[r] <= (w.box[1] + w.box[3]) / 2 < grid.ys[r + 1]]
        bands = merged_positions([y for y, _ in places], 0.4 * body)
        full = [len({c for y, c in places if abs(y - b) <= 0.4 * body and 0 <= c < cols}) == cols for b in bands]
        if cols >= 2 and len(bands) >= 3 and sum(full) >= FULL_LINES * len(bands):
            extra |= {(bands[k - 1] + bands[k]) / 2 for k in range(1, len(bands)) if full[k]}
    return extra


def covered(segments: list[tuple[float, float, float]], at: float, lo: float, hi: float, tol: float) -> float:
    spans = sorted((max(lo, s), min(hi, e)) for p, s, e in segments if abs(p - at) <= tol and min(hi, e) > max(lo, s))
    total, reach = 0.0, lo
    for s, e in spans:
        if e > reach:
            total += e - max(s, reach)
            reach = e
    return total / max(1e-6, hi - lo)


def cells(grid: Grid, lines: list[Line], body: float) -> tuple[list[list[str]], dict[tuple[int, int], tuple[int, int]]] | None:
    """The grid's cells as text, merged where no line separates two cells; spans hold (rows, columns) for merged cells."""
    extra = implied(grid, lines, body)
    if extra:
        grid = Grid(grid.box, sorted(grid.ys + list(extra)), grid.xs, grid.across, grid.down)
    rows, cols, tol = len(grid.ys) - 1, len(grid.xs) - 1, max(3.0, 0.5 * body)
    parent = list(range(rows * cols))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for r in range(rows):
        for c in range(cols):
            if c + 1 < cols and covered(grid.down, grid.xs[c + 1], grid.ys[r], grid.ys[r + 1], tol) < COVER:
                parent[find(r * cols + c)] = find(r * cols + c + 1)
            if r + 1 < rows and grid.ys[r + 1] not in extra and covered(grid.across, grid.ys[r + 1], grid.xs[c], grid.xs[c + 1], tol) < COVER:
                parent[find(r * cols + c)] = find((r + 1) * cols + c)
    members: dict[int, list[int]] = {}
    for i in range(rows * cols):
        members.setdefault(find(i), []).append(i)
    owner = list(range(rows * cols))
    for group in members.values():
        rs, cs = [i // cols for i in group], [i % cols for i in group]
        if len(group) == (max(rs) - min(rs) + 1) * (max(cs) - min(cs) + 1):
            for i in group:
                owner[i] = min(rs) * cols + min(cs)
    words: dict[int, list[tuple[int, float, str]]] = {}
    for line in lines:
        for w in line.words or [line]:
            cx, cy = (w.box[0] + w.box[2]) / 2, (w.box[1] + w.box[3]) / 2
            r, c = bisect_right(grid.ys, cy) - 1, bisect_right(grid.xs, cx) - 1
            if 0 <= r < rows and 0 <= c < cols and w.text.strip():
                words.setdefault(owner[r * cols + c], []).append((round(cy / (0.7 * body)), w.box[0], w.text))
    if len(words) < 2 or sum(any(owner[r * cols + c] in words for c in range(cols)) for r in range(rows)) < 0.5 * rows:
        return None
    grid_text = [["" for _ in range(cols)] for _ in range(rows)]
    spans: dict[tuple[int, int], tuple[int, int]] = {}
    for top, group in {o: [i for i in range(rows * cols) if owner[i] == o] for o in set(owner)}.items():
        r0, c0 = divmod(top, cols)
        grid_text[r0][c0] = " ".join(t for _, _, t in sorted(words.get(top, [])))
        height = max(i // cols for i in group) - r0 + 1
        width = max(i % cols for i in group) - c0 + 1
        if height > 1 or width > 1:
            spans[(r0, c0)] = (height, width)
    return grid_text, spans


def filled(text: list[list[str]], spans: dict[tuple[int, int], tuple[int, int]]) -> float:
    """The share of a grid's cells (a merged cell counted once) that hold words."""
    hidden = {(r + i, c + j) for (r, c), (h, w) in spans.items() for i in range(h) for j in range(w) if i or j}
    shown = [t for r, row in enumerate(text) for c, t in enumerate(row) if (r, c) not in hidden]
    return sum(bool(t.strip()) for t in shown) / max(1, len(shown))


def inside(line: Line, box: Box) -> bool:
    x, y = (line.box[0] + line.box[2]) / 2, (line.box[1] + line.box[3]) / 2
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]
