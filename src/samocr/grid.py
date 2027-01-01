"""Tables drawn with ruled lines: their grid, merged cells and the words in each cell."""
from __future__ import annotations

import re
from bisect import bisect_right
from dataclasses import dataclass, replace

import numpy as np

from samocr.detector import Box
from samocr.pipeline import Line

INK_BELOW_PAPER = 50
SIDE = 2.5
UPRIGHT = 1.5
COVER = 0.6
THIN = 0.5
FULL = 0.9
UNDER = 0.75
FULL_LINES = 0.7
OPEN_ROWS = 2
ONE_COLUMN_ROWS = 3
OPEN_SIDES = 1.5
SIDE_LINES = 0.2
OPEN_ENDS = 1.0
PALE = 8
PALE_NOISE = 5.0
PALE_RUN = 1.0
PALE_SIDE = 4.0
PALE_THICK = 0.25
PALE_EVEN = 0.9
PALE_CLEAR = 20
PALE_OPEN = 0.3
SHADE = 5
SHADE_NOISE = 4.0
SHADE_SEEN = 0.4
FAINT_COVER = 0.4
SHADE_SIDE = 2.5
BANDS = 1.2
MEND = 0.3
MEND_OFF = 3.0
MEND_OVER = 1.0
BAND_EVEN = 25
BAND_ROWS = 0.2
HEADED = (3, 0.6)  # words in so many cells of the first row that has any, and in this share of the columns, are a table's heading


@dataclass
class Grid:
    box: Box
    ys: list[float]
    xs: list[float]
    across: list[tuple[float, float, float]]
    down: list[tuple[float, float, float]]
    faint: bool = False


def window(a: np.ndarray, size: int, op) -> np.ndarray:
    """np.maximum or np.minimum over a centred run of `size` pixels along each row."""
    b = np.pad(a, ((0, 0), (size // 2, size - 1 - size // 2)), constant_values=0 if op is np.maximum else 255)
    span = 1
    while span * 2 <= size:
        b = op(b[:, :-span], b[:, span:])
        span *= 2
    return op(b[:, :a.shape[1]], b[:, size - span:size - span + a.shape[1]])


def runs(mask: np.ndarray, length: int) -> list[tuple[int, int, int]]:
    """Runs of ink along each row at least `length` long, as (row, start, end)."""
    step = max(1, length // 4)
    some = mask[:, ::step]  # a run that long covers four of these columns one after the other
    held = some[:, 3:] & some[:, 2:-1] & some[:, 1:-2] & some[:, :-3] if length >= 4 else some
    rows = np.flatnonzero(held.any(axis=1))
    padded = np.zeros((len(rows), mask.shape[1] + 2), bool)
    padded[:, 1:-1] = mask[rows]
    turns = np.flatnonzero(padded[:, 1:] != padded[:, :-1])  # where ink begins, where it ends, and so on
    row, start = np.divmod(turns[::2], mask.shape[1] + 1)
    size = turns[1::2] - turns[::2]
    keep = size >= length
    return list(zip(rows[row[keep]].tolist(), start[keep].tolist(), (start[keep] + size[keep]).tolist()))


def strokes(mask: np.ndarray, length: int, thick: float, gap: int = 3) -> list[tuple[float, float, float]]:
    """Long runs on neighbouring rows that overlap, merged into ruled lines no thicker than `thick`: (position, start, end)."""
    groups: list[list[float]] = []  # kept in order of their last row, as a stable sort would leave them
    for row, start, end in sorted(runs(mask, length)):
        joined = False
        for i in range(len(groups) - 1, -1, -1):
            g = groups[i]
            if row - g[4] > gap:
                break
            if start < g[3] and end > g[2]:
                last = g[4]
                g[0] += row
                g[1] += 1
                g[2], g[3], g[4] = min(g[2], start), max(g[3], end), row
                if last != row:  # its last row is now the latest: it goes just before the groups that already end on this row
                    del groups[i]
                    at = len(groups)
                    while at > 0 and groups[at - 1][4] == row:
                        at -= 1
                    groups.insert(at, g)
                joined = True
                break
        if not joined:
            groups.append([row, 1, start, end, row, row])
    return [(g[0] / g[1], g[2], g[3]) for g in groups if g[4] - g[5] + 1 <= thick]


def mended(lines: list[tuple[float, float, float]], gap: float) -> list[tuple[float, float, float]]:
    """Ruled lines with the pieces of a broken one joined: on the same row, no more than `gap` between them."""
    out: list[list[float]] = []
    for at, start, end in sorted(lines, key=lambda s: s[1]):
        near = [o for o in out if abs(o[0] - at) <= MEND_OFF and -MEND_OVER * gap <= start - o[2] <= gap]
        if near:
            o = min(near, key=lambda o: abs(o[0] - at))
            o[0] = (o[0] * (o[2] - o[1]) + at * (end - start)) / (o[2] - o[1] + end - start)
            o[2] = max(o[2], end)
        else:
            out.append([at, start, end])
    return [(at, start, end) for at, start, end in out]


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


def background(gray: np.ndarray, size: int) -> np.ndarray:
    """The page with its thin dark marks closed over: lines and letters go, filled bands and pictures stay."""
    g = np.ascontiguousarray(gray, dtype=np.uint8)
    for op in (np.maximum, np.minimum):
        g = window(g, size, op)
        g = np.ascontiguousarray(window(np.ascontiguousarray(g.T), size, op).T)
    return g


def rules(gray: np.ndarray, body: float) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]]]:
    """The drawn lines on a page picture: across (y, x0, x1) and down (x, y0, y1)."""
    thick = max(6.0, 0.4 * body)
    ink = gray.astype(np.int16) < background(gray, 2 * int(thick) + 1).astype(np.int16) - INK_BELOW_PAPER
    wide, tall = ink.copy(), ink.copy()
    wide[1:] |= ink[:-1]
    wide[:-1] |= ink[1:]
    tall[:, 1:] |= ink[:, :-1]
    tall[:, :-1] |= ink[:, 1:]
    across = mended(strokes(wide, max(12, int(SIDE * body)), thick), MEND * body)
    down = mended(strokes(np.ascontiguousarray(tall.T), max(12, int(UPRIGHT * body)), thick), MEND * body)
    return across, [line for line in down if not between_letters(gray, line, int(2 * thick))]


def between_letters(gray: np.ndarray, line: tuple[float, float, float], reach: int) -> bool:
    """A line down that is the strip between two light letters on a dark band: at its ends the band runs on to both sides."""
    x, y0, y1 = (int(round(v)) for v in line)
    beside = gray[y0:y1, max(0, x - reach):x + reach + 1].astype(np.int16)
    even = np.abs(beside - np.median(gray[y0:y1, x])) < BAND_EVEN
    return float((even.mean(1) >= 0.9).mean()) > BAND_ROWS


def faint(gray: np.ndarray, body: float, drawn: tuple[list, list]) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]]]:
    """Pale lines and the edges of shaded cells, across and down: what a table may show in place of drawn lines."""
    across, down = shades(gray, body)
    return across + pale(gray, body, drawn[0], PALE_SIDE), down + pale(np.ascontiguousarray(gray.T), body, drawn[1], UPRIGHT)


def averaged(a: np.ndarray, size: int) -> np.ndarray:
    """The mean of a uint8 picture over a centred run of `size` pixels along each row."""
    padded = np.pad(a, ((0, 0), (size // 2 + 1, size - 1 - size // 2)), mode="edge")
    total = np.cumsum(padded, axis=1, dtype=np.int32)
    return (total[:, size:] - total[:, :-size]).astype(np.float32) / size


def upper_quarter(a: np.ndarray) -> np.floating:
    """np.percentile(a, 75) of a 1-D array, from the two values it lies between (np.partition), interpolated as numpy does
    (in the array's own type: the weight cast to it, from the far end when it is at least a half)."""
    at = 0.75 * (len(a) - 1)
    lo = int(at)
    hi = min(lo + 1, len(a) - 1)
    part = np.partition(a, [lo, hi]) if hi > lo else np.partition(a, lo)
    t = a.dtype.type(at - lo)
    below, above = part[lo], part[hi]
    diff = above - below
    return above - diff * (1 - t) if t >= 0.5 else below + diff * t


def pale(gray: np.ndarray, body: float, found: list[tuple[float, float, float]], side: float) -> list[tuple[float, float, float]]:
    """Lines across too faint for `rules`: rows that are, all along, a little darker than the paper on both sides of them."""
    level = averaged(gray, max(9, int(PALE_RUN * body)))
    step = max(4, int(round(0.2 * body)))
    beside = np.full(gray.shape, -1.0, np.float32)
    beside[step:-step] = np.minimum(level[:-2 * step], level[2 * step:])
    contrast = beside - level
    noise = 1.48 * float(np.median(np.abs(level[step:][::3, ::3] - level[:-step][::3, ::3])))
    mask = contrast > max(PALE, PALE_NOISE * noise)
    mask[1:-1] |= mask[:-2] & mask[2:]
    out = []
    near = None  # the mean of 5 pixels along each row of the whole page, made when a line first needs it
    for y, x0, x1 in strokes(mask, max(20, int(side * body)), max(6.0, PALE_THICK * body)):
        if any(abs(y - at) <= 0.3 * body and s <= x0 + 0.5 * body and e >= x1 - 0.5 * body for at, s, e in found):
            continue
        top = max(0, int(y) - 1)
        r = top + int(np.argmax(contrast[top:min(len(gray), int(y) + 3), x0:x1].mean(axis=1)))
        around = beside[r, x0:x1]
        if 2 <= x0 and x1 + 2 <= gray.shape[1] and 1 <= r and r + 2 <= len(gray):  # away from the page's edges: the same means
            if near is None:
                near = averaged(gray, 5)
            line = near[r - 1:r + 2, x0:x1].min(axis=0)
        else:
            left = max(0, x0 - 2)  # the mean of 5 pixels reaches 2 beyond the line
            line = averaged(gray[max(0, r - 1):r + 2, left:x1 + 2], 5)[:, x0 - left:x1 - left].min(axis=0)
        clear = around >= upper_quarter(around) - PALE_CLEAR
        least = 0.5 * float(contrast[r, x0:x1][clear].mean())
        if clear.mean() >= PALE_OPEN and float((around - line > least)[clear].mean()) >= PALE_EVEN:
            seen = np.maximum(level[r - step, x0:x1], level[r + step, x0:x1]) - line > least
            out += [(y, x0 + a, x0 + b) for a, b in solid(seen, max(5, int(0.5 * body))) if b - a >= side * body]
    return out


def solid(dark: np.ndarray, size: int) -> list[tuple[int, int]]:
    """The stretches of a line at which it is really dark: mostly dark pixels in every `size` of them."""
    total = np.concatenate([[0], np.cumsum(dark)])
    starts = np.flatnonzero(total[size:] - total[:-size] >= 0.8 * size)
    held = np.zeros(len(dark) + 1, np.int32)
    held[starts] += 1
    held[starts + size] -= 1
    out = []
    for _, a, b in runs(np.cumsum(held)[None, :-1] > 0, 1):
        marks = a + np.flatnonzero(dark[a:b])
        out.append((int(marks[0]), int(marks[-1]) + 1))
    return out


def even(level: np.ndarray, size: int, most: float) -> bool:
    """Whether the brightness along an edge changes only from one filled cell to the next."""
    size = min(len(level), size)
    padded = np.pad(level, (size // 2, size - 1 - size // 2), mode="edge")
    around = np.median(np.lib.stride_tricks.sliding_window_view(padded, size), axis=1)
    return float((np.abs(level - around) <= most).mean()) >= PALE_EVEN


def shades(gray: np.ndarray, body: float) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]]]:
    """The long straight edges of filled bands and cells: across (y, x0, x1) and down (x, y0, y1)."""
    b = max(4, int(round(0.2 * body)))
    h, w = gray.shape[0] // b, gray.shape[1] // b
    blocks = gray[:h * b, :w * b].reshape(h, b, w, b).swapaxes(1, 2).reshape(h, w, b * b)
    quarters = [3 * b * b // 4, b * b // 4]
    light, dark = np.moveaxis(np.partition(blocks, quarters, axis=2)[:, :, quarters], 2, 0)
    light, dark = background(light, 5).astype(np.int16), 255 - background(255 - dark, 5).astype(np.int16)
    out: tuple[list, list] = ([], [])
    for edges, plain, inked, side in ((out[0], light, dark, SHADE_SIDE), (out[1], light.T, dark.T, UPRIGHT)):
        step = np.zeros(plain.shape, np.int16)
        step[1:-1] = plain[2:] - plain[:-2]
        least = max(SHADE, SHADE_NOISE * 1.48 * float(np.median(np.abs(step))))
        for m in (plain, inked):
            rise = np.zeros(m.shape, np.int16)
            rise[1:-1] = m[2:] - m[:-2]
            for sign in (1, -1):
                for at, x0, x1 in strokes(np.ascontiguousarray(sign * rise > least), max(3, int(side * body / b)), 3.0, gap=1):
                    r = int(round(at))
                    if not 0 < r < len(m) - 1 or (m is inked and float((sign * step[r, x0:x1] > least).mean()) < SHADE_SEEN):
                        continue
                    if all(even(v, max(3, int(UPRIGHT * body / b)), 0.5 * least) for v in (m[r - 1, x0:x1], m[r + 1, x0:x1])):
                        edges.append(((at + 0.5) * b, x0 * b, x1 * b))
    return out


def grids(gray: np.ndarray, body: float, boxes: list[Box] | None = None, drawn: tuple[list, list] | None = None) -> list[Grid]:
    """The ruled grids on a page picture: groups of drawn lines across and down that meet, with two or more of each (one
    column of boxed rows counts when it has ONE_COLUMN_ROWS rows). Grids that need faint lines come first, marked as such."""
    drawn = drawn if drawn is not None else rules(gray, body)
    firm = meeting(*drawn, set(), gray.shape, body, boxes or [])
    more = faint(gray, body, drawn)
    soft = set(more[0]) | set(more[1])
    firm = [replace(g, across=g.across + more[0], down=g.down + more[1]) for g in firm]
    wide = meeting(drawn[0] + more[0], drawn[1] + more[1], soft, gray.shape, body, boxes or []) if soft else []
    return [g for g in wide if not any(same_edges(g, f, body) for f in firm)] + firm


def same_edges(a: Grid, b: Grid, near: float) -> bool:
    return all(len(p) == len(q) and all(abs(v - w) <= near for v, w in zip(p, q)) for p, q in ((a.xs, b.xs), (a.ys, b.ys)))


def meeting(across: list[tuple[float, float, float]], down: list[tuple[float, float, float]], soft: set[tuple[float, float, float]],
            shape: tuple[int, ...], body: float, boxes: list[Box]) -> list[Grid]:
    """Groups of lines across and down that meet, as grids; with `soft` lines given, only the grids that have some of them."""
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
        if soft and not soft & {*a, *d}:
            continue
        columns = merged_positions([x for x, _, _ in d], tol)
        a = [s for s in a if not stray(s, columns, tol, boxes, body)]
        if len(a) < 2 or len(d) < (1 if OPEN_SIDES else 2):
            continue
        ys = thinned(merged_positions([y for y, _, _ in a], tol), THIN * body)
        xs = with_sides(thinned(merged_positions([x for x, _, _ in d], tol), THIN * body), a, body) if OPEN_SIDES else thinned(merged_positions([x for x, _, _ in d], tol), THIN * body)
        if len(d) < 2 and (len(xs) < 3 or d[0][2] - d[0][1] < 0.8 * (ys[-1] - ys[0])):
            continue
        ys = with_ends(ys, d, body)
        if soft and len(ys) >= 3 and len(xs) >= 3:
            xs = [xs[0], *(x for x in xs[1:-1] if covered(d, x, ys[0], ys[-1], tol) >= FAINT_COVER), xs[-1]]
            ys = [ys[0], *(y for y in ys[1:-1] if covered(a, y, xs[0], xs[-1], tol) >= FAINT_COVER), ys[-1]]
        if soft and (len(ys) < 4 or len(xs) < 3):
            continue
        if len(ys) < 3 or len(xs) < 2 or (len(xs) == 2 and (not ONE_COLUMN_ROWS or len(ys) < ONE_COLUMN_ROWS + 1)):
            continue
        box = (min(xs[0], min(x0 for _, x0, _ in a)), min(ys[0], min(y0 for _, y0, _ in d)),
               max(xs[-1], max(x1 for _, _, x1 in a)), max(ys[-1], max(y1 for _, _, y1 in d)))
        if (box[2] - box[0]) * (box[3] - box[1]) > 0.95 * shape[0] * shape[1]:
            continue
        out.append(Grid(box, ys, xs, a, d, bool(soft)))
    return out


def with_ends(ys: list[float], down: list[tuple[float, float, float]], body: float) -> list[float]:
    """The row edges, and the ends of the lines down where most of them reach past the outermost lines across."""
    above = [y0 for _, y0, _ in down if y0 < ys[0] - OPEN_ENDS * body]
    below = [y1 for _, _, y1 in down if y1 > ys[-1] + OPEN_ENDS * body]
    places = len(merged_positions([x for x, _, _ in down], 0.5 * body))
    least = max(2, 0.5 * places)
    return ([float(np.median(above))] if len(above) >= least else []) + ys + ([float(np.median(below))] if len(below) >= least else [])


def with_bands(grid: Grid, lines: list[Line], body: float) -> Grid:
    """The grid with a row for the text in its frame above its first row edge or below its last, such as a title on a dark band."""
    ys, (_, top, _, bottom) = list(grid.ys), grid.box
    within = [(line.box[1] + line.box[3]) / 2 for line in lines if inside(line, grid.box)]
    edges = []
    if BANDS and ys[0] - top >= BANDS * body and any(y < ys[0] for y in within):
        edges.append(ys[0])
        ys = [top] + ys
    if BANDS and bottom - ys[-1] >= BANDS * body and any(y > ys[-1] for y in within):
        edges.append(ys[-1])
        ys = ys + [bottom]
    return replace(grid, ys=ys, across=grid.across + [(y, grid.xs[0], grid.xs[-1]) for y in edges]) if edges else grid


def with_sides(xs: list[float], across: list[tuple[float, float, float]], body: float) -> list[float]:
    """The column edges, and the ends that several of the lines across reach past the outermost lines down: a table open at its sides."""
    most = max(x1 - x0 for _, x0, x1 in across)
    long = [(x0, x1) for _, x0, x1 in across if x1 - x0 > 0.5 * most]
    few = min(len(long) - 1, max(1, round(SIDE_LINES * len(long)) - 1))
    left, right = sorted(x0 for x0, _ in long)[few], sorted((x1 for _, x1 in long), reverse=True)[few]
    return ([left] if left < xs[0] - OPEN_SIDES * body else []) + xs + ([right] if right > xs[-1] + OPEN_SIDES * body else [])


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


def figures(grid: Grid, lines: list[Line]) -> set[tuple[int, int]]:
    """Cells that hold figures only, set in the middle of their row."""
    held: dict[tuple[int, int], list[tuple[str, float]]] = {}
    for line in lines:
        for w in line.words or [line]:
            x, y = (w.box[0] + w.box[2]) / 2, (w.box[1] + w.box[3]) / 2
            r, c = bisect_right(grid.ys, y) - 1, bisect_right(grid.xs, x) - 1
            if 0 <= r < len(grid.ys) - 1 and 0 <= c < len(grid.xs) - 1 and w.text.strip():
                held.setdefault((r, c), []).append((w.text, (y - grid.ys[r]) / (grid.ys[r + 1] - grid.ys[r])))
    return {at for at, words in held.items() if re.search(r"\d", "".join(t for t, _ in words)) and all(not re.search(r"[^\W\d]", t) and 0.25 < y < 0.75 for t, y in words)}


def owners(grid: Grid, extra: set[float], alone: set[tuple[int, int]], body: float) -> tuple[list[int], bool]:
    """Which cell each place of the grid belongs to, no drawn line parting the places of one cell, and whether some of the joined
    places make no rectangle (they stay apart)."""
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
                if not {(r, c), (r + 1, c)} <= alone:
                    parent[find(r * cols + c)] = find((r + 1) * cols + c)
    members: dict[int, list[int]] = {}
    for i in range(rows * cols):
        members.setdefault(find(i), []).append(i)
    owner, odd = list(range(rows * cols)), False
    for group in members.values():
        rs, cs = [i // cols for i in group], [i % cols for i in group]
        if len(group) == (max(rs) - min(rs) + 1) * (max(cs) - min(cs) + 1):
            for i in group:
                owner[i] = min(rs) * cols + min(cs)
        else:
            odd = True
    return owner, odd


def odd_shaped(grid: Grid, lines: list[Line], body: float) -> bool:
    """Whether missing lines leave a cell of the grid that is no rectangle."""
    return owners(grid, implied(grid, lines, body), figures(grid, lines), body)[1]


def cells(grid: Grid, lines: list[Line], body: float) -> tuple[list[list[str]], dict[tuple[int, int], tuple[int, int]]] | None:
    """The grid's cells as text, merged where no line separates two cells; spans hold (rows, columns) for merged cells."""
    extra = implied(grid, lines, body)
    if extra:
        grid = Grid(grid.box, sorted(grid.ys + list(extra)), grid.xs, grid.across, grid.down)
    rows, cols = len(grid.ys) - 1, len(grid.xs) - 1
    owner, _ = owners(grid, extra, figures(grid, lines), body)
    words: dict[int, list[tuple[int, float, str]]] = {}
    rowed = len({line.row for line in lines}) > 1
    for line in lines:
        for w in line.words or [line]:
            cx, cy = (w.box[0] + w.box[2]) / 2, (w.box[1] + w.box[3]) / 2
            r, c = bisect_right(grid.ys, cy) - 1, bisect_right(grid.xs, cx) - 1
            if 0 <= r < rows and 0 <= c < cols and w.text.strip():
                words.setdefault(owner[r * cols + c], []).append((line.row if rowed else round(cy / (0.7 * body)), w.box[0], w.text))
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


def with_heading(grid: Grid, lines: list[Line]) -> bool:
    """Whether the first row of a grid that holds words has them in most of its columns, as the heading of a form's table does."""
    rows: dict[int, set[int]] = {}
    for line in lines:
        for w in line.words or [line]:
            r = bisect_right(grid.ys, (w.box[1] + w.box[3]) / 2) - 1
            c = bisect_right(grid.xs, (w.box[0] + w.box[2]) / 2) - 1
            if 0 <= r < len(grid.ys) - 1 and 0 <= c < len(grid.xs) - 1 and any(x.isalpha() for x in w.text):
                rows.setdefault(r, set()).add(c)
    first = rows[min(rows)] if rows else ()
    return len(first) >= max(HEADED[0], HEADED[1] * (len(grid.xs) - 1))


def inside(line: Line, box: Box) -> bool:
    x, y = (line.box[0] + line.box[2]) / 2, (line.box[1] + line.box[3]) / 2
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]
