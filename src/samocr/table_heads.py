"""Header rows of a table: the columns each header text stands over, and the empty cells that belong to it."""
from __future__ import annotations

import re
from functools import lru_cache

Box = tuple[float, float, float, float]
Spans = dict[tuple[int, int], tuple[int, int]]

MOST_ROWS = 8
OPEN_COLUMN = 0.3
GROUPED = 0.9
YEAR = re.compile(r"(?:(?:fy|fiscal)\s?)?['’]?(?:19|20)\d\d\s?[a-z*†]?|(?:\d{1,2}/){1,2}(?:19|20)?\d\d", re.I)
UNITS = re.compile(r"\b(?:millions?|thousands?|billions?)\b", re.I)
VALUE = re.compile(r"[-–—(+~<>≤≥$€£¥S ]*[\d.,][\d.,\s]*(?:[)%x*†‡a-c]|\(\w\)|\s)*|[-–—]+|n/?[am]|nm", re.I)


def head_count(grid: list[list[str]]) -> int:
    """How many rows stand above the first row of values; 0 when there is none among the first rows."""
    for r, row in enumerate(grid[:MOST_ROWS]):
        values = [text for text in row[1:] if text]
        numbers = sum(bool(VALUE.fullmatch(text)) and not YEAR.fullmatch(text) for text in values)
        if values and 2 * numbers >= len(values) or r and row[0] and not values:
            return r
    return 0


def column_edges(grid: list[list[str]], spans: Spans, boxes: dict[tuple[int, int], Box], heads: int) -> list[tuple[float, float]] | None:
    edges = []
    for c in range(len(grid[0])):
        for first in (heads, 0):
            held = [box for (r, k), box in boxes.items() if k == c and r >= first and spans.get((r, k), (1, 1))[1] == 1]
            if held:
                break
        if not held:
            return None
        edges.append((min(b[0] for b in held), max(b[2] for b in held)))
    return edges if all(a[0] < b[0] for a, b in zip(edges, edges[1:])) else None


def over(texts: list[Box], edges: list[tuple[float, float]], marks: list[tuple[int, int] | None]) -> list[tuple[int, int]]:
    """For header texts from left to right, the run of columns each stands over: the marked one, else the runs whose
    middles lie closest to the texts, with a small price for every column left without a header."""
    n, m = len(edges), len(texts)
    pitch = (edges[-1][1] - edges[0][0]) / n

    def price(k: int, a: int, b: int) -> float:
        if marks[k] is not None:
            return 0.0 if (a, b) == marks[k] else 100.0
        return abs((texts[k][0] + texts[k][2]) / 2 - (edges[a][0] + edges[b][1]) / 2) / pitch

    @lru_cache(maxsize=None)
    def best(k: int, start: int) -> tuple[float, tuple]:
        if k == m:
            return OPEN_COLUMN * (n - start), ()
        out = (1e9, ())
        for a in range(start, n - (m - k) + 1):
            for b in range(a, n - (m - k) + 1):
                rest = best(k + 1, b + 1)
                cost = OPEN_COLUMN * (a - start) + price(k, a, b) + rest[0]
                if cost < out[0] - 1e-6:
                    out = (cost, ((a, b), *rest[1]))
        return out

    return list(best(0, 0)[1])


def marked(box: Box, below: float, edges: list[tuple[float, float]], across: list) -> tuple[int, int] | None:
    """The value columns over the line drawn under a header text, when it does not run on under the row labels."""
    height, middle = box[3] - box[1], (box[0] + box[2]) / 2
    for y, x0, x1 in across:
        if box[3] - 0.4 * height <= y <= below and x0 <= middle <= x1:
            held = [c for c, (a, b) in enumerate(edges) if x0 - 0.3 * height <= (a + b) / 2 <= x1 + 0.3 * height]
            if held and held[0] > 0:
                return held[0], held[-1]
    return None


def join_heads(grid: list[list[str]], spans: Spans, boxes: dict[tuple[int, int], Box], across: list) -> tuple[list[list[str]], Spans]:
    heads = head_count(grid)
    n = len(grid[0]) if grid else 0
    edges = column_edges(grid, spans, boxes, heads) if heads and n > 2 else None
    if edges is None:
        return grid, spans
    grid = [list(row) for row in grid]
    out = {k: v for k, v in spans.items() if k[0] >= heads}
    held: dict[tuple[int, int], tuple[int, int]] = {}
    for r in range(heads):
        cells = [c for c in range(1, n) if grid[r][c] and (r, c) in boxes]
        if not cells:
            continue
        lower = [boxes[(r + 1, c)][3] for c in range(n) if (r + 1, c) in boxes]
        marks = [marked(boxes[(r, c)], min(lower, default=boxes[(r, c)][3] + 40), edges, across) for c in cells]
        if r == heads - 1 and len(cells) > 1 and not any(marks):
            runs = [(c, c) for c in cells]
        else:
            runs = [(a + 1, b + 1) for a, b in over([boxes[(r, c)] for c in cells], edges[1:], [m and (m[0] - 1, m[1] - 1) for m in marks])]
        texts = [grid[r][c] for c in cells]
        for c in range(1, n):
            grid[r][c] = ""
        for (a, b), text in zip(runs, texts):
            grid[r][a] = text
            for c in range(a, b + 1):
                held[(r, c)] = (a, b)
    size = {(r, a): (1, b - a + 1) for (r, c), (a, b) in held.items() if c == a}
    size.update({(r, 0): (1, 1) for r in range(heads) if grid[r][0]})
    taken = set(held) | {(r, 0) for r in range(heads) if grid[r][0]}
    for (r, a), (h, w) in sorted(size.items(), reverse=True):
        top = r
        while top and all((top - 1, c) not in taken for c in range(a, a + w)):
            top -= 1
        if top < r:
            grid[top][a], grid[r][a] = grid[r][a], ""
            del size[(r, a)]
            size[(top, a)] = (r - top + 1, w)
            taken |= {(k, c) for k in range(top, r) for c in range(a, a + w)}
    for (r, a), (h, w) in sorted(size.items()):
        end = r + h
        while end < heads and all((end, c) not in taken for c in range(a, a + w)):
            taken |= {(end, c) for c in range(a, a + w)}
            end += 1
        size[(r, a)] = (end - r, w)
    for c in range(n):
        if all((r, c) not in taken for r in range(heads)):
            size[(0, c)] = (heads, 1)
    out.update({k: v for k, v in size.items() if v != (1, 1)})
    return grid, out


def units(text: str) -> bool:
    return len(text) <= 60 and bool(UNITS.search(text)) and not any(ch.isdigit() for ch in text)


def units_rows(grid: list[list[str]], spans: Spans, heads: int) -> tuple[list[list[str]], Spans]:
    """A header row that only says the units, like "(in millions)", stands over every column of values beside it, but not over columns of percentages with a heading of their own reaching down to it."""
    n = len(grid[0]) if grid else 0
    if n < 3:
        return grid, spans
    out, grid = dict(spans), [list(row) for row in grid]
    share = [2 * sum(row[c].strip().endswith("%") for row in grid[heads:]) > sum(bool(row[c].strip()) for row in grid[heads:]) for c in range(n)]
    for r in range(min(heads, MOST_ROWS)):
        cells = [c for c in range(1, n) if grid[r][c].strip()]
        if len(cells) != 1 or grid[r][0].strip() or not units(grid[r][cells[0]]):
            continue
        down = {c for (a, b), (h, w) in out.items() if a < r < a + h for c in range(b, b + w)}
        text, first, last = grid[r][cells[0]], cells[0], cells[0]
        while first > 1 and not (share[first - 1] and first - 1 in down):
            first -= 1
        while last < n - 1 and not (share[last + 1] and last + 1 in down):
            last += 1
        for (a, b), (h, w) in list(out.items()):
            if first <= b <= last and a < r < a + h:
                out[(a, b)] = (r - a, w)
            elif a == r and first <= b <= last:
                del out[(a, b)]
        grid[r][first:last + 1] = [text] + [""] * (last - first)
        out[(r, first)] = (1, last - first + 1)
    return grid, {k: v for k, v in out.items() if v != (1, 1)}


def number(text: str) -> bool:
    return bool(VALUE.fullmatch(text))


def reach_down(grid: list[list[str]], spans: Spans, heads: int) -> Spans:
    """The spans with first-column labels that stand for several rows covering the empty cells below them, in a table laid out that way:
    nearly all its rows in such groups, or many of them with text beside the labels."""
    hidden = {(r + i, c + j) for (r, c), (h, w) in spans.items() for i in range(h) for j in range(w)} - set(spans)
    groups, r = [], heads
    while r < len(grid):
        h, w = spans.get((r, 0), (1, 1))
        stop = r + h
        if not grid[r][0].strip() or w > 1 or not any(grid[r][1:]):
            r = stop
            continue
        while stop < len(grid) and (stop, 0) not in spans and (stop, 0) not in hidden and not grid[stop][0].strip() and any(grid[stop][1:]):
            stop += 1
        beside = [grid[k][1].strip() for k in range(r, stop) if (k, 1) not in hidden]
        if stop - r > 1 and beside and beside[0]:
            groups.append((r, stop, 2 * sum(map(number, beside)) > sum(map(bool, beside))))
        r = stop
    held = sum(b - a for a, b, _ in groups) / max(1, len(grid) - heads)
    out = dict(spans)
    for a, b, numbers in groups:
        if held >= GROUPED or (len(groups) > 2 and held >= 0.5 if numbers else len(groups) > 1 or held >= 0.5):
            out[a, 0] = (b - a, 1)
    return out



BARE_FIGURE = re.compile(r"[(\-–—]?\s*[$€£¥]?\s*\(?\d[\d,.]*\)?\s*%?\)?|[-–—]+")

MONEY = re.compile(r"\$|\(\s*\d[\d,.]*\s*\)|\d,\d{3}")


def body_unspan(grid: list[list[str]], spans: Spans, heads: int, last_only: bool = False, money: bool = False) -> Spans:
    """Body row labels of the first column that span rows holding figures stand in their own row only: annual-report keys leave the label
    cell of a total or other figures row below a label empty (77 of the 4,965 training tables inexact for it, 34 keys span such a label).
    Only where the rows below hold nothing but figures (articles span labels over rows with their own sub-labels). With last_only, only spans
    that reach the table's last row; with money, only in tables that write amounts ("$", "1,234", "(56)"): articles span region labels over
    rows of plain figures."""
    if money and not any(MONEY.search(text) for row in grid[heads:] for text in row):
        return spans
    out = dict(spans)
    for (r, c), (h, w) in spans.items():
        if c or h < 2 or r < heads or not grid[r][0].strip():
            continue
        if last_only and r + h < len(grid):
            continue
        below = [text for row in grid[r + 1:r + h] for text in row[1:] if text.strip()]
        if below and all(BARE_FIGURE.fullmatch(text.strip()) for text in below):
            if w == 1:
                del out[r, c]
            else:
                out[r, c] = (1, w)
    return out


def heading_gaps(grid: list[list[str]], spans: Spans, heads: int) -> tuple[list[list[str]], Spans]:
    """A heading cell left empty beside a spanning heading, with a heading under it, is taken in by that heading ("Year Ended December 31"
    over every year below it): 22 of the 4,965 training tables carry such a gap, the key none."""
    grid = [list(row) for row in grid]
    spans = dict(spans)
    changed = True
    while changed:
        changed = False
        hidden = {(r + i, c + j): (r, c) for (r, c), (h, w) in spans.items() for i in range(h) for j in range(w) if i or j}
        for r in range(min(heads - 1, len(grid) - 1)):
            for c in range(1, len(grid[r])):
                if (r, c) in hidden or (r, c) in spans or grid[r][c].strip():
                    continue
                if (r + 1, c) in hidden or not grid[r + 1][c].strip():
                    continue
                left = hidden.get((r, c - 1), (r, c - 1))
                h, w = spans.get(left, (1, 1))
                if left[0] == r and w > 1 and h == 1 and left[1] + w == c and grid[r][left[1]].strip():
                    spans[left] = (1, w + 1)
                    changed = True
                    break
                h, w = spans.get((r, c + 1), (1, 1))
                if c + 1 < len(grid[r]) and (r, c + 1) not in hidden and w > 1 and h == 1 and grid[r][c + 1].strip():
                    del spans[r, c + 1]
                    spans[r, c] = (1, w + 1)
                    grid[r][c], grid[r][c + 1] = grid[r][c + 1], ""
                    changed = True
                    break
            if changed:
                break
    return grid, spans


def label_rows(grid: list[list[str]], spans: Spans, heads: int) -> Spans:
    """A body row with text in its first cell only spans that cell across the row: the key does so in 3,344 such rows of the 4,965 training
    tables and leaves label and empty cells in 16 (ours left 81, in 51 inexact tables). Tables of three columns or more."""
    if not grid or len(grid[0]) < 3:
        return spans
    out = dict(spans)
    hidden = {(r + i, c + j) for (r, c), (h, w) in spans.items() for i in range(h) for j in range(w) if i or j}
    n = len(grid[0])
    for r in range(heads, len(grid)):
        if (r, 0) in hidden or (r, 0) in spans or not grid[r][0].strip():
            continue
        if all((r, c) not in hidden and (r, c) not in spans and not grid[r][c].strip() for c in range(1, n)):
            out[r, 0] = (1, n)
    return out


def tidy_body(grid: list[list[str]], spans: Spans, heads: int) -> tuple[list[list[str]], Spans]:
    """Shapes the training keys never have and our exact tables never show (4,891 tables): a body cell after the first column spanning
    rows (13 of ours) stands in its own row; a label alone in its row spanning part of it (8) spans the row; a row with no text and no
    span through it (8) is taken out."""
    if not grid:
        return grid, spans
    n = len(grid[0])
    out: Spans = {}
    for (r, c), (h, w) in spans.items():
        if r >= heads and c > 0 and h > 1:
            h = 1
        if r >= heads and c == 0 and 1 < w < n and grid[r][0].strip() and not any(text.strip() for text in grid[r][w:]):
            w = n
        if (h, w) != (1, 1):
            out[r, c] = (h, w)
    spans = out
    through = {r + i for (r, c), (h, w) in spans.items() for i in range(h)} | {r for (r, c), (h, w) in spans.items() if w > 1}
    blank = [r for r in range(heads, len(grid)) if r not in through and not any(text.strip() for text in grid[r]) and len(grid) > 2]
    if not blank:
        return grid, spans
    keep = [r for r in range(len(grid)) if r not in blank]
    new_row = {r: i for i, r in enumerate(keep)}
    return [grid[r] for r in keep], {(new_row[r], c): v for (r, c), v in spans.items() if r in new_row}

FIGURE = re.compile(r"^[(\-$€£¥]*\s*[\d.,]*\d[\d.,]*\s*%?\)?$")
DOTS = re.compile(r"^[.…·_\-\s]+$")
THIN_SHARE = 0.3


def thin_label_column(grid, spans, heads):
    """A column right after the row labels that is empty in most body rows and holds no figures, only a label's
    continuation (like "Awards (in millions)" beside "Stock Compensation"), leader dots or specks, while the column after it
    holds figures: its words go back to their labels and the column goes."""
    n = len(grid[0]) if grid else 0
    if n < 3:
        return grid, spans
    body = range(heads, len(grid))
    if not len(body):
        return grid, spans
    if any(grid[r][1].strip() for r in range(heads)):
        return grid, spans
    if any(c == 1 and grid[a][1].strip() for (a, c) in spans):
        return grid, spans
    filled = [r for r in body if grid[r][1].strip()]
    words = [r for r in filled if not DOTS.match(grid[r][1].strip())]
    figures = sum(bool(FIGURE.match(grid[r][2].strip())) for r in body)
    if len(words) > THIN_SHARE * len(body) or 2 * figures < len(body):
        return grid, spans
    if any(FIGURE.match(grid[r][1].strip()) for r in filled):
        return grid, spans
    out = [list(row) for row in grid]
    for r in filled:
        t = out[r][1].strip()
        if not DOTS.match(t) and (len(t) > 2 or any(ch.isalpha() for ch in t) and len(t) > 1):
            out[r][0] = f"{out[r][0]} {t}".strip()
    out = [row[:1] + row[2:] for row in out]
    moved = {}
    for (a, c), (h, w) in spans.items():
        if c == 1 and w == 1:
            continue
        moved[(a, c - 1 if c > 1 else c)] = (h, w - 1 if c < 1 < c + w or c == 1 else w)
    return out, {k: v for k, v in moved.items() if v != (1, 1) and v[1] > 0}


def covered(spans: Spans) -> set[tuple[int, int]]:
    """The cells that a spanning cell covers, not the spanning cells themselves."""
    return {(r + i, c + j) for (r, c), (h, w) in spans.items() for i in range(h) for j in range(w)} - set(spans)


def lone_titles(grid: list[list[str]], spans: Spans, heads: int) -> tuple[list[list[str]], Spans]:
    """In a header row above the last one, a lone title over the value columns (all others empty there) spread over them all, as
    "Year Ended December 31" stands over the years under it."""
    grid, spans = [list(row) for row in grid], dict(spans)
    n = len(grid[0]) if grid else 0
    for r in range(max(0, heads - 1)):
        hidden = covered(spans)
        seen = [c for c in range(1, n) if (r, c) not in hidden]
        full = [c for c in seen if grid[r][c].strip()]
        if len(full) != 1 or len(seen) < 2 or len(seen) < n - 1 or any(spans.get((r, c), (1, 1))[0] > 1 for c in seen):
            continue
        text, tall = grid[r][full[0]], spans.get((r, full[0]), (1, 1))[0]
        for c in range(1, n):
            spans.pop((r, c), None)
            grid[r][c] = ""
        grid[r][1], spans[r, 1] = text, (tall, n - 1)
    return grid, spans


def stub_down(grid: list[list[str]], spans: Spans, heads: int) -> tuple[list[list[str]], Spans]:
    """The top-left cell of a table with two or more header rows runs down all of them, when the cells under it there are empty."""
    grid, spans = [list(row) for row in grid], dict(spans)
    if heads < 2 or len(grid) < heads:
        return grid, spans
    hidden = covered(spans)
    if any((r, 0) in hidden and not any((a, 0) in spans for a in range(r)) for r in range(heads)) or any(spans.get((r, 0), (1, 1))[1] > 1 for r in range(heads)):
        return grid, spans
    texts = [grid[r][0].strip() for r in range(heads) if (r, 0) not in hidden]
    if sum(map(bool, texts)) > 1:
        return grid, spans
    text = next((t for t in texts if t), "")
    for r in range(heads):
        spans.pop((r, 0), None)
        grid[r][0] = ""
    grid[0][0], spans[0, 0] = text, (heads, 1)
    return grid, spans
