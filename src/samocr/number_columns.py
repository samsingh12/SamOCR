"""Columns of figures that a table's cells hold two or more of: "4.87% 4.50% 3.71%" in one cell where the columns stand close together.

Where most body cells of a column hold the same number of figures (two to six) and nothing but figures, the column is split into that many
columns: each such cell gives one figure to each, a cell with one figure goes to the side it is printed nearer, and a heading or other cell
over the column spans all of them. Ranges ("10 - 30") and words keep the column whole.
"""
from __future__ import annotations

import re

Box = tuple[float, float, float, float]
Spans = dict[tuple[int, int], tuple[int, int]]

FIGURE = re.compile(r"[(\-–—]?[$€£¥]?\(?\d[\d,.]*\)?%?\)?|\(\d{1,2}\)|[-–—]+")
RANGE = re.compile(r"\d\s*[-–—]\s*\d|\bto\b|\d\s*/\s*\d", re.I)
SIGNS = {"$", "€", "£", "¥", "("}
MOST = 6
SHARE = 0.5


def figures(text: str) -> list[str] | None:
    """The figures of a cell that holds nothing else, a sign standing alone joined to the figure after it; None for any other cell."""
    if not text.strip():
        return []
    if RANGE.search(text) or re.search(r"[A-Za-z]", text):
        return None
    out: list[str] = []
    for word in text.split():
        if out and out[-1] in SIGNS:
            out[-1] += word
        elif out and word in (")", "%"):
            out[-1] += word
        else:
            out.append(word)
    return out if all(FIGURE.fullmatch(word) for word in out) else None


def cover(spans: Spans) -> dict[tuple[int, int], tuple[int, int]]:
    """For every cell hidden under a span, the cell the span starts at."""
    return {(r + i, c + j): (r, c) for (r, c), (h, w) in spans.items() for i in range(h) for j in range(w) if i or j}


def split_figures(cells: list[list[str]], spans: Spans, boxes: dict[tuple[int, int], Box], heads: int) -> tuple[list[list[str]], Spans, dict]:
    """The table with each column of joined figures split as the module says; unchanged where no column qualifies."""
    if not cells or len(cells[0]) < 2:
        return cells, spans, boxes
    for c in range(len(cells[0]) - 1, 0, -1):
        hidden = cover(spans)
        own = [r for r in range(len(cells)) if (r, c) not in hidden and spans.get((r, c), (1, 1)) == (1, 1)]
        body = [(r, figures(cells[r][c])) for r in own if r >= heads and cells[r][c].strip()]
        if not body or any(parts is None for _, parts in body):
            continue
        many = {len(parts) for _, parts in body if len(parts) > 1}
        if len(many) != 1:
            continue
        k = many.pop()
        multi = [r for r, parts in body if len(parts) == k]
        if k > MOST or len(multi) < 2 or len(multi) < SHARE * len(body) or any(len(parts) not in (1, k) for _, parts in body):
            continue
        cells, spans, boxes = widened(cells, spans, boxes, c, k, heads)
    return cells, spans, boxes


def widened(cells: list[list[str]], spans: Spans, boxes: dict[tuple[int, int], Box], c: int, k: int, heads: int) -> tuple[list[list[str]], Spans, dict]:
    """Column c made k columns."""
    hidden = cover(spans)
    sides = [boxes[r, c] for r in range(len(cells)) if (r, c) in boxes and len(figures(cells[r][c]) or []) == k]
    lo, hi = (min(b[0] for b in sides), max(b[2] for b in sides)) if sides else (0.0, 1.0)
    new_cells, new_spans, new_boxes = [], {}, {}
    for (r, j), (h, w) in spans.items():
        if j < c < j + w or j == c:
            new_spans[r, j] = (h, w + k - 1)
        else:
            new_spans[r, j + k - 1 if j > c else j] = (h, w)
    for (r, j), box in boxes.items():
        if j != c:
            new_boxes[r, j + k - 1 if j > c else j] = box
    for r, row in enumerate(cells):
        parts = figures(row[c]) if (r, c) not in hidden and (r, c) not in spans else None
        put = [""] * k
        if parts is not None and len(parts) == k:
            put = parts
            if (r, c) in boxes:
                b = boxes[r, c]
                step = (b[2] - b[0]) / k
                for i in range(k):
                    new_boxes[r, c + i] = (b[0] + i * step, b[1], b[0] + (i + 1) * step, b[3])
        elif parts is not None and len(parts) == 1:
            b = boxes.get((r, c))
            edges = [lo + (hi - lo) * (i + 1) / k for i in range(k)]
            i = min(range(k), key=lambda i: abs(b[2] - edges[i])) if b else 0
            put[i] = parts[0]
            if b:
                new_boxes[r, c + i] = b
        else:
            put[0] = row[c]
            if (r, c) in boxes:
                new_boxes[r, c] = boxes[r, c]
            if (r, c) not in hidden and (r, c) not in spans and row[c].strip():
                new_spans[r, c] = (1, k)
        new_cells.append(row[:c] + put + row[c + 1:])
    return new_cells, new_spans, new_boxes


def stray(text: str) -> bool:
    """A mark too small to be a column of its own: three characters at most and no letters (a speck read as ".", a footnote "2", "*")."""
    text = text.strip()
    return len(text) <= 3 and not any(ch.isalpha() for ch in text)


def stray_columns(cells: list[list[str]], spans: Spans, boxes: dict[tuple[int, int], Box]) -> tuple[list[list[str]], Spans, dict]:
    """Columns after the first whose own cells hold at most one stray mark are taken out: the mark joins the cell on its left and
    cells spanning the column narrow by one (35 of the 4,965 training tables carry one, the key none)."""
    if not cells or len(cells[0]) < 3:
        return cells, spans, boxes
    for c in range(len(cells[0]) - 1, 0, -1):
        hidden = cover(spans)
        own = [r for r in range(len(cells)) if (r, c) not in hidden and spans.get((r, c), (1, 1))[1] == 1]
        marks = [r for r in own if cells[r][c].strip()]
        if len(marks) > 1 or any(not stray(cells[r][c]) for r in marks) or len(cells[0]) < 3:
            continue
        cells = [list(row) for row in cells]
        for r in marks:
            left = hidden.get((r, c - 1), (r, c - 1))
            cells[left[0]][left[1]] = (cells[left[0]][left[1]].rstrip() + " " + cells[r][c].strip()).strip()
        new_spans: Spans = {}
        for (r, j), (h, w) in spans.items():
            if j < c < j + w or j == c and w > 1:
                if w - 1 > 1 or h > 1:
                    new_spans[r, j] = (h, w - 1)
            elif j > c:
                new_spans[r, j - 1] = (h, w)
            elif j < c:
                new_spans[r, j] = (h, w)
        boxes = {(r, j - (j > c)): b for (r, j), b in boxes.items() if j != c}
        cells = [row[:c] + row[c + 1:] for row in cells]
        spans = new_spans
    return cells, spans, boxes


FIGURE_MARKS = True
DECIMAL_COMMA = re.compile(r"[(\-$€£¥]*\d{1,3}(?:\.\d{3})*,\d{1,2}\)?%?")
THOUSANDS_COMMA = re.compile(r"[(\-$€£¥]*\d{1,3}(?:,\d{3})+(?:\.\d+)?\)?%?")
TIGHT = [(re.compile(r"([$€£¥])\s+(?=[\d(.\-—–])"), r"\1"), (re.compile(r"(?<=[\d)—–\-])\s+%"), "%"),
         (re.compile(r"\(\s+(?=[\d$.])"), "("), (re.compile(r"(?<=[\d%])\s+\)"), ")")]


GROUPS = re.compile(r"^([(\-$€£¥]*)([1-9]\d{0,2})((?:\.\d{3})+)(\.\d{1,2})?(\)?)$")
DATE_DOT = re.compile(r"\b((?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2})\.$", re.I)
FIGURE_DOT = re.compile(r"^([(\-$€£¥]*\d[\d,]*(?:\.\d+)?\)?)\.$")


def figure_marks(text: str, english: bool = True) -> str:
    """Dots read where the page has thousands commas ("1.389" for "1,389": 1,564 cells of the exact training tables, the reverse 2), a date
    heading's comma read as a dot ("December 31." for "December 31,": 113) and a dot after a figure ("$(524)."). Percents and "0." figures
    are left alone; thousands dots are mended only in English-style tables (German, French and Italian tables write "1.389")."""
    words = text.split(" ")
    for i, word in enumerate(words):
        m = GROUPS.match(word)
        if m and english and not word.endswith("%"):
            words[i] = m.group(1) + m.group(2) + m.group(3).replace(".", ",") + (m.group(4) or "") + m.group(5)
        elif FIGURE_DOT.match(word) and len(words) == 1:
            words[i] = word[:-1]
    return DATE_DOT.sub(r"\1,", " ".join(words))


def tight_figures(cells: list[list[str]]) -> list[list[str]]:
    """Figures written as English annual reports print them: "$5,087", "30.5%", "(1,234)" (the training keys write "$5,087" in 16,117
    cells and "$ 5,087" in 318, "5%" in 5,852 and "5 %" in 5). Tables with decimal commas ("1,5") keep "5 %" and their dots."""
    words = [word for row in cells for text in row for word in text.split()]
    european = any(DECIMAL_COMMA.fullmatch(word) for word in words)
    english = not european and any(THOUSANDS_COMMA.fullmatch(word) for word in words)
    out = []
    for row in cells:
        new = []
        for text in row:
            for pattern, put in TIGHT[:1] + ([] if european else TIGHT[1:]):
                text = pattern.sub(put, text)
            if FIGURE_MARKS:
                text = figure_marks(text, english)
            new.append(text)
        out.append(new)
    return out
