"""Web pages from scans: headings, paragraphs, lists, tables, pictures and tick boxes, laid out from the lines SamOCR reads."""
from __future__ import annotations

import base64
import html
import io
import re
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from typing import Callable, Iterator

import numpy as np
from PIL import Image, ImageOps

from samocr.detector import Box
from samocr.grid import cells as grid_cells, filled as grid_filled, grids, inside as grid_inside
from samocr.models import cache_dir, fetch, manifest, model_dir
from samocr.order import reading_order
from samocr.pipeline import OCR, PAGE_LENGTH, PDF_DPI, Line, image_dpi
from samocr.roles import Roles, share

BULLET = re.compile(r"^(?:[•·▪◦●○■►▸‣⁃∙*–—-]|\(?\d{1,3}[.)]|\(?[a-zA-Z][.)]|\(?(?:i{1,3}|iv|vi{0,3}|ix|x)[.)])\s+\S")
ORDERED = re.compile(r"^\(?(?:\d{1,3}|[a-zA-Z]|i{1,3}|iv|vi{0,3}|ix|x)[.)]\s")
NUMBERED = re.compile(r"^(?:\d{1,2}(?:\.\d{1,2}){0,4}\.?|[A-Z]\.(?:\d{1,2}\.?)*|[IVX]{1,5}\.|"
                      r"(?i:chapter|section|part|appendix|annex|article|unit|lesson)\s+[\dA-Z]{1,4}[.:]?)\s+\S")
CAPTION = re.compile(r"^(?i:figure|fig\.|table|chart|exhibit|diagram|map|photo|plate|graph)\s*(?:[A-Z]?\d{1,3}|[A-Z])(?:[.\-–]\d{1,3})*\s*[.:\-–—]?(?:\s|$)")
BULLET_SIGNS = {"•", "·", ".", "-", "*", "o", "▪", "◦", "●", "■", "–", "►", "▸", "○"}
SECTION = re.compile(r"^(?:\d{1,2}(?:\.\d{1,2}){0,4}|[A-Z](?:\.\d{1,2})+|[IVX]{1,5}\.)\s+[A-Z]")
NUMBER_ONLY = re.compile(r"(?:\d{1,2}(?:\.\d{1,2}){0,4}\.?|[A-Z]\.|[IVX]{1,5}\.)")
FOLIO = re.compile(r"^(?i:page\s*)?(?:\d{1,4}|[ivxlc]{1,7}|[IVXLC]{1,7})(?:\s*(?i:of|/)\s*\d{1,4})?$")

JOIN = 0.7
SAME_SIZE = 1.3
HEADING = 1.2
BOLD = 1.3
LOOK = 1.35
COLON_HEADS = 1
BIG_REPEAT = 1.3
TOP_HEADS = 1
NO_DASH = 1
WEIGHT_CHANGE = 1.35
MEASURE_HEIGHT = 60
TITLE = 1.6
EDGE = 0.07
FOLIO_EDGE = 0.12
GRID = 320
PICTURE_AREA = 0.012
PICTURE_SIDE = 0.03
PICTURE_INK = 0.15
PICTURE_TEXT = 0.3
CHART_AREA = 0.03
LABEL_REACH = 2.5
RULED = 1
GRID_PICTURE = 0.5
GRID_FILLED = 0.5
TABLE_ROWS = 3
CELL_WORDS = 6
CAPTION_GAP = 3.0
PICTURE_WIDTH = 1200
ROLE_HEADING = 0.5
ROLE_NOT_HEADING = 0.05
ROLE_TABLE = 0.4
ROLE_KEEP_TABLE = 0.2
ROW_JOIN = 1
SPLIT_GAP = 0.8
HEAD_ROWS = 2
ROLES_FILE = "roles.pt"

STYLE = """body{font-family:system-ui,sans-serif;line-height:1.5;max-width:52rem;margin:2rem auto;padding:0 1rem;color:#111}
section.page{border-bottom:1px solid #ccc;margin-bottom:2rem;padding-bottom:1rem}
.running{color:#666;font-size:.85em}
table{border-collapse:collapse;margin:1rem 0}
th,td{border:1px solid #bbb;padding:.2rem .5rem;text-align:left;vertical-align:top}
figure{margin:1rem 0}
figure img{max-width:100%;height:auto}
ul.marks,ol.marks{list-style:none;padding-left:1.5rem}
p.row span+span{margin-left:2rem}"""


@dataclass
class Block:
    kind: str
    lines: list[Line] = field(default_factory=list)
    box: Box = (0.0, 0.0, 0.0, 0.0)
    text: str = ""
    cells: list[list[str]] = field(default_factory=list)
    header: bool = False
    picture: str = ""
    caption: str = ""
    size: float = 1.0
    weight: float = 1.0
    level: int = 0
    tag: int = 0
    band: str = ""
    spans: dict = field(default_factory=dict)


def header_rows(b: Block) -> int:
    """Rows of a table's header: the first row, and those its taller merged cells reach down to."""
    if not b.header:
        return 0
    return max([1] + [h for (r, _), (h, _) in b.spans.items() if r == 0])


def overlap(a: Box, b: Box) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def union(a: Box, b: Box) -> Box:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def span(lines: list[Line]) -> Box:
    box = lines[0].box
    for line in lines[1:]:
        box = union(box, line.box)
    return box


def tall(line: Line) -> float:
    return max(1.0, line.box[3] - line.box[1])


def across(a: Box, b: Box) -> float:
    return min(a[2], b[2]) - max(a[0], b[0])


def body_height(lines: list[Line]) -> float:
    long = [tall(line) for line in lines if len(line.text) >= 25]
    heights = long if len(long) >= 3 else [tall(line) for line in lines]
    return float(np.median(heights)) if heights else 20.0


def measures(gray: np.ndarray, box: Box) -> tuple[float, float]:
    """Stroke width and the height of the dense band of ink (about the x-height) in a box, in pixels; zeros without ink."""
    x0, y0, x1, y1 = (max(0, int(round(v))) for v in box)
    crop = gray[y0:y1, x0:x1]
    if crop.shape[0] < 4 or crop.shape[1] < 4 or int(crop.max()) - int(crop.min()) < 40:
        return 0.0, 0.0
    scale = min(3.0, max(1.0, MEASURE_HEIGHT / crop.shape[0]))
    if scale > 1:
        crop = np.asarray(Image.fromarray(crop).resize((round(crop.shape[1] * scale), round(crop.shape[0] * scale)), Image.BILINEAR))
    p = np.bincount(crop.ravel(), minlength=256) / crop.size
    omega, mu = np.cumsum(p), np.cumsum(p * np.arange(256))
    ink = crop <= int(np.argmax((mu[-1] * omega - mu) ** 2 / np.maximum(omega * (1 - omega), 1e-9)))
    if ink.mean() > 0.5:
        ink = ~ink
    core = ink[1:-1, 1:-1]
    if core.sum() < 10:
        return 0.0, 0.0
    inner = core & ink[:-2, 1:-1] & ink[2:, 1:-1] & ink[1:-1, :-2] & ink[1:-1, 2:]
    width = 2.0 * core.sum() / max(1, int(core.sum() - inner.sum()))
    profile = ink.mean(axis=1)
    return float(width / scale), float((profile >= 0.35 * profile.max()).sum() / scale)


def joined(lines: list[Line], words: dict | None = None) -> str:
    """The lines' text as one paragraph; a word split by a hyphen at a line's end is mended when the word list knows it."""
    out = ""
    for line in lines:
        text = " ".join(line.text.split())
        if not text:
            continue
        head, tail = re.search(r"([^\W\d_]+)-$", out), re.match(r"[^\W\d_]+", text)
        if head and tail and text[0].islower():
            whole = head.group(1) + tail.group(0)
            known = words is not None and (whole in words or whole.lower() in words)
            out = out[:-1] + text if known else out + text
        else:
            out = f"{out} {text}" if out else text
    return out


def in_order(lines: list[Line], width: float) -> list[Line]:
    if len(lines) < 2 or len({line.row for line in lines}) > 1:
        return lines
    groups = reading_order([line.box for line in lines], width, None, [line.text for line in lines])
    out = []
    for r, group in enumerate(groups):
        for i in group:
            lines[i].row = r
            out.append(lines[i])
    return out


def rows_of(lines: list[Line]) -> list[list[Line]]:
    return [sorted(group, key=lambda line: line.box[0]) for _, group in groupby(lines, key=lambda line: line.row)]


def top(row: list[Line]) -> float:
    return min(line.box[1] for line in row)


def bottom(row: list[Line]) -> float:
    return max(line.box[3] for line in row)


def columns(rows: list[list[Line]]) -> list[list[float]]:
    cols: list[list[float]] = []
    for a, b in sorted((line.box[0], line.box[2]) for row in rows if len(row) > 1 for line in row):
        if cols and a < cols[-1][1]:
            cols[-1][1] = max(cols[-1][1], b)
        else:
            cols.append([a, b])
    return cols


def column(line: Line, cols: list[list[float]]) -> int:
    return max(range(len(cols)), key=lambda k: min(line.box[2], cols[k][1]) - max(line.box[0], cols[k][0]))


def table_columns(run: list[list[Line]]) -> list[list[float]] | None:
    multi = [row for row in run if len(row) > 1]
    if len(multi) < TABLE_ROWS:
        return None
    cols = columns(multi)
    if len(cols) < 2:
        return None
    if np.median([len(line.text.split()) for row in multi for line in row]) > CELL_WORDS:
        return None
    if sum(any(line.text.rstrip().endswith(":") for line in row) for row in multi) >= 0.5 * len(multi):
        return None
    if sum(len({column(line, cols) for line in row}) == len(row) for row in multi) < 0.8 * len(multi):
        return None
    return cols


def tables(rows: list[list[Line]], body: float) -> dict[int, tuple[int, list[list[float]]]]:
    found, i = {}, 0
    while i < len(rows):
        if len(rows[i]) < 2:
            i += 1
            continue
        j = i + 1
        while j < len(rows):
            gap = top(rows[j]) - bottom(rows[j - 1])
            if len(rows[j]) > 1 and -0.5 * body < gap < 2.5 * body:
                j += 1
            elif len(rows[j]) == 1 and -0.5 * body < gap < 0.6 * body and j + 1 < len(rows) and len(rows[j + 1]) > 1:
                j += 1
            else:
                break
        cols = table_columns(rows[i:j])
        if cols:
            found[i] = (j, cols)
        i = j
    return found


def role_tables(rows: list[list[Line]], found: dict[int, tuple[int, list[list[float]]]], chances: np.ndarray,
                height: int, width: int) -> dict[int, tuple[int, list[list[float]]]]:
    table = lambda run: share(chances, span([line for row in run for line in row]), height, width, "table")
    kept = {i: (j, cols) for i, (j, cols) in found.items() if table(rows[i:j]) >= ROLE_KEEP_TABLE}
    taken = {k for i, (j, _) in kept.items() for k in range(i, j)}
    i = 0
    while i < len(rows):
        if i in taken or table(rows[i:i + 1]) < ROLE_TABLE:
            i += 1
            continue
        j = i + 1
        while j < len(rows) and j not in taken and table(rows[j:j + 1]) >= ROLE_TABLE:
            j += 1
        multi = [row for row in rows[i:j] if len(row) > 1]
        cols = columns(multi) if len(multi) >= 2 else []
        if len(cols) >= 2 and j - i >= TABLE_ROWS:
            kept[i] = (j, cols)
        i = j
    return kept


def pieces(line: Line, gap: float) -> list[Line]:
    words = line.words
    if gap <= 0 or len(words) < 2:
        return [line]
    parts, start = [], 0
    for i in range(1, len(words)):
        if words[i].box[0] - words[i - 1].box[2] > gap * tall(line):
            parts.append(words[start:i])
            start = i
    parts.append(words[start:])
    if len(parts) == 1:
        return [line]
    return [Line(" ".join(w.text for w in ws), (ws[0].box[0], min(w.box[1] for w in ws), ws[-1].box[2], max(w.box[3] for w in ws)),
                 line.confidence, line.row, words=ws) for ws in parts]


def continues(cell: str, text: str) -> bool:
    return bool(cell) and cell[-1] not in ".!?:" and text[:1].islower()


def carries_on(grid_row: list[str], row: list[Line], cols: list[list[float]]) -> bool:
    above = [grid_row[column(line, cols)] for line in row]
    return (any(continues(cell, line.text) for cell, line in zip(above, row))
            and all(not cell or continues(cell, line.text) for cell, line in zip(above, row)))


def cells(run: list[list[Line]], cols: list[list[float]], body: float) -> list[list[str]]:
    grid: list[list[str]] = []
    last = 0.0
    for row in run:
        close = bool(grid) and top(row) - last < 0.5 * body
        if close and (len(row) == 1 or ROW_JOIN and carries_on(grid[-1], row, cols)):
            for line in row:
                k = column(line, cols)
                grid[-1][k] = f"{grid[-1][k]} {line.text}".strip()
        else:
            new = [""] * len(cols)
            for line in row:
                k = column(line, cols)
                new[k] = f"{new[k]} {line.text}".strip()
            grid.append(new)
        last = bottom(row)
    return grid


def has_header(grid: list[list[str]]) -> bool:
    if len(grid) < 3:
        return False
    digit = lambda s: any(c.isdigit() for c in s)
    return not any(digit(c) for c in grid[0]) and sum(any(digit(c) for c in row) for row in grid[1:]) >= 0.5 * (len(grid) - 1)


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


def merged(boxes: list[Box]) -> list[Box]:
    boxes = list(boxes)
    changed = True
    while changed:
        changed = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                    boxes[i] = union(a, b)
                    del boxes[j]
                    changed = True
                    break
            if changed:
                break
    return boxes


def grow(mask: np.ndarray, steps: int = 1) -> np.ndarray:
    out = mask.copy()
    for _ in range(steps):
        step = out.copy()
        step[1:] |= out[:-1]
        step[:-1] |= out[1:]
        step[:, 1:] |= out[:, :-1]
        step[:, :-1] |= out[:, 1:]
        out = step
    return out


def chart_labels(lines: list[Line], box: Box) -> list[Line] | None:
    within = [line for line in lines if inside(line, box)]
    short = [line for line in within if len(line.text.split()) <= 3 and any(c.isdigit() for c in line.text)]
    rows = rows_of(within)
    if len(short) < 4 or len(short) < 0.6 * len(within) or sum(len(r) > 1 for r in rows) > 0.35 * len(rows):
        return None
    return within


def pictures(gray: np.ndarray, lines: list[Line], body: float) -> list[Box]:
    """Parts of the page with ink that no text line covers (photos, drawings, unread handwriting), and charts with their labels."""
    height, width = gray.shape
    cell = max(2, -(-max(height, width) // GRID))
    h, w = height // cell, width // cell
    if h < 4 or w < 4:
        return []
    grid = gray[:h * cell, :w * cell].reshape(h, cell, w, cell)
    ink = ((grid < 160).mean(axis=(1, 3)) >= 0.04) | ((grid < 215).mean(axis=(1, 3)) >= 0.5)
    text = np.zeros_like(ink)
    for line in lines:
        pad = 0.25 * tall(line)
        x0, y0 = int((line.box[0] - pad) // cell), int((line.box[1] - pad) // cell)
        x1, y1 = int((line.box[2] + pad) // cell) + 1, int((line.box[3] + pad) // cell) + 1
        text[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = True
    ink &= ~text
    found = []
    for x0, y0, x1, y1 in regions(grow(ink)):
        bw, bh = x1 - x0, y1 - y0
        if bw * bh < PICTURE_AREA * h * w or bw < PICTURE_SIDE * w or bh < PICTURE_SIDE * h:
            continue
        if ink[y0:y1, x0:x1].mean() < PICTURE_INK or text[y0:y1, x0:x1].mean() > PICTURE_TEXT:
            continue
        if (x0 == 0 or y0 == 0 or x1 == w or y1 == h) and max(bw / bh, bh / bw) > 6:
            continue
        found.append((float(x0 * cell), float(y0 * cell), float(x1 * cell), float(y1 * cell)))
    for x0, y0, x1, y1 in regions(grow(ink, 2)):
        if not CHART_AREA * h * w <= (x1 - x0) * (y1 - y0) <= 0.6 * h * w:
            continue
        pad = 1.5 * body
        box = trimmed((x0 * cell - pad, y0 * cell - pad, x1 * cell + pad, y1 * cell + pad), lines)
        labels = chart_labels(lines, box) if box else None
        if labels:
            found.append(span(labels + [Line("", (float(x0 * cell), float(y0 * cell), float(x1 * cell), float(y1 * cell)), 1.0)]))
    kept = []
    for box in merged(found):
        box = trimmed(box, lines)
        if not box or (box[2] - box[0]) * (box[3] - box[1]) < PICTURE_AREA * height * width:
            continue
        if box[2] - box[0] >= 5 * (box[3] - box[1]) and any(
                box[1] <= (line.box[1] + line.box[3]) / 2 <= box[3] and line.box[2] >= box[0] - 2 * tall(line)
                and line.box[0] <= box[2] + 2 * tall(line) for line in lines):
            continue
        kept.append(with_labels(box, lines, body))
    return merged(kept)


def label(line: Line) -> bool:
    return len(line.text.split()) <= 4 and any(c.isdigit() for c in line.text)


def with_labels(box: Box, lines: list[Line], body: float) -> Box:
    """A chart's box grown over the number labels around it (axis values, data labels)."""
    for _ in range(3):
        pad = LABEL_REACH * body
        reach = (box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad)
        near = [line for line in lines if inside(line, reach) and not inside(line, box) and label(line)]
        if len(near) < 3 and sum(label(line) for line in lines if inside(line, box)) < 3 or not near:
            break
        box = span(near + [Line("", box, 1.0)])
    return box


def inside(line: Line, box: Box) -> bool:
    return box[0] <= (line.box[0] + line.box[2]) / 2 <= box[2] and box[1] <= (line.box[1] + line.box[3]) / 2 <= box[3]


def trimmed(box: Box, lines: list[Line]) -> Box | None:
    """The box cut back so that no line of running text (five words or more) stays inside it."""
    x0, y0, x1, y1 = box
    for line in sorted(lines, key=lambda line: line.box[1]):
        if len(line.text.split()) < 5 or not inside(line, (x0, y0, x1, y1)):
            continue
        if (line.box[1] + line.box[3]) / 2 > (y0 + y1) / 2:
            y1 = min(y1, line.box[1])
        else:
            y0 = max(y0, line.box[3])
    return (x0, y0, x1, y1) if y1 > y0 else None


def data_uri(image: Image.Image, box: Box) -> str:
    x0, y0, x1, y1 = (int(v) for v in box)
    crop = image.crop((max(0, x0 - 4), max(0, y0 - 4), min(image.width, x1 + 4), min(image.height, y1 + 4)))
    if crop.width > PICTURE_WIDTH:
        crop = crop.resize((PICTURE_WIDTH, max(1, round(crop.height * PICTURE_WIDTH / crop.width))), Image.LANCZOS)
    buffer = io.BytesIO()
    crop.convert("RGB").save(buffer, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def joins(block: Block, line: Line, body: float, size: dict[int, float], weight: dict[int, float]) -> bool:
    prev = block.lines[-1]
    small = min(tall(prev), tall(line))
    a, b = size.get(id(prev), 1.0), size.get(id(line), 1.0)
    if max(a, b) > SAME_SIZE * min(a, b) and max(tall(prev), tall(line)) > SAME_SIZE * small:
        return False
    u, v = weight.get(id(prev), 1.0), weight.get(id(line), 1.0)
    if min(u, v) > 0 and max(u, v) / min(u, v) > WEIGHT_CHANGE:
        return False
    if BULLET.match(line.text) or CAPTION.match(line.text):
        return False
    ends = prev.text.rstrip()[-1:] in ".!?:;"
    if len(block.lines) == 1 and section(prev.text) and not ends and line.text[:1].isupper():
        return False
    gap = line.box[1] - prev.box[3]
    if gap < -0.6 * small:
        return (len(block.lines) > 1 and not ends and line.text[:1].islower() and line.box[0] >= prev.box[2] - body
                and max(a, b) <= 1.15 * min(a, b))
    if gap > JOIN * small or across(block.box, line.box) <= 0:
        return False
    if len(block.lines) > 1:
        gaps = [d.box[1] - c.box[3] for c, d in zip(block.lines, block.lines[1:]) if d.box[1] > c.box[1]]
        if gaps and gap > max(1.6 * max(gaps) + 0.15 * small, 0.45 * small):
            return False
    return not (ends and (prev.box[2] < block.box[2] - 2.5 * body or line.box[0] > block.box[0] + 1.2 * body))


def section(text: str) -> bool:
    return SECTION.match(text) is not None and not ORDERED.match(text) and len(text.split()) <= 9


def furniture(block: Block, height: float) -> str | None:
    words = block.text.split()
    top_band, foot_band = block.box[3] <= EDGE * height, block.box[1] >= (1 - EDGE) * height
    folio = FOLIO.match(block.text) and (block.box[3] <= FOLIO_EDGE * height or block.box[1] >= (1 - FOLIO_EDGE) * height)
    if top_band and not folio and TOP_HEADS and len(words) <= 10 and (block.size >= HEADING or block.size * block.weight >= LOOK):
        return None
    if (top_band or foot_band) and len(words) <= 12 or folio:
        return "head" if block.box[1] < height / 2 else "foot"
    return None


def heading(block: Block) -> bool:
    words = block.text.split()
    if not words or len(words) > 20 or len(block.lines) > 3 or sum(c.isalpha() for c in block.text) < 3:
        return False
    if block.text[-1] in ".,;:" and not (COLON_HEADS and block.text[-1] == ":" and len(block.lines) == 1 and block.weight >= BOLD
                                         and len(words) <= 6):
        return False
    if block.size >= HEADING or (block.size * block.weight >= LOOK and len(words) <= 10):
        return True
    caps = block.text.upper() == block.text and len(words) <= 10
    numbered = NUMBERED.match(block.text) is not None and len(words) <= 14
    if len(block.lines) == 1 and section(block.text):
        return True
    return (block.weight >= BOLD and len(words) <= 14) or (caps and numbered) or ((caps or numbered) and block.weight >= 1.2)


def role_heading(block: Block, chances: np.ndarray | None, height: int, width: int) -> bool:
    if NO_DASH and block.text[:1] in "—–-":
        return False
    if chances is None:
        return heading(block)
    head = share(chances, block.box, height, width, "heading", "title")
    words = block.text.split()
    if head >= ROLE_HEADING and words and len(words) <= 20 and len(block.lines) <= 3 and sum(c.isalpha() for c in block.text) >= 3:
        return True
    return head >= ROLE_NOT_HEADING and heading(block)


def head_rows(row: list[Line], chances: np.ndarray, height: int, width: int) -> list[list[Line]]:
    if len(row) < 2 or not HEAD_ROWS:
        return [row]
    chance = [share(chances, line.box, height, width, "heading", "title") for line in row]
    heads = [c >= ROLE_HEADING for c in chance]
    if all(heads):
        return [[Line(" ".join(line.text for line in row), span(row), min(line.confidence for line in row), row[0].row,
                      words=[w for line in row for w in line.words])]]
    if HEAD_ROWS < 2 or not any(heads):
        return [row]
    named = all(len(line.text.split()) >= 2 and sum(c.isalpha() for c in line.text) >= 6 for line, h in zip(row, heads) if h)
    rest = [line for line, h in zip(row, heads) if not h]
    plain = all(c < 0.2 for c, h in zip(chance, heads) if not h) and not all(FOLIO.match(line.text.strip()) for line in rest)
    return [[line] for line in row] if named and plain else [row]


def role_break(block: Block, line: Line, chances: np.ndarray | None, height: int, width: int) -> bool:
    if chances is None:
        return False
    a = share(chances, block.lines[-1].box, height, width, "heading", "title")
    b = share(chances, line.box, height, width, "heading", "title")
    return max(a, b) >= ROLE_HEADING and min(a, b) < ROLE_NOT_HEADING


def bullet_row(row: list[Line]) -> list[Line]:
    """A row that starts with a bullet or a section number read as its own piece, as one line (or, for a bullet before table cells, the cells)."""
    sign = row[0]
    if len(row) == 2 and NUMBER_ONLY.fullmatch(sign.text.strip()) and row[1].text.strip()[:1].isupper():
        return [Line(f"{sign.text.strip()} {row[1].text.strip()}", span(row), min(line.confidence for line in row), sign.row)]
    if sign.text.strip() not in BULLET_SIGNS or sign.box[2] - sign.box[0] > 2 * tall(sign):
        return row
    if len(row) > 2:
        return row[1:]
    return [Line(f"• {row[1].text.strip()}", span(row), min(line.confidence for line in row), sign.row)]


def dotted(gray: np.ndarray, line: Line, covered: list[Box]) -> bool:
    """A filled dot just left of the line that no text line covers: a bullet the reader did not keep."""
    h = tall(line)
    x0, x1 = int(max(0, line.box[0] - 2.5 * h)), int(max(0, line.box[0] - 0.15 * h))
    y0, y1 = int(max(0, line.box[1])), int(line.box[3])
    if x1 - x0 < 3 or any(across(box, (x0, y0, x1, y1)) > 0 and box[1] < y1 and y0 < box[3] for box in covered):
        return False
    ink = gray[y0:y1, x0:x1] < 128
    if ink.sum() < 4:
        return False
    ys, xs = np.nonzero(ink)
    bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    return 0.12 * h <= bw <= 0.6 * h and 0.12 * h <= bh <= 0.6 * h and 0.6 <= bw / bh <= 1.6 and ink.sum() >= 0.55 * bw * bh


def layout(image: Image.Image | np.ndarray, lines: list[Line], words: dict | None = None, roles: Roles | None = None) -> list[Block]:
    """The blocks of one page in reading order, from its picture and the lines read on it."""
    picture = Image.fromarray(image) if isinstance(image, np.ndarray) else ImageOps.exif_transpose(image)
    gray = np.asarray(picture.convert("L"))
    height, width = gray.shape
    lines = in_order([line for line in lines if line.text.strip()], width)
    chances = roles.page(gray, [w.box for line in lines for w in (line.words or [line])]) if roles is not None else None
    body = body_height(lines)
    ruled: list[Block] = []
    for grid in (grids(gray, body, [w.box for line in lines for w in (line.words or [line])]) if RULED else []):
        inner = [line for line in lines if grid_inside(line, grid.box)]
        made = grid_cells(grid, inner, body)
        if made is None or (chances is not None and share(chances, grid.box, height, width, "picture") > GRID_PICTURE
                            and share(chances, grid.box, height, width, "table") < ROLE_KEEP_TABLE and grid_filled(*made) < GRID_FILLED):
            continue
        table = Block("table", inner, grid.box)
        table.cells, table.spans = made
        table.header = has_header(table.cells)
        ruled.append(table)
    taken = {id(line) for t in ruled for line in t.lines}
    lines = [line for line in lines if id(line) not in taken]
    figures = [Block("figure", box=box) for box in pictures(gray, lines, body)
               if not any(overlap(box, t.box) > 0.5 * max(1.0, (box[2] - box[0]) * (box[3] - box[1])) for t in ruled)]
    for f in figures:
        f.lines = [line for line in lines if inside(line, f.box)]
        f.text = " ".join(line.text for line in f.lines)
        f.picture = data_uri(picture, f.box)
    taken = {id(line) for f in figures for line in f.lines}
    lines = [line for line in lines if id(line) not in taken]

    rows = [bullet_row(row) if len(row) > 1 else row for row in rows_of(lines)]
    boxes = [line.box for line in lines]
    for r, row in enumerate(rows):
        if len(row) == 1 and not BULLET.match(row[0].text) and dotted(gray, row[0], boxes):
            rows[r] = [Line(f"• {row[0].text}", row[0].box, row[0].confidence, row[0].row, row[0].polygon, row[0].words)]
    rows = [kept for kept in ([line for line in row if any(c.isalnum() or c in "☐☑" for c in line.text)] for row in rows) if kept]
    if chances is not None:
        rows = [part for row in rows for part in head_rows(row, chances, height, width)]
    lines = [line for row in rows for line in row]
    seen = {id(line): measures(gray, line.box) for line in lines}
    long = [line for line in lines if len(line.text) >= 25 and seen[id(line)][1] > 0] or [line for line in lines if seen[id(line)][1] > 0]
    x_body = float(np.median([seen[id(line)][1] for line in long])) if long else 0.0
    size = {id(line): (seen[id(line)][1] / x_body if x_body and seen[id(line)][1] else tall(line) / body) for line in lines}
    ref = float(np.median([seen[id(line)][0] / size[id(line)] for line in long])) if long else 0.0
    weight = {id(line): (seen[id(line)][0] / size[id(line)] / ref if ref and seen[id(line)][0] else 1.0) for line in lines}

    found = tables(rows, body)
    if chances is not None:
        found = role_tables(rows, found, chances, height, width)
    blocks: list[Block] = []
    k = 0
    while k < len(rows):
        if k in found:
            end, cols = found[k]
            run = rows[k:end]
            if chances is not None and SPLIT_GAP > 0:
                split = []
                for row in run:
                    split.append([])
                    for line in row:
                        for piece in pieces(line, SPLIT_GAP):
                            size[id(piece)], weight[id(piece)] = size[id(line)], weight[id(line)]
                            split[-1].append(piece)
                run = split
                cols = columns([row for row in run if len(row) > 1]) or cols
            table = Block("table", [line for row in run for line in row])
            table.box, table.cells = span(table.lines), cells(run, cols, body)
            table.header = has_header(table.cells)
            blocks.append(table)
            k = end
            continue
        row = rows[k]
        k += 1
        if len(row) > 1:
            blocks.append(Block("row", row, span(row), " ".join(line.text for line in row)))
        elif (blocks and blocks[-1].kind == "p" and joins(blocks[-1], row[0], body, size, weight)
              and not role_break(blocks[-1], row[0], chances, height, width)):
            blocks[-1].lines.append(row[0])
            blocks[-1].box = union(blocks[-1].box, row[0].box)
        else:
            blocks.append(Block("p", [row[0]], row[0].box))

    for b in blocks:
        if b.kind == "p":
            b.text = joined(b.lines, words)
        if b.lines:
            b.size = float(np.median([size[id(line)] for line in b.lines]))
            b.weight = float(np.median([weight[id(line)] for line in b.lines]))
        if b.box[3] <= FOLIO_EDGE * height or b.box[1] >= (1 - FOLIO_EDGE) * height:
            b.band = "head" if b.box[1] < height / 2 else "foot"
        if b.kind in ("p", "row"):
            b.kind = furniture(b, height) or b.kind
        if b.kind == "p":
            if CAPTION.match(b.text):
                b.kind = "caption"
            elif role_heading(b, chances, height, width):
                b.kind = "h"
            elif BULLET.match(b.text):
                b.kind = "li"

    for f in sorted(ruled, key=lambda t: t.box[1]) + sorted(figures, key=lambda f: f.box[1]):
        at = next((i for i, b in enumerate(blocks) if b.kind not in ("head", "foot") and b.box[1] >= f.box[1]
                   and across(b.box, f.box) > 0), len(blocks))
        blocks.insert(at, f)
    for i, b in enumerate(blocks):
        if b.kind != "caption":
            continue
        kind = "table" if b.text[:5].lower() == "table" else "figure"
        between = []
        while i - len(between) - 1 >= 0 and len(between) < 2 and blocks[i - len(between) - 1].kind == "p" and len(blocks[i - len(between) - 1].text.split()) <= 5:
            between.append(i - len(between) - 1)
        options = [(i - len(between) - 1, between), (i + 1, [])] if between else [(i - 1, []), (i + 1, [])]
        for at, inner in options:
            if not (0 <= at < len(blocks)) or blocks[at].kind != kind or blocks[at].caption or across(blocks[at].box, b.box) <= 0:
                continue
            if max(blocks[at].box[1] - b.box[3], b.box[1] - blocks[at].box[3]) > CAPTION_GAP * body + sum(blocks[k].box[3] - blocks[k].box[1] for k in inner):
                continue
            blocks[at].caption, b.kind = b.text, "gone"
            for k in inner:
                blocks[at].text = f"{blocks[at].text} {blocks[k].text}".strip()
                blocks[k].kind = "gone"
            break
        else:
            b.kind = "p"
    return [b for b in blocks if b.kind != "gone"]


def depth(text: str) -> int:
    m = re.match(r"(?:[A-Z]|\d{1,2})((?:\.\d{1,2}){0,4})\.?\s", text)
    return m.group(1).count(".") + 1 if m else 1


def style(block: Block) -> tuple[int, bool, bool]:
    return round(float(np.log(max(block.size, 0.5)) / np.log(1.15))), block.weight >= BOLD, block.text.upper() == block.text


def levels(heads: list[Block]) -> None:
    keys = sorted({style(b) for b in heads}, reverse=True)
    for b in heads:
        b.level = keys.index(style(b)) + 1
    numbered = [b for b in heads if NUMBERED.match(b.text)]
    if len(numbered) < max(2, 0.5 * len(heads)):
        return
    sizes: dict[int, list[float]] = {}
    for b in numbered:
        b.level = depth(b.text)
        sizes.setdefault(b.level, []).append(float(np.log(max(b.size, 0.5))))
    middle = {d: float(np.median(v)) for d, v in sizes.items()}
    for b in heads:
        if not NUMBERED.match(b.text):
            size = float(np.log(max(b.size, 0.5)))
            b.level = min(middle, key=lambda d: (abs(middle[d] - size), d))


def arrange(pages: list[tuple[int, list[Block]]], title: str) -> str:
    """Marks running heads and feet that repeat, the title and heading levels; returns the title."""
    seen: dict[str, int] = {}
    sizes: dict[str, list[float]] = {}
    for _, blocks in pages:
        for text in {re.sub(r"\d+", "#", b.text.lower()) for b in blocks if b.band and b.text}:
            seen[text] = seen.get(text, 0) + 1
        for b in blocks:
            if b.band and b.text:
                sizes.setdefault(re.sub(r"\d+", "#", b.text.lower()), []).append(b.size)
    for _, blocks in pages:
        for b in blocks:
            key = re.sub(r"\d+", "#", b.text.lower())
            if (b.band and b.kind in ("p", "row", "h") and seen.get(key, 0) >= 2
                    and not (BIG_REPEAT and b.size > BIG_REPEAT * float(np.median(sizes[key])))):
                b.kind = b.band
    heads = [b for _, blocks in pages for b in blocks if b.kind == "h"]
    if pages:
        first = [b for b in pages[0][1] if b.kind not in ("head", "foot", "figure")][:3]
        top = max((b for b in first if b.kind == "h"), key=lambda b: b.size, default=None)
        if top is not None and top.size >= TITLE and top.size >= 0.9 * max(b.size for b in heads) and not NUMBERED.match(top.text):
            top.kind = "title"
            heads.remove(top)
            title = top.text
    levels(heads)
    under = 1 if any(b.kind == "title" for _, blocks in pages for b in blocks) else 0
    open_: list[int] = []
    for _, blocks in pages:
        for b in blocks:
            if b.kind == "title":
                b.tag, open_ = 1, []
            elif b.kind == "h":
                while open_ and open_[-1] >= b.level:
                    open_.pop()
                open_.append(b.level)
                b.tag = min(6, len(open_) + under)
    return title


def grouped(blocks: list[Block]) -> list[Block | tuple[str, list[str]]]:
    """A page's blocks without its running heads and feet, each run of list items as ("ul" or "ol", items)."""
    flow = [b for b in blocks if b.kind not in ("head", "foot")]
    out: list[Block | tuple[str, list[str]]] = []
    i = 0
    while i < len(flow):
        if flow[i].kind != "li":
            out.append(flow[i])
            i += 1
            continue
        kind = "ol" if ORDERED.match(flow[i].text) else "ul"
        j = i
        while j < len(flow) and flow[j].kind == "li" and ("ol" if ORDERED.match(flow[j].text) else "ul") == kind:
            j += 1
        items = [b.text for b in flow[i:j]]
        signs = [t[0] for t in items if t[0] in BULLET_SIGNS]
        if len(signs) == len(items) and len(set(signs)) > 1:
            items = [max(signs, key=signs.count) + t[1:] for t in items]
        out.append((kind, items))
        i = j
    return out


def page_html(pages: list[tuple[int, list[Block]]], title: str, lang: str = "en") -> str:
    """The web page for blocks that have been through `arrange`."""
    from samocr import __version__

    esc = lambda s: html.escape(s, quote=False)
    out = ["<!DOCTYPE html>", f'<html lang="{html.escape(lang)}">', "<head>", '<meta charset="utf-8">',
           '<meta name="viewport" content="width=device-width, initial-scale=1">', f'<meta name="generator" content="SamOCR {__version__}">',
           f"<title>{esc(title)}</title>", f"<style>\n{STYLE}\n</style>", "</head>", "<body>", "<main>"]

    def element(b: Block) -> str:
        if b.kind == "title":
            return f"<h1>{esc(b.text)}</h1>"
        if b.kind == "h":
            return f"<h{b.tag}>{esc(b.text)}</h{b.tag}>"
        if b.kind in ("row", "head", "foot") and len(b.lines) > 1:
            return '<p class="row">' + " ".join(f"<span>{esc(line.text)}</span>" for line in b.lines) + "</p>"
        if b.kind == "table":
            rows = []
            hidden = {(r + i, c + j) for (r, c), (h, w) in b.spans.items() for i in range(h) for j in range(w)} - set(b.spans)
            for r, row in enumerate(b.cells):
                cell = "th" if r < header_rows(b) else "td"
                scope = ' scope="col"' if cell == "th" else ""
                parts = []
                for c, text in enumerate(row):
                    if (r, c) in hidden:
                        continue
                    h, w = b.spans.get((r, c), (1, 1))
                    extra = (f' rowspan="{h}"' if h > 1 else "") + (f' colspan="{w}"' if w > 1 else "")
                    parts.append(f"<{cell}{scope}{extra}>{esc(text)}</{cell}>")
                rows.append("<tr>" + "".join(parts) + "</tr>")
            caption = f"<caption>{esc(b.caption)}</caption>" if b.caption else ""
            return "<table>" + caption + "".join(rows) + "</table>"
        if b.kind == "figure":
            caption = f"<figcaption>{esc(b.caption)}</figcaption>" if b.caption else ""
            return f'<figure><img src="{b.picture}" alt="{html.escape(b.text)}">{caption}</figure>'
        return f"<p>{esc(b.text)}</p>"

    for n, blocks in pages:
        out.append(f'<section class="page" id="page-{n}" aria-label="Page {n}">')
        head = [b for b in blocks if b.kind == "head"]
        if head:
            out.append('<header class="running">' + "".join(element(b) for b in head) + "</header>")
        for item in grouped(blocks):
            if isinstance(item, tuple):
                kind, items = item
                out.append(f'<{kind} class="marks">' + "".join(f"<li>{esc(t)}</li>" for t in items) + f"</{kind}>")
            else:
                out.append(element(item))
        foot = [b for b in blocks if b.kind == "foot"]
        if foot:
            out.append('<footer class="running">' + "".join(element(b) for b in foot) + "</footer>")
        out.append("</section>")
    out += ["</main>", "</body>", "</html>", ""]
    return "\n".join(out)


def document(pages: list[tuple[int, list[Block]]], title: str, lang: str = "en") -> str:
    """The web page for the blocks of each page."""
    return page_html(pages, arrange(pages, title), lang)


def to_html(pages: list[tuple[Image.Image | np.ndarray, list[Line]]], title: str = "Scan", lang: str = "en",
            words: dict | None = None, roles: Roles | None = None) -> str:
    """A web page from page pictures and the lines OCR.read found on each."""
    return document([(n, layout(image, lines, words, roles)) for n, (image, lines) in enumerate(pages, 1)], title, lang)


def page_images(path: str | Path, dpi: float | None = None, pages: list[int] | None = None) -> Iterator[tuple[int, Image.Image, float | None]]:
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(str(path))
        try:
            for n in pages or range(1, len(pdf) + 1):
                yield n, pdf[n - 1].render(scale=(dpi or PDF_DPI) / 72).to_pil(), dpi or PDF_DPI
        finally:
            pdf.close()
        return
    with Image.open(path) as image:
        for i in range(getattr(image, "n_frames", 1)):
            if pages and i + 1 not in pages:
                continue
            image.seek(i)
            yield i + 1, ImageOps.exif_transpose(image).convert("RGB"), dpi or image_dpi(image)


@lru_cache(maxsize=4)
def _roles(path: str) -> Roles:
    return Roles(path)


def page_roles(ocr: OCR) -> Roles | None:
    """The page finder that goes with the OCR's models, if there is one."""
    models = getattr(ocr, "options", {}).get("models")
    root = Path(models) if models else model_dir()
    path = root / ROLES_FILE
    if not path.exists() and root == cache_dir() and ROLES_FILE in manifest():
        path = fetch(ROLES_FILE)
    return _roles(str(path)) if path.exists() else None


@dataclass
class Page:
    number: int
    blocks: list[Block]
    lines: list[Line]
    width: int
    height: int
    dpi: float
    picture: object = None


def read_pages(ocr: OCR, path: str | Path, dpi: float | None = None, pages: list[int] | None = None, cores: int | None = None,
               roles: Roles | bool | None = None, keep: Callable[[Image.Image], object] | None = None) -> list[Page]:
    """Read an image file or PDF and lay out each page; `keep` turns each page picture into what its Page holds."""
    roles = page_roles(ocr) if roles is None or roles is True else roles or None
    read = ocr.read_files([path], dpi, pages, cores=cores)[0] if cores else None
    lexicon = getattr(ocr.recognizer, "lexicon", None)
    words = lexicon.freq if lexicon is not None else None
    done = []
    for k, (n, image, d) in enumerate(page_images(path, dpi, pages)):
        lines = read[k] if read is not None else ocr.read(image, d)
        done.append(Page(n, layout(image, lines, words, roles), lines, image.width, image.height,
                         d or max(image.size) / PAGE_LENGTH, keep(image) if keep else None))
    return done


def export(ocr: OCR, path: str | Path, dpi: float | None = None, pages: list[int] | None = None, cores: int | None = None,
           lang: str = "en", roles: Roles | bool | None = None) -> str:
    """Read an image file or PDF and return it as one web page; roles=False lays it out without the page finder."""
    done = read_pages(ocr, path, dpi, pages, cores, roles)
    return document([(p.number, p.blocks) for p in done], Path(path).stem, lang)
