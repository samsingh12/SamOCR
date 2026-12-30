"""Table structure from the words OCR found: a small network says which pieces of text share a cell, a row or a column."""
from __future__ import annotations

import math
import re
import zlib
from dataclasses import replace

import numpy as np
import torch
from torch import nn

from samocr.pipeline import Line, Word
from samocr.section_net import SECTION, load as load_section
from samocr.table_head import shape_head, stub_rows
from samocr.typewriter import BLANK

PIECE_GAP = 0.8
MAX_PIECES = 600
FEATURES = 34
TEXT_FEATURES = 24
PITCH_FEATURES = 11
ROOM_FEATURES = 7
WORD_IDS = 4096
PAIRS = 12
PAIRS_AT_ONCE = 2048  # pairs of pieces that a processor takes at a time: their numbers stay in its cache
CUT = 0.5
OWN_HEAD = 1  # the networks that tell tables apart also name the header cells and the text outside the table
OWN_MEMBER = 1
LINE_CELLS = 0.7
LINE_ROWS = 0.5
LEAN_MOST = 0.04
LEAN_PAIRS = 10
LEAN_GAIN = 1.05
NUMBER = re.compile(r"^[(\-$€£¥]*[\d.,]*\d[\d.,]*%?\)?$")
AMOUNT = re.compile(r"\(?[$€£¥]?\d+(?:,\d{3})*(?:\.\d+)?\)?%?\)?[.,]?")
SIGNS_BEFORE = "$€£¥"
NEAR_ROWS = 8
SIGNS = re.compile(r"[$€£¥%()]")
BESIDE_APART = 0.5
ROW_LINES = 0.5  # weight of the line-level row head, where a network has one
ROW_REACH = 3
OVER_APART = 0.8


def visual_lines(lines: list[Line]) -> list[list[Line]]:
    """Lines side by side at one height, top to bottom, each left to right."""
    rows: list[list[Line]] = []
    for line in sorted(lines, key=lambda x: x.box[1]):
        t, b = line.box[1], line.box[3]
        for row in reversed(rows[-6:]):
            rt, rb = min(x.box[1] for x in row), max(x.box[3] for x in row)
            apart = all(line.box[0] >= x.box[2] - 1 or line.box[2] <= x.box[0] + 1 for x in row)
            if apart and min(b, rb) - max(t, rt) > 0.5 * min(b - t, rb - rt):
                row.append(line)
                break
        else:
            rows.append([line])
    rows.sort(key=lambda row: sum(x.box[1] + x.box[3] for x in row) / len(row))
    return [sorted(row, key=lambda x: x.box[0]) for row in rows]


def lean(lines: list[Line]) -> float:
    """How much the rows of a table sink from left to right, from the heights of its pieces of text; 0 when there is no telling."""
    box = np.array([line.box for line in lines], float).reshape(-1, 4)
    if len(box) < 3:
        return 0.0
    body = max(1.0, float(np.median(box[:, 3] - box[:, 1])))
    x, y = (box[:, 0] + box[:, 2]) / 2, (box[:, 1] + box[:, 3]) / 2
    dx, dy = x[:, None] - x[None], y[:, None] - y[None]
    near = (dx > 2 * body) & (np.abs(dy) < 1.6 * body)
    dx, dy = dx[near], dy[near]
    if len(dx) < LEAN_PAIRS:
        return 0.0
    slopes = np.linspace(-LEAN_MOST, LEAN_MOST, 81)
    level = np.array([np.exp(-((dy - slope * dx) / (0.18 * body)) ** 2).sum() for slope in slopes])
    best = int(level.argmax())
    return float(slopes[best]) if level[best] > LEAN_GAIN * level[40] else 0.0


def straightened(lines: list[Line], across: list, down: list) -> tuple[list[Line], list, list, float, tuple[float, float]]:
    """A leaning table's lines and ruled lines turned level, how much it leaned and the point it was turned around."""
    slope = lean(lines)
    if not slope:
        return lines, across, down, 0.0, (0.0, 0.0)
    x0, y0 = (float(np.mean([(line.box[k] + line.box[k + 2]) / 2 for line in lines])) for k in (0, 1))

    def moved(box: tuple, at: tuple | None = None, sloped: bool = False) -> tuple:
        x, y = at or ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        dx, dy = slope * (y - y0), -slope * (x - x0)
        thin = min(0.25 * (box[3] - box[1]), abs(slope) * (box[2] - box[0]) / 2) if sloped else 0.0
        return box[0] + dx, box[1] + dy + thin, box[2] + dx, box[3] + dy - thin

    out = []
    for line in lines:
        words = line.words or []
        middles = [(w.box[1] + w.box[3]) / 2 for w in words]
        sloped = bool(middles) and max(middles) - min(middles) > 0.5
        at = None if sloped else ((line.box[0] + line.box[2]) / 2, (line.box[1] + line.box[3]) / 2)
        out.append(replace(line, box=moved(line.box, None, sloped), words=[replace(w, box=moved(w.box, at, sloped)) for w in words]))
    across = [(y - slope * ((a + b) / 2 - x0), a + slope * (y - y0), b + slope * (y - y0)) for y, a, b in across]
    down = [(x + slope * ((a + b) / 2 - y0), a - slope * (x - x0), b - slope * (x - x0)) for x, a, b in down]
    return out, across, down, slope, (x0, y0)


def table_lines(lines: list[Line]) -> list[list[Line]]:
    """A table's lines side by side at one height, also when the table leans."""
    level = straightened(lines, [], [])[0]
    own = {id(b): a for a, b in zip(lines, level)}
    return [[own[id(line)] for line in row] for row in visual_lines(level)]


def pieces(lines: list[Line], down: list, body: float) -> tuple[list[list[Word]], list[int]]:
    """Runs of words along each visual line, cut at gaps wider than PIECE_GAP text heights, at drawn lines down and (LINE_CUTS)
    where one reading line ends and the next begins: header cells of tight tables stand closer than PIECE_GAP. On typewritten pages words
    with one blank between them stay together, mostly also those of two reading lines."""
    out: list[list[Word]] = []
    line_of: list[int] = []
    blank = BLANK.get()
    gap = max(PIECE_GAP * body, blank)
    rows = [sorted(((w, k) for k, x in enumerate(row) for w in (x.words or [Word(x.text, x.box, x.confidence)])), key=lambda p: p[0].box[0])
            for row in visual_lines(lines)]
    for n, words in enumerate(rows):
        run: list[Word] = []
        last = -1
        for at, (w, k) in enumerate(words):
            if run:
                end, mid = run[-1].box[2], (w.box[1] + w.box[3]) / 2
                ruled = any(end - 2 <= x <= w.box[0] + 2 and y0 <= mid <= y1 for x, y0, y1 in down)
                goes_on = k == last or blank > 0 and w.box[0] - end <= blank and not two_cells(run[-1].text, w.text)
                if w.box[0] - end > gap or ruled or not goes_on or next_amount(run[-1], w, words[at + 1:at + 2], rows[max(0, n - NEAR_ROWS):n + NEAR_ROWS + 1], body):
                    out.append(run)
                    line_of.append(n)
                    run = []
            run.append(w)
            last = k
        if run:
            out.append(run)
            line_of.append(n)
    return out, line_of


def two_cells(left: str, right: str) -> bool:
    """Whether words of two reading lines, one typed blank apart, are likelier two cells of a tight table: two figures, or two units in brackets."""
    figure = lambda text: any(ch.isdigit() for ch in text) and not any(ch.isalpha() for ch in text) and text[0] != "("
    return figure(left) and figure(right) or left.endswith(")") and right.startswith("(")


def next_amount(left: Word, right: Word, then: list, rows: list, body: float) -> bool:
    """Whether the next column's amount begins at `right`: a currency sign, alone or with its figure, straight after a whole figure, while at
    least two lines near it have a wide gap between what stands in line with the one and with the other."""
    own = [right] + [w for w, _ in then if right.text in SIGNS_BEFORE and w.box[0] - right.box[2] <= PIECE_GAP * body]
    if not AMOUNT.fullmatch(left.text) or right.text[:1] not in SIGNS_BEFORE or not any(ch.isdigit() for w in own for ch in w.text):
        return False
    end = own[-1].box[2]
    level = lambda w, x0, x1: min(w.box[2], x1) - max(w.box[0], x0) > 0.5 * min(w.box[2] - w.box[0], x1 - x0)
    beside = [any(b.box[0] - a.box[2] > PIECE_GAP * body and level(a, left.box[0], left.box[2]) and level(b, right.box[0], end)
                  for (a, _), (b, _) in zip(row, row[1:])) for row in rows]
    return sum(beside) >= 2


def part_columns(place: list[tuple[int, int, int, int]], spots: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Where two cells that stand beside each other claim the same place, the right one begins where the left one ends."""
    place, order = list(place), sorted(range(len(place)), key=lambda k: spots[k, 0])
    for n, a in enumerate(order):
        for b in order[n + 1:]:
            (r0, r1, c0, c1), (s0, s1, d0, d1) = place[a], place[b]
            if max(r0, s0) >= min(r1, s1) or max(c0, d0) >= min(c1, d1) or (spots[b, 0] + spots[b, 2]) / 2 <= spots[a, 2]:
                continue
            if d0 > c0:
                place[a] = (r0, r1, c0, d0)
            elif d1 > c1:
                place[b] = (s0, s1, c1, d1)
            elif c1 - c0 > 1:
                place[a], place[b] = (r0, r1, c0, c1 - 1), (s0, s1, c1 - 1, c1)
    return place


def piece_boxes(ps: list[list[Word]]) -> np.ndarray:
    return np.array([[min(w.box[0] for w in p), min(w.box[1] for w in p), max(w.box[2] for w in p), max(w.box[3] for w in p)]
                     for p in ps], float).reshape(-1, 4)


def piece_features(ps: list[list[Word]], line_of: list[int], body: float, across: list, down: list) -> tuple[np.ndarray, np.ndarray]:
    boxes = piece_boxes(ps)
    out = np.zeros((len(ps), FEATURES), np.float32)
    if not ps:
        return out, boxes
    B = max(body, 1.0)
    bx0, by0 = boxes[:, 0].min(), boxes[:, 1].min()
    W, H = max(boxes[:, 2].max() - bx0, 1.0), max(boxes[:, 3].max() - by0, 1.0)
    lines = max(line_of) + 1
    per: dict[int, list[int]] = {}
    for i, r in enumerate(line_of):
        per.setdefault(r, []).append(i)
    most = max(len(v) for v in per.values())
    top = {r: boxes[v, 1].min() for r, v in per.items()}
    bottom = {r: boxes[v, 3].max() for r, v in per.items()}
    for i, (p, r) in enumerate(zip(ps, line_of)):
        x0, y0, x1, y1 = boxes[i]
        xc, yc = (x0 + x1) / 2, (y0 + y1) / 2
        text = " ".join(w.text for w in p)
        chars = max(1, len(text.replace(" ", "")))
        words = text.split()
        row = per[r]
        k = row.index(i)
        gaps = [(x0 - boxes[row[k - 1], 2]) / B if k else 20.0, (boxes[row[k + 1], 0] - x1) / B if k + 1 < len(row) else 20.0,
                (y0 - bottom[r - 1]) / B if r - 1 in bottom else 20.0, (top[r + 1] - y1) / B if r + 1 in top else 20.0]
        ruled = [min([(y0 - y) / B for y, a, b in across if a - 2 <= xc <= b + 2 and y <= yc] + [20.0]),
                 min([(y - y1) / B for y, a, b in across if a - 2 <= xc <= b + 2 and y >= yc] + [20.0]),
                 min([(x0 - x) / B for x, a, b in down if a - 2 <= yc <= b + 2 and x <= xc] + [20.0]),
                 min([(x - x1) / B for x, a, b in down if a - 2 <= yc <= b + 2 and x >= xc] + [20.0])]
        out[i] = [(x0 - bx0) / W, (x1 - bx0) / W, (xc - bx0) / W, (x1 - x0) / W, (y0 - by0) / H, (y1 - by0) / H, (yc - by0) / H,
                  min((y0 - by0) / B, 200) / 50, min((x0 - bx0) / B, 200) / 50, (y1 - y0) / B, math.log1p((x1 - x0) / B) / 3,
                  r / max(1, lines - 1), k / max(1, len(row) - 1), len(row) / most, math.log1p(lines) / 4,
                  float(len(row) == most), float(len(row) == 1),
                  sum(c.isdigit() for c in text) / chars, sum(c.isalpha() for c in text) / chars,
                  sum(c.isupper() for c in text) / chars, math.log1p(chars) / 4, float(text.rstrip().endswith(":")),
                  float(text[:1].isupper()), float(bool(SIGNS.search(text))),
                  sum(bool(NUMBER.match(w)) for w in words) / max(1, len(words)), float(np.mean([w.confidence for w in p])),
                  *[max(-20.0, min(g, 20.0)) / 20 for g in gaps], *[max(0.0, min(g, 20.0)) / 20 for g in ruled]]
    return out, boxes


def text_features(ps: list[list[Word]]) -> tuple[np.ndarray, np.ndarray]:
    """What each piece's text looks like: the kinds of its first and last sign, open brackets, signs that end or carry on a
    phrase; and numbers for its first and last word (digits read as 0)."""
    kind = lambda c: (0 if c.islower() else 1 if c.isupper() else 2 if c.isdigit() else 3 if c in "([{" else 4 if c in ")]}" else 5 if c in "-–—" else
                      6 if c in ",;" else 7 if c in ".:" else 8 if c in "$€£¥%±<>≤≥=~+*†‡§" else 9)
    out, ids = np.zeros((len(ps), TEXT_FEATURES), np.float32), np.zeros((len(ps), 2), np.int64)
    for i, p in enumerate(ps):
        words = " ".join(w.text for w in p).split()
        text = " ".join(words)
        if not text:
            continue
        out[i, kind(text[0])] = 1
        out[i, 10 + kind(text[-1])] = 1
        out[i, 20] = min(3, sum(c in "([{" for c in text)) - min(3, sum(c in ")]}" for c in text))
        out[i, 21] = math.log1p(len(words)) / 3
        out[i, 22] = float(words[-1].lower() in {"and", "or", "of", "the", "in", "to", "for", "with", "by", "from", "on", "at", "per", "a", "an", "&", "/", "vs", "vs."})
        out[i, 23] = float(all(c in "-–—." for c in text))
        for k, w in enumerate((words[0], words[-1])):
            ids[i, k] = 1 + zlib.crc32(re.sub(r"\d", "0", w.lower()).encode()) % (WORD_IDS - 1)
    return out, ids


def pitch_features(boxes: np.ndarray, line_of: np.ndarray) -> np.ndarray:
    """How far each piece's line stands from the lines above and below it, and each piece from the ones over and under it,
    against the closest and the usual line distance of the table: in a table of even lines every line is a row."""
    n = len(boxes)
    out = np.zeros((n, PITCH_FEATURES), np.float32)
    if not n:
        return out
    line_of = np.asarray(line_of)
    mid = (boxes[:, 1] + boxes[:, 3]) / 2
    ids, at = np.unique(line_of, return_inverse=True)
    at_line = np.array([np.median(mid[at == k]) for k in range(len(ids))])
    steps = np.diff(at_line)
    if not len(steps):
        return out
    steps = np.maximum(steps, 1.0)
    low, usual, high = np.percentile(steps, 10), np.median(steps), np.percentile(steps, 90)
    rel = lambda v, base: float(np.clip(v / base, 0, 4)) / 2
    up = np.concatenate([[4 * high], steps])[at]
    down = np.concatenate([steps, [4 * high]])[at]
    share = np.minimum(boxes[:, None, 2], boxes[None, :, 2]) - np.maximum(boxes[:, None, 0], boxes[None, :, 0])
    under = share > 0.3 * np.minimum(boxes[:, 2] - boxes[:, 0], (boxes[:, 2] - boxes[:, 0])[:, None])
    gap = mid[None, :] - mid[:, None]
    other = at[None, :] != at[:, None]
    below = np.where(under & other & (gap > 0), gap, np.inf).min(1)
    above = np.where(under & other & (gap < 0), -gap, np.inf).min(1)
    even = float(np.clip(math.log(high / low), 0, 2))
    for i in range(n):
        out[i] = [rel(up[i], low), rel(up[i], usual), rel(down[i], low), rel(down[i], usual), rel(min(above[i], 9e9), low), rel(min(above[i], 9e9), usual),
                  rel(min(below[i], 9e9), low), rel(min(below[i], 9e9), usual), even, rel(up[i], down[i]), rel(down[i], up[i])]
    return out


def room_features(ps: list[list[Word]], boxes: np.ndarray, line_of: np.ndarray) -> np.ndarray:
    """Whether the first word of the piece below would have fitted at the end of each piece, given how wide its column gets, and
    its own at the end of the piece above: lines broken early are rows of their own, not one text broken to fit."""
    n = len(ps)
    out = np.zeros((n, ROOM_FEATURES), np.float32)
    if n < 2:
        return out
    line_of = np.asarray(line_of)
    x0, y0, x1, y1 = boxes.T
    wide, tall = np.maximum(x1 - x0, 1.0), np.maximum(np.median(y1 - y0), 1.0)
    first = np.array([p[0].box[2] - p[0].box[0] for p in ps])
    shared = np.minimum(x1[:, None], x1[None]) - np.maximum(x0[:, None], x0[None])
    over = shared > 0.3 * np.minimum(wide[:, None], wide[None])
    same = line_of[:, None] == line_of[None]
    column = over & ((over.astype(np.float32) @ same.astype(np.float32)).T < 1.5) | np.eye(n, dtype=bool)
    left, right = np.where(column, x0[None], np.inf).min(1), np.where(column, x1[None], -np.inf).max(1)
    middle = (y0 + y1) / 2
    gap = middle[None] - middle[:, None]
    below = np.where(over & ~same & (gap > 0), gap, np.inf)
    above = np.where(over & ~same & (gap < 0), -gap, np.inf)
    room = (right - left - wide) / tall
    fits = lambda i, j: room[i] - 0.3 - first[j] / tall
    clip = lambda v, most: float(np.clip(v / most, -1, 1))
    for i in range(n):
        d, u = int(below[i].argmin()), int(above[i].argmin())
        out[i] = [clip(room[i], 20), clip(first[i] / tall, 10), clip((x0[i] - left[i]) / tall, 10), clip((right[i] - x1[i]) / tall, 10),
                  clip(fits(i, d), 5) if np.isfinite(below[i, d]) else 0.0, clip(fits(u, i), 5) if np.isfinite(above[i, u]) else 0.0,
                  float(np.isfinite(below[i, d])) - float(np.isfinite(above[i, u]))]
    return out


def between(boxes: np.ndarray, across: list, down: list) -> tuple[np.ndarray, np.ndarray]:
    """For every two pieces, whether a drawn line down (v) or across (h) runs between them."""
    n = len(boxes)
    v, h = np.zeros((n, n), np.float32), np.zeros((n, n), np.float32)
    if not n:
        return v, h
    x0, y0, x1, y1 = boxes.T
    for x, a, b in down:
        side = (y1 >= a - 2) & (y0 <= b + 2)
        left, right = side & (x1 <= x + 2), side & (x0 >= x - 2)
        v = np.maximum(v, np.outer(left, right))
    for y, a, b in across:
        side = (x1 >= a - 2) & (x0 <= b + 2)
        over, under = side & (y1 <= y + 2), side & (y0 >= y - 2)
        h = np.maximum(h, np.outer(over, under))
    return np.maximum(v, v.T), np.maximum(h, h.T)


def pair_features(boxes: torch.Tensor, line: torch.Tensor, body: torch.Tensor, v: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    B = body.clamp(min=1.0)[:, None, None]
    x0, y0, x1, y1 = boxes.unbind(-1)
    diff = lambda a: ((a[:, None, :] - a[:, :, None]) / B / 20).clamp(-2, 2)
    w, t = (x1 - x0).clamp(min=1.0), (y1 - y0).clamp(min=1.0)
    ox = (torch.minimum(x1[:, :, None], x1[:, None]) - torch.maximum(x0[:, :, None], x0[:, None])) / torch.minimum(w[:, :, None], w[:, None])
    oy = (torch.minimum(y1[:, :, None], y1[:, None]) - torch.maximum(y0[:, :, None], y0[:, None])) / torch.minimum(t[:, :, None], t[:, None])
    gap = (line[:, None, :] - line[:, :, None]).float()
    return torch.stack([diff((x0 + x1) / 2), diff((y0 + y1) / 2), ox.clamp(-2, 1), oy.clamp(-2, 1), diff(x0), diff(x1), diff(y0), diff(y1),
                        (gap == 0).float(), (gap.abs() / 10).clamp(max=2), v, h], -1)


def over_pairs(net: nn.Module, x: torch.Tensor, *more: torch.Tensor) -> torch.Tensor:
    """`net` on every two pieces: on what the two are together (sum, product, difference) and on `more` about them. A processor takes a few
    rows of pairs at a time: the same numbers in half the time, and a page of small print needs no gigabytes for them."""
    n = x.shape[1]
    step = max(1, n if net.training or x.device.type != "cpu" else PAIRS_AT_ONCE // max(1, n))
    out = []
    for i in range(0, max(1, n), step):
        a, c = x[:, i:i + step, None], x[:, None]
        out.append(net(torch.cat([a + c, a * c, (a - c).abs(), *(m[:, i:i + step] for m in more)], -1)))
    return torch.cat(out, 1)


class TableNet(nn.Module):
    """Pieces through a transformer; for every two pieces, same cell / same row / same column (/ same table); for each piece, whether
    it belongs to a table and whether it is a column header. A second look reads the first pair guesses as attention biases."""

    def __init__(self, d: int = 96, layers: int = 3, heads: int = 4, refine: int = 1, text: int = 0, near: int = 0, pitch: int = 0, room: int = 0,
                 own: int = 0, lines: int = 0):
        super().__init__()
        self.config = {"d": d, "layers": layers, "heads": heads, "refine": refine, "text": text, "near": near, "pitch": pitch, "room": room, "own": own}
        if lines:
            self.config["lines"] = lines
        self.lines = lines
        says = 3 + own
        self.heads, self.text, self.near, self.pitch, self.room = heads, text, near, pitch, room
        seen = FEATURES + (TEXT_FEATURES if text else 0) + (PITCH_FEATURES if pitch else 0) + (ROOM_FEATURES if room else 0)
        self.inp = nn.Sequential(nn.Linear(seen, d), nn.GELU(), nn.Linear(d, d))
        if text:
            self.word = nn.ModuleList(nn.Embedding(WORD_IDS, text, padding_idx=0) for _ in range(2))
            self.words = nn.Linear(2 * text, d)
        if near:
            self.place = nn.Sequential(nn.Linear(PAIRS, 32), nn.GELU(), nn.Linear(32, heads))
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 2 * d, 0.1, batch_first=True, norm_first=True), layers,
                                         enable_nested_tensor=False)
        self.pair = nn.Sequential(nn.Linear(3 * d + PAIRS, d), nn.GELU(), nn.Linear(d, d), nn.GELU(), nn.Linear(d, says))
        self.refine = refine
        if refine:
            self.bias = nn.Linear(says + PAIRS, heads)
            self.enc2 = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 2 * d, 0.1, batch_first=True, norm_first=True),
                                              refine, enable_nested_tensor=False)
            self.pair2 = nn.Sequential(nn.Linear(3 * d + PAIRS + says, d), nn.GELU(), nn.Linear(d, d), nn.GELU(), nn.Linear(d, says))
        self.member = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        if lines:
            self.lpos = nn.Linear(4, d)
            self.lenc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 2 * d, 0.1, batch_first=True, norm_first=True), lines,
                                              enable_nested_tensor=False)
            self.lnext = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, 1))

    def line_rows(self, x, boxes, line, body, mask):
        """For each line of text and the next (by line number), the logit that they are one row: (batch, lines - 1)."""
        b, n = line.shape
        most = int(line.max()) + 2
        on = torch.zeros(b, most, n, device=x.device, dtype=x.dtype).scatter_(1, line[:, None].long(), mask[:, None].to(x.dtype))
        size = on.sum(2, keepdim=True)
        tok = on @ x / size.clamp(min=1)
        geo = on @ boxes.to(x.dtype) / size.clamp(min=1)
        scale = body.to(x.dtype).reshape(b, 1, 1).clamp(min=1)
        geo = (geo - geo[:, :1, :]) / (20 * scale)
        tok = self.lenc(tok + self.lpos(geo), src_key_padding_mask=size[..., 0] <= 0)
        a, c = tok[:, :-1], tok[:, 1:]
        return self.lnext(torch.cat([a + c, a * c, (a - c).abs()], -1))[..., 0]

    def attend(self, enc, x, bias, mask):
        n = x.shape[1]
        bias = bias.permute(0, 3, 1, 2).masked_fill(~mask[:, None, None, :], -1e4).reshape(-1, n, n)
        fast = torch.backends.mha.get_fastpath_enabled()
        torch.backends.mha.set_fastpath_enabled(False)
        try:
            return enc(x, mask=bias)
        finally:
            torch.backends.mha.set_fastpath_enabled(fast)

    def forward(self, feats, boxes, line, body, v, h, mask, ids=None):
        x = self.inp(feats)
        if self.text:
            x = x + self.words(torch.cat([e(ids[..., k]) for k, e in enumerate(self.word)], -1))
        pf = pair_features(boxes, line, body, v, h)
        x = self.attend(self.enc, x, self.place(pf), mask) if self.near else self.enc(x, src_key_padding_mask=~mask)
        logits = over_pairs(self.pair, x, pf)
        if self.refine:
            x = self.attend(self.enc2, x, self.bias(torch.cat([logits, pf], -1)), mask)
            logits = logits + over_pairs(self.pair2, x, pf, torch.sigmoid(logits))
        if self.lines:
            self.line_logits = self.line_rows(x, boxes, line, body, mask)
        return logits, self.member(x)[..., 0], self.head(x)[..., 0]


class Nets(list):
    """The networks of a tables file; `sections` marks the rows that title a section, when the file has that network."""

    sections = None


def load(path: str) -> Nets:
    """The networks in a tables file: one, or several whose guesses are averaged."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    nets = Nets()
    for one in saved.get("nets", [saved]):
        net = TableNet(**one["config"])
        net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in one["state"].items()})
        nets.append(net.eval())
    if "sections" in saved:
        nets.sections = load_section(saved["sections"])
    return nets


def cluster(sim: np.ndarray, cut: float) -> list[list[int]]:
    """Average-linkage groups: join the two groups with the highest mean likeness while it is above `cut`."""
    groups = [[i] for i in range(len(sim))]
    S = sim.astype(np.float64).copy()
    np.fill_diagonal(S, 0.0)
    size = np.ones(len(sim))
    alive = np.ones(len(sim), bool)
    while alive.sum() > 1:
        mean = S / np.outer(size, size)
        mean[~alive] = -1
        mean[:, ~alive] = -1
        np.fill_diagonal(mean, -1)
        i, j = np.unravel_index(int(mean.argmax()), mean.shape)
        if mean[i, j] <= cut:
            break
        S[i] += S[j]
        S[:, i] += S[:, j]
        S[i, i] = 0.0
        size[i] += size[j]
        alive[j] = False
        groups[i] += groups[j]
        groups[j] = []
    return [g for g in groups if g]


def bands(sim: np.ndarray, cut: float, pos: np.ndarray) -> list[tuple[int, int]]:
    """Rows or columns of cells in order; a cell spans every band it is like on average (at least its own)."""
    groups = sorted(cluster(sim, cut), key=lambda g: float(np.mean(pos[g])))
    own = {i: k for k, g in enumerate(groups) for i in g}
    out = []
    for i in range(len(sim)):
        hit = [k for k, g in enumerate(groups) if np.mean([sim[i, j] for j in g if j != i] or [1.0]) > cut] + [own[i]]
        out.append((min(hit), max(hit) + 1))
    return out


def line_votes(row: np.ndarray, line_of: np.ndarray) -> np.ndarray:
    """For every two pieces, the mean same-row chance over all pieces of their two lines of text."""
    _, at = np.unique(line_of, return_inverse=True)
    on = np.zeros((at.max() + 1, len(at)))
    on[at, np.arange(len(at))] = 1.0
    size = on.sum(1)
    return (on @ row @ on.T / np.outer(size, size))[at][:, at]


def clash(place: list[tuple[int, int, int, int]], spots: np.ndarray) -> tuple[int, int] | None:
    """Two cells put in one place, the upper one first."""
    order = sorted(range(len(place)), key=lambda k: (spots[k, 1] + spots[k, 3]) / 2)
    for i, a in enumerate(order):
        for b in order[i + 1:]:
            (r0, r1, c0, c1), (s0, s1, d0, d1) = place[a], place[b]
            if max(r0, s0) < min(r1, s1) and max(c0, d0) < min(c1, d1) and (spots[b, 1] + spots[b, 3]) / 2 > spots[a, 3]:
                return a, b
    return None


def side(spot: np.ndarray, upper: np.ndarray, lower: np.ndarray) -> int:
    """Where a cell stands beside two others, one above the other: 0 the upper row, 1 the lower one, 2 both."""
    beside = [min(spot[3], o[3]) - max(spot[1], o[1]) > 0.2 * min(spot[3] - spot[1], o[3] - o[1]) for o in (upper, lower)]
    if beside[0] != beside[1]:
        return int(beside[1])
    y, ya, yb = ((o[1] + o[3]) / 2 for o in (spot, upper, lower))
    return 0 if y < ya + 0.3 * (yb - ya) else 1 if y > ya + 0.7 * (yb - ya) else 2


def part_rows(place: list[tuple[int, int, int, int]], spots: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Where two cells share a place, the lower one begins where the upper one ends, in a new row if they had the same one."""
    place = list(place)
    for _ in range(len(place)):
        pair = clash(place, spots)
        if pair is None:
            break
        a, b = pair
        (r0, r1, c0, c1), (s0, s1, d0, d1) = place[a], place[b]
        if s0 > r0:
            place[a] = (r0, s0, c0, c1)
        elif s1 > r1:
            place[b] = (r1, s1, d0, d1)
        else:
            r = s0
            for k, (t0, t1, e0, e1) in enumerate(place):
                at = 0 if k == a else 1 if k == b else side(spots[k], spots[a], spots[b])
                if t0 > r:
                    t0, t1 = t0 + 1, t1 + 1
                elif t1 > r:
                    t0, t1 = r + 1 if t0 == r and at == 1 else t0, t1 + 1 if t1 > r + 1 or at else t1
                place[k] = (t0, t1, e0, e1)
            place[a], place[b] = (r0, r + 1, c0, c1), (r + 1, max(s1 + 1, r + 2), d0, d1)
    return place


def cell_votes(votes: np.ndarray, cells: list[list[int]]) -> np.ndarray:
    """The mean vote between the pieces of every two cells."""
    member = np.zeros((len(cells), len(votes)))
    for k, g in enumerate(cells):
        member[k, g] = 1.0 / len(g)
    return member @ votes @ member.T


def decode(probs: np.ndarray, boxes: np.ndarray, head: np.ndarray, line_of: np.ndarray | None = None, cut: float = CUT
           ) -> tuple[list[list[int]], list[tuple[int, int, int, int]], list[bool]]:
    """Pair likeness (n, n, 3) into cells (lists of pieces), each with its rows and columns (first, last + 1) and whether
    it is a header cell; a header cell spans the columns whose body cells lie under it. With each piece's line of text,
    whole lines vote on which of them are one row, and pieces share a cell only within a row."""
    if not len(probs):
        return [], [], []
    same, row = probs[:, :, 0], probs[:, :, 1]
    if line_of is not None:
        votes = line_votes(row, line_of)
        same = np.minimum(same, (1 - LINE_CELLS) * row + LINE_CELLS * votes)
        row = (1 - LINE_ROWS) * row + LINE_ROWS * votes
    cells = sorted(cluster(same, cut), key=lambda g: (boxes[g, 1].min(), boxes[g, 0].min()))
    R, C = cell_votes(row, cells), cell_votes(probs[:, :, 2], cells)
    rows = bands(R, cut, np.array([boxes[g, 1].min() for g in cells]))
    cols = bands(C, cut, np.array([(boxes[g, 0].min() + boxes[g, 2].max()) / 2 for g in cells]))
    is_head = [float(np.mean(head[g])) > 0.5 for g in cells]
    mids: dict[int, list[float]] = {}
    for k, (c0, c1) in enumerate(cols):
        if not is_head[k] and c1 - c0 == 1:
            mids.setdefault(c0, []).append((boxes[cells[k], 0].min() + boxes[cells[k], 2].max()) / 2)
    middle = {c: float(np.median(v)) for c, v in mids.items()}
    for k, g in enumerate(cells):
        if is_head[k]:
            under = [c for c, m in middle.items() if boxes[g, 0].min() - 2 <= m <= boxes[g, 2].max() + 2]
            if under:
                cols[k] = (min(under), max(under) + 1)
    place = [(r0, r1, c0, c1) for (r0, r1), (c0, c1) in zip(rows, cols)]
    spots = np.array([[*boxes[g, :2].min(0), *boxes[g, 2:].max(0)] for g in cells])
    place = part_rows(place, spots)
    return cells, part_columns(place, spots), is_head


def inputs(lines: list[Line], across: list, down: list, body: float):
    ps, line_of = pieces(lines, down, body)
    ps, line_of = ps[:MAX_PIECES], line_of[:MAX_PIECES]
    feats, boxes = piece_features(ps, line_of, body, across, down)
    v, h = between(boxes, across, down)
    looks, ids = text_features(ps)
    return ps, line_of, feats, boxes, v, h, looks, pitch_features(boxes, line_of), room_features(ps, boxes, line_of), ids


@torch.no_grad()
def guess(nets: list[TableNet], feats, boxes, line_of, body, v, h, looks, steps, room, ids) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = lambda a, dtype=torch.float32: torch.as_tensor(np.asarray(a), dtype=dtype)[None]
    args = (t(boxes), t(line_of, torch.long), torch.tensor([float(body)]), t(v), t(h), torch.ones(1, len(feats), dtype=torch.bool), t(ids, torch.long))
    seen = lambda net: np.concatenate([feats] + [part for part, on in ((looks, net.text), (steps, net.pitch), (room, net.room)) if on], 1)
    out = [net(t(seen(net)), *args) for net in nets]
    says = min(o[0].shape[-1] for o in out)
    probs = np.mean([torch.sigmoid(o[0])[0, ..., :says].numpy() for o in out], 0)
    probs = (probs + probs.transpose(1, 0, 2)) / 2
    own = [o for o, net in zip(out, nets) if net.config.get("own")] or out
    member = np.mean([torch.sigmoid(o[1])[0].numpy() for o in (own if OWN_MEMBER else out)], 0)
    head = np.mean([torch.sigmoid(o[2])[0].numpy() for o in (own if OWN_HEAD else out)], 0)
    heads = [torch.sigmoid(net.line_logits)[0].numpy() for net in nets if getattr(net, "lines", 0)]
    if heads and ROW_LINES:
        probs = probs.copy()
        probs[:, :, 1] = row_lines(probs[:, :, 1], np.mean(heads, 0), np.asarray(line_of))
    return probs, member, head


def row_lines(row: np.ndarray, nxt: np.ndarray, line_of: np.ndarray) -> np.ndarray:
    """Same-row chances of pieces on two different lines up to ROW_REACH apart, mixed with the line head's: lines i and j are one row when
    every line between them goes on the row of the one above (the product of the line-and-next chances)."""
    most = len(nxt) + 1
    same = np.eye(most)
    for i in range(most):
        p = 1.0
        for j in range(i + 1, min(most, i + ROW_REACH + 1)):
            p *= float(nxt[j - 1])
            same[i, j] = same[j, i] = p
    li = np.clip(line_of, 0, most - 1)
    near = (li[:, None] != li[None, :]) & (np.abs(li[:, None] - li[None, :]) <= ROW_REACH)
    return np.where(near, (1 - ROW_LINES) * row + ROW_LINES * same[li][:, li], row)


def own_lines(own: np.ndarray, member: np.ndarray, line_of: np.ndarray, areas: np.ndarray | None = None, trust: float = 0.0) -> list[list[int]]:
    """The visual lines of each table, from the chance that two pieces are in one table and that a piece is in any. `areas` is the
    page finder's table around each piece (-1: none); `trust` is its part of the vote on two lines that lie in two of its tables."""
    ids, at = np.unique(np.asarray(line_of), return_inverse=True)
    on = np.zeros((len(ids), len(at)))
    on[at, np.arange(len(at))] = 1.0
    size = on.sum(1)
    chance, same = on @ member / size, on @ own @ on.T / np.outer(size, size)
    if areas is not None:
        area = np.array([max(set(own), key=own.count) for own in (areas[at == k].tolist() for k in range(len(ids)))])
        both = (area[:, None] >= 0) & (area[None, :] >= 0)
        same = np.where(both & (area[:, None] != area[None, :]), (1 - trust) * same, same)
    held = [k for k in range(len(ids)) if chance[k] > 0.5]
    return sorted(sorted(int(ids[held[k]]) for k in g) for g in cluster(same[np.ix_(held, held)], CUT)) if held else []


def tables_among(nets: list[TableNet], lines: list[Line], across: list, down: list, body: float, seen: dict[int, float] | None = None,
                 trust: float = 0.0, areas: dict[int, int] | None = None, apart: float = 0.0, least: float = 0.0) -> list[list[list[Line]]] | None:
    """The rows of each table among `lines`, as the networks that tell tables apart see them (None when no network does, or there is
    too much text). `seen` is each line's chance of being in a table as the page finder sees it, and `areas` the page finder's table
    around it; they count for `trust` and `apart` of the votes. Pieces with less than `least` of the first vote are left out."""
    nets = [net for net in nets if net.config.get("own")]
    if not nets or not lines:
        return None
    level, across, down, _, _ = straightened(lines, across, down)
    first = {id(b): a for a, b in zip(lines, level)}
    rows = visual_lines(level)
    ps, line_of, feats, boxes, v, h, looks, steps, room, ids = inputs(level, across, down, body)
    if not 2 <= len(ps) < MAX_PIECES:
        return None
    probs, member, _ = guess(nets, feats, boxes, line_of, body, v, h, looks, steps, room, ids)
    at = [min(range(len(row)), key=lambda i: gap_between(p, row[i])) for p, row in zip(ps, (rows[k] for k in line_of))]
    of = [id(first[id(rows[k][i])]) for k, i in zip(line_of, at)]
    weak = set()
    if seen and trust:
        own: dict[int, list[float]] = {}
        for i, line in enumerate(of):
            own.setdefault(line, []).append((1 - trust) * float(member[i]) + trust * seen[line])
        weak = {line for line, votes in own.items() if float(np.mean(votes)) < least}
        row_seen = [float(np.average([seen[id(first[id(line)])] for line in row], weights=[len(line.words or [1]) for line in row])) for row in rows]
        member = (1 - trust) * member + trust * np.array([row_seen[k] for k in line_of])
    places = np.array([areas.get(line, -1) for line in of]) if areas else None
    found = [[[first[id(line)] for line in rows[k] if id(first[id(line)]) not in weak] for k in group]
             for group in own_lines(probs[:, :, 3], member, line_of, places, apart)]
    return [rows for rows in ([row for row in group if row] for group in found) if rows]


def gap_between(piece: list[Word], line: Line) -> float:
    """How far a piece's middle lies outside a line's box, sideways."""
    x = (piece[0].box[0] + piece[-1].box[2]) / 2
    return max(line.box[0] - x, x - line.box[2], 0.0)


def grid_look(nets: list[TableNet], lines: list[Line], across: list, down: list, body: float, xs: list[float], ys: list[float]) -> tuple[bool, int]:
    """What the networks make of a drawn grid: whether its cells hold several of theirs (most of the figures side by side in one
    cell apart, or most of those over each other), and how many of its rows are headings."""
    ps, line_of, feats, boxes, v, h, looks, steps, room, ids = inputs(lines, across, down, body)
    if len(ps) < 4:
        return False, 0
    probs, _, head = guess(nets, feats, boxes, line_of, body, v, h, looks, steps, room, ids)
    at: dict[tuple[int, int], list[int]] = {}
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        at.setdefault((int(np.searchsorted(ys, (y0 + y1) / 2)), int(np.searchsorted(xs, (x0 + x1) / 2))), []).append(i)
    pairs = [(a, b) for cell in at.values() for own in [sorted(cell, key=lambda i: (line_of[i], boxes[i, 0]))] for a, b in zip(own, own[1:])]
    digit = [any(c.isdigit() for w in p for c in w.text) for p in ps]
    number = [NUMBER.match(p[-1].text.strip()) is not None and not any(c.isalpha() for w in p for c in w.text) for p in ps]
    beside, over = ([(a, b) for a, b in pairs if (line_of[a] == line_of[b]) == level] for level in (True, False))
    crowded = False
    for near, marked, most, least in ((beside, digit, BESIDE_APART, 3), (over, digit, OVER_APART, 2), (over, number, 0.5, 3)):
        apart = [probs[a, b, 0] < 0.5 for a, b in near if marked[a] and marked[b]]
        crowded |= len(apart) >= max(least, 0.3 * len(near)) and float(np.mean(apart)) > most
    heads = 0
    for r in range(1, len(ys)):
        votes = [head[i] for (row, _), cell in at.items() if row == r for i in cell]
        if votes and float(np.mean(votes)) < 0.5:
            break
        heads = r if votes else heads
    return crowded, heads if heads < len(ys) - 1 else 0


def second_look(nets: list[TableNet], lines: list[Line], across: list, down: list, body: float, xs: list[float],
                ys: list[float]) -> tuple[float, list[float], list[tuple[int, int]], list[tuple[int, int]]]:
    """What the networks make of a drawn grid: how many neighbours in one cell they part (0 to 1), the row edges it lacks (where
    they part the pieces above from those below in two or more columns), and the cells (row, column) whose words they part from
    those in the next column and in the next row."""
    ps, line_of, feats, boxes, v, h, looks, steps, room, ids = inputs(lines, across, down, body)
    if len(ps) < 4:
        return 0.0, [], [], []
    probs, _, _ = guess(nets, feats, boxes, line_of, body, v, h, looks, steps, room, ids)
    at: dict[tuple[int, int], list[int]] = {}
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        at.setdefault((int(np.searchsorted(ys, (y0 + y1) / 2)) - 1, int(np.searchsorted(xs, (x0 + x1) / 2)) - 1), []).append(i)
    pairs = [(r, a, b) for (r, _), cell in at.items() for own in [sorted(cell, key=lambda i: (line_of[i], boxes[i, 0]))] for a, b in zip(own, own[1:])]
    apart = float(np.mean([probs[a, b, 0] < 0.5 for _, a, b in pairs])) if pairs else 0.0
    edges = []
    for r in {r for r, _, _ in pairs}:
        over = [(a, b) for q, a, b in pairs if q == r and line_of[a] != line_of[b]]
        gaps = sorted((boxes[a, 3], boxes[b, 1]) for a, b in over if probs[a, b, 0] < 0.5 and boxes[b, 1] > boxes[a, 1] + 0.5 * body)
        while gaps:
            near = [g for g in gaps if abs(sum(g) - sum(gaps[0])) < body]
            if len(near) >= 2 and len(near) >= 0.6 * len(over):
                edges.append(float(np.mean([sum(g) / 2 for g in near])))
            gaps = [g for g in gaps if g not in near]
    parted = [[(r, c) for (r, c), cell in at.items() if (r + dr, c + dc) in at and max(probs[a, b, 0] for a in cell for b in at[r + dr, c + dc]) < 0.5]
              for dr, dc in ((0, 1), (1, 0))]
    return apart, edges, *parted


def as_read(members: list[int], boxes: np.ndarray) -> list[int]:
    """The pieces of one cell line by line, those at the same height from left to right."""
    rows: list[list[int]] = []
    for i in sorted(members, key=lambda i: boxes[i, 1] + boxes[i, 3]):
        top, bottom = (boxes[rows[-1][0], k] for k in (1, 3)) if rows else (0.0, 0.0)
        if rows and min(bottom, boxes[i, 3]) - max(top, boxes[i, 1]) > 0.5 * min(bottom - top, boxes[i, 3] - boxes[i, 1]):
            rows[-1].append(i)
        else:
            rows.append([i])
    return [i for row in rows for i in sorted(row, key=lambda i: boxes[i, 0])]


@torch.no_grad()
def section_chances(net: nn.Module, lines: list[Line], across: list, down: list, body: float) -> list[tuple[str, float]]:
    """The pieces of text of a table in reading order, each with the chance that its row titles a section."""
    level, across, down, _, _ = straightened(lines, across, down)
    ps, line_of = pieces(level, down, body)
    ps, line_of = ps[:MAX_PIECES], line_of[:MAX_PIECES]
    if len(ps) < 2:
        return []
    feats, boxes = piece_features(ps, line_of, body, across, down)
    looks, ids = text_features(ps)
    seen = np.concatenate([feats, looks, pitch_features(boxes, line_of), room_features(ps, boxes, line_of)], 1)
    t = lambda a, dtype=torch.float32: torch.as_tensor(np.asarray(a), dtype=dtype)[None]
    out = net(t(seen), t(line_of, torch.long), torch.ones(1, len(ps), dtype=torch.bool), t(ids, torch.long))
    chance = torch.sigmoid(out[0, :, SECTION]).numpy()
    order = sorted(range(len(ps)), key=lambda i: (line_of[i], boxes[i][0]))
    return [(" ".join(w.text for w in ps[i]), float(chance[i])) for i in order]


def structure(nets: list[TableNet], lines: list[Line], across: list, down: list, body: float, keep_all: bool = False,
              floor: float = 0.0) -> tuple[list[list[str]], dict, int, list[list[Word]], dict] | None:
    """The table among `lines`: its grid of cell texts, spans {(row, col): (rows, cols)}, header rows, the pieces it holds
    (all of them with keep_all, else those the network puts in the table) and each cell's box. None when the network puts
    fewer than `floor` of the pieces in a table: its pair guesses mean little there."""
    level, across, down, slope, (x0, y0) = straightened(lines, across, down)
    own = {id(b): a for before, after in zip(lines, level) for a, b in zip(before.words or [], after.words or [])}
    ps, line_of, feats, boxes, v, h, looks, steps, room, ids = inputs(level, across, down, body)
    if len(ps) < 4:
        return None
    probs, member, head = guess(nets, feats, boxes, line_of, body, v, h, looks, steps, room, ids)
    if float(np.mean(member)) < floor:
        return None
    keep = [i for i in range(len(ps)) if keep_all or member[i] > 0.5]
    if len(keep) < 4:
        return None
    sub = np.ix_(keep, keep)
    cells, place, is_head = decode(probs[sub], boxes[keep], head[keep], np.asarray(line_of)[keep])
    tall, wide = (cell_votes(probs[sub][:, :, k], cells) for k in (1, 2))
    spots = np.array([[*boxes[keep][g, :2].min(0), *boxes[keep][g, 2:].max(0)] for g in cells])
    place, blank = shape_head(place, spots, is_head, across, body, tall, wide)
    place = stub_rows(place, is_head, tall)
    n_rows, n_cols = max(p[1] for p in place), max(p[3] for p in place)
    if n_rows < 2 or n_cols < 2:
        return None
    grid = [[""] * n_cols for _ in range(n_rows)]
    spans, taken, held = {}, {}, {}
    for g, (r0, r1, c0, c1) in sorted(zip(cells, place), key=lambda x: (x[1][0], x[1][2])):
        if (r0, c0) in taken:
            r0 = next((r for r in range(r0, r1) if (r, c0) not in taken), r0)
        members = as_read([keep[i] for i in g], boxes)
        text = " ".join(" ".join(w.text for w in ps[i]) for i in members)
        a, b, c, d = (float(f(boxes[members, k])) for k, f in enumerate((np.min, np.min, np.max, np.max)))
        dx, dy = -slope * ((b + d) / 2 - y0), slope * ((a + c) / 2 - x0)
        spot = (a + dx, b + dy, c + dx, d + dy)
        if (r0, c0) in taken:  # no place left: its text joins the cell that has the place
            (r, c), other = taken[(r0, c0)], held[taken[(r0, c0)]]
            grid[r][c] = f"{text} {grid[r][c]}" if spot[2] <= other[0] else f"{grid[r][c]} {text}"
            held[(r, c)] = (min(spot[0], other[0]), min(spot[1], other[1]), max(spot[2], other[2]), max(spot[3], other[3]))
            continue
        grid[r0][c0] = f"{grid[r0][c0]} {text}".strip()
        held[(r0, c0)] = spot
        for r in range(r0, r1):
            for c in range(c0, c1):
                taken[(r, c)] = (r0, c0)
        if r1 - r0 > 1 or c1 - c0 > 1:
            spans[(r0, c0)] = (r1 - r0, c1 - c0)
    spans |= {at: (high, 1) for at, high in blank.items() if at not in taken}
    heads = 0
    for r in range(n_rows):
        row = [k for k, p in enumerate(place) if p[0] == r]
        if row and all(is_head[k] for k in row):
            heads = r + 1
        else:
            break
    return grid, spans, heads, [[own.get(id(w), w) for w in ps[i]] for i in keep], held
