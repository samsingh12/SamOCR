"""Tick boxes on a page picture: small squares with four thin sides and clear paper around them, and whether they are marked."""
from __future__ import annotations

import numpy as np
from PIL import Image

SIDES = (6.5, 20.0)
COVER = 0.94
CORNER = 0.75
CLEAR = 0.35
OUTSIDE = 1.1
ENDS = 3
FULL = 0.97
SAME = 2.0
INNER = 0.25
MARK = 0.1
FILLED = 0.75
TWIN = 12.0
BAND = (0.15, 0.3)
THICK = 0.55
CLEAR_MIDDLE = 0.5
ROUND_DEPTH = 0.25
ROUND_SIZE = 0.1
ROUND = 0.5
WORK_SCALE = 2.0
MIN_SCALE = 1.4
TICKED, EMPTY = "\u2611", "\u2610"
SIGNS = set("\u25a1\u2610\u2611\u2612\u25a0\u53e3\u56fd\u56fe\u5188\u5708\u56de\ufffd")
NEAR = 3
JUNK = set("Xx1Il|[]()_-oO0")
SPILL = "xXeMmCc/|[]()_-.,'`~"
DIGITS = "0123456789"


def _sums(a: np.ndarray, axis: int) -> np.ndarray:
    return np.concatenate([np.zeros_like(np.take(a, [0], axis), np.int32), np.cumsum(a, axis, dtype=np.int32)], axis)


def _ink(gray: np.ndarray) -> np.ndarray:
    small = gray[::8, ::8].astype(np.float32)
    ground = np.array([[np.median(small[i:i + 16, j:j + 16]) for j in range(0, small.shape[1], 16)] for i in range(0, small.shape[0], 16)], np.float32)
    ground = ground.repeat(128, 0).repeat(128, 1)[:gray.shape[0], :gray.shape[1]]
    return np.abs(gray.astype(np.float32) - ground) > 55


def find(gray: np.ndarray, scale: float) -> list[dict]:
    """Boxes on a grayscale page with `scale` pixels a point, as {"box": (x0, y0, x1, y1) in pixels, "checked", "ink", "full", "twin"}.

    Pictures coarser than MIN_SCALE are not searched: there a box is no larger than the holes of letters.
    """
    if scale < MIN_SCALE:
        return []
    if scale > WORK_SCALE * 1.1:
        size = (max(1, round(gray.shape[1] * WORK_SCALE / scale)), max(1, round(gray.shape[0] * WORK_SCALE / scale)))
        small = np.asarray(Image.fromarray(gray).resize(size, Image.BILINEAR))
        factor = gray.shape[1] / size[0]
        return [dict(b, box=tuple(v * factor for v in b["box"])) for b in find(small, WORK_SCALE)]
    out_by = max(2, round(OUTSIDE * scale))
    ink = np.pad(_ink(gray), out_by + 2)
    H, W = ink.shape
    fat_h, fat_v = ink.copy(), ink.copy()
    fat_h[1:] |= ink[:-1]
    fat_h[:-1] |= ink[1:]
    fat_v[:, 1:] |= ink[:, :-1]
    fat_v[:, :-1] |= ink[:, 1:]
    row, col = _sums(fat_h, 1), _sums(fat_v, 0)
    thin_row, thin_col, full = _sums(ink, 1), _sums(ink, 0), _sums(_sums(ink, 0), 1)
    n = max(4, round(SIDES[0] * scale / 5))
    ys, xs = np.nonzero((row[:, n:] - row[:, :-n] >= CORNER * n)[:H - n + 1, :W - n + 1] & (col[n:] - col[:-n] >= CORNER * n)[:, :W - n + 1])
    found = []
    for s in range(int(SIDES[0] * scale), int(SIDES[1] * scale) + 1):
        k = (ys + s + out_by + 1 < H) & (xs + s + out_by + 1 < W) & (ys > out_by) & (xs > out_by)
        y, x = ys[k], xs[k]
        sides = np.stack([row[y, x + s + 1] - row[y, x], row[y + s, x + s + 1] - row[y + s, x],
                          col[y + s + 1, x] - col[y, x], col[y + s + 1, x + s] - col[y, x + s]]) / (s + 1)
        k = (sides >= COVER).all(0)
        y, x, sides = y[k], x[k], sides[:, k].mean(0)
        ends = np.stack([row[y, x + s + 1] - row[y, x + s + 1 - n], col[y + n, x + s] - col[y, x + s], row[y + s, x + n] - row[y + s, x],
                         col[y + s + 1, x] - col[y + s + 1 - n, x], row[y + s, x + s + 1] - row[y + s, x + s + 1 - n],
                         col[y + s + 1, x + s] - col[y + s + 1 - n, x + s]])
        o = out_by
        paper = np.stack([thin_row[y - o, x + s + 1] - thin_row[y - o, x], thin_row[y + s + o, x + s + 1] - thin_row[y + s + o, x],
                          thin_col[y + s + 1, x - o] - thin_col[y, x - o], thin_col[y + s + 1, x + s + o] - thin_col[y, x + s + o]]) / (s + 1) < CLEAR
        k = (ends >= CORNER * n).all(0) & (paper.sum(0) >= 3)
        found += zip(sides[k].tolist(), [s] * int(k.sum()), x[k].tolist(), y[k].tolist(), paper.sum(0)[k].tolist())
    found.sort(reverse=True)
    out: list[dict] = []
    taken: list[tuple] = []
    for _, s, x, y, clear in found:
        if any(abs(x + s / 2 - a) < (s + t) / 2 and abs(y + s / 2 - b) < (s + t) / 2 for a, b, t in taken):
            continue
        taken.append((x + s / 2, y + s / 2, s))
        e, q = max(3, s // 4), 3
        runs = [fat_h[v, max(0, x - q - e):max(0, x - q)] for v in (y, y + s)] + [fat_h[v, x + s + q:x + s + q + e] for v in (y, y + s)] \
            + [fat_v[max(0, y - q - e):max(0, y - q), v] for v in (x, x + s)] + [fat_v[y + s + q:y + s + q + e, v] for v in (x, x + s)]
        if sum(r.size > 0 and r.mean() > 0.8 for r in runs) > ENDS:
            continue

        def inside(share: float) -> float:
            m = max(3, round(s * share))
            a, b, c, d = y + m, y + s - m + 1, x + m, x + s - m + 1
            return float(full[b, d] - full[a, d] - full[b, c] + full[a, c]) / ((b - a) * (d - c))

        p = out_by + 2
        ink = inside(INNER)
        if ink <= FILLED and not bowl(full, x, y, s, clear):
            out.append({"box": (x - p, y - p, x + s - p, y + s - p), "checked": ink >= MARK, "ink": round(ink, 3), "full": inside(0.2) > FULL})
    open_sizes = [b["box"][2] - b["box"][0] for b in out if not b["full"]]
    out = [b for b in out if not b["full"] or any(abs(b["box"][2] - b["box"][0] - w) <= SAME for w in open_sizes)]
    for b in out:
        b["twin"] = any(c is not b and twins(b["box"], c["box"]) for c in out)
    return out


def bowl(full: np.ndarray, x: int, y: int, s: int, clear: int = 0) -> bool:
    """Whether a square is the bowl of a large bold letter (b, d, p, o) rather than a drawn box: its sides are thick, so that the bands just inside them
    (from BAND[0] to BAND[1] of its size in) are inked along at least three sides, while its middle is clear (a box filled in by pen has ink there too).
    With clear paper on all four sides it must also be round inside: ink in the corners just within the bands, where a bold drawn box is square and clear."""
    a, c = max(1, round(BAND[0] * s)), max(2, round(BAND[1] * s))
    if s - 2 * c < 1:
        return False

    def share(y0: int, y1: int, x0: int, x1: int) -> float:
        return float(full[y1, x1] - full[y0, x1] - full[y1, x0] + full[y0, x0]) / max(1, (y1 - y0) * (x1 - x0))

    sides = sorted([share(y + a, y + c, x + c, x + s - c + 1), share(y + s - c + 1, y + s - a + 1, x + c, x + s - c + 1),
                    share(y + c, y + s - c + 1, x + a, x + c), share(y + c, y + s - c + 1, x + s - c + 1, x + s - a + 1)])
    if sides[1] < THICK or share(y + c, y + s - c + 1, x + c, x + s - c + 1) >= CLEAR_MIDDLE:
        return False
    if clear < 4:
        return True
    d, w = max(1, round(ROUND_DEPTH * s)), max(1, round(ROUND_SIZE * s))
    corners = [share(y + d, y + d + w, x + d, x + d + w), share(y + d, y + d + w, x + s - d + 1 - w, x + s - d + 1),
               share(y + s - d + 1 - w, y + s - d + 1, x + d, x + d + w), share(y + s - d + 1 - w, y + s - d + 1, x + s - d + 1 - w, x + s - d + 1)]
    return sum(corners) / 4 >= ROUND


def twins(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    """Whether two boxes of one size stand in one row or column, a few sizes apart, as a form's options do."""
    s = a[2] - a[0]
    dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
    return abs(b[2] - b[0] - s) <= SAME and min(dx, dy) <= 0.3 * s and s < dx + dy <= TWIN * s


def tokens(text: str) -> list[tuple[int, int]]:
    out, k = [], 0
    for part in text.split(" "):
        if part:
            out.append((k, k + len(part)))
        k += len(part) + 1
    return out


def place(text: str, box: tuple[float, ...], found: dict) -> tuple[int, int, str] | None:
    """The part of a line's text that a box found in its picture was read as (start, end), and what goes after the box sign.

    Where the line has no sign for it, only a box with another like it in its row or column is written in.
    """
    square = found["box"]
    s = square[2] - square[0]
    middle = (square[0] + square[2]) / 2
    if middle > box[2] or middle < box[0] - 2 * s:
        return None
    width = max(1.0, box[2] - box[0])
    at = max(0, round((middle - box[0]) / width * len(text)))
    for d in range(NEAR + 1):
        for k in (at - d, at + d):
            if 0 <= k < len(text) and text[k] in SIGNS:
                a = b = k
                while a > 0 and text[a - 1] in SIGNS:
                    a -= 1
                while b < len(text) and text[b] in SIGNS:
                    b += 1
                return a, b, ""
    if not found.get("twin"):
        return None
    reach = NEAR + s / width * len(text)
    for a, b in sorted(tokens(text), key=lambda t: abs(t[0] - at)):
        if abs(a - at) > reach:
            break
        if b - a <= 2 and set(text[a:b]) <= JUNK:
            return a, b, ""
    if middle < box[0] + 2 * s:
        return 0, 0, " "
    return None


def mark(text: str, box: tuple[float, ...], squares: list[dict]) -> str:
    """A line's text with each box in it written as a ticked or empty box sign."""
    for square in sorted(squares, key=lambda b: -b["box"][0]):
        spot = place(text, box, square)
        if spot:
            a, b, after = spot
            text = text[:a] + (TICKED if square["checked"] else EMPTY) + after + text[b:]
    return tidy(text)


def tidy(text: str) -> str:
    """Drops what a tick reaching out of its box was read as: one stray sign after a box before the option's word (a digit only after a ticked one), and a stray
    letter just before a box."""
    words = text.split()
    out = []
    for k, w in enumerate(words):
        prev, nxt = words[k - 1] if k else "", words[k + 1] if k + 1 < len(words) else ""
        after_tick = prev in (TICKED, EMPTY) and len(w) == 1 and w in SPILL + (DIGITS if prev == TICKED else "") and sum(c.isalpha() for c in nxt) >= 2
        before_box = nxt in (TICKED, EMPTY) and len(w) == 1 and w in SPILL and (not prev or prev[-1].isalpha() or prev in (TICKED, EMPTY))
        if not (after_tick or before_box):
            out.append(w)
    return " ".join(out) if len(out) < len(words) else text


def on_line(box: tuple[float, ...], squares: list[dict]) -> list[dict]:
    """The boxes standing in a line's row: inside it, or just before its start."""
    out = []
    for square in squares:
        s = square["box"][2] - square["box"][0]
        x, y = (square["box"][0] + square["box"][2]) / 2, (square["box"][1] + square["box"][3]) / 2
        if box[1] <= y <= box[3] and box[0] - 2 * s <= x <= box[2]:
            out.append(square)
    return out
