"""Lines of text that run across the white space between two columns, cut in two."""
from __future__ import annotations

from statistics import median

import numpy as np

from samocr.detector import Box

INK = 40
DARK_GROUND = 110
LINES = 6
PITCH = 1.3
WIDE = 0.35
PIECE = 8.0
TEXT_INK = 0.05
NEAR = 8.0
REACH = 0.3
STARTS = 0.6
SIDE_LINES = 6
SMALL = 20
SPECKS = 0.003
INDENT = 4.0


def ink(page: np.ndarray, size: int) -> np.ndarray:
    """Where the page is darker than the paper around, or lighter on a dark ground, single specks left out."""
    h, w = page.shape
    rows, cols = -(-h // size), -(-w // size)
    padded = np.pad(page, ((0, rows * size - h), (0, cols * size - w)), mode="edge")
    blocks = padded.reshape(rows, size, cols, size).swapaxes(1, 2).reshape(rows, cols, size * size)
    quarters = [size * size // 4, size * size // 2, 3 * size * size // 4]
    low, middle, up = np.moveaxis(np.partition(blocks, quarters, axis=2)[:, :, quarters], 2, 0).astype(np.int16)
    around = np.lib.stride_tricks.sliding_window_view(np.pad(middle, 2, mode="edge"), (5, 5))
    ground = np.median(around, axis=(2, 3)) < DARK_GROUND
    whole = np.ones((size, size), np.int16)
    level = page.astype(np.int16) - np.kron(np.where(ground, low, up), whole)[:h, :w]
    dark = (np.where(np.kron(ground, whole)[:h, :w] > 0, level, -level) > INK).astype(np.uint8)
    near = np.pad(dark, 1)
    near = near[:-2] + near[1:-1] + near[2:]
    near = near[:, :-2] + near[:, 1:-1] + near[:, 2:]
    return (dark > 0) & (near > 2)


def stripes(dark: np.ndarray, high: float) -> list[tuple[int, int, int, int]]:
    """White stripes down the page, a third of a line wide or more and LINES lines long, as (x0, x1, y0, y1)."""
    h, w = dark.shape
    long, wide = int((LINES - 1) * PITCH * high), max(3, round(WIDE * high))
    if long >= h or wide >= w:
        return []
    tops = np.arange(0, h - long + 1, max(2, int(high / 4)))
    total = np.zeros((h + 1, w), np.int32)
    np.cumsum(dark, axis=0, out=total[1:])
    side = np.zeros((len(tops), w + 1), np.int32)
    np.cumsum(total[tops + long] - total[tops], axis=1, out=side[:, 1:])
    clear = np.zeros((len(tops), w - wide + 3), np.int8)
    clear[:, 1:-1] = side[:, wide:] - side[:, :-wide] <= SPECKS * wide * long
    out: list[tuple[int, int, int, int]] = []
    going: list[tuple[int, int, int, int]] = []
    for y, row in zip(tops.tolist(), np.diff(clear, axis=1)):
        runs = [(a, b + wide - 1) for a, b in zip(np.nonzero(row == 1)[0].tolist(), np.nonzero(row == -1)[0].tolist())]
        now, held = [], set()
        for x0, x1 in runs:
            best = max(going, key=lambda s: min(x1, s[1]) - max(x0, s[0]), default=None)
            if best is not None and min(x1, best[1]) - max(x0, best[0]) >= wide:
                held.add(best)
                now.append((max(x0, best[0]), min(x1, best[1]), best[2], y + long))
            else:
                now.append((x0, x1, y, y + long))
        out += [s for s in going if s not in held]
        going = now
    return out + going


def halved(page: np.ndarray) -> np.ndarray:
    h, w = page.shape[0] // 2 * 2, page.shape[1] // 2 * 2
    a = page[:h, :w].astype(np.uint16)
    return ((a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2]) // 4).astype(np.uint8)


def gutters(page: np.ndarray, boxes: list[Box]) -> list[tuple[int, int, int, int, float]]:
    """The white stripes that part two columns: lines end before them, and lines start after them or run across, SIDE_LINES times,
    with text right after them (the stripes in rows of dots have next to nothing there); and where the left column starts."""
    high = median(b[3] - b[1] for b in boxes)
    if high >= SMALL:
        return [tuple(2 * v for v in s) for s in gutters(halved(page), [tuple(v / 2 for v in b) for b in boxes])]
    dark, out = ink(page, max(8, int(high))), []
    for x0, x1, y0, y1 in stripes(dark, high):
        level = [b for b in boxes if y0 <= (b[1] + b[3]) / 2 <= y1 and b[2] - b[0] > PIECE * high]
        through = [b for b in level if b[0] < x0 - PIECE * high and b[2] > x1 + PIECE * high]
        ends = [b for b in level if x0 - NEAR * high < b[2] <= x1 + REACH * high]
        starts = [b for b in level if x0 - REACH * high <= b[0] < x1 + STARTS * high]
        if len(through) + min(len(starts), len(ends)) < SIDE_LINES:
            continue
        near = through + starts + ends
        y0, y1 = int(min(b[1] for b in near)), int(max(b[3] for b in near))
        after = dark[y0:y1, x1:x1 + int(2 * high)]
        if after.size and after.mean() >= TEXT_INK:
            out.append((x0, x1, y0, y1, float(median(b[0] for b in through + ends))))
    return out


def parted(page: np.ndarray, found: list[tuple[Box, float]]) -> list[tuple[Box, float]]:
    """The lines found, those that cross the white space between two columns of text cut there."""
    boxes = [box for box, _ in found]
    if len(found) < SIDE_LINES:
        return found
    high = median(b[3] - b[1] for b in boxes)
    if not any(b[2] - b[0] > 2 * PIECE * high for b in boxes):
        return found
    white = gutters(page, boxes)
    out = []
    for box, slope in found:
        cuts = sorted((x0, x1) for x0, x1, y0, y1, left in white
                      if y0 <= (box[1] + box[3]) / 2 <= y1 and x1 > box[0] - REACH * high and x0 < box[2] + REACH * high
                      and not (box[0] > left + INDENT * high and box[2] > x1 + REACH * high and box[0] < x0))
        start, end = box[0], box[2]
        for x0, x1 in cuts:
            if x0 - start >= PIECE * high and end - x1 >= PIECE * high:
                out.append(((start, box[1], float(x0 + 1), box[3]), slope))
                start = float(x1 - 1)
            elif x0 < end <= x1 + REACH * high and x0 - start >= PIECE * high:
                end = float(x0 + 1)
            elif x0 - REACH * high <= start < x1 and end - x1 >= PIECE * high:
                start = float(x1 - 1)
        out.append(((start, box[1], end, box[3]), slope))
    return out
