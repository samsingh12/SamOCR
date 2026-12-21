from __future__ import annotations

from statistics import median

from samocr.detector import Box

LINK = 0.3
GAP_COST = 0.05
MIN_GUTTER = 0.8
MIN_ROWS = 3
MIN_COLUMN = 0.25


def overlap(a: Box, b: Box) -> float:
    """Vertical overlap of two boxes as a share of the shorter one's height."""
    height = min(a[3] - a[1], b[3] - b[1])
    if height <= 0:
        return 0.0
    return (min(a[3], b[3]) - max(a[1], b[1])) / height


def rows(boxes: list[Box], link: float = LINK) -> list[list[int]]:
    """Group line boxes into rows, each read left to right, the rows from top to bottom."""
    groups: list[list[int]] = []
    for i in sorted(range(len(boxes)), key=lambda i: (boxes[i][0], boxes[i][1])):
        box = boxes[i]
        best, score = None, float("-inf")
        for group in groups:
            last = boxes[group[-1]]
            height = min(box[3] - box[1], last[3] - last[1])
            if height <= 0 or box[0] < last[2] - 0.5 * height:
                continue
            share = overlap(box, last)
            s = share - GAP_COST * max(0.0, box[0] - last[2]) / height
            if share >= link and s > score:
                best, score = group, s
        if best is None:
            groups.append([i])
        else:
            best.append(i)
    return sorted(groups, key=lambda g: (median((boxes[i][1] + boxes[i][3]) / 2 for i in g), boxes[g[0]][0]))


def column_run(groups: list[list[int]], start: int, boxes: list[Box], width: float) -> tuple[int, float] | None:
    """The longest run of rows from `start` that share a white gutter with long lines on both sides, as (end, gutter x)."""
    gutter = MIN_GUTTER * median(b[3] - b[1] for b in boxes)
    first = sorted(groups[start], key=lambda i: boxes[i][0])
    best = None
    for a, b in zip(first, first[1:]):
        lo, hi = boxes[a][2], boxes[b][0]
        if hi - lo < gutter:
            continue
        left, right, both, end = [], [], 0, start
        for k in range(start, len(groups)):
            mid = (lo + hi) / 2
            ls = [i for i in groups[k] if (boxes[i][0] + boxes[i][2]) / 2 < mid]
            rs = [i for i in groups[k] if (boxes[i][0] + boxes[i][2]) / 2 >= mid]
            new_lo = max([lo] + [boxes[i][2] for i in ls])
            new_hi = min([hi] + [boxes[i][0] for i in rs])
            if new_hi - new_lo < gutter:
                break
            lo, hi, end = new_lo, new_hi, k + 1
            left += [boxes[i][2] - boxes[i][0] for i in ls]
            right += [boxes[i][2] - boxes[i][0] for i in rs]
            both += bool(ls) and bool(rs)
        if both >= MIN_ROWS and min(median(left), median(right)) >= MIN_COLUMN * width:
            if best is None or end > best[0]:
                best = (end, (lo + hi) / 2)
    return best


def reading_order(boxes: list[Box], width: float | None = None) -> list[list[int]]:
    """Rows of line boxes in reading order; where long lines stand in columns, each column is read before the next."""
    if not boxes:
        return []
    width = width or max(b[2] for b in boxes) - min(b[0] for b in boxes)
    groups = rows(boxes)
    out: list[list[int]] = []
    k = 0
    while k < len(groups):
        run = column_run(groups, k, boxes, width)
        if run is None:
            out.append(groups[k])
            k += 1
            continue
        end, x = run
        inside = [i for g in groups[k:end] for i in g]
        for side in ([i for i in inside if (boxes[i][0] + boxes[i][2]) / 2 < x], [i for i in inside if (boxes[i][0] + boxes[i][2]) / 2 >= x]):
            out += [[side[j] for j in g] for g in reading_order([boxes[i] for i in side], width)]
        k = end
    return out
