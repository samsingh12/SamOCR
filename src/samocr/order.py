from __future__ import annotations

from statistics import median

from samocr.detector import Box

LINK = 0.3
GAP_COST = 0.05
MIN_GUTTER = 0.8
MIN_ROWS = 3
MIN_COLUMN = 0.25
SAME_SLOPE = 0.08
MAX_LABEL_WORDS = 6
MAX_INDENT = 2.0
TALLER = 1.15
MAX_FIELD_GAP = 1.0
TIGHT = 0.5


def overlap(a: Box, b: Box) -> float:
    """Vertical overlap of two boxes as a share of the shorter one's height."""
    height = min(a[3] - a[1], b[3] - b[1])
    if height <= 0:
        return 0.0
    return (min(a[3], b[3]) - max(a[1], b[1])) / height


def shifted(box: Box, rise: float) -> Box:
    return box[0], box[1] + rise, box[2], box[3] + rise


def line_starts(boxes: list[Box], slopes: list[float]) -> list[Box]:
    """Each line's box moved to where the line begins; sloping lines written under each other are compared at the same place."""
    starts = [shifted(b, -k * (b[2] - b[0]) / 2) for b, k in zip(boxes, slopes)]
    sloping = [i for i, k in enumerate(slopes) if k]
    for i in sloping:
        block = [i]
        for j in block:
            a = boxes[j]
            for m in sloping:
                b = boxes[m]
                if m in block or abs(slopes[m] - slopes[j]) > SAME_SLOPE or min(a[2], b[2]) <= max(a[0], b[0]):
                    continue
                x = (max(a[0], b[0]) + min(a[2], b[2])) / 2
                apart = (b[1] + b[3] - a[1] - a[3]) / 2 + slopes[m] * (x - (b[0] + b[2]) / 2) - slopes[j] * (x - (a[0] + a[2]) / 2)
                if abs(apart) <= 2.5 * max(a[3] - a[1], b[3] - b[1]):
                    block.append(m)
        left = min(boxes[j][0] for j in block)
        starts[i] = shifted(boxes[i], slopes[i] * (left - (boxes[i][0] + boxes[i][2]) / 2))
    return starts


def rows(boxes: list[Box], link: float = LINK, slopes: list[float] | None = None) -> list[list[int]]:
    """Group line boxes into rows, each read left to right, the rows from top to bottom. A sloping line joins the row it begins beside."""
    ends = boxes
    if slopes and any(slopes):
        ends = [shifted(b, k * (b[2] - b[0]) / 2) for b, k in zip(boxes, slopes)]
        boxes = line_starts(boxes, slopes)
    groups: list[list[int]] = []
    for i in sorted(range(len(boxes)), key=lambda i: (boxes[i][0], boxes[i][1])):
        box = boxes[i]
        best, score = None, float("-inf")
        for group in groups:
            last = ends[group[-1]]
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


def is_label(text: str) -> bool:
    """Whether a piece of text could name a field: a few words without digits."""
    words = text.split()
    return 0 < len(words) <= MAX_LABEL_WORDS and any(c.isalpha() for c in text) and not any(c.isdigit() for c in text)


def fields(labels: list[int], values: list[int], boxes: list[Box]) -> list[list[int]] | None:
    """The values standing under each label of a row of labels; None unless every value begins below one."""
    out: list[list[int]] = [[] for _ in labels]
    for v in sorted(values, key=lambda i: boxes[i][0]):
        height = boxes[v][3] - boxes[v][1]
        under = [k for k, i in enumerate(labels) if boxes[i][0] - height <= boxes[v][0]]
        if not under:
            return None
        k = under[-1]
        if not out[k] and boxes[v][0] - boxes[labels[k]][0] > MAX_INDENT * height:
            return None
        if k + 1 < len(labels) and boxes[v][2] > boxes[labels[k + 1]][0]:
            return None
        out[k].append(v)
    return out


def gap_between(upper: list[int], lower: list[int], boxes: list[Box]) -> float | None:
    """The space between two rows, None when either is missing."""
    if not upper or not lower:
        return None
    return median(boxes[i][1] for i in lower) - median(boxes[i][3] for i in upper)


def aligned(a: list[int], b: list[int], boxes: list[Box]) -> int:
    """How many pieces of row `b` begin where a piece of row `a` begins."""
    return sum(any(abs(boxes[i][0] - boxes[j][0]) <= boxes[j][3] - boxes[j][1] for i in a) for j in b)


def field_pair(groups: list[list[int]], k: int, boxes: list[Box], texts: list[str], chained: bool) -> tuple[list[list[int]], bool] | None:
    """Whether row `k` is a row of labels with its answers in row k + 1: the answers under each label, and whether their height tells them apart.

    `chained` says the two rows above were such a pair, so the row above is answers, not part of a table.
    """
    labels = groups[k]
    if len(labels) < 2 or k + 1 >= len(groups) or not all(is_label(texts[i]) for i in labels):
        return None
    values = groups[k + 1]
    before = groups[k - 1] if k else []
    after = groups[k + 2] if k + 2 < len(groups) else []
    small = median(boxes[i][3] - boxes[i][1] for i in labels)
    tall = median(boxes[i][3] - boxes[i][1] for i in values)
    gap = gap_between(labels, values, boxes)
    taller = tall >= TALLER * small
    near = [g for g in (gap_between(before, labels, boxes), gap_between(values, after, boxes)) if g is not None]
    close = bool(near) and gap <= TIGHT * max(near) and gap <= TIGHT * tall
    table = len(after) >= 2 and aligned(values, after, boxes) >= 2 and not (
        all(is_label(texts[i]) for i in after) and median(boxes[i][3] - boxes[i][1] for i in after) <= max(small * 1.1, tall / TALLER))
    table = table or (not chained and len(before) >= 2 and aligned(labels, before, boxes) >= 2
                      and median(boxes[i][3] - boxes[i][1] for i in before) <= small * 1.1)
    if not (taller or close) or table or gap > MAX_FIELD_GAP * tall:
        return None
    found = fields(labels, values, boxes)
    return (found, taller) if found else None


def split_fields(groups: list[list[int]], boxes: list[Box], texts: list[str]) -> list[list[int]]:
    """Forms print a row of labels with the answers below them: each answer is read after its own label instead of after the last one.

    Answers are told from labels by their height (handwriting, typed entries), or by sitting close under them where such pairs
    follow one another; a row of labels over a table, or inside one, is left alone: there the rows above or below line up with it.
    """
    pairs: dict[int, tuple[list[list[int]], bool]] = {}
    for k in range(len(groups)):
        pair = field_pair(groups, k, boxes, texts, k - 2 in pairs)
        if pair:
            pairs[k] = pair
    out: list[list[int]] = []
    k = 0
    while k < len(groups):
        pair = pairs.get(k)
        if pair and (pair[1] or k - 2 in pairs or k + 2 in pairs):
            for label, under in zip(groups[k], pair[0]):
                out += [[label], under] if under else [[label]]
            k += 2
        else:
            out.append(groups[k])
            k += 1
    return out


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


def reading_order(boxes: list[Box], width: float | None = None, slopes: list[float] | None = None, texts: list[str] | None = None) -> list[list[int]]:
    """Rows of line boxes in reading order; where long lines stand in columns, each column is read before the next.

    `slopes` gives the slope of each line, whose box is then the one it would have if it were turned level around its middle.
    `texts` lets the answers of a form be read with their labels.
    """
    if not boxes:
        return []
    width = width or max(b[2] for b in boxes) - min(b[0] for b in boxes)
    slopes = slopes or [0.0] * len(boxes)
    groups = rows(boxes, slopes=slopes)
    if texts:
        groups = split_fields(groups, boxes, texts)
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
            out += [[side[j] for j in g] for g in reading_order([boxes[i] for i in side], width, [slopes[i] for i in side], [texts[i] for i in side] if texts else None)]
        k = end
    return out
