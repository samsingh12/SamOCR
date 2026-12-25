"""The order in which the lines of a page are read: columns of text one after the other, tables and framed text in one piece."""
from __future__ import annotations

from dataclasses import dataclass
from statistics import median

from samocr.detector import Box
from samocr.order import reading_order

CROSSING = 0.5
NARROW, GUTTER = 0.35, 0.8
LONG_ROWS = 5
COMMON = 2.0
TEXT_WORDS = 3
TEXT_LINES = 2
LARGER = 1.4
NEW_PART = 2.5
OVERHANG = 0.4
FILL, FILLED = 0.7, 0.4
WIDE_COLUMN = 0.25
FRAME_SIDE = 5.0


@dataclass
class Item:
    box: Box
    lines: list[int]
    words: int
    whole: bool = False


def middle(box: Box) -> float:
    return (box[1] + box[3]) / 2


def around(boxes: list[Box]) -> Box:
    x0, y0, x1, y1 = zip(*boxes)
    return min(x0), min(y0), max(x1), max(y1)


def texty(side: list[Item], width: float) -> bool:
    """Whether lines read as running text: several words long and most as wide as their column, or wide anyway."""
    if any(i.whole for i in side):
        return True
    if sum(i.words >= TEXT_WORDS for i in side) < TEXT_LINES:
        return False
    wide = [i.box[2] - i.box[0] for i in side]
    x0, _, x1, _ = around([i.box for i in side])
    return median(wide) >= WIDE_COLUMN * width or sum(w >= FILL * (x1 - x0) for w in wide) >= FILLED * len(wide)


def facing(side: list[Item], to_right: bool) -> list[Item]:
    """The lines of a group with nothing between them and the white space on its right (or left)."""
    def hidden(i: Item, j: Item) -> bool:
        return (j.box[0] >= i.box[2] if to_right else j.box[2] <= i.box[0]) and i.box[1] < middle(j.box) < i.box[3]
    return [i for i in side if not any(hidden(i, j) for j in side)]


def columns(left: list[Item], right: list[Item], high: float, width: float) -> float:
    """How much text stands side by side in two groups of lines, or 0 when they are no two columns."""
    a, b = around([i.box for i in left]), around([i.box for i in right])
    y0, y1 = max(a[1], b[1]), min(a[3], b[3])
    gap = b[0] - a[2]
    beside = [[i for i in side if y0 < middle(i.box) < y1 or i.whole] for side in (left, right)]
    if y1 - y0 < COMMON * high or not all(beside):
        return 0.0
    count = min(sum(1 for _ in side) if not any(i.whole for i in side) else LONG_ROWS for side in beside)
    if gap < (NARROW if count >= LONG_ROWS else GUTTER) * high:
        return 0.0
    tall = sorted(median(i.box[3] - i.box[1] for i in side) for side in beside if not any(i.whole for i in side))
    uneven = len(tall) == 2 and tall[1] >= LARGER * tall[0]
    if not uneven and not all(texty(facing(side, to_right), width) for side, to_right in zip(beside, (True, False))):
        return 0.0
    return y1 - y0


def split(items: list[Item], high: float, width: float) -> tuple[list[Item], list[Item], list[Item], list[Item]] | None:
    """The lines above, left, right and below of the longest white space between two columns."""
    best, most = None, 0.0
    order = sorted(items, key=lambda i: middle(i.box))
    step = 0.25 * high
    for x in sorted({round(i.box[2] / step) * step for i in items}):
        crossing = [i for i in order if i.box[0] < x - CROSSING * high and i.box[2] > x + CROSSING * high]
        bounds = [float("-inf")] + [middle(i.box) for i in crossing] + [float("inf")]
        for y0, y1 in zip(bounds, bounds[1:]):
            inside = [i for i in order if y0 < middle(i.box) < y1]
            left = [i for i in inside if (i.box[0] + i.box[2]) / 2 <= x]
            right = [i for i in inside if (i.box[0] + i.box[2]) / 2 > x]
            if not left or not right:
                continue
            left, right = beside(left, right, high)
            if not left or not right:
                continue
            score = columns(left, right, high, width)
            if score > most:
                best, most = (left, right), score
    if best is None:
        return None
    left, right = best
    left = left + carried_on(left, right, [i for i in order if i not in left and i not in right], high)
    taken = {id(i) for i in left + right}
    y = (max(min(i.box[1] for i in left), min(i.box[1] for i in right)) + min(max(i.box[3] for i in left), max(i.box[3] for i in right))) / 2
    rest = [i for i in order if id(i) not in taken]
    return [i for i in rest if middle(i.box) < y], left, right, [i for i in rest if middle(i.box) >= y]


def beside(left: list[Item], right: list[Item], high: float) -> tuple[list[Item], list[Item]]:
    """The two columns without what stands over the right one's start or, after a gap, under the shorter one's end."""
    top = min(i.box[1] for i in left)
    while right and right[0].box[3] <= top + 0.3 * high:
        right = right[1:]
    if not right:
        return left, right
    for one, other in ((0, 1), (1, 0)):
        sides = [left, right]
        end = max(i.box[3] for i in sides[other])
        kept: list[Item] = []
        for i in sides[one]:
            if kept and middle(i.box) > end and i.box[1] - max(k.box[3] for k in kept) > NEW_PART * high:
                break
            kept.append(i)
        sides[one] = kept
        left, right = sides
    return left, right


def carried_on(left: list[Item], right: list[Item], rest: list[Item], high: float) -> list[Item]:
    """Lines below the right column that go on with the left one's last paragraph, a little wider than the column."""
    end, out = max(i.box[3] for i in right), []
    last = max(left, key=lambda i: i.box[3])
    edge = min(i.box[0] for i in right)
    for i in rest:
        if middle(i.box) <= middle(last.box) or i.whole:
            continue
        if i.box[1] < end - 0.3 * high or i.box[1] - last.box[3] > 0.6 * high or abs(i.box[0] - last.box[0]) > high or i.box[2] - edge > OVERHANG * (i.box[2] - i.box[0]):
            break
        out.append(i)
        last = i
    return out


def flow(items: list[Item], high: float, width: float) -> list[Item | list[Item]]:
    """Whole items and groups of lines, in reading order."""
    parts = split(items, high, width) if len(items) > 1 else None
    if parts is not None:
        return [part for side in parts if side for part in flow(side, high, width)]
    out: list[Item | list[Item]] = []
    left = sorted((i for i in items if not i.whole), key=lambda i: middle(i.box))
    for unit in sorted((i for i in items if i.whole), key=lambda i: i.box[1]):
        first = [i for i in left if middle(i.box) < unit.box[1] or middle(i.box) < unit.box[3] and i.box[2] <= unit.box[0] + high]
        out += ([first] if first else []) + [unit]
        left = [i for i in left if i not in first]
    return out + ([left] if left else [])


def frames(across: list[tuple[float, float, float]], down: list[tuple[float, float, float]], body: float, area: float) -> list[Box]:
    """Drawn frames around text: two lines down of one height joined above and below, with no lines inside."""
    out = []
    for i, (xa, a0, a1) in enumerate(down):
        for xb, b0, b1 in down[i + 1:]:
            x0, x1, y0, y1 = min(xa, xb), max(xa, xb), (a0 + b0) / 2, (a1 + b1) / 2
            if x1 - x0 < FRAME_SIDE * body or y1 - y0 < 2 * body or max(abs(a0 - b0), abs(a1 - b1)) > body or (x1 - x0) * (y1 - y0) > 0.7 * area:
                continue
            joined = [any(abs(y - at) < body and min(e, x1) - max(s, x0) > 0.8 * (x1 - x0) for y, s, e in across) for at in (y0, y1)]
            inner = any(x0 + body < x < x1 - body and min(e, y1) - max(s, y0) > 0.5 * (y1 - y0) for x, s, e in down) \
                or any(y0 + body < y < y1 - body and min(e, x1) - max(s, x0) > 0.8 * (x1 - x0) for y, s, e in across)
            if all(joined) and not inner:
                out.append((x0, y0, x1, y1))

    def touch(a: Box, b: Box) -> bool:
        return min(a[2], b[2]) > max(a[0], b[0]) - body and min(a[3], b[3]) > max(a[1], b[1]) - body

    return [f for i, f in enumerate(out) if not any(touch(f, g) for k, g in enumerate(out) if k != i)]


def page_order(boxes: list[Box], texts: list[str], units: list[Box], width: float) -> list[list[int]]:
    """The lines of a page as rows in reading order; the lines inside each of `units` (tables, frames) stay together."""
    if not boxes:
        return []
    high = median(b[3] - b[1] for b in boxes)
    free, items = set(range(len(boxes))), []
    for unit in units:
        inside = [i for i in sorted(free) if unit[0] <= (boxes[i][0] + boxes[i][2]) / 2 <= unit[2] and unit[1] <= middle(boxes[i]) <= unit[3]]
        if len(inside) > 1:
            free -= set(inside)
            items.append(Item(around([boxes[i] for i in inside]), inside, 0, True))
    items += [Item(boxes[i], [i], len(texts[i].split())) for i in sorted(free)]
    out = []
    for part in flow(items, high, width):
        held = part.lines if isinstance(part, Item) else [i for item in part for i in item.lines]
        out += [[held[k] for k in group] for group in reading_order([boxes[i] for i in held], width, None, [texts[i] for i in held])]
    return out
