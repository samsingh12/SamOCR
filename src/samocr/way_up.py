"""Pages that lie on their side or upside down.

A page read the wrong way up gives itself away: on its side its lines come apart into single letters, upside down they are read with
little confidence, and hardly a line is read whole and for sure. Only such a page, or one with hardly a line on it, has its longest lines
read the other ways up as well."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

SURE = 0.9  # a line read with this confidence or more was read the right way up
DOUBT = 0.95  # a page whose middle line is read with less may lie the wrong way up
FEW = 10  # and so may a page with no more lines than this
WHOLE = 6  # letters: a line of so many or more, read for sure, was read the right way up (figures can be sure upside down too)
STANDS = 0.1  # a page stands when so large a share of its lines are like that, and at least LINES of them
LONGEST = 12  # lines looked at each way up
LETTERS = 20  # letters that must be read for sure the other way up
LINES = 3  # in at least so many lines: a single one runs up the margin of a page that stands
TIMES = 2.0  # and how many times as many as the way the page lies

Point = tuple[float, float]


def letters(text: str) -> int:
    return sum(c.isalnum() for c in text)


def sure_letters(read: list[tuple]) -> int:
    """The letters and digits in the readings (text, confidence, ...) that are sure."""
    return sum(letters(text) for text, confidence, *_ in read if confidence >= SURE)


def reads(read: list[tuple]) -> int:
    """The sure letters of the longest lines seen another way up; 0 when too few lines hold them for a page to stand that way."""
    sure = sum(confidence >= SURE and letters(text) > 1 for text, confidence, *_ in read)
    return sure_letters(read) if sure >= LINES else 0


def longest(boxes: list[tuple]) -> list[int]:
    return sorted(range(len(boxes)), key=lambda i: boxes[i][0] - boxes[i][2])[:LONGEST]


def stands(read: list[tuple]) -> bool:
    """Whether a page read like this stands upright, however bad the rest of it is: a faint receipt has some lines read whole and for sure,
    a page the wrong way up one or two, and one with its table on its side its running heads."""
    whole = sum(confidence >= SURE and sum(c.isalpha() for c in text) >= WHOLE for text, confidence, *_ in read)
    return whole >= max(LINES, STANDS * len(read))


def ways(read: list[tuple]) -> tuple[bool, bool]:
    """Whether a page read like this may stand on its head, and whether it may lie on its side."""
    if stands(read):
        return False, False
    doubt = not read or float(np.median([r[1] for r in read])) < DOUBT
    return doubt and bool(read), doubt or len(read) <= FEW


def laid(points: list[Point], quarters: int, shape: tuple[int, ...]) -> list[Point]:
    """Points of a page that was turned by `quarters` quarter turns to the left, as they lie on the page of `shape` before the turn."""
    h, w = shape[:2]
    return [((x, y), (w - y, x), (w - x, h - y), (y, h - x))[quarters % 4] for x, y in points]


def laid_line(line, quarters: int, shape: tuple[int, ...]):
    """A line of a turned page with its places as they lie on the page of `shape` before the turn."""
    def moved(part, **more):
        polygon = laid(part.polygon, quarters, shape)
        xs, ys = zip(*polygon)
        box = (max(0.0, min(xs)), max(0.0, min(ys)), min(float(shape[1]), max(xs)), min(float(shape[0]), max(ys)))
        return replace(part, polygon=polygon, box=box, **more)
    return moved(line, words=[moved(word) for word in line.words])


def lies(lines: list) -> int:
    """The quarter turns to the left that bring the page upright, told by the way most of its letters run, by far: a drawing with many
    notes on their side still stands."""
    run = [0] * 4
    for line in lines:
        (x0, y0), (x1, y1) = line.polygon[:2]
        dx, dy = x1 - x0, y1 - y0
        run[(0 if dx >= 0 else 2) if abs(dx) >= abs(dy) else 1 if dy > 0 else 3] += letters(line.text)
    most = max(range(4), key=lambda k: (run[k], -k))
    return most if run[most] > TIMES * run[0] else 0
