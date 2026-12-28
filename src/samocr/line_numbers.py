"""Numbers printed beside the lines of a draft, a bill or a court paper, which count its lines. The reader takes each for the beginning of its
line, so every line would become a paragraph or a row of its own, and a heading would begin with a number that is not its own. They are left
out of a page's text; a searchable PDF keeps them where they are printed.

A page shows them by itself where they count lines of running text (`counted`). Where it holds something else, such as a table of contents
or a form, they are known by those of the pages before and after it (`by_others`)."""
from __future__ import annotations

import re
import statistics
from collections import Counter
from dataclasses import dataclass

import numpy as np
from PIL import Image

from samocr.detector import Box
from samocr.pipeline import Line

NUMBER, ALIKE = re.compile(r"\d{1,5}"), re.compile(r"\S{1,5}")  # a line number, and one that was read wrong, where the others have theirs
COUNT = (5, 3)  # so many on a page at least, where every line has one, and where every fifth or tenth has
MOST = 0.6  # of the page's lines from the first number to the last one are counted: words in a picture have no number
GAP = 0.8  # line heights from them to the text
EDGE = 0.6  # line heights: they stand below each other so nearly
STEADY = 0.8  # of them are as many more than the one above as there are lines from there
LOWER = 0.2  # of the numbered lines begin with a small letter: running text, not the lines of a form or a list,
WORDS, LONG = 5, 0.5  # and so many words stand next to the number in half of them
LETTERS, DIGITS = 5, 2  # of a text or an amount beyond them: fewer are what is read of a line that runs up the margin
SHIFT = 0.03  # of the page's width: so far off may the numbers of the next page stand in a scan
LINES = 70  # on a page, at most
THROUGH, DARKER = 0.9, 40  # a line drawn beside the numbers goes through so much of the height from one to the next, and is so many shades
# darker than the paper


@dataclass
class Count:
    """The numbers that count a page's lines (`lines`, as they were read), at which side of the page and with which edge below each other
    (`at`, in page widths), by how many they rise, and the first and last of them."""
    lines: list[Line]
    side: int
    edge: int
    at: float
    step: int
    first: float
    last: float


def median(values: list[float]) -> float:
    return statistics.median(values) if values else 0.0


def slope(line: Line) -> float:
    (x0, y0), (x1, y1) = line.polygon[:2]
    return (y1 - y0) / (x1 - x0) if x1 != x0 else 0.0


def flat(part, turn: float) -> Box:
    """The box of a line or word as if it ran level; `turn` is the slope of the whole page, which is taken out too."""
    (ax, ay), (bx, by), (_, cy), (_, dy) = getattr(part, "polygon", None) or corners(part.box)
    x, y = (ax + bx) / 2, (ay + by + cy + dy) / 4
    half, tall = (bx - ax) / 2, (cy + dy - ay - by) / 4
    x, y = x + turn * y, y - turn * x
    return x - half, y - tall, x + half, y + tall


def corners(box: Box) -> list[tuple[float, float]]:
    x0, y0, x1, y1 = box
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def halves(line: Line, at: int) -> tuple[Line, Line]:
    """A line cut in two before one of its words."""
    a, b, c, d = line.polygon
    ends, out = (line.words[at - 1].box[2], line.words[at].box[0]), []
    for words, xs in ((line.words[:at], (a[0], ends[0])), (line.words[at:], (ends[1], b[0]))):
        t0, t1 = ((x - a[0]) / max(1.0, b[0] - a[0]) for x in xs)
        (p0, p1), (q0, q1) = ([(p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])) for t in (t0, t1)] for p, q in ((a, b), (d, c)))
        points = [p0, p1, q1, q0]
        across, down = [x for x, _ in points], [y for _, y in points]
        out.append(Line(" ".join(w.text for w in words), (min(across), min(down), max(across), max(down)), line.confidence, line.row, points, words))
    return out[0], out[1]


class Column:
    """The numbers at one side of a page that may count its lines: `side` is 0 for the left and -1 for the right one."""

    def __init__(self, lines: list[Line], side: int):
        self.side, self.lines = side, [line for line in lines if line.text.strip()]
        self.turn = median([slope(line) for line in self.lines if len(line.text) >= 20])
        self.boxes = [flat(line, self.turn) for line in self.lines]
        self.words = [(line.words or [line])[::-1 if side else 1] for line in self.lines]  # from the page's edge inwards
        self.height, self.step = median([b[3] - b[1] for b in self.boxes]) or 1.0, 1
        self.gather([i for i in range(len(self.lines)) if self.apart(i, NUMBER)])

    def gather(self, found: list[int]) -> None:
        """Keeps the most of these numbers that stand below each other."""
        self.at, self.edge, self.found = 0.0, 2, []
        for k in (2, 0):  # numbers of one and two digits end or begin at the same edge
            places = {i: self.place(i)[k] for i in found}
            for edge in places.values():
                near = [j for j in found if abs(places[j] - edge) <= EDGE * self.height]
                if len(near) > len(self.found):
                    self.at, self.edge, self.found = edge, k, near
        self.found.sort(key=self.middle)

    def which(self, i: int) -> int:
        """Which of a line's words is its number: a letter of a text that runs up the margin may stand before it."""
        words = [word.text.strip() for word in self.words[i][:2]]
        return int(len(words) > 1 and len(words[0]) <= 2 and not NUMBER.fullmatch(words[0]) and NUMBER.fullmatch(words[1]) is not None)

    def apart(self, i: int, form: re.Pattern, k: int | None = None) -> bool:
        """Whether a line begins (or ends) with a number that stands apart, or is nothing else; `k` says which word that should be."""
        words = self.words[i][self.which(i) if k is None else k:]
        if not words or not form.fullmatch(words[0].text.strip()):
            return False
        a, b = (words[1], words[0]) if self.side and len(words) > 1 else (words[0], words[-1] if len(words) < 2 else words[1])
        return len(words) < 2 or b.box[0] - a.box[2] >= GAP * self.height

    def place(self, i: int) -> Box:
        """Where the number of a line stands on the levelled page."""
        return flat(self.words[i][self.which(i)], self.turn)

    def middle(self, i: int) -> float:
        _, y0, _, y1 = self.place(i)
        return (y0 + y1) / 2

    def value(self, i: int) -> int:
        return int(self.words[i][self.which(i)].text.strip())

    def rows(self) -> list[list[int]]:
        """The page's printed lines, from the first number to the last one; a line that leans may lie above or below its own number."""
        top, bottom = self.middle(self.found[0]) - 0.5 * self.height, self.middle(self.found[-1]) + 0.5 * self.height
        level = {i: (b[1] + b[3]) / 2 for i, b in enumerate(self.boxes)}
        out: list[list[int]] = []
        for i in sorted((i for i, y in level.items() if top <= y <= bottom or i in self.found), key=level.get):
            if out and level[i] - level[out[-1][0]] <= 0.5 * self.height:
                out[-1].append(i)
            else:
                out.append([i])
        return out

    def counts(self) -> bool:
        """Whether they count the page's lines, and these are running text."""
        if len(self.found) < min(COUNT):
            return False
        rows, numbers = self.rows(), set(self.found)
        at = {i: r for r, row in enumerate(rows) for i in row if i in numbers}
        steps = [(self.value(j) - self.value(i), at[j] - at[i]) for i, j in zip(self.found, self.found[1:])]
        self.step = max(1, Counter(up for up, _ in steps).most_common(1)[0][0])
        if len(self.found) < COUNT[self.step > 1] or sum(up == down > 0 for up, down in steps) < STEADY * len(steps) \
                or abs(self.value(self.found[-1]) - self.value(self.found[0])) < MOST * (len(rows) - 1):
            return False
        marked = [row for row in rows if numbers & set(row)]
        text = lambda i: i in numbers or sum(c.isalpha() for c in self.lines[i].text) >= LETTERS or sum(c.isdigit() for c in self.lines[i].text) >= DIGITS
        outer = [(max if self.side else min)(filter(text, row), key=lambda i: self.boxes[i][2 if self.side else 0]) in numbers for row in marked]
        if sum(outer) < STEADY * len(marked):
            return False  # a table's first column, beside the text of another column
        beside = [self.beside(row) for row in (rows if self.step > 1 else marked)]  # a form's or a list's second lines have no number
        texts = [text for text in beside if any(c.isalpha() for c in text)]
        small = sum(next(c for c in text if c.isalpha()).islower() for text in texts)
        return small >= max(2, LOWER * len(beside)) and sum(len(text.split()) >= WORDS for text in texts) >= LONG * len(beside)

    def fits(self, other: Count, width: float, low: float, high: float) -> bool:
        """Keeps the numbers that stand where those of another page do and lie between `low` and `high`; whether there are any, and they rise."""
        self.step = other.step
        self.gather([i for i in range(len(self.lines)) if self.apart(i, NUMBER) and low < self.value(i) < high
                     and abs(self.place(i)[other.edge] - other.at * width) <= SHIFT * width])
        rising = [self.value(i) < self.value(j) for i, j in zip(self.found, self.found[1:])]
        return bool(self.found) and sum(rising) >= STEADY * len(rising)

    def beside(self, row: list[int]) -> str:
        """The text of a printed line that stands next to the numbers, without its number."""
        beyond = lambda box: box[0] >= self.at - EDGE * self.height if self.side else box[2] <= self.at + EDGE * self.height
        texts = [text for i in sorted(row, key=lambda i: self.boxes[i][0]) if not beyond(self.boxes[i]) and (text := self.rest(i))]
        return texts[self.side] if texts else ""

    def rest(self, i: int) -> str:
        """A line's text without its number."""
        words = [word.text for word in self.words[i][self.which(i) + 1 if i in self.found else 0:]]
        return " ".join(words[::-1] if self.side else words)

    def all(self) -> dict[int, int]:
        """The lines with a number, also those where it was read wrong, and before which word the text begins (behind which it ends)."""
        top, bottom = self.middle(self.found[0]) - 3 * self.height, self.middle(self.found[-1]) + 3 * self.height
        here = lambda i, k: self.apart(i, ALIKE, k) and abs(flat(self.words[i][k], self.turn)[self.edge] - self.at) <= EDGE * self.height \
            and (k == 0 or len(self.words[i][0].text.strip()) <= 2)
        which = {i: self.which(i) if i in self.found else next((k for k in (0, 1) if here(i, k)), None) for i in range(len(self.lines))
                 if i in self.found or top <= self.middle(i) <= bottom}
        return {id(self.lines[i]): len(self.words[i]) - k - 1 if self.side else k + 1 for i, k in which.items() if k is not None}


    def taken(self, lines: list[Line], width: float) -> tuple[list[Line], Count]:
        """The page's lines without these numbers, and the numbers."""
        numbered, text, numbers = self.all(), [], []
        for line in lines:
            at = numbered.get(id(line))
            if at is None:
                text.append(line)
            elif not 0 < at < len(line.words):
                numbers.append(line)
            else:
                first, second = halves(line, at)
                text.append(first if self.side else second)
                numbers.append(second if self.side else first)
        return text, Count(numbers, self.side, self.edge, self.at / width, self.step, *self.ends())

    def ends(self) -> tuple[float, float]:
        """The first and the last number, as most of the five next to them have it."""
        values = [self.value(i) for i in self.found]
        return median([v - self.step * k for k, v in enumerate(values[:5])]), median([v + self.step * k for k, v in enumerate(values[:-6:-1])])


def counted(lines: list[Line], width: float) -> tuple[list[Line], Count | None]:
    """A page's lines without the numbers that count them, and these numbers where the page shows by itself that they do."""
    columns = (Column(lines, side) for side in (0, -1)) if len(lines) >= min(COUNT) else ()
    column = next((column for column in columns if column.counts()), None)
    return column.taken(lines, width) if column else (lines, None)


def without_ink(image: Image.Image, lines: list[Line], count: Count | None) -> Image.Image:
    """A page's picture without the numbers and the line that is drawn between them and the text (`lines`) of a court paper: ink that belongs
    to no line of text would be taken for a picture."""
    if count is None:
        return image
    image = image if image.mode in ("L", "RGB") else image.convert("RGB")
    page, gray, right = np.array(image), np.asarray(image.convert("L")), bool(count.side)
    ends = [(line.polygon[1][0], line.polygon[1][1], line.polygon[2][1]) if right else (line.polygon[0][0], line.polygon[0][1], line.polygon[3][1]) for line in lines]
    middles = sorted((line.box[1] + line.box[3]) / 2 for line in count.lines)
    pitch = median([b - a for a, b in zip(middles, middles[1:])])
    for x0, y0, x1, y1 in (line.box for line in count.lines):
        pad, y = 0.25 * (y1 - y0), (y0 + y1) / 2
        text = [x for x, top, bottom in ends if top < y < bottom and (x <= x0 if right else x >= x1)]  # where the text beside it ends or begins
        edge = (max(text, default=x0 - pad) if right else min(text, default=x1 + pad))
        a, b = (max(edge, x0 - pad), x1 + pad) if right else (x0 - pad, min(edge, x1 + pad))
        own = np.s_[max(0, round(y0 - pad)):max(0, round(y1 + pad)), max(0, round(a)):max(0, round(b))]
        if not gray[own].size:
            continue
        paper, shade = np.median(page[own], axis=(0, 1)), float(np.median(gray[own]))
        half = max(pitch / 2, pad + (y1 - y0) / 2)
        top, left = max(0, round(y - half)), max(0, round(edge if right else b))
        gap = np.s_[top:max(0, round(y + half)), left:max(0, round(a if right else edge))]
        page[own] = paper
        if gray[gap].size:
            dark, wide = gray[gap] < shade - DARKER, 2 + (len(gray[gap]) // 50)  # the page may lean
            near = np.pad(dark, ((0, 0), (wide, wide)))
            near = np.any([near[:, k:k + dark.shape[1]] for k in range(2 * wide + 1)], axis=0)
            edges = np.flatnonzero(np.diff(np.pad(near.mean(axis=0) >= THROUGH, 1).astype(int)))
            for start, end in zip(edges[::2], edges[1::2]):
                if end - start <= y1 - y0 + 2 * wide:  # what is wider belongs to a picture
                    page[gap][:, start:end] = paper
    return Image.fromarray(page)


def of_document(pages: list[tuple[int, list[Line], float]]) -> list[tuple[list[Line], Count | None]]:
    """The lines of each page (number, lines, width) of a document without the numbers that count them, and these numbers."""
    alone = [counted(lines, width) for _, lines, width in pages]
    others = by_others([(*page, count) for page, (_, count) in zip(pages, alone)])
    return [others.get(k, one) for k, one in enumerate(alone)]


def by_others(pages: list[tuple[int, list[Line], float, Count | None]]) -> dict[int, tuple[list[Line], Count]]:
    """For the pages of a document (number, lines, width, the count each shows by itself): which others have such numbers too, known by
    those of the pages before and after, with their lines and their numbers."""
    order = sorted(range(len(pages)), key=lambda k: pages[k][0])  # they may have been asked for in another one
    pages = [pages[k] for k in order]
    known = {k: count for k, (_, _, _, count) in enumerate(pages) if count}
    if not known:
        return {}
    sure, out = sorted(known), {}
    anew = len(sure) == 1 or any(known[i].last >= known[j].first for i, j in zip(sure, sure[1:]))  # they begin with 1 on every page
    for k in [*range(sure[0])[::-1], *range(sure[0], len(pages))]:  # from the first sure page on, up and down
        number, lines, width, _ = pages[k]
        if k in known or not lines:
            continue
        before, after = max((i for i in known if i < k), default=None), min((i for i in known if i > k), default=None)
        away = {i: abs(pages[i][0] - number) for i in (before, after) if i is not None}
        near = known[min(away, key=away.get)]
        low = max([0] + ([known[before].last] if before is not None else []) + ([known[after].first - LINES * away[after] - 1] if after is not None else []))
        high = min(([known[after].first] if after is not None else []) + ([known[before].last + LINES * away[before] + 1] if before is not None else []))
        column = Column(lines, near.side)
        if column.fits(near, width, low, high) or anew and column.fits(near, width, 0, LINES) and len(column.found) > 1 \
                and column.ends()[0] <= column.step:
            out[order[k]] = column.taken(lines, width)
            known[k] = out[order[k]][1]
    return out
