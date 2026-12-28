"""The end of one page and the start of the next laid out as one page, so that a table cut by the page break is read whole."""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Callable

import numpy as np

from samocr.page_breaks import CONTINUED, ENDED, YEAR, columns_of, joined, plain
from samocr.pipeline import Box, Line, turn, turn_back
from samocr.table_net import lean, visual_lines

if TYPE_CHECKING:
    from samocr.html import Block

VIEW = 0.5
GAP = 0.35
REACH = 6
ONE_REACH = 2
OPENING = 6
TOP_ROWS = 4
TITLE_WORDS = 14
TITLE_ROWS = 2
PROSE_ROWS, PROSE_WIDE = 4, 8.0
SAME_SIZE = 0.15
PART = 0.5
SIDEWAYS = 0.08
SAME_EDGE = 0.3
MEET = 2.0
MEET_SHARE = 0.15
NEAR_ROWS = 20
FEW_ROWS = 10
UNDER = 8.5
SAME_PLACE = 1.5
SAME_WORDS = 0.9
SAME_WORD = 0.75
SAME_TEXT = 0.95
IN_FIGURES = 0.75
IN_WORDS = 0.1
UNREAD, FEW_LETTERS, MOSTLY = 0.9, 3, 0.8
SENTENCE_WORDS = 6
GOES_ON = re.compile(r"\(\s*cont[^)]*\)|^\W*cont(inued|['’]?d)\b|\bcont(inued|['’]?d|\.)\W*$", re.IGNORECASE)
NUMBERED = re.compile(r"^\W*\d{1,2}(\.\d{1,2})*\.?\s")
SECTION = re.compile(r"^\W*(\d{1,2}\.){1,4}(\d{1,2})?\s+[^\W\d_a-z][^\W\d_]")
SENTENCE = re.compile(r"^\W*[^\W\d_a-z].*[^\W\d_]{2}\W?\.\W*$")
PAGE_OF = re.compile(r"\bpage\b|\b\d+ of \d+\b", re.IGNORECASE)
YEAR_IN = re.compile(r"\b(?:19|20)\d\d\b")
UNIT = re.compile(r"^\W*\(|\b(thousands?|millions?|billions?|dollars|except|per share|amounts?)\b", re.IGNORECASE)
NOTE = re.compile(r"\.\W*$|\bnotes?\b|^\W*[*†‡§#]|^\(\w{1,2}\)\s", re.IGNORECASE)
Rows = list[list[Line]]
Look = Callable[..., list["Block"]]


@dataclass
class Side:
    """A page as a look over a page break needs it."""
    gray: np.ndarray
    lines: list[Line]
    blocks: list[Block]


@dataclass
class Taken:
    """What a table that goes on over a page break took from one of the two pages: each block that it holds lines of, with the blocks that
    stay in its place; whether part of the page's own table was out of sight (`cut`), or in sight but not taken (`left`)."""
    stays: list[tuple[Block, list[Block]]] = field(default_factory=list)
    cut: bool = False
    left: bool = False


@dataclass
class Over:
    """What the two sides of a page break show together: the table that goes on over it, if any, in the places of the upper page, and what
    it took from either page; the rows that the lower page repeats from the upper one, and whether heading rows are among them (`headed`);
    whether a table of one of the pages was not seen as one (`blind`), or one table ends and another begins right at the page break
    (`touching`); whether the table holds lines that no page has in a table (`others`)."""
    table: Block | None = None
    upper: Taken = field(default_factory=Taken)
    lower: Taken = field(default_factory=Taken)
    again: list[str] = field(default_factory=list)
    headed: bool = False
    blind: bool = False
    touching: bool = False
    others: bool = False


class Half:
    """One of the two pages, made level by the lean of its table at the page break (where that differs from the page's): its blocks without
    running heads and feet, that table, and the lines of the page, of the table, of the tables beside it and of the paragraphs."""

    def __init__(self, side: Side, below: bool):
        from samocr.html import LEVEL_FROM, page_lean, turned_line
        self.blocks = flow(side.blocks)
        far, table = nearest(self.blocks, below)
        self.table = table if far <= REACH else None
        self.picture, self.level, self.move, shape = side.gray, lambda line: line, (0.0, 0.0), side.gray.shape
        self.height = shape[0]
        slope = page_lean(side.gray, side.lines) if side.lines else 0.0
        if self.table:
            page_angle = -float(np.degrees(np.arctan(slope)))
            slope += lean([turned_line(line, lambda points: turn_back(points, page_angle, shape, shape)) for line in self.table.lines])
        if abs(slope) >= LEVEL_FROM:
            angle = float(np.degrees(np.arctan(slope)))
            self.picture = turn(side.gray, angle)
            self.level = lambda line: turned_line(line, lambda points: turn_back(points, -angle, shape, self.picture.shape))
        away = [line.box for b in side.blocks if b.kind in ("head", "foot") for line in b.lines]
        self.lines = [self.level(line) for line in side.lines if line.text.strip() and words_in(line, away) < PART]
        self.own = [self.level(line) for line in self.table.lines] if self.table else []
        self.group = [self.level(line) for b in next_to(self.table, self.blocks) for line in b.lines] if self.table else []
        self.prose = [[self.level(line)] for b in self.blocks if b.kind in ("p", "li") and len(b.lines) > 1 for line in b.lines]

    def __call__(self, line: Line) -> Line:
        """A line of the page at its place on the page put together."""
        return slid(self.level(line), *self.move)


@dataclass
class Seam:
    """The page put together: its picture, the lines of either side at their places there, and the heights at which the upper side begins,
    the lower side begins and the lower side ends."""
    picture: np.ndarray
    first: list[Line]
    second: list[Line]
    top: float
    join: float
    end: float


def slid(line: Line, dx: float, dy: float) -> Line:
    moved = lambda one: {"box": (one.box[0] + dx, one.box[1] + dy, one.box[2] + dx, one.box[3] + dy), "polygon": [(x + dx, y + dy) for x, y in one.polygon]}
    return replace(line, **moved(line), words=[replace(w, **moved(w)) for w in line.words])


def flow(blocks: list[Block]) -> list[Block]:
    return [b for b in blocks if b.kind not in ("head", "foot")]


def around_lines(lines: list[Line]) -> Box:
    return tuple(f(line.box[k] for line in lines) for k, f in enumerate((min, min, max, max)))


def middle(w) -> tuple[float, float]:
    return (w.box[0] + w.box[2]) / 2, (w.box[1] + w.box[3]) / 2


def lines_between(t: Block, blocks: list[Block], below: bool) -> int:
    """The lines of text that stand between a table and the end of its page (`below`) or the start of it."""
    n = 0
    for b in blocks:
        if b is not t and b.kind != "row" and min(b.box[2], t.box[2]) > max(b.box[0], t.box[0]):
            away = [middle(x)[1] > t.box[3] if below else middle(x)[1] < t.box[1] for x in (b.lines if b.kind != "figure" else [b])]
            n += sum(away) if b.kind != "figure" else 99 * away[0]
    return n


def nearest(blocks: list[Block], below: bool) -> tuple[int, Block | None]:
    """The table closest to the end (`below`) or the start of a page, and the lines of text between them."""
    near = [(lines_between(t, blocks, below), -t.box[3] if below else t.box[1], k) for k, t in enumerate(blocks) if t.kind == "table" and t.lines]
    return (min(near)[0], blocks[min(near)[2]]) if near else (99, None)


def worth_a_look(upper: list[Block], lower: list[Block]) -> bool:
    """Whether a table may go on from the blocks `upper` to the blocks `lower`: tables stand close to both sides of the page break, or
    one at it."""
    a, b = nearest(upper, True)[0], nearest(lower, False)[0]
    return max(a, b) <= REACH or min(a, b) <= ONE_REACH


def next_to(b: Block, blocks: list[Block]) -> list[Block]:
    """The table and those that stand beside it."""
    high = lambda x: min(x.box[3], b.box[3]) - max(x.box[1], b.box[1])
    return [x for x in blocks if x is b or x.kind == "table" and x.lines and high(x) >= PART * min(x.box[3] - x.box[1], b.box[3] - b.box[1])]


def words_in(line: Line, boxes: list[Box]) -> float:
    """The share of a line's words whose middle lies in one of the boxes."""
    held = [any(x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1 in boxes) for x, y in map(middle, line.words or [line])]
    return sum(held) / len(held)


def ends(rows: Rows, tall: float, side: int, n: int) -> np.ndarray:
    """How many pieces of text (words with less than a line height between them) begin (side 0) or end (side 1) at each place across a page."""
    out = np.zeros(n)
    for row in rows:
        words = sorted((w for line in row for w in (line.words or [line])), key=lambda w: w.box[0])
        for k, w in enumerate(words):
            near = words[k - 1] if side == 0 and k else words[k + 1] if side and k + 1 < len(words) else None
            if near is None or (w.box[0] - near.box[2] if side == 0 else near.box[0] - w.box[2]) > 0.8 * tall:
                out[min(n - 1, max(0, int(w.box[2 * side])))] += 1
    reach = max(1, int(SAME_EDGE * tall))
    return np.convolve(out, 1 - np.abs(np.arange(-reach, reach + 1)) / (reach + 1), "same")


def sideways(pairs: list[tuple[Rows, Rows]], tall: float, wide: int) -> int:
    """How far the lower page must move sideways to stand under the upper one: the move at which most beginnings and ends of the pieces
    of rows of one kind (the rows of the tables, the lines of the paragraphs) meet; none when hardly more meet than without."""
    most = int(SIDEWAYS * wide)
    score = np.zeros(2 * most + 1)
    for upper, lower in pairs:
        for side in (0, 1):
            a, b = (ends(rows, tall, side, wide) for rows in (upper, lower))
            a = np.pad(a, most)
            score += np.array([float(np.minimum(a[most + k:most + k + wide], b).sum()) for k in range(-most, most + 1)])
    best = int(np.argmax(score - 1e-3 * np.abs(np.arange(-most, most + 1))))
    return best - most if score[best] - score[most] >= max(MEET, MEET_SHARE * score[most]) else 0


def said(row: list[Line]) -> str:
    return " ".join(line.text for line in sorted(row, key=lambda line: line.box[0]))


def goes_on(text: str) -> bool:
    """Whether a short line says that a table or a page goes on, as "(Continued)" does."""
    return bool(GOES_ON.search(text)) and len(text.split()) <= TITLE_WORDS


def like(x: str, y: str, least: float) -> bool:
    return x == y or difflib.SequenceMatcher(None, x, y, autojunk=False).ratio() >= least


def same_row(x: str, y: str) -> bool:
    """Whether two rows say the same word by word, a "continued" and reading errors aside."""
    one, two = ([w for w in map(plain, CONTINUED.sub(" ", t).split()) if w] for t in (x, y))
    if not one or not two or re.findall(r"\d", "".join(one)) != re.findall(r"\d", "".join(two)):
        return False
    return len(one) == len(two) and all(like(u, v, SAME_WORD) for u, v in zip(one, two)) or like("".join(one), "".join(two), SAME_TEXT)


def next_page(x: str, y: str) -> bool:
    """Whether `y` is the running head `x` on the page after: the same but for the page's number, one higher."""
    one, two = (re.findall(r"\d+", t) for t in (x, y))
    steps = [int(b) - int(a) for a, b in zip(one, two)]
    return bool(PAGE_OF.search(x)) and len(one) == len(two) and sorted(steps)[-1:] == [1] and sum(map(abs, steps)) == 1 \
        and like(*(plain(re.sub(r"\d+", " ", t)) for t in (x, y)), SAME_TEXT)


def unread(lines: list[Line]) -> bool:
    """Whether the lines of a page make no sense, as those of a page that lies on its side do: most hold a few letters at best, and the
    reader was not sure of them."""
    return float(np.median([line.confidence for line in lines])) < UNREAD and sum(len(line.text.strip()) <= FEW_LETTERS for line in lines) >= MOSTLY * len(lines)


def stands_in(row: list[Line], rows: Rows, dx: float, tall: float) -> bool:
    """Whether the words of a row, moved by `dx`, stand in the rows `rows` at the same places across the page."""
    there = [(plain(w.text), middle(w)[0]) for own in rows for line in own for w in (line.words or [line])]
    words = [(plain(w.text), middle(w)[0] + dx) for line in row for w in (line.words or [line]) if plain(w.text)]
    known = [any(abs(x - v) <= SAME_PLACE * tall and (t == u if re.search(r"\d", t) else like(t, u, SAME_WORD)) for u, v in there) for t, x in words]
    return bool(words) and all(ok for ok, (t, _) in zip(known, words) if re.search(r"\d", t)) \
        and sum(len(t) for ok, (t, _) in zip(known, words) if ok) >= SAME_WORDS * sum(len(t) for t, _ in words)


def data_row(row: list[Line]) -> bool:
    """Whether a row holds a figure (not a year) beside its label, as no heading row does."""
    cells = sorted(row, key=lambda line: line.box[0])[1:]
    return any(re.search(r"\d", YEAR.sub("", line.text)) and not re.search(r"[^\W\d]{3}", line.text) for line in cells)


def pieces(row: list[Line], tall: float) -> Rows:
    """The words of a row, as lines, in pieces with less than a line height between their words."""
    out: Rows = []
    for w in sorted((w for line in row for w in (line.words or [line])), key=lambda w: w.box[0]):
        word = Line(w.text, w.box, 1.0)
        if out and w.box[0] - out[-1][-1].box[2] <= 0.8 * tall:
            out[-1].append(word)
        else:
            out.append([word])
    return out


def over_columns(row: list[Line], left: float, tall: float) -> bool:
    """Whether a row without figures heads the columns of a table that begins at `left`: it names no row there, only a unit or a year."""
    first = pieces(row, tall)[0]
    return first[0].box[0] > left + 2 * tall or bool(UNIT.search(said(first)) or YEAR_IN.search(said(first)))


def renamed(row: list[Line], heads: Rows, dx: float, tall: float) -> bool:
    """Whether a row is one of the heading rows `heads` for another table: with other years, or with the same words over the columns but
    another name before them ("By project" after "By subsidiary"); an amount's unit is no name."""
    text, letters = said(row), lambda text: re.sub(r"[\W\d_]+", "", text.lower())
    years, own = YEAR_IN.findall(text), pieces(row, tall)
    rest = [w for piece in own[1:] for w in piece]
    named = lambda piece: len(letters(said(piece))) >= 3 and not UNIT.search(said(piece))
    for head in heads:
        other = YEAR_IN.findall(said(head))
        if len(years) == len(other) and 2 * sum(x != y for x, y in zip(years, other)) >= max(1, len(years)) and like(letters(text), letters(said(head)), 0.9) \
                and (len(years) > 1 or len(letters(text)) >= 6):
            return True
        above = pieces(head, tall)
        if rest and len(above) > 1 and named(own[0]) and named(above[0]) and above[0][-1].box[2] < rest[0].box[0] + dx \
                and not like(letters(said(own[0])), letters(said(above[0])), SAME_WORD) and stands_in(rest, [[w for piece in above[1:] for w in piece]], dx, tall):
            return True
    return False


def new_section(rows: Rows, above: Rows, tall: float) -> bool:
    """Whether a page starts with a numbered title ("4.2 Message type"), after a table whose rows `above` have no such numbers; the text of
    a numbered row of a table begins where the text of other rows does."""
    for k, row in enumerate(rows[:TOP_ROWS]):
        if SECTION.match(said(row)):
            words = sorted((w for line in row for w in (line.words or [line])), key=lambda w: w.box[0])
            text = next((w.box[0] for w in words if re.match(r"\W*[^\W\d_]{2}", w.text)), words[0].box[0])
            begins = [piece[0].box[0] for x in rows[k + 1:k + NEAR_ROWS] if not SECTION.match(said(x)) for piece in pieces(x, tall)]
            return not any(NUMBERED.match(said(x)) for x in above) and not any(abs(x - text) <= PART * tall for x in begins)
        if data_row(row):
            return False
    return False


def instruction(rows: Rows, tall: float) -> bool:
    """Whether a page starts with a title and a whole sentence under it, each alone in its row, over rows of several pieces, as a new set
    of exercises does."""
    alone = [len(pieces(row, tall)) == 1 for row in rows[:TITLE_ROWS + 1]]
    return alone == [True, True, False] and bool(SENTENCE.match(said(rows[1]))) and len(said(rows[1]).split()) >= SENTENCE_WORDS \
        and not ENDED.search(said(rows[0])) and abs(rows[0][0].box[0] - rows[1][0].box[0]) < tall


def one_kind(t: Block, join: float, tall: float) -> bool:
    """Whether the rows of a table above the page break, at the height `join`, and those below it may be one table's: neither side is a
    title alone, and the rows do not end in figures above and in words below, as a list of contents and the glossary after it do."""
    shares = []
    for below in (False, True):
        rows = [pieces(row, tall) for row in visual_lines([line for line in t.lines if (middle(line)[1] >= join) == below])]
        last = [said(row[-1]) for row in rows if len(row) > 1]
        if not last and len(rows) <= TITLE_ROWS:
            return False
        shares.append(sum(bool(re.search(r"\d", x)) and not re.search(r"[^\W\d]{3}", x) for x in last) / len(last) if len(last) >= 3 else 0.5)
    return shares[0] < IN_FIGURES or shares[1] > IN_WORDS


def headings(rows: Rows, tops: list[float], tall: float) -> tuple[Rows, Rows, Rows]:
    """The rows over the tables that begin at the heights `tops`, the tables' heading rows (those before the first row with a figure), and
    the first row with a figure of each."""
    titles, heads, firsts = [], [], []
    for top in tops:
        start = next((k for k, row in enumerate(rows) if max(line.box[3] for line in row) > top + 0.5 * tall), 0)
        opening = rows[start:start + OPENING]
        end = next((k for k, row in enumerate(opening) if data_row(row)), len(opening))
        titles += rows[max(0, start - OPENING):start]
        heads += opening[:end]
        firsts += opening[end:end + 1]
    return titles, heads, firsts


def repeated(one: Half, two: Half, dx: float, tall: float) -> tuple[Rows, Rows, bool, bool]:
    """The rows on top of the lower page that repeat a title, a heading row or (as printed web pages do) the first row of the tables with
    as many columns as the one before the page break; the running heads among them (rows that the upper page has at its top, too); whether
    any repeats a heading row; and whether a line of its own stands above such a row, as the title of a new table does (one that begins
    right of the middle is a running head). A heading may come again from the middle of the table above, and a year under the heading rows
    that come again names a section, unless the title comes again too: then it is the same statement of another year. A table at the top of its page all of whose rows come again is the head of the page, and goes on nowhere."""
    beside = lambda lines, dx: lines
    if one.own and two.own:
        a, b = around_lines(one.own), around_lines(two.own)
        x0, x1 = min(a[0], b[0] + dx) - 2 * tall, max(a[2], b[2] + dx) + 2 * tall
        if min(a[2], b[2] + dx) - max(a[0], b[0] + dx) > PART * min(a[2] - a[0], b[2] - b[0]):
            beside = lambda lines, dx: [line for line in lines if x0 <= middle(line)[0] + dx <= x1]
    above, below = visual_lines(beside(one.lines, 0)), visual_lines(beside(two.lines, dx))
    titles, heads, firsts = [], [row for row in above[-FEW_ROWS:] if not data_row(row)], []
    if one.table:
        alike = [b for b in one.blocks if b is one.table or b.kind == "table" and b.lines and columns_of(b) == columns_of(one.table)]
        titles, heads, firsts = headings(above, [min(one.level(line).box[1] for line in b.lines) for b in alike], tall)
    inner = [row for row in visual_lines(one.own) if not data_row(row) and len(pieces(row, tall)) > 1 and over_columns(row, around_lines(one.own)[0], tall)]
    texts, running = ([said(row) for row in some] for some in (titles + heads + inner, above[:TOP_ROWS]))
    start = [said(row) for row in below[:OPENING + 2]]
    if one.own and around_lines(one.own)[1] < around_lines(above[0])[3] and all(any(same_row(said(row), x) or next_page(said(row), x) for x in start) for row in visual_lines(one.own)):
        return [], [], False, True
    centre = sum(around_lines(two.own or two.lines)[0:3:2]) / 2
    known = {plain(w) for row in heads for w in said(row).split()}
    found, aside, waiting, last, headed, titled, own, new, carried = [], [], [], -1, False, False, False, False, False
    for k, row in enumerate(below[:OPENING + 2]):
        text = said(row)
        head = stands_in(row, heads, dx, tall) or any(stands_in(row, [first], dx, tall) for first in firsts)
        same, single = any(same_row(text, x) for x in texts), len(pieces(row, tall)) == 1
        full = not single and (head or any(same_row(text, said(x)) for x in heads + inner))
        section = headed and single and not titled
        if firsts and not (head or same or section or carried or data_row(row)) and renamed(row, heads, dx, tall):
            return [], [], False, True
        carried |= bool(CONTINUED.search(text)) and any(same_row(text, x) and not CONTINUED.search(x) for x in map(said, titles))
        if head or same or goes_on(text):
            found += waiting + [row]
            last, waiting, headed, titled, new = k, [], headed or full, titled or not head and not full, new or full and own
        elif any(same_row(text, x) or next_page(x, text) for x in running):
            aside.append(row)
            last = k
        elif k - last > 1 or re.search(r"\d", text):
            break
        elif all(plain(w) in known for w in text.split()):
            waiting.append(row)
        elif not text.startswith("(") and min(line.box[0] for line in row) < centre:
            own = True
    return (found, aside, headed, new) if len(found) + len(aside) < len(below) else ([], [], False, False)


def without_running(first: list[Line], own: list[Line], second: list[Line], other: list[Line]) -> list[Line]:
    """The lines before a page break without those under the table `own` that say that the page goes on, and without a sentence or a note
    that stands under the table `other` of the next page too."""
    low, under = around_lines(own)[3], around_lines(other or second)[3]
    texts = [said(row) for row in visual_lines([line for line in second if line.box[1] >= under - 1])]
    rows = visual_lines(first)
    while len(rows) > 1 and min(line.box[1] for line in rows[-1]) >= low - 1:
        text = said(rows[-1])
        if not (goes_on(text) or NOTE.search(text) and any(same_row(text, x) for x in texts)):
            break
        rows = rows[:-1]
    return [line for row in rows for line in row]


def put_together(one: Half, two: Half, first: list[Line], second: list[Line], gone: list[Line], dx: int, tall: float) -> Seam | None:
    """The end of the upper page from its last tables on (without a table, its last rows), over the start of the lower page down to a few
    lines under its first tables, without the lines `gone` on top and moved sideways by `dx`: half a page of each side, or more where the
    other needs less."""
    rows, others = visual_lines(first), visual_lines(second)
    high = around_lines(one.group)[1] - tall / 2 if one.own else min(line.box[1] for line in rows[max(0, len(rows) - FEW_ROWS)])
    deep = around_lines(two.group)[3] + UNDER * tall if two.own else max(line.box[3] for line in others[min(len(others), FEW_ROWS) - 1])
    first, second = [line for line in first if middle(line)[1] >= high], [line for line in second if middle(line)[1] <= deep]
    if not first or not second:
        return None
    page_tall, wide = max(one.height, two.height), max(one.picture.shape[1], two.picture.shape[1])
    begin = min(line.box[1] for line in second)
    cut = int(max(line.box[3] for line in first) + GAP * tall)
    on = max([0, int(begin - GAP * tall), *(int(line.box[3]) + 1 for line in gone if line.box[3] <= begin)])
    top, low = max(0, int(high - tall)), min(int(deep + tall), len(two.picture))
    most = lambda other: int(max(VIEW * page_tall, page_tall - other))
    top, low = max(top, cut - most(low - on)), min(low, on + most(cut - top))
    parts = one.picture[top:cut], two.picture[on:low]
    if not all(map(len, parts)):
        return None
    a, b = (np.pad(g, ((0, 0), (0, wide - g.shape[1])), constant_values=int(np.median(g))) for g in parts)
    if dx:
        moved = np.full_like(b, int(np.median(b)))
        moved[:, max(0, dx):wide + min(0, dx)] = b[:, max(0, -dx):wide - max(0, dx)]
        b = moved
    room = max(0, page_tall - len(a) - len(b))
    over = min(top, room)
    one.move, two.move = (0.0, over - top), (dx, over + len(a) - on)
    first, second = [slid(line, *one.move) for line in first if line.box[1] >= top], [slid(line, *two.move) for line in second if line.box[3] <= low]
    if not first or not second:
        return None
    blank = lambda n: np.full((n, wide), int(np.median(a)), np.uint8)
    return Seam(np.concatenate([blank(over), a, b, blank(room - over)]), first, second, over, over + len(a), over + len(a) + len(b))


def look_over(upper: Side, lower: Side, lay: Look) -> Over | None:
    """What `lay` (the layout of one page, from its picture, its lines and, if known, the boxes of lines that make one table) sees when
    the end of page `upper` and the start of page `lower` stand on one page; None when no table comes near the page break."""
    above, below = flow(upper.blocks), flow(lower.blocks)
    if not above or not below or not worth_a_look(above, below) or abs(upper.gray.shape[1] / lower.gray.shape[1] - 1) > SAME_SIZE:
        return None
    one, two = Half(upper, True), Half(lower, False)
    if not one.lines or not two.lines:
        return None
    if unread(one.lines) or unread(two.lines):
        return Over()
    tall = float(np.median([line.box[3] - line.box[1] for line in one.lines + two.lines]))
    rows = visual_lines(one.own)[-NEAR_ROWS:], visual_lines(two.own)[:NEAR_ROWS]
    dx = sideways([rows, (one.prose, two.prose)], tall, max(one.picture.shape[1], two.picture.shape[1])) if all(rows) else 0
    again, aside, headed, new = repeated(one, two, dx, tall)
    gone = [line for row in again + aside for line in row]
    second = [line for line in two.lines if not any(line is x for x in gone)]
    below = visual_lines(second)
    if new or new_section(below, visual_lines(one.own) if one.own else visual_lines(one.lines)[-FEW_ROWS:], tall) or instruction(below, tall):
        return Over()
    first = without_running(one.lines, one.own, second, two.own) if one.own else one.lines
    page = put_together(one, two, first, second, gone, dx, tall)
    if page is None:
        return Over()
    out = Over(again=[said(row) for row in again], headed=headed)
    seen, table = read_together(page, lay, [in_sight(half, lines) for half, lines in ((one, page.first), (two, page.second))], out)
    if table is None:
        return out
    if not headed and not one_kind(table, page.join, tall):
        return Over()
    held, (repeats, running) = [line.box for line in table.lines], ([slid(line, *two.move).box for row in some for line in row] for some in (again, aside))
    lines, places = [], []
    for half, side in ((one, out.upper), (two, out.lower)):
        held_in_prose, before = 0, len(lines)
        for b in half.blocks:
            if b.kind == "figure" or not b.lines:
                continue
            there = [half(line) for line in b.lines]
            taken = [(half is one) == (middle(line)[1] < page.join) and words_in(line, held) >= PART for line in there]
            twice = [half is two and words_in(line, repeats) >= PART for line in there]
            if not any(taken) and not all(twice):
                continue
            mine = [line for line, x in zip(b.lines, taken) if x]
            rest = [(line, new) for line, new, x, y in zip(b.lines, there, taken, twice) if not x and not y]
            lines += mine
            held_in_prose += len(mine) if in_prose(b, tall) else 0
            places += mine if half is one else []
            if b.kind == "table":
                side.cut |= any(new.box[1] < page.top if half is one else new.box[3] > page.end for _, new in rest)
                side.left |= any(half is one or words_in(new, running) < PART for _, new in rest)
            else:
                out.others |= any(x and not y for x, y in zip(taken, twice))
            side.stays.append((b, what_stays(b, rest, [x for x in seen if x is not table])))
        if not half.own and held_in_prose and held_in_prose >= PART * (len(lines) - before):
            return Over()
    out.table = replace(table, lines=lines, box=around_lines(places) if places else table.box)
    return out


def in_prose(b: Block, tall: float) -> bool:
    """Whether a block is running text: at least PROSE_WIDE line heights wide, with PROSE_ROWS or more rows of one piece under each other
    that begin at the same place."""
    run, most, left = 0, 0, -np.inf
    for row in visual_lines(b.lines) if b.kind in ("p", "li") and b.box[2] - b.box[0] >= PROSE_WIDE * tall else []:
        parts = pieces(row, tall)
        run = 0 if len(parts) > 1 else run + 1 if abs(parts[0][0].box[0] - left) < tall else 1
        most, left = max(most, run), parts[0][0].box[0]
    return most >= PROSE_ROWS


def in_sight(half: Half, lines: list[Line]) -> list[Line]:
    """The lines of the page's own table that are among the lines `lines` of the page put together."""
    boxes = {line.box for line in lines}
    return [line for line in (slid(x, *half.move) for x in half.own) if line.box in boxes]


def read_together(page: Seam, lay: Look, own: list[list[Line]], out: Over) -> tuple[list[Block], Block | None]:
    """The blocks of the page put together and the table that goes on over the page break. It is laid out again with the lines of the
    pages' own tables (`own`) that stand beside this table but not in it made part of it, which stands when it holds more lines then."""
    lines = page.first + page.second
    seen = lay(page.picture, lines)
    table = over_break(seen, page.first, page.second)
    if table is None:
        shown = [line.box for t in seen if t.kind == "table" and t.cells for line in t.lines]
        out.blind = any(side and sum(words_in(line, shown) >= PART for line in side) < PART * len(side) for side in own)
        holder = lambda row: next((b for b in seen if words_in(row[0], [line.box for line in b.lines]) >= PART), None)
        ends = [holder(row) for row in (visual_lines(page.first)[-1], visual_lines(page.second)[0])]
        out.touching = all(b is not None and b.kind == "table" for b in ends)
        return seen, None
    held, (_, top, _, low) = [line.box for line in table.lines], around_lines(table.lines)
    missing = [line.box for side in own for line in side if top <= middle(line)[1] <= low and words_in(line, held) < PART]
    if missing:
        more = lay(page.picture, lines, held + missing)
        other = over_break(more, page.first, page.second)
        if other is not None and held_lines(other, lines) > held_lines(table, lines):
            return more, other
    return seen, table


def held_lines(t: Block, lines: list[Line]) -> int:
    """How many of the lines a block holds."""
    held = [line.box for line in t.lines]
    return sum(words_in(line, held) >= PART for line in lines)


def over_break(blocks: list[Block], first: list[Line], second: list[Line]) -> Block | None:
    """The table with the most lines among those that hold lines from both sides of the page break."""
    best, most = None, 0
    for t in blocks:
        if t.kind == "table" and t.cells:
            n, m = held_lines(t, first), held_lines(t, second)
            if n and m and n + m > most:
                best, most = t, n + m
    return best


def what_stays(b: Block, rest: list[tuple[Line, Line]], seen: list[Block]) -> list[Block]:
    """What stays of block `b` when a table took some of its lines: the lines `rest` (each on its page and on the page put together),
    as the blocks `seen` there hold them, else as text."""
    if not rest:
        return []
    if b.kind != "table":
        own = [line for line, _ in rest]
        return [replace(b, lines=own, box=around_lines(own), text=joined(own))]
    out, left = [], list(rest)
    for t in seen:
        held = [line.box for line in t.lines]
        mine = [line for line, new in left if words_in(new, held) >= PART]
        if mine:
            left = [(line, new) for line, new in left if words_in(new, held) < PART]
            out.append(replace(t, lines=mine, box=around_lines(mine)) if t.kind == "table" and t.cells else
                       replace(t, kind="p" if t.kind in ("table", "row", "figure") else t.kind, lines=mine, box=around_lines(mine), text=joined(mine)))
    for row in visual_lines([line for line, _ in left]):
        out.append(replace(b, kind="p", lines=row, box=around_lines(row), text=joined(row), cells=[], spans={}, columns=[], marks=[], header=0, caption=""))
    return sorted(out, key=lambda x: x.box[1])
