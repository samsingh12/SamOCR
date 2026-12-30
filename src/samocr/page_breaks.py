"""Tables, paragraphs and list items that go on over a page break, as one."""
from __future__ import annotations

import difflib
import re
from collections import Counter
from dataclasses import replace
from typing import TYPE_CHECKING

from samocr.pipeline import Line

if TYPE_CHECKING:
    from samocr.html import Block
    from samocr.seams import Over

LOW = 0.6
SAME_HEAD = 0.85
COLUMN_OVERLAP = 0.5
SIZE_SHIFT = 0.15
HEAD_EDGE = 0.2
HEAD_BLOCKS = 5
HEAD_SHIFT = 0.02
HEAD_LETTERS = 12
HEAD_PAGES = 0.65
LABEL_ROWS = 3
LABEL_WORDS = 10
RUNNING_LINES, RUNNING_MOST, RUNNING_SHARE, RUNNING_WORDS = 1, 2, 0.8, 3  # (2026-12-27) lines over the lower page's table that only repeat
# the upper page's words over its table (a statement's bank and account), at most this many, of at least this many words, this share
# found there; or that say the table goes on ("continued"): they stand aside and the table joins the one above
GOES_ON_LINE = re.compile(r"\b(?:continued|cont'?d\.?)\b|\(cont", re.I)
TOKEN = re.compile(r"[a-z0-9]{2,}", re.I)
LOGO_ENDS = 0.2, 0.95  # a picture above or below these shares of the page is a letterhead's: a table goes on past it
PAGE_ENDS, ENDS_HIGH, ENDS_SIDEWAYS, ENDS_SHARE = 1, 5.0, 2.0, 0.85  # (2026-12-28) blocks at most this many line heights high that say the same at
# the top or bottom of two pages that follow each other are the pages' own lines, not their text; their words stand so many line heights
# further left or right at most, and at least this share of them must be on both pages
LEDGERS, LEDGER_SHARE, LEDGER_ROWS, LEDGER_LEAD = 1, 0.6, 3, 3  # (2026-12-28) dated rows (a statement's) that a page break cut, where the
# other rules could not join them: page 2's rows go into page 1's columns by where they stand; both tables this share of dated rows, at
# least this many, page 2's table at most this many undated rows (heading rows read again) before its first dated one
MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
DATED = re.compile(rf"^\s*(?:\d{{1,2}}[/.-]\d{{1,2}}(?:[/.-]\d{{2,4}})?|\d{{4}}-\d{{2}}-\d{{2}}|\d{{1,2}}\s+{MONTH}|{MONTH}\s+\d{{1,2}})\b", re.I)
FIGURE = re.compile(r"\d[\d,.]*\d")
LEDGER_CROWDED = 0.1  # no join where in more than this share of rows a figure would share its cell with other text
PAGE_ROW = re.compile(r"^\s*(?:page\s+)?\d+\s+(?:of|/)\s+\d+\s*$", re.I)
LABEL_GAP = 1.2
NO_MIXING = 1
COUNT = re.compile(r"\bpage\s+\w+(\s+of\s+\w+)?|^\W*\d+\b|\b\d+\W*$", re.IGNORECASE)
NUMBER = re.compile(r"\b\d+\b|\b[IVXLCDM]{2,}\b|\b[IVX](?=[.:]|\s*$)")
CONTINUED = re.compile(r"\bcont(inued|inuing|['’]?d)?\b|\bcont\.", re.IGNORECASE)
YEAR = re.compile(r"\b(19|20)\d\d\b")
ENDED = re.compile(r"[.!?:;…][\"'”’)\]]*$")
plain = lambda text: re.sub(r"\W+", "", text.lower())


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


def rise(a: str, b: str) -> int | None:
    """By how much the number in a word goes up from one page (`a`) to the next one (`b`): 0 when both say the same, None when they do not."""
    x, y = ([int(n) for n in re.findall(r"\d{1,9}", text)] for text in (a, b))
    steps = [m - n for n, m in zip(x, y) if m != n]
    one, two = (re.sub(r"[\W\d_]+", "", text.lower()) for text in (a, b))
    if len(x) != len(y) or len(steps) > 1 or one != two and not alike([one], [two]) or not one and not x and a.strip() != b.strip():
        return None
    return sum(steps) if not steps or steps[0] in (1, 2) else None


def on_both(b: Block, others: list[Block], later: bool) -> list[Block] | None:
    """The blocks of the page before (`later`) or after that say at the same place what `b` says, with at most one number that goes up by one,
    or by two where only one side of each sheet is there; None when they do not. A lone number must go up."""
    words, theirs = [w for line in b.lines for w in line.words or [line]], [(w, o) for o in others for line in o.lines for w in line.words or [line]]
    tall, steps, found, held = min(line.box[3] - line.box[1] for line in b.lines), 0, [], 0
    for w in words:
        for o, block in theirs:
            if max(abs(o.box[1] - w.box[1]), abs(o.box[3] - w.box[3])) > tall:
                continue
            step = rise(o.text, w.text) if later else rise(w.text, o.text)
            aside = min(abs(o.box[k] - w.box[k]) for k in (0, 2))
            if step is not None and (aside <= ENDS_SIDEWAYS * tall or step and len(words) == 1):
                steps, held = steps + (step > 0), held + len(w.text)
                found += [block] if not any(block is x for x in found) else []
                break
    said = sum(len(w.text) for w in words)
    return found if held >= ENDS_SHARE * said and steps <= 1 and (steps or re.search(r"[^\W\d_]", b.text)) else None


def page_ends(upper: list[Block], lower: list[Block]) -> dict[int, str]:
    """The blocks, by their ids, at the top and bottom of two pages that follow each other that are the pages' running lines, though they were
    taken for text: "head" or "foot". All that they say stands on the other page as well, and nothing but running lines between them and the
    page's end; a line close to a table may be the table's heading and is left, and so is a heading that the other page has as one too."""
    found: dict[int, str] = {}
    running = lambda b: b.kind in ("head", "foot")
    for kind, order in (("head", lambda b: b.box[1]), ("foot", lambda b: -b.box[3])):
        for blocks, other in ((upper, lower), (lower, upper)):
            others = [b for b in other if b.kind not in ("figure", "table") and b.lines]
            for b in sorted((b for b in blocks if b.kind != "figure" and not running(b)), key=order):
                if b.kind not in ("p", "row", "li", "caption", "h") or not b.lines or id(b) in found:
                    break
                twins = on_both(b, others, blocks is lower)
                high = b.box[3] - b.box[1] > ENDS_HIGH * min(line.box[3] - line.box[1] for line in b.lines)
                if not twins or high or b.kind == "h" and not all(running(x) for x in twins) or any(beside_table(b, t) for t in blocks):
                    break
                found[id(b)] = kind
    return found


def beside_table(b: Block, t: Block) -> bool:
    """Whether a block stands right over or under a table."""
    tall = min(line.box[3] - line.box[1] for line in b.lines)
    return (t.kind == "table" and max(t.box[1] - b.box[3], b.box[1] - t.box[3]) <= LABEL_GAP * tall and min(b.box[2], t.box[2]) > max(b.box[0], t.box[0]))


def logo(b: Block, low: float) -> bool:
    """Whether a block is a picture without a caption at the very top or bottom of a page, `low` being where the pages' text ends."""
    return b.kind == "figure" and not b.caption and (b.box[3] <= LOGO_ENDS[0] * low or b.box[1] >= LOGO_ENDS[1] * low)


def without_ends(pages: list[list[Block]], looks: list[Over | None] | None = None) -> list[list[Block]]:
    """The pages' blocks, with the running lines that only two pages together show marked as such, but for what a look over a page break
    counted to a table."""
    out = [list(blocks) for blocks in pages]
    taken = {id(b) for look in looks or [] if look for side in (look.upper, look.lower) for b, _ in side.stays}
    for k in range(1, len(pages)) if PAGE_ENDS else ():
        ends = page_ends(pages[k - 1], pages[k])
        for j in (k - 1, k) if ends else ():
            out[j] = [replace(b, kind=ends[id(b)]) if id(b) in ends and id(b) not in taken else b for b in out[j]]
    return out


def mended(pages: list[list[Block]], words: dict | None = None, looks: list[Over | None] | None = None) -> tuple[list[list[Block]], set[int]]:
    """Each page's blocks, with what a page break cut in two whole on the page where it starts; and the numbers (from 0) of the
    pages whose text goes on from the page before. `looks` holds for each page what seams.look_over saw at the break before it (None:
    not looked at), which then says whether a table goes on."""
    out = without_ends(pages, looks)
    low = max((b.box[3] for blocks in out for b in blocks if b.kind not in ("head", "foot")), default=0.0)
    on: set[int] = set()
    into: dict[int, tuple[int, Block]] = {}
    open_ = None
    text_of = lambda blocks: [b for b in blocks if b.kind not in ("head", "foot") and not logo(b, low)]
    for k, blocks in enumerate(out):
        flow = text_of(blocks)
        if not flow:
            open_ = None
            continue
        look = looks[k] if looks and k and of_these(looks[k], pages[k - 1], pages[k]) else None
        if look is not None and RUNNING_LINES and open_ is not None and open_[1].kind == "table" and open_[0] == k - 1:
            aside = running_lines(flow, [b for b in out[open_[0]] if b.box[3] <= open_[1].box[1] + 1 and b.kind != "table"])
            after = flow[len(aside)] if aside and len(flow) > len(aside) else None
            same = after is not None and after.kind == "table" and columns_of(after) == columns_of(open_[1])
            if aside and (look.table is None or same and any(b is x for b, _ in look.lower.stays for x in aside)
                          and longer(open_[1], open_[2], after)):
                look = None  # the look at the break saw no table going on, or took the running lines into a table the rules can join
        seen = look is not None and look.table is not None and looked_together(out, pages, k, look, into)
        if seen:
            at, whole, last = seen
            left = text_of(out[k])
            if not left or left[0] is not flow[0]:
                on.add(k)
            flow = left
            if not flow:
                open_ = at, whole, last, whole, []
                continue
        elif open_ is not None:
            at, start, last, own, below = open_
            first, whole, gone = flow[0], None, []
            if start.kind == "table" and last.box[3] >= LOW * low and (look is None or look.headed or look.blind or look.touching and not first.header):
                lead = (first, []) if first.kind == "table" else head_labels(flow)
                aside: list[Block] = []
                if lead is None and RUNNING_LINES:
                    aside = running_lines(flow, [b for b in out[at] if b.box[3] <= start.box[1] + 1 and b.kind != "table"])
                    rest = flow[len(aside):]
                    if aside and rest:
                        lead = (rest[0], []) if rest[0].kind == "table" else head_labels(rest)
                if lead is not None:
                    first, above = lead
                    made = longer(start, last, with_rows(first, above, True))
                    if made:
                        whole, gone = made[-1], [*aside, *above]
                        out[at] = [x for b in out[at] if not any(b is y for y in below) for x in (made if b is own else [b])]
                        into[id(first)] = at, whole
            elif start.kind in ("p", "li"):
                first = next((b for b in flow[:3] if b.kind != "figure"), first)
                if first.kind == "p" and runs_on(start, first):
                    whole = replace(start, text=joined([Line(b.text, b.box, 1.0) for b in (start, first)], words), lines=start.lines + first.lines)
            if whole is not None:
                if start.kind != "table":
                    out[at] = [whole if b is start else b for b in out[at]]
                taken = [first, *gone]
                out[k] = [b for b in blocks if not any(b is y for y in taken)]
                if flow[0] is first or gone:
                    on.add(k)
                flow = [b for b in flow if not any(b is y for y in taken)]
                if not flow:
                    open_ = at, whole, first, whole, []
                    continue
        body = [b for b in flow if not b.note] or flow
        found = tail_labels(body) if body[-1].kind != "table" else None
        if found is not None:
            table, under_it = found
            open_ = k, with_rows(table, under_it, False), under_it[-1], table, under_it
        else:
            open_ = k, body[-1], body[-1], body[-1], []
    if LEDGERS:
        ledgers(out, on, low)
    return out, on


def without_heads_again(b: Block) -> Block:
    """The table without the rows further down that repeat its heading row (read again on the next page), where no merged cell
    touches them."""
    if not b.header or not b.cells or sum(bool(t.strip()) for t in b.cells[0]) < 3 or figures(b.cells[0]):
        return b
    covered = {r + i for (r, _), (h, _) in b.spans.items() for i in range(h)}
    gone = [r for r in range(int(b.header), len(b.cells)) if r not in covered and repeated(b.cells[0], b.cells[r]) and not figures(b.cells[r])]
    if not gone:
        return b
    shift = lambda r: r - sum(g < r for g in gone)
    return replace(b, cells=[row for r, row in enumerate(b.cells) if r not in gone], spans={(shift(r), c): v for (r, c), v in b.spans.items()})


def dated(row: list[str]) -> bool:
    """Whether a row starts with a date ("05/16/2023", "18 Sep", "Oct 15"; a day and its month in two cells)."""
    texts = [t.strip() for t in row if t.strip()]
    return bool(texts) and bool(DATED.match(" ".join(texts[:2])))


def ledger(b: Block) -> bool:
    """Whether a table is a list of dated rows, as a statement's."""
    rows = [row for row in b.cells[int(b.header):] if any(t.strip() for t in row)] if b.cells else []
    n = sum(dated(row) for row in rows)
    return n >= LEDGER_ROWS and n >= LEDGER_SHARE * len(rows)


def into_columns(upper: Block, lower: Block) -> list[list[str]] | None:
    """The rows of `lower` in the columns of `upper`: each of its columns in the one of `upper` that it overlaps most, or stands nearest."""
    n = len(upper.cells[0])
    if len(upper.columns) != n or len(lower.columns) != len(lower.cells[0]) or not any(upper.columns):
        return None
    known = [c for c in range(n) if upper.columns[c] is not None]
    mid = lambda side: (side[0] + side[1]) / 2
    sides = [(j, side) for j, side in enumerate(lower.columns) if side is not None]
    best = {c: (abs(mid(sides[0][1]) - mid(upper.columns[c])), [c]) for c in known} if sides else {}
    for _, side in sides[1:]:  # each column in the one whose middle stands nearest, keeping their order from left to right
        best = {c: (min((best[d][0], d) for d in known if d <= c and d in best)[0] + abs(mid(side) - mid(upper.columns[c])),
                    best[min((best[d][0], d) for d in known if d <= c and d in best)[1]][1] + [c]) for c in known
                if any(d <= c and d in best for d in known)}
    chosen = min(best.values())[1] if best else []
    place: list[int | None] = [None] * len(lower.columns)
    for (j, _), c in zip(sides, chosen):
        place[j] = c
    rows, crowded = [], 0
    for row in lower.cells:
        out, seen = [""] * n, [[] for _ in range(n)]
        for c, text in zip(place, row):
            if text.strip():
                if c is None:
                    return None
                out[c] = f"{out[c]} {text.strip()}".strip()
                seen[c].append(text)
        crowded += any(len(texts) > 1 and any(FIGURE.search(t) for t in texts) for texts in seen)
        rows.append(out)
    return rows if crowded <= LEDGER_CROWDED * len(rows) else None


def ledgers(out: list[list[Block]], on: set[int], low: float) -> None:
    """Joins what is left of dated rows cut by a page break: the last table of a page that reaches its foot (only pictures without words
    after it) and the first table of the next (after running lines repeating the first page's words over its table, and at most a few
    undated rows), both lists of dated rows."""
    for k in range(1, len(out)):
        flow = [b for b in out[k] if b.kind not in ("head", "foot")]
        at = next((j for j in range(k - 1, -1, -1) if any(b.kind not in ("head", "foot") for b in out[j])), None)
        if at is None or not flow:
            continue
        before = [b for b in out[at] if b.kind not in ("head", "foot")]
        while before and before[-1].kind == "figure" and not (before[-1].text or "").strip():
            before.pop()
        if not before or before[-1].kind != "table" or not before[-1].cells or before[-1].box[3] < LOW * low:
            continue
        start = before[-1]
        aside = running_lines(flow, [b for b in out[at] if b.box[3] <= start.box[1] + 1 and b.kind != "table"])
        rest = flow[len(aside):]
        if not rest or rest[0].kind != "table" or not rest[0].cells or not ledger(start) or not ledger(rest[0]):
            continue
        first = rest[0]
        lead = next((r for r, row in enumerate(first.cells) if dated(row)), None)
        rows = into_columns(start, first)
        if lead is None or lead > LEDGER_LEAD or rows is None:
            continue
        cells = [list(row) for row in start.cells]
        while len(cells) > 1 and PAGE_ROW.match(" ".join(t for t in cells[-1] if t.strip())):
            cells.pop()
        hidden = {r for (r, _), (h, _) in start.spans.items() for r in range(r, r + h)}
        if len(cells) < len(start.cells) and any(r >= len(cells) for r in hidden):
            continue
        whole = replace(start, cells=cells + rows[lead:], lines=start.lines + first.lines, marks=start.marks + first.marks)
        out[at] = [whole if b is start else b for b in out[at]]
        out[k] = [b for b in out[k] if not any(b is x for x in (*aside, first))]
        on.add(k)


def running_lines(flow: list[Block], over: list[Block]) -> list[Block]:
    """The one-line text blocks that start the lower page and only repeat what stands over the upper page's table (a statement's bank,
    account number and period), or say that what follows goes on ("Statement continued"); none unless a table or its labels follow."""
    seen = {w.lower() for b in over for w in TOKEN.findall(b.text or "")}
    aside: list[Block] = []
    for b in flow[:RUNNING_MOST + 1]:
        if b.kind == "table":
            break
        words = [w.lower() for w in TOKEN.findall(b.text or "")]
        repeated = len(words) >= RUNNING_WORDS and sum(w in seen for w in words) >= RUNNING_SHARE * len(words) \
            or b.lines and on_both(b, [a for a in over if a.lines], True)
        if (len(aside) == RUNNING_MOST or b.kind not in ("p", "h", "head", "row") or len(b.lines) != 1 and b.kind != "row"
                or not (repeated or GOES_ON_LINE.search(b.text or ""))):
            return []
        aside.append(b)
    return aside


def columns_of(b: Block) -> int:
    return len(b.cells[0]) if b.cells else 0


def of_these(look: Over | None, upper: list[Block], lower: list[Block]) -> bool:
    """Whether `look` was taken of these very blocks of two pages: copies of them (pages stored one by one and loaded again) are others."""
    return look is not None and all(any(b is x for x in blocks) for side, blocks in ((look.upper, upper), (look.lower, lower)) for b, _ in side.stays)


def mixed(whole: Block, upper: Block, lower: Block) -> bool:
    """Whether a cell of the reading across the break holds a cell of the upper page's table and one of the lower page's together."""
    tops = {plain(t) for row in upper.cells for t in row if plain(t)}
    lows = {plain(t) for row in lower.cells for t in row if plain(t)}
    for row in whole.cells:
        for text in row:
            words = text.split()
            for n in range(1, len(words)):
                if plain(" ".join(words[:n])) in tops and plain(" ".join(words[n:])) in lows:
                    return True
    return False


def looked_together(out: list[list[Block]], pages: list[list[Block]], k: int, look: Over, into: dict[int, tuple[int, Block]]) -> tuple[int, Block, Block] | None:
    """Puts the table that `look` saw going on from page k - 1 to page k on the page where it starts, and takes its parts from both; the
    number of that page, the table and its last part. None when its parts do not go together. Where the pages' own tables have as many
    columns as each other and the look did not have all of the table in sight or saw other columns, they stand, one under the other, and
    `alone`, without lines around them that the look took, where its reading and theirs share no row."""
    upper, lower = ([b for b, _ in side.stays if b.kind == "table"] for side in (look.upper, look.lower))
    at, base = into.get(id(upper[0]), (k - 1, upper[0])) if upper else (k - 1, None)
    whole, with_upper, with_lower = look.table, False, False
    alike = len(upper) == len(lower) == 1 and columns_of(base) == columns_of(lower[0]) > 0
    stacked = lambda: (put_under(base, lower[0], repeats(lower[0], look.again), upper[0]), True, True)
    alone = False
    if alike and NO_MIXING and mixed(whole, base, lower[0]):
        whole, with_upper, with_lower = stacked()
    elif alike and not look.others and (look.upper.cut or look.lower.cut or columns_of(whole) != columns_of(base)):
        whole, with_upper, with_lower = stacked()
    if base is not None and not with_upper and (at < k - 1 or look.upper.cut or look.upper.left):
        both = united(base, whole, look.again)
        if both is None and (at < k - 1 or look.upper.cut):
            if not alike:
                return None
            (whole, with_upper, with_lower), alone = stacked(), True
        else:
            whole, with_upper = both or whole, both is not None
    if lower and not with_lower and (look.lower.cut or look.lower.left):
        both = united(whole, lower[-1], look.again)
        if both is None and look.lower.cut:
            if not alike:
                return None
            (whole, with_upper, with_lower), alone = stacked(), True
        else:
            whole, with_lower = both or whole, both is not None
    if base is not None and base.caption:
        whole = replace(whole, caption=base.caption, above=base.above)
    if RUNNING_LINES:
        whole = without_heads_again(whole)
    above, below = ({id(b): left for b, left in side.stays if not alone or b.kind == "table"} for side in (look.upper, look.lower))
    kept = lambda b, left, whole_part: [b] if id(b) not in left else [] if b.kind == "table" and whole_part else left[id(b)]
    rest, placed = [], at < k - 1
    for b in out[k - 1]:
        parts = kept(b, above, with_upper)
        if not placed and id(b) in above:
            over = [x for x in parts if x.box[1] < whole.box[1]]
            rest += [*over, whole, *(x for x in parts if not any(x is y for y in over))]
            placed = True
        else:
            rest += parts
    out[k - 1] = rest
    if at < k - 1:
        out[at] = [whole if b is base else b for b in out[at]]
    out[k] = [x for b in out[k] for x in kept(b, below, with_lower)]
    for b in lower:
        into[id(b)] = at, whole
    return at, whole, lower[-1] if lower else whole


def repeats(b: Block, again: list[str]) -> int:
    """How many rows on top of a table say only what the repeated rows `again` say."""
    known, n = Counter(plain(w) for text in again for w in text.split()), 0
    for row in b.cells[:-1]:
        words = Counter(plain(w) for text in row for w in text.split() if plain(w))
        if sum((words & known).values()) < SAME_HEAD * sum(words.values()):
            break
        n += 1
    return n


def put_under(one: Block, two: Block, skip: int, last: Block) -> Block:
    """The table `one`, whose last piece is `last`, with the rows of the piece `two` of the next page under it, but for the first `skip`;
    a row that the page break cut in two is one again."""
    a, b = [list(row) for row in one.cells], two.cells[skip:]
    spans = {(r - skip, c): size for (r, c), size in two.spans.items() if r >= skip}
    if cut_row(a, one.spans, b, spans):
        a[-1] = [joined([Line(x, last.box, 1.0), Line(y, two.box, 1.0)]) if x and y else x or y for x, y in zip(a[-1], b[0])]
        b, spans = b[1:], {(r - 1, c): size for (r, c), size in spans.items() if r >= 1}
    return replace(one, cells=a + b, spans=one.spans | {(r + len(a), c): size for (r, c), size in spans.items()}, lines=one.lines + two.lines,
                   marks=one.marks + two.marks)


def common_columns(one: Block, two: Block, pairs: list[tuple[int, int]]) -> tuple[list[int], list[int], int] | None:
    """Where the columns of two readings of a table stand on one grid, from the rows `pairs` that both hold; None when they cross."""
    votes: Counter = Counter()
    for i, j in pairs:
        a, b = ([(c, plain(text)) for c, text in enumerate(row) if plain(text)] for row in (one.cells[i], two.cells[j]))
        if [x for _, x in a] == [x for _, x in b]:
            votes.update((c, d) for (c, _), (d, _) in zip(a, b))
    same: dict[int, int] = {}
    for (c, d), _ in votes.most_common():
        if c not in same and d not in same.values():
            same[c] = d
    steps = sorted(same.items())
    if not steps or any(a[1] >= b[1] for a, b in zip(steps, steps[1:])):
        return None
    n, m = len(one.cells[0]), len(two.cells[0])
    at, of, size, c, d = [], [], 0, 0, 0
    for x, y in [*steps, (n, m)]:
        if x - c == y - d:
            at += range(size, size + x - c)
            of += range(size, size + x - c)
            size += x - c
        else:
            at += range(size, size + x - c)
            size += x - c
            of += range(size, size + y - d)
            size += y - d
        if x < n:
            at.append(size)
            of.append(size)
            size += 1
        c, d = x + 1, y + 1
    return at, of, size


def held_in(text: str, other: str) -> float:
    """The share of the letters and digits of `text` that `other` has in the same order."""
    return sum(m.size for m in difflib.SequenceMatcher(None, text, other, autojunk=False).get_matching_blocks()) / len(text) if text else 1.0


def united(one: Block, two: Block, again: list[str]) -> Block | None:
    """Two readings of one table, of which `two` goes on where `one` ends, as one table: rows that both hold as `two` has them, the rows
    `again` (headings repeated after a page break) left out. None when they share no row or their columns do not go together."""
    if not one.cells or not two.cells:
        return None
    x, y = ([plain("".join(row)) for row in b.cells] for b in (one, two))
    steps = difflib.SequenceMatcher(None, x, y, autojunk=False).get_opcodes()
    pairs = [(i0 + n, j0 + n) for tag, i0, i1, j0, _ in steps if tag == "equal" for n in range(i1 - i0) if x[i0 + n]]
    places = common_columns(one, two, pairs) if pairs else None
    if places is None:
        return None
    at, of, size = places
    repeats = [plain(CONTINUED.sub(" ", text)) for text in again]
    old = lambda j: any(held_in(y[j], r) >= SAME_HEAD and held_in(r, y[j]) >= SAME_HEAD for r in repeats) if y[j] else False
    rows: list[tuple[int, int]] = []
    for tag, i0, i1, j0, j1 in steps:
        mine, new = [(0, i) for i in range(i0, i1)], [(1, j) for j in range(j0, j1) if tag == "equal" or not old(j)]
        if tag == "equal":
            rows += new
        elif tag == "delete":
            rows += mine
        elif tag == "insert":
            rows += new
        else:
            a, b = "".join(x[i0:i1]), "".join(y[j] for _, j in new)
            rows += new if held_in(a, b) >= SAME_HEAD else mine if held_in(b, a) >= SAME_HEAD else mine + new
    grids = [widened(b.cells, b.spans, where, size) for b, where in ((one, at), (two, of))]
    cells = [grids[k][0][r] for k, r in rows]
    place = {source: r for r, source in enumerate(rows)}
    spans = {}
    for k, (_, own) in enumerate(grids):
        for (r, c), (h, w) in own.items():
            if (k, r) in place:
                start = place[(k, r)]
                high = next((n for n in range(1, h) if start + n >= len(rows) or rows[start + n] != (k, r + n)), h)
                if (high, w) != (1, 1):
                    spans[(start, c)] = high, w
    sides: list = [None] * size
    for b, where in ((two, of), (one, at)):
        for c, side in zip(where, b.columns if len(b.columns) == len(where) else []):
            sides[c] = side or sides[c]
    head = next((n for n, (k, r) in enumerate(rows) if r >= (one, two)[k].header), 0)
    known = {id(line) for line in one.lines}
    return replace(one, cells=cells, spans=spans, columns=sides, header=head, lines=one.lines + [line for line in two.lines if id(line) not in known],
                   marks=one.marks + [m for m in two.marks if m not in one.marks])


def label(b: Block) -> bool:
    """A line that names the rows of a table (one line of a few words, without figures, years aside, or a sentence's end), or a row of
    pieces side by side that the page's layout left out of its table."""
    text = b.text.strip()
    if b.kind == "row":
        return len(b.lines) > 1 and not b.note
    return (b.kind in ("p", "h") and len(b.lines) == 1 and not b.note and 0 < len(text.split()) <= LABEL_WORDS
            and not re.search(r"\d", YEAR.sub("", text)) and not re.search(r"[.!?]$", text) and not (RUNNING_LINES and GOES_ON_LINE.search(text)))


def as_row(x: Block, table: Block) -> list[str]:
    """The cells of the label or row `x` in the columns of `table`: a label in the first column, the pieces of a row each in the column
    that holds its middle or stands nearest."""
    n = len(table.cells[0])
    known = [c for c, side in enumerate(table.columns) if side is not None]
    if x.kind != "row" or len(table.columns) != n or not known:
        return [x.text.strip()] + [""] * (n - 1)
    row = [""] * n
    for line in x.lines:
        mid = (line.box[0] + line.box[2]) / 2
        c = min(known, key=lambda c: max(table.columns[c][0] - mid, mid - table.columns[c][1], 0.0))
        row[c] = f"{row[c]} {line.text.strip()}".strip()
    return row


def near(upper: Block, lower: Block, table: Block, line: Block) -> bool:
    """Whether `lower` follows `upper` closely, the label line `line` (one of them) within the width of `table`."""
    tall = line.box[3] - line.box[1]
    return lower.box[1] - upper.box[3] <= LABEL_GAP * tall and line.box[0] >= table.box[0] - tall and line.box[2] <= table.box[2] + tall


def tail_labels(body: list[Block]) -> tuple[Block, list[Block]] | None:
    """The page's last table and the label lines close under it that end the page, as where a page break falls between a table's rows."""
    labels: list[Block] = []
    for b in reversed(body):
        if b.kind == "table":
            break
        if len(labels) == LABEL_ROWS or not label(b):
            return None
        labels.insert(0, b)
    else:
        return None
    return (b, labels) if labels and b.cells and all(near(u, x, b, x) for u, x in zip([b, *labels], labels)) else None


def head_labels(flow: list[Block]) -> tuple[Block, list[Block]] | None:
    """The page's first table and the label lines close over it that start the page."""
    labels: list[Block] = []
    for b in flow:
        if b.kind == "table":
            break
        if len(labels) == LABEL_ROWS or not label(b):
            return None
        labels.append(b)
    else:
        return None
    return (b, labels) if labels and b.cells and all(near(x, d, b, x) for x, d in zip(labels, [*labels[1:], b])) else None


def with_rows(table: Block, labels: list[Block], before: bool) -> Block:
    """The table with each label line or left-out row as a row of its own."""
    if not labels:
        return table
    rows = [as_row(x, table) for x in labels]
    lines = [line for x in labels for line in x.lines]
    box = (min(b.box[0] for b in (table, *labels)), min(b.box[1] for b in (table, *labels)), max(b.box[2] for b in (table, *labels)),
           max(b.box[3] for b in (table, *labels)))
    if before:
        return replace(table, cells=rows + table.cells, spans={(r + len(rows), c): s for (r, c), s in table.spans.items()}, lines=lines + table.lines,
                       box=box, header=0)
    return replace(table, cells=table.cells + rows, lines=table.lines + lines, box=box)


def runs_on(a: Block, b: Block) -> bool:
    end, start = a.text.rstrip(), b.text.lstrip()
    if not end or not start or ENDED.search(end) or abs(a.size - b.size) > SIZE_SHIFT * max(a.size, b.size):
        return False
    return start[0].islower() or end[-1] in ",-–" and start[0].isalpha()


def under(a: list, b: list) -> list[int] | None:
    """For each column of `b` the number of columns of `a` left of it, when every one stands below a column of its own."""
    found: list[int] = []
    for box in b:
        if box is None:
            found.append(-1)
            continue
        shares = [0.0 if o is None else (min(o[1], box[1]) - max(o[0], box[0])) / max(1.0, min(o[1] - o[0], box[1] - box[0])) for o in a]
        best = max(range(len(a)), key=lambda i: shares[i], default=0)
        if sum(x >= COLUMN_OVERLAP for x in shares) != 1:
            return None
        found.append(best)
    for i, c in enumerate(found):
        if c < 0:
            before = found[i - 1] if i else -1
            after = next((x for x in found[i + 1:] if x >= 0), len(a))
            if after - before < 2:
                return None
            found[i] = before + 1
    return found if all(x < y for x, y in zip(found, found[1:])) else None


def beside(a: list, b: list) -> bool:
    """Whether the columns `b` are the columns `a` moved to another side of the page, as where a table goes on in the next column."""
    if None in a or None in b:
        return False
    shift = b[0][0] - a[0][0]
    return all(min(x1 + shift, y1) - max(x0 + shift, y0) >= COLUMN_OVERLAP * max(x1 - x0, y1 - y0) for (x0, x1), (y0, y1) in zip(a, b))


def figures(row: list[str]) -> bool:
    """Whether a row holds numbers other than years, as no heading row does."""
    return any(re.search(r"\d", YEAR.sub("", text)) and not re.search(r"[^\W\d]{3}", text) for text in row[1:])


def widened(cells: list[list[str]], spans: dict, at: list[int], n: int) -> tuple[list[list[str]], dict]:
    """The table on a grid of `n` columns, its columns at the places `at`."""
    rows = []
    for row in cells:
        new = [""] * n
        for c, text in zip(at, row):
            new[c] = text
        rows.append(new)
    return rows, {(r, at[c]): (h, at[min(len(at), c + w) - 1] - at[c] + 1) for (r, c), (h, w) in spans.items()}


def compact(cells: list[list[str]], spans: dict, columns: list) -> tuple[list[list[str]], dict, list]:
    """The table without the columns in which none of its cells starts."""
    n = len(columns)
    hidden = {(r + i, c + j) for (r, c), (h, w) in spans.items() for i in range(h) for j in range(w)} - set(spans)
    keep = [c for c in range(n) if any((r, c) not in hidden for r in range(len(cells)))]
    ends = keep[1:] + [n]
    place = {c: i for i, c in enumerate(keep)}
    known = lambda c, end: [columns[i] for i in range(c, end) if columns[i] is not None]
    sides = [(min(x[0] for x in known(c, e)), max(x[1] for x in known(c, e))) if known(c, e) else None for c, e in zip(keep, ends)]
    narrow = {(r, place[c]): (h, sum(c <= k < c + w for k in keep)) for (r, c), (h, w) in spans.items()}
    return [[row[c] for c in keep] for row in cells], {k: v for k, v in narrow.items() if v != (1, 1)}, sides


def one_cell(row: list[str]) -> bool:
    return sum(bool(text.strip()) for text in row) == 1 and bool(row[0].strip()) and len(row) > 1


def alike(x: list[str], y: list[str]) -> bool:
    one, two = plain("".join(x)), plain("".join(y))
    return bool(one) and bool(two) and difflib.SequenceMatcher(None, one, two, autojunk=False).ratio() >= SAME_HEAD


def repeated(x: list[str], y: list[str]) -> bool:
    """Whether two rows are the same row printed twice. Entries of a list ("10.23 Amendment Agreement, incorporated herein by reference",
    "10.24 Agreement with ...") share most of their letters, but not their numbers, nor every cell."""
    if not alike(x, y) or re.findall(r"\d", "".join(x)) != re.findall(r"\d", "".join(y)):
        return False
    one, two = ([text for text in row if plain(text)] for row in (x, y))
    return len(one) != len(two) or all(alike([a], [b]) or misread(a, b) for a, b in zip(one, two))


def misread(a: str, b: str) -> bool:
    """Whether two cells of four letters or more differ in one letter only, as a scan misreads it ("Paid In" read "Paid \u00ceN" on the
    next page): a short cell falls under SAME_HEAD with one letter wrong, but entries of a list differ in more."""
    one, two = plain(a), plain(b)
    if min(len(one), len(two)) < 4:
        return False
    same = sum(m.size for m in difflib.SequenceMatcher(None, one, two, autojunk=False).get_matching_blocks())
    return max(len(one), len(two)) - same <= 1


def longer(start: Block, last: Block, first: Block) -> list[Block] | None:
    """The table `start`, whose last piece is `last`, with the piece `first` of the next page: one table, or two when the heading
    row repeated on the next page stands in the middle of `start`. None when `first` is another table."""
    if not start.cells or not first.cells or first.caption and not CONTINUED.search(first.caption):
        return None
    if len(start.columns) != len(start.cells[0]) or len(first.columns) != len(first.cells[0]):
        return None
    a, sa, b, sb, columns = start.cells, start.spans, first.cells, first.spans, start.columns
    before = None
    again = next((r for r, row in enumerate(a) if r and alike(row, b[0]) and sum(bool(t.strip()) for t in b[0]) >= 3), None)
    if again is not None and not alike(a[0], b[0]) and all(r >= again or r + h <= again for (r, _), (h, _) in sa.items()):
        upper, su, cu = compact(a[:again], {k: v for k, v in sa.items() if k[0] < again}, columns)
        a, sa, columns = compact(a[again:], {(r - again, c): v for (r, c), v in sa.items() if r >= again}, columns)
        before = replace(start, cells=upper, spans=su, columns=cu)
        start = replace(start, cells=a, spans=sa, columns=columns, caption="", header=1)
    n, m = len(columns), len(first.columns)
    at = under(columns, first.columns) if m <= n else under(first.columns, columns)
    if at is None and m == n and not first.header and beside(columns, first.columns):
        at = list(range(n))
    if at is None:
        return None
    if m <= n:
        b, sb = widened(b, sb, at, n)
        sides = list(columns)
        for c, x in zip(at, first.columns):
            sides[c] = x or sides[c]
    else:
        a, sa = widened(a, sa, at, m)
        sides = first.columns
    heads = 0
    for x, y in zip(a[:3], b[:3]):
        if not repeated(x, y):
            break
        heads += 1
    if not heads and (one_cell(a[0]) and one_cell(b[0]) and not b[0][0].rstrip().endswith(":") or start.header and first.header and all(first.cells[0])
                      and not figures(first.cells[0])) or heads == len(b):
        return None
    whole = put_under(replace(start, cells=a, spans=sa, columns=sides), replace(first, cells=b, spans=sb), heads, last)
    return [before, whole] if before else [whole]


def cut_row(a: list[list[str]], sa: dict, b: list[list[str]], sb: dict) -> bool:
    """Whether the first row after a page break is the rest of the last row before it."""
    end, row = a[-1], b[0]
    filled = [c for c, text in enumerate(row) if text.strip()]
    if not filled or any(r + h >= len(a) for (r, _), (h, _) in sa.items()) or any(r == 0 for r, _ in sb):
        return False
    if all(row[c].lstrip("(\"'“‘")[:1].islower() for c in filled) and any(end[c] for c in filled):
        return True
    if end[0].strip() and not any(text.strip() for text in end[1:]) and not end[0].rstrip().endswith(":") and row[0].lstrip("(\"'“‘")[:1].islower():
        return True
    others = [r[0] for r in a[1:]] + [r[0] for r in b[1:]]
    return not row[0].strip() and len(others) >= 4 and all(text.strip() for text in others)


def letterheads(pages: list[list[Block]]) -> None:
    """Marks as running heads the blocks that stand at the top of most pages with the same words, however they are split into blocks."""
    low = max((b.box[3] for blocks in pages for b in blocks), default=0.0)
    tops = [[b for b in blocks if b.kind != "figure"][:HEAD_BLOCKS] for blocks in pages]
    tops = [[b for k, b in enumerate(top) if all(c.box[3] <= HEAD_EDGE * low and c.kind != "table" for c in top[:k + 1])] for top in tops]
    texts = [[COUNT.sub(" ", " ".join(b.text for b in top[:k + 1])) for k in range(len(top))] for top in tops]
    ends = [[max(b.box[3] for b in top[:k + 1]) for k in range(len(top))] for top in tops]
    same = lambda x, y: NUMBER.findall(x) == NUMBER.findall(y) and alike([x], [y])
    found = [0] * len(pages)
    for i, j in ((i, j) for i in range(len(pages)) for j in range(i + 1, min(len(pages), i + 3))):
        fits = [(t + u, t, u) for t, x in enumerate(texts[i]) for u, y in enumerate(texts[j])
                if len(plain(x)) >= HEAD_LETTERS and abs(ends[i][t] - ends[j][u]) <= HEAD_SHIFT * low and same(x, y)]
        if fits:
            _, t, u = max(fits)
            found[i], found[j] = max(found[i], t + 1), max(found[j], u + 1)
    if sum(n > 0 for n in found) < max(2, HEAD_PAGES * len(pages)):
        return
    for top, n in zip(tops, found):
        for b in top[:n]:
            b.kind = "head"
