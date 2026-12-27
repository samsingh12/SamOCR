"""Tables, paragraphs and list items that go on over a page break, as one."""
from __future__ import annotations

import difflib
import re
from dataclasses import replace
from typing import TYPE_CHECKING

from samocr.pipeline import Line

if TYPE_CHECKING:
    from samocr.html import Block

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
LABEL_GAP = 1.2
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


def mended(pages: list[list[Block]], words: dict | None = None) -> tuple[list[list[Block]], set[int]]:
    """Each page's blocks, with what a page break cut in two whole on the page where it starts; and the numbers (from 0) of the
    pages whose text goes on from the page before."""
    out = [list(blocks) for blocks in pages]
    low = max((b.box[3] for blocks in pages for b in blocks if b.kind not in ("head", "foot")), default=0.0)
    on: set[int] = set()
    open_ = None
    for k, blocks in enumerate(out):
        flow = [b for b in blocks if b.kind not in ("head", "foot")]
        if not flow:
            open_ = None
            continue
        if open_ is not None:
            at, start, last, own, below = open_
            first, whole, gone = flow[0], None, []
            if start.kind == "table" and last.box[3] >= LOW * low:
                lead = (first, []) if first.kind == "table" else head_labels(flow)
                if lead is not None:
                    first, above = lead
                    made = longer(start, last, with_rows(first, above, True))
                    if made:
                        whole, gone = made[-1], above
                        out[at] = [x for b in out[at] if not any(b is y for y in below) for x in (made if b is own else [b])]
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
    return out, on


def label(b: Block) -> bool:
    """A line that names the rows of a table (one line of a few words, without figures, years aside, or a sentence's end), or a row of
    pieces side by side that the page's layout left out of its table."""
    text = b.text.strip()
    if b.kind == "row":
        return len(b.lines) > 1 and not b.note
    return (b.kind in ("p", "h") and len(b.lines) == 1 and not b.note and 0 < len(text.split()) <= LABEL_WORDS
            and not re.search(r"\d", YEAR.sub("", text)) and not re.search(r"[.!?]$", text))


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
        if not alike(x, y):
            break
        heads += 1
    if not heads and (one_cell(a[0]) and one_cell(b[0]) and not b[0][0].rstrip().endswith(":") or start.header and first.header and all(first.cells[0])
                      and not figures(first.cells[0])) or heads == len(b):
        return None
    b = b[heads:]
    sb = {(r - heads, c): s for (r, c), s in sb.items() if r >= heads}
    a = [list(row) for row in a]
    if cut_row(a, sa, b, sb):
        a[-1] = [joined([Line(x, last.box, 1.0), Line(y, first.box, 1.0)]) if x and y else x or y for x, y in zip(a[-1], b[0])]
        b, sb = b[1:], {(r - 1, c): s for (r, c), s in sb.items() if r >= 1}
    whole = replace(start, cells=a + b, spans={**sa, **{(r + len(a), c): s for (r, c), s in sb.items()}}, lines=start.lines + first.lines,
                    columns=sides, marks=start.marks + first.marks)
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
