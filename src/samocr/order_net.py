"""The order in which the lines of a page are read, as a small network tells it for each two lines: the page is cut along its white
space, again and again, so that as little as possible is read against what the network says."""
from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np
import torch
from torch import nn

from samocr.detector import Box
from samocr.line_net import MOST_LINES, LineNet, inputs
from samocr.order import LINK, overlap, split_fields
from samocr.pipeline import Line

WIDE = 48
SLACK = (0.3, 0.25)  # how far two parts may reach into each other: sideways in text heights, up and down in shares of a line's height
AGREED = 1e-3
TRIED, LOOKS_MOST = 20, 400
ONE_BLOCK, ROW_AFTER_ROW, WHOLE = 0.5, 10.0, 5.0
LINE_HIGH = 1.5  # a line is at most this many text heights high; for higher items the slack does not grow
FAR, TEXT_NEAR = 3.0, 2.0  # line heights: two texts so far apart on one line are read together when the text at most so far above or below runs across
FILLED = 0.75  # the lines of two columns fill more than this share of their width
CURRENCY = (r"(?:(?:Rp|Rs|RM|IDR|INR|MYR|SGD|THB|PHP|VND|KRW|JPY|CNY|RMB|TWD|HKD|USD|CAD|AUD|NZD|MXN|BRL|ZAR|EUR|GBP|CHF|SEK|NOK|DKK|PLN|CZK|HUF|RON|TRY|AED|SAR|ILS|kr|TL)"
            r"\.?|[A-Z]{0,2}[$€£¥₹₩₫₱฿])")
AMOUNT = re.compile(rf"(?!\(?\d+\)$)(?:[xX×@*] ?)?[-+(]{{0,2}} ?(?:{CURRENCY} ?)?[-+]?(?:\d{{1,3}}(?:[., ']\d{{3}})+|\d+|[.,]\d{{2,3}})(?:[.,]\d{{1,3}})?"
                    rf"(?: ?(?:%|{CURRENCY}|[A-Z]{{1,2}}|[xX])|[.,]?-)?\)?|\d+")  # a price, a sum, a share or a count; no "(12)", "1999)." or "40."
MONEY = re.compile(rf"{CURRENCY}|%|\d[., ']\d{{3}}(?!\d)|\d[.,]\d{{2}}(?!\d)")
AMOUNT_NEAR, AMOUNT_EDGE, AMOUNT_GAP = 3.0, 0.6, 1.5  # line heights: between amounts one below the other, between their ends, from the text to its amount
AMOUNT_FILL, AMOUNT_OTHERS, AMOUNT_LONE = 0.8, 0.5, 2.0  # how much of the way to the amount the text fills; other lines under the amounts and the texts, for each amount
AMOUNT_LEVEL = 0.45  # the middles of a text and its amount are at most so many line heights apart
AMOUNT_WORDS = 6  # items of a receipt have no more words; a longer text is one only where the lines above and below have their amounts too
COUNT_SIGNS = 4  # a number of at most so many signs before a text tells how many of it there are
ASIDE, AT_THE_ENDS = 0.5, 20.0  # a page header or footer is one from this chance on, and is read before or after the rest so surely


class OrderNet(LineNet):
    """The line network's body, with a head that tells for each two lines which one is read first."""

    def __init__(self, d: int = 128, layers: int = 3, heads: int = 4, text: int = 24, drop: float = 0.1, own: int = 0):
        super().__init__(d, layers, heads, text, drop, own)
        del self.role, self.join
        self.sides = nn.Linear(d, 2 * WIDE)
        self.place = nn.Sequential(nn.Linear(self.pairs, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, looks: torch.Tensor, ids: torch.Tensor, pair: torch.Tensor, held: torch.Tensor) -> torch.Tensor:
        """For each two lines how strongly the first one is read before the second one."""
        one, other = self.sides(self.known(looks, ids, pair, held)).chunk(2, -1)
        ahead = one @ other.transpose(1, 2) / WIDE ** 0.5 + self.place(pair)[..., 0]
        return ahead - ahead.transpose(1, 2)


def tell(nets: list[OrderNet], lines: list[Line], shares: np.ndarray, measured: np.ndarray, height: int, width: int,
         told: np.ndarray | None = None) -> np.ndarray | None:
    """How strongly each line is read before each other one; None on a page with too many lines."""
    if len(lines) < 2 or len(lines) > MOST_LINES:
        return None
    looks, ids, pair = (torch.from_numpy(v)[None] for v in inputs(lines, shares, measured, height, width, told if nets[0].own else None))
    held = torch.ones(1, len(lines), dtype=torch.bool)
    with torch.no_grad():
        return sum(net(looks, ids, pair, held)[0].numpy() for net in nets) / len(nets)


def cuts(idx: np.ndarray, spans: np.ndarray, against: np.ndarray) -> list[tuple[float, np.ndarray, np.ndarray]]:
    """All straight cuts through the white space of some items: what speaks against each, the part read first and the other one."""
    out = []
    for axis in (0, 1):
        near, far = spans[idx, axis], spans[idx, axis + 2]
        order = np.argsort(near, kind="stable")
        at = np.nonzero(np.maximum.accumulate(far[order])[:-1] <= near[order][1:])[0] + 1
        if not len(at):
            continue
        held = idx[order]
        total = against[np.ix_(held, held)].cumsum(0).cumsum(1)
        for k in at:
            both = total[k - 1, k - 1]
            out.append((float(total[k - 1, -1] - both), held[:k], held[k:]))
            if axis == 0:
                out.append((float(total[-1, k - 1] - both), held[k:], held[:k]))
    return out


def cut_order(ahead: np.ndarray, boxes: list[Box], high: float, bound: np.ndarray | None = None) -> list[int]:
    """The items in the order of the cuts with the least said against them; what no cut divides is read by the most votes.
    `bound`: how surely each two items stand in one block, which a cut should leave whole as long as there is something beside it."""
    plain = np.maximum(0.0, -ahead)
    against = plain if bound is None else plain + WHOLE * bound
    x0, y0, x1, y1 = np.array(boxes, np.float64).T
    side, up = np.minimum(SLACK[0] * high, 0.45 * (x1 - x0)), SLACK[1] * np.minimum(y1 - y0, LINE_HIGH * high)
    spans = np.stack([x0 + side, y0 + up, x1 - side, y1 - up], 1)
    done: dict[bytes, tuple[float, list[int]]] = {}

    def by_votes(idx: np.ndarray) -> tuple[float, list[int]]:
        votes = (ahead[np.ix_(idx, idx)] > 0).sum(1)
        order = idx[np.lexsort((spans[idx, 0], spans[idx, 1], -votes))]
        return float(np.triu(against[np.ix_(order, order)], 1).sum()), order.tolist()

    def best(idx: np.ndarray) -> tuple[float, list[int]]:
        if len(idx) < 2:
            return 0.0, idx.tolist()
        idx = np.sort(idx)
        key = idx.tobytes()
        if key not in done:
            one_block = bound is not None and (bound[np.ix_(idx, idx)] > 0).all()
            found = sorted(cuts(idx, spans, plain if one_block else against), key=lambda c: c[0])
            most = None if found else by_votes(idx)
            for cost, first, then in found[:1] if found and found[0][0] <= AGREED or len(done) > LOOKS_MOST else found[:TRIED]:
                if most is not None and cost >= most[0]:
                    break
                (a, one), (b, other) = best(first), best(then)
                if most is None or cost + a + b < most[0]:
                    most = cost + a + b, one + other
            done[key] = most
        return done[key]

    return best(np.arange(len(boxes)))[1]


def by_blocks(ahead: np.ndarray, boxes: list[Box], blocks: np.ndarray) -> np.ndarray:
    """What the network says for each two lines, told by all lines of their two blocks together; inside a block row follows row.
    `blocks`: how alike the blocks of each two lines are (`line_net.alike`)."""
    same = np.where(blocks >= ONE_BLOCK, blocks, 0.0)
    np.fill_diagonal(same, 1.0)
    share = same / same.sum(1, keepdims=True)
    x0, y0, x1, y1 = np.array(boxes, np.float64).T
    level = np.minimum(y1[:, None], y1) - np.maximum(y0[:, None], y0) > 0.5 * np.minimum((y1 - y0)[:, None], y1 - y0)
    rows = np.where(level, np.sign(x0[None, :] - x0[:, None]), np.sign((y0 + y1)[None, :] - (y0 + y1)[:, None]))
    return share @ ahead @ share.T + ROW_AFTER_ROW * same * (rows - rows.T) / 2


def ends(header: np.ndarray, footer: np.ndarray) -> np.ndarray:
    """Which lines belong to the page and not to its text: -1 for a page header, which is read first, 1 for a footer, which is read last."""
    return (footer >= ASIDE).astype(np.float64) - (header >= ASIDE)


def far_pairs(boxes: list[Box], texts: list[str], free: list[int]) -> list[list[int]]:
    """Two texts on one height, the right one ending where the text above or below ends, which runs across the wide gap between them: a name and
    its address, a label and its value. They are read together, though they look like the lines of two columns."""
    if len(free) < 3:
        return []
    x0, y0, x1, y1 = np.array([boxes[i] for i in free], np.float64).T
    high = y1 - y0
    least = np.minimum(high[:, None], high)
    apart = np.maximum(y0[:, None], y0) - np.minimum(y1[:, None], y1)  # white space between two lines, one above the other; below 0 on one height
    level = -apart >= LINK * least
    beside = x0[None, :] - x1[:, None]  # [i, j]: the gap from line i to line j on its right
    right = np.where(level & (beside >= -0.5 * least), beside, np.inf)
    np.fill_diagonal(right, np.inf)
    after, before = right.argmin(1), right.argmin(0)
    near = lambda a, b: -0.5 * least[a, b] <= apart[a, b] <= TEXT_NEAR * least[a, b]
    ends_with = lambda a, b: abs(x1[a] - x1[b]) <= 0.6 * least[a, b]
    every = {int(after[i]): i for i in range(len(free)) if np.isfinite(right[i, after[i]]) and before[after[i]] == i and right[i, after[i]] >= least[i, after[i]]}
    group = {j: j for j in every}  # right texts one below the other that end at one edge, their partners beginning at one edge too
    for j in sorted(every, key=lambda j: y0[j]):
        for k in every:
            if k != j and near(j, k) and ends_with(j, k) and abs(x0[every[j]] - x0[every[k]]) <= TEXT_NEAR * least[j, k]:
                old, new = group[k], group[j]
                group = {m: new if g == old else g for m, g in group.items()}
    ragged = set()
    for g in set(group.values()):
        starts = np.array([at for _, at in {texts[free[j]]: x0[j] for j in every if group[j] == g}.items()])
        if np.ptp(starts) >= 4 * high[g] and (np.abs(starts[:, None] - starts) <= 0.5 * high[g]).mean(1).max() <= 0.7:
            ragged |= {j for j in every if group[j] == g}
    open_ = {j for j, i in every.items() if right[i, j] >= FAR * least[i, j] and x1[i] - x0[i] + x1[j] - x0[j] <= FILLED * (x1[j] - x0[i])}
    pairs = [(i, j) for j, i in every.items() if j in open_ or j in ragged]  # and not the lines of two columns, which fill them and begin at one edge
    partners = {j for _, j in pairs}
    held: dict[int, int] = {}
    text: dict[int, np.ndarray] = {}  # which lines run across the white space of a pair
    for i, j in pairs:
        gap = x0[j] - x1[i]
        text[j] = (x0 <= x1[i] + 0.1 * gap) & (x1 >= x0[j] - 0.1 * gap)
        below = (apart[j] <= 0.8 * least[j]) & (apart[j] >= -0.5 * least[j]) & (np.minimum(x1, x1[j]) > np.maximum(x0, x0[j])) & ~text[j]
        if not any(k not in partners and k != j for k in np.nonzero(below)[0]):  # else it goes on there, as the lines of a column do
            held[j] = i
    good = {j for j in held if j in open_ and any(k not in held and near(j, k) and ends_with(k, j) for k in np.nonzero(text[j])[0])}
    more = True
    while more:
        more = False
        for j, i in held.items():
            if j not in good and any(near(j, k) and ends_with(j, k) and abs(x0[held[k]] - x0[i]) <= TEXT_NEAR * least[i, held[k]] for k in good):
                good.add(j)
                more = True
    both = {i for i, j in pairs if j in good} & good
    return [[free[i], free[j]] for i, j in pairs if j in good and i not in both and j not in both]


def amount_rows(boxes: list[Box], texts: list[str], free: list[int], read: list[int] | None = None) -> list[list[int]]:
    """Rows that end in an amount, as on a receipt or a bill: two or more amounts one below the other that end or begin at one edge, each with a text to
    its left on one height, and with the count before that text. They are read row by row, though texts and amounts look like two columns.
    `read`: the row in which each line was read, which holds on crooked photos too."""
    if len(free) < 4:
        return []
    x0, y0, x1, y1 = np.array([boxes[i] for i in free], np.float64).T
    high, middle = y1 - y0, (y0 + y1) / 2
    least = np.minimum(high[:, None], high)
    apart = np.maximum(y0[:, None], y0) - np.minimum(y1[:, None], y1)
    beside = x0[None, :] - x1[:, None]  # [i, j]: the gap from line i to line j on its right
    level = np.abs(middle[:, None] - middle) <= AMOUNT_LEVEL * least  # rows of a receipt stand so close that their boxes reach into each other
    if read is not None:
        row = np.array([read[i] for i in free])
        as_read = (row[:, None] == row) & (-apart > 0)
        several = as_read.sum(1) > 1  # a line that was read in a row with others belongs to that row and no other
        level = np.where(several[:, None] | several, as_read, level)
    right = np.where(level & (beside >= -0.5 * least), beside, np.inf)
    np.fill_diagonal(right, np.inf)
    after, before = right.argmin(1), right.argmin(0)
    said = [texts[i].strip() for i in free]
    number = [bool(AMOUNT.fullmatch(text)) for text in said]
    left = {j: int(before[j]) for j in range(len(free)) if np.isfinite(right[before[j], j]) and after[before[j]] == j}
    last = [j for j in sorted(left, key=lambda j: y0[j]) if number[j] and not np.isfinite(right[j]).any()]
    one_edge = lambda a, b: min(abs(x1[a] - x1[b]), abs(x0[a] - x0[b])) <= AMOUNT_EDGE * least[a, b]
    group = {j: j for j in last}
    for a in last:
        for b in last:
            if group[a] != group[b] and apart[a, b] <= AMOUNT_NEAR * least[a, b] and one_edge(a, b):
                old, new = group[b], group[a]
                group = {j: new if g == old else g for j, g in group.items()}

    def whole(j: int) -> tuple[list[int], int]:
        """The row of an amount, and the text it belongs to: past other numbers to the left up to a text, and on over the pieces close to it."""
        row = [j]
        while number[row[0]] and row[0] in left:
            row.insert(0, left[row[0]])
        text = row[0]
        while not number[text] and row[0] in left:
            piece = left[row[0]]
            if beside[piece, row[0]] > AMOUNT_GAP * least[piece, row[0]] and not (number[piece] and len(said[piece]) <= COUNT_SIGNS):
                break
            row.insert(0, piece)
        return row, text

    out: list[list[int]] = []
    for g in dict.fromkeys(group.values()):
        amounts = [j for j in last if group[j] == g]
        if len(amounts) < 2 or len(amounts) == 2 and not any(MONEY.search(said[j]) for j in amounts):
            continue  # two bare numbers are page numbers of a contents list or parts of a formula
        rows, heads = zip(*map(whole, amounts))
        rows, heads = list(rows), list(heads)
        mine = np.zeros(len(free), bool)
        mine[[k for row in rows for k in row]] = True

        def runs_on(row: list[int], j: int) -> bool:
            """Whether a row begins with a line of a paragraph that happens to stand beside the numbers of a table or a drawing."""
            if sum(len(said[k].split()) for k in row if not number[k]) <= AMOUNT_WORDS:
                return False
            wide = x1[j] - x0[j]
            return bool((~mine & (np.abs(x0 - x0[j]) <= AMOUNT_EDGE * high[j]) & (x1 - x0 >= 0.5 * wide) & (apart[j] <= high[j])).any())

        kept = [k for k, (row, j) in enumerate(zip(rows, heads)) if not runs_on(row, j)]
        if len(kept) < 2:
            continue
        rows, heads, amounts = [rows[k] for k in kept], [heads[k] for k in kept], [amounts[k] for k in kept]
        beyond = (middle >= y0[amounts].min()) & (middle <= y1[amounts].max()) & ~mine
        under = lambda m: beyond & (np.minimum(x1, x1[m].max()) - np.maximum(x0, x0[m].min()) > 0.5 * (x1 - x0))
        others = under(amounts)
        named = sum(not number[j] for j in heads)
        fills = np.median((x1[heads] - x0[heads]) / np.maximum(1.0, x0[amounts] - x0[heads]))
        gaps = np.median([beside[row[-2], row[-1]] / least[row[-2], row[-1]] for row in rows])
        if 2 * named >= len(amounts) and others.sum() <= AMOUNT_OTHERS * len(amounts) and (under(heads) & ~others).sum() <= AMOUNT_LONE * len(amounts) and fills <= AMOUNT_FILL and gaps >= AMOUNT_GAP:
            out += [[free[k] for k in row] for row in rows]
    return out


def told_order(ahead: np.ndarray, boxes: list[Box], texts: list[str], units: list[Box], high: float, blocks: np.ndarray | None = None,
               place: np.ndarray | None = None, pictures: Sequence[Box] = (), rules: Sequence[Box] = (), read: list[int] | None = None) -> list[list[int]]:
    """The lines of a page as rows in reading order; the lines inside each of `units` (tables, frames) and `pictures` stay together, no cut runs
    through a picture or a drawn line (`rules`), and page headers and footers (`place`, see `ends`) stand at the page's ends."""
    if blocks is not None:
        ahead = by_blocks(ahead, boxes, blocks)
    if place is not None:
        ahead = ahead + AT_THE_ENDS * (place[None, :] - place[:, None])
    middle = lambda b: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    free, held = set(range(len(boxes))), []
    drawn: list[tuple[list[int], Box]] = []
    for k, unit in enumerate([*units, *pictures]):
        inside = [i for i in sorted(free) if unit[0] <= middle(boxes[i])[0] <= unit[2] and unit[1] <= middle(boxes[i])[1] <= unit[3]]
        if k >= len(units):
            free -= set(inside)
            drawn.append((inside, unit))
        elif len(inside) > 1:
            free -= set(inside)
            held.append(inside)
    paired = amount_rows(boxes, texts, sorted(free), read)
    free -= {i for row in paired for i in row}
    paired += far_pairs(boxes, texts, sorted(free)) if FAR else []
    free -= {i for pair in paired for i in pair}
    items = held + paired + [[i] for i in sorted(free)]
    around = [(min(boxes[i][0] for i in m), min(boxes[i][1] for i in m), max(boxes[i][2] for i in m), max(boxes[i][3] for i in m)) for m in items]
    items, around = items + [m for m, _ in drawn] + [[] for _ in rules], around + [box for _, box in drawn] + [*rules]
    member = np.zeros((len(items), len(boxes)), np.float64)
    for k, m in enumerate(items):
        member[k, m] = 1.0
    bound = member @ np.where(blocks >= ONE_BLOCK, blocks, 0.0) @ member.T if blocks is not None and WHOLE else None
    order = [items[k] for k in cut_order(member @ ahead @ member.T, around, high, bound) if items[k]] if len(items) > 1 else items
    order = [part for item in order for part in ([[i] for i in item] if item in paired else [item])]
    out: list[list[int]] = []
    for whole, run in runs(order):
        if whole:
            run = [[i] for part in inner_order(ahead, boxes, texts, run[0], high, read) for i in part]
        out += split_fields(in_rows([m[0] for m in run], boxes), boxes, texts)
    return out


def inner_order(ahead: np.ndarray, boxes: list[Box], texts: list[str], inner: list[int], high: float, read: list[int] | None = None) -> list[list[int]]:
    """The lines of one unit in reading order, the rows that end in an amount in one piece."""
    parts = amount_rows(boxes, texts, inner, read)
    parts += [[i] for i in inner if not any(i in row for row in parts)]
    member = np.zeros((len(parts), len(boxes)), np.float64)
    for k, part in enumerate(parts):
        member[k, part] = 1.0
    around = [(min(boxes[i][0] for i in m), min(boxes[i][1] for i in m), max(boxes[i][2] for i in m), max(boxes[i][3] for i in m)) for m in parts]
    return [parts[k] for k in cut_order(member @ ahead @ member.T, around, high)]


def runs(order: list[list[int]]) -> list[tuple[bool, list[list[int]]]]:
    """Whole units one by one, the single lines between them together."""
    out: list[tuple[bool, list[list[int]]]] = []
    for item in order:
        if len(item) > 1:
            out.append((True, [item]))
        elif out and not out[-1][0]:
            out[-1][1].append(item)
        else:
            out.append((False, [item]))
    return out


def in_rows(order: list[int], boxes: list[Box]) -> list[list[int]]:
    """Lines read one after the other that stand on one height, the next one to the right, as one row."""
    out: list[list[int]] = []
    for i in order:
        last = boxes[out[-1][-1]] if out else None
        if last is not None and overlap(boxes[i], last) >= LINK and boxes[i][0] >= last[2] - 0.5 * min(boxes[i][3] - boxes[i][1], last[3] - last[1]):
            out[-1].append(i)
        else:
            out.append([i])
    return out
