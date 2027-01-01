"""What each line of a page is (heading, text, list item and so on) and which lines make one paragraph, from the lines' looks, words and
places and from what the page finder sees."""
from __future__ import annotations

import re
import zlib
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from samocr.pipeline import Line
from samocr.roles import NAMES

BUCKETS = 4096
WORDS = 3
REACH = 6
MOST_LINES = 600
LONG = 25
BULLET = re.compile(r"[•·▪◦●○■►▸‣⁃∙*–—-]\s*\S")
NUMBER = re.compile(r"\(?(?:\d{1,3}|[a-zA-Z]|[ivxIVX]{1,4})[.)]\s*\S")
SECTION = re.compile(r"(?:\d{1,2}(?:\.\d{1,2}){0,4}\.?|[A-Z]\.(?:\d{1,2}\.?)*|[IVX]{1,5}\.)\s+[A-Z]")
CAPTION = re.compile(r"(?i:figure|fig\.|table|chart|exhibit|diagram|map|photo|plate|graph|box|scheme)\s*[A-Z]?\d")
FOLIO = re.compile(r"(?i:page\s*)?(?:\d{1,4}|[ivxlc]{1,7})(?:\s*(?i:of|/)\s*\d{1,4})?")
LINK = re.compile(r"www\.|https?:|\.(?:com|org|gov|edu|net)\b|@\w")


def signed(x: np.ndarray, most: float = 8.0) -> np.ndarray:
    """Distances in text heights, near ones told apart better than far ones."""
    return np.sign(x) * np.log1p(np.minimum(np.abs(x), 50.0)) / np.log1p(most)


def body_height(boxes: np.ndarray, long: np.ndarray) -> float:
    tall = np.maximum(1.0, boxes[:, 3] - boxes[:, 1])
    return float(np.median(tall[long] if long.sum() >= 3 else tall))


def size_and_weight(boxes: np.ndarray, measured: np.ndarray, long: np.ndarray, body: float) -> tuple[np.ndarray, np.ndarray]:
    """How large and how bold each line is beside the page's running text, from its stroke width and x-height in pixels."""
    stroke, small = measured[:, 0], measured[:, 1]
    usual = long & (small > 0) if (long & (small > 0)).any() else small > 0
    tall = np.maximum(1.0, boxes[:, 3] - boxes[:, 1]) / body
    if not usual.any():
        return tall, np.ones(len(boxes))
    size = np.where(small > 0, small / np.median(small[usual]), tall)
    ref = float(np.median(stroke[usual] / size[usual]))
    return size, np.where(stroke > 0, stroke / size / ref, 1.0) if ref else np.ones(len(boxes))


def wording(text: str) -> list[float]:
    words, letters = text.split(), [c for c in text if c.isalpha()]
    n = max(1, len(text))
    capital = [w for w in words if w[:1].isupper()]
    last = text.rstrip()[-1:]
    return [np.log1p(len(words)) / 3, np.log1p(len(text)) / 5, len(letters) / n, sum(c.isdigit() for c in text) / n,
            sum(c.isupper() for c in letters) / max(1, len(letters)), len(capital) / max(1, len(words)),
            last == ".", last in ":", last in ",;", last in "-–—", last in "?!", last in ")]", text[:1].islower(), text[:1].isupper(), text[:1].isdigit(),
            bool(BULLET.match(text)), bool(NUMBER.match(text)), bool(SECTION.match(text)), bool(CAPTION.match(text)), bool(FOLIO.fullmatch(text.strip())),
            bool(LINK.search(text)), "=" in text, text.strip()[:1] in "☐☑", len(words) == 1]


def word_ids(text: str) -> list[int]:
    words = re.sub(r"\d", "0", text.lower()).split() or [""]
    return [zlib.crc32(w.encode()) % BUCKETS for w in (words[0], words[1] if len(words) > 1 else "", words[-1])]


def shared(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """The area that each box of `p` shares with each one of `q`."""
    return np.clip(np.minimum(p[:, None, 2], q[None, :, 2]) - np.maximum(p[:, None, 0], q[None, :, 0]), 0, None) \
        * np.clip(np.minimum(p[:, None, 3], q[None, :, 3]) - np.maximum(p[:, None, 1], q[None, :, 1]), 0, None)


def area(p: np.ndarray) -> np.ndarray:
    return np.maximum(1e-6, (p[:, 2] - p[:, 0]) * (p[:, 3] - p[:, 1]))


def alike(told: np.ndarray) -> np.ndarray:
    """How alike the blocks of each two lines are: what their boxes share of the room they take together."""
    both = shared(told, told)
    return both / np.maximum(1e-6, area(told)[:, None] + area(told)[None, :] - both)


def own_inputs(told: np.ndarray, boxes: np.ndarray, body: float) -> tuple[np.ndarray, np.ndarray]:
    """How each line stands in its own block, as the page finder tells that block's box (`told`: the box and how sure it is), and for each
    two lines how alike their blocks are and how much of the one lies in the block of the other."""
    x0, y0, x1, y1 = boxes.T
    l, t, r, b, sure = told.T
    looks = np.stack([signed((y0 - t) / body), signed((b - y1) / body), signed((x0 - l) / body), signed((r - x1) / body), sure], 1)
    held = shared(told, boxes) / area(boxes)[None, :]
    return looks, np.stack([alike(told), held, held.T], 2)


def inputs(lines: list[Line], shares: np.ndarray, measured: np.ndarray, height: int, width: int,
           told: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The features of each line, its word ids, and how each two lines stand to each other. `shares` holds what the page finder
    sees under each line, `measured` its stroke width and x-height, `told` the box of each line's own block (`roles.own_boxes`)."""
    n = len(lines)
    boxes = np.array([line.box for line in lines], np.float64)
    long = np.array([len(line.text) >= LONG for line in lines])
    body = body_height(boxes, long)
    size, weight = size_and_weight(boxes, measured, long, body)
    x0, y0, x1, y1 = boxes.T
    middle, tall = (y0 + y1) / 2, np.maximum(1.0, y1 - y0)
    shared = np.minimum(x1[:, None], x1) - np.maximum(x0[:, None], x0)
    over = shared > 0.1 * np.minimum((x1 - x0)[:, None], x1 - x0)
    gap = y0[None, :] - y1[:, None]
    beside = np.minimum(y1[:, None], y1) - np.maximum(y0[:, None], y0) > 0.5 * np.minimum(tall[:, None], tall)
    np.fill_diagonal(beside, False)
    below = over & ~beside & (middle[None, :] > middle[:, None])
    near = np.where(below, gap, np.inf)
    after, before = near.argmin(1), near.T.argmin(1)
    has_after, has_before = below.any(1), below.any(0)
    ends = np.array([line.text.rstrip()[-1:] in ".!?:" for line in lines])
    at = np.arange(n)

    def to(other: np.ndarray, there: np.ndarray, distance: np.ndarray) -> list[np.ndarray]:
        rows = [np.where(there, signed(distance / body), 1.5), there, np.where(there, signed((x0[other] - x0) / body), 0), np.where(there, signed((x1[other] - x1) / body), 0),
                np.where(there, np.log(size[other] / size), 0), np.where(there, np.log(np.maximum(weight[other], 0.1) / np.maximum(weight, 0.1)), 0), there & ends[other]]
        return [np.clip(v.astype(float), -3, 3) for v in rows]

    look = np.stack([x0 / width, x1 / width, y0 / height, y1 / height, (x0 + x1) / 2 / width, (x1 - x0) / width, np.clip(np.log(tall / body), -2, 2),
                     np.clip(np.log(np.maximum(size, 0.2)), -2, 2), np.clip(np.log(np.maximum(weight, 0.2)), -2, 2), measured[:, 1] > 0,
                     at / max(1, n - 1), np.minimum(beside.sum(1), 6) / 6, np.full(n, np.log1p(n) / 6), np.full(n, height / width - 1.3), np.full(n, body / height * 50),
                     (y0 <= y0.min() + body), (y1 >= y1.max() - body),
                     *to(before, has_before, y0 - y1[before]), *to(after, has_after, y0[after] - y1)], 1)
    text = np.array([wording(line.text) for line in lines], np.float64).reshape(n, -1)
    sure = np.array([[line.confidence] for line in lines])
    pair = np.stack([signed((x0[None, :] - x0[:, None]) / body), signed((x1[None, :] - x1[:, None]) / body), signed(gap / body), signed((middle[None, :] - middle[:, None]) / body),
                     over, beside, np.clip((at[None, :] - at[:, None]) / 8, -2, 2), np.abs(at[None, :] - at[:, None]) == 1,
                     np.clip(np.log(size[None, :] / size[:, None]), -1.5, 1.5), np.clip(np.log(np.maximum(weight, 0.1)[None, :] / np.maximum(weight, 0.1)[:, None]), -1.5, 1.5),
                     np.broadcast_to(ends[:, None], (n, n))], 2)
    if told is not None:
        more, two = own_inputs(told, boxes, body)
        sure, pair = np.concatenate([sure, more], 1), np.concatenate([pair, two], 2)
    return (np.concatenate([shares, look, text, sure], 1).astype(np.float32), np.array([word_ids(line.text) for line in lines], np.int64).reshape(n, WORDS),
            pair.astype(np.float32))


LOOKS = len(NAMES) + 17 + 14 + 24 + 1
PAIRS = 11
OWN = (5, 3)  # features more where the page finder tells each line's own block


class Layer(nn.Module):
    def __init__(self, d: int, heads: int, drop: float):
        super().__init__()
        self.heads = heads
        self.before, self.between = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ask, self.give = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.think = nn.Sequential(nn.Linear(d, 3 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(3 * d, d))
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        q, k, v = self.ask(self.before(x)).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        seen = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.drop(self.give(seen.transpose(1, 2).reshape(b, n, d)))
        return x + self.drop(self.think(self.between(x)))


class LineNet(nn.Module):
    def __init__(self, d: int = 128, layers: int = 3, heads: int = 4, text: int = 24, drop: float = 0.1, own: int = 0):
        super().__init__()
        self.config = {"d": d, "layers": layers, "heads": heads, "text": text} | ({"own": own} if own else {})
        self.own, self.pairs = own, PAIRS + own * OWN[1]
        self.words = nn.Embedding(BUCKETS, text)
        self.first = nn.Sequential(nn.Linear(LOOKS + own * OWN[0] + WORDS * text, d), nn.GELU(), nn.Linear(d, d))
        self.near = nn.Sequential(nn.Linear(self.pairs, 32), nn.GELU(), nn.Linear(32, heads * layers))
        self.layers = nn.ModuleList(Layer(d, heads, drop) for _ in range(layers))
        self.last = nn.LayerNorm(d)
        self.role = nn.Linear(d, len(NAMES))
        self.join = nn.Sequential(nn.Linear(2 * d + self.pairs, 64), nn.GELU(), nn.Linear(64, 1))

    def known(self, looks: torch.Tensor, ids: torch.Tensor, pair: torch.Tensor, held: torch.Tensor) -> torch.Tensor:
        """What the network knows about each line once it has seen all of them."""
        x = self.first(torch.cat([looks, self.words(ids).flatten(2)], 2))
        bias = self.near(pair).permute(0, 3, 1, 2).masked_fill(~held[:, None, None, :], -1e4)
        for k, layer in enumerate(self.layers):
            x = layer(x, bias[:, k * layer.heads:(k + 1) * layer.heads])
        return self.last(x)

    def forward(self, looks: torch.Tensor, ids: torch.Tensor, pair: torch.Tensor, held: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Role scores for each line, and for each line and each of the REACH lines read after it whether both are in one block."""
        n = looks.shape[1]
        x = self.known(looks, ids, pair, held)
        i = torch.arange(n, device=x.device)[:, None].expand(n, REACH)
        j = (i + torch.arange(1, REACH + 1, device=x.device)).clamp(max=n - 1)
        return self.role(x), self.join(torch.cat([x[:, i], x[:, j], pair[:, i, j]], 3))[..., 0]


class Nets(list):
    """Line networks, and beside them the networks that tell the order of the lines (`order_net`), where a file holds any."""
    order: list = []


def opened(parts: list[dict], kind: type[LineNet]) -> list[LineNet]:
    nets = []
    for part in parts:
        net = kind(**part["config"])
        net.load_state_dict({k: v.float() for k, v in part["state"].items()})
        nets.append(net.eval())
    return nets


def load(path: str | Path) -> Nets:
    from samocr.order_net import OrderNet

    ck = torch.load(path, map_location="cpu", weights_only=True)
    nets = Nets(opened(ck.get("nets", [ck]), LineNet))
    nets.order = opened(ck.get("order", []), OrderNet)
    return nets


def tell(nets: list[LineNet], lines: list[Line], shares: np.ndarray, measured: np.ndarray, height: int, width: int,
         told: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The chance of each role for each line, and of each of the REACH lines read after it being in the same block."""
    if not lines or len(lines) > MOST_LINES:
        return shares.copy(), np.full((len(lines), REACH), 0.5)
    looks, ids, pair = (torch.from_numpy(v)[None] for v in inputs(lines, shares, measured, height, width, told if nets[0].own else None))
    held = torch.ones(1, len(lines), dtype=torch.bool)
    with torch.no_grad():
        out = [net(looks, ids, pair, held) for net in nets]
    return sum(torch.softmax(r[0], 1).numpy() for r, _ in out) / len(out), sum(torch.sigmoid(j[0]).numpy() for _, j in out) / len(out)
