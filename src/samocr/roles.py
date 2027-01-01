from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from samocr.detector import Box
from samocr.ready import ready

H, W = 256, 192
OWN_STEP = 4
OWN_SAME = 0.6
OWN_POINTS = 8
MOST_POINTS = 2500  # of a page that are asked for their own block
NAMES = ("none", "caption", "footnote", "formula", "list", "footer", "header", "picture", "heading", "table", "text", "title")


def _block(a: int, b: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
                         nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))


class RoleNet(nn.Module):
    def __init__(self, widths: tuple[int, ...] = (24, 48, 64, 96, 128), classes: int = len(NAMES), layers: int = 2, stride: int = 2, attend: int = 0):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(layers, widths[0], 3, stride=stride, padding=1, bias=False),
                                  nn.BatchNorm2d(widths[0]), nn.ReLU(inplace=True))
        self.down = nn.ModuleList(_block(widths[max(0, i - 1)], b) for i, b in enumerate(widths))
        self.up = nn.ModuleList(_block(widths[i + 1] + widths[i], widths[i]) for i in range(len(widths) - 1))
        self.out = nn.Conv2d(widths[0], classes, 1)
        self.attend = attend
        if attend:
            d = widths[-2]
            self.place = nn.Parameter(torch.zeros(1, d, 16, 12))
            self.wide = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 8, 2 * d, 0.0, batch_first=True, norm_first=True), attend, enable_nested_tensor=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        skips = []
        for i, d in enumerate(self.down):
            x = d(F.max_pool2d(x, 2) if i else x)
            if self.attend and i == len(self.down) - 2:
                seen = x + F.interpolate(self.place, size=x.shape[-2:], mode="bilinear", align_corners=False)
                x = x + self.wide(seen.flatten(2).transpose(1, 2)).transpose(1, 2).reshape(x.shape)
            skips.append(x)
        for i in reversed(range(len(self.up))):
            x = F.interpolate(x, size=skips[i].shape[-2:], mode="nearest")
            x = self.up[i](torch.cat([x, skips[i]], 1))
        return self.out(x)


class Roles:
    """What each part of a page picture is: caption, footnote, formula, list, footer, header, picture, heading, table, text or title."""

    def __init__(self, path: str | Path):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        self.nets = []
        for part in ck.get("nets", [ck]):
            net = RoleNet(tuple(part["widths"]), len(NAMES) + 4 * part.get("edges", 0), stride=part.get("stride", 2), attend=part.get("attend", 0))
            net.load_state_dict(part["state"])
            net.size = tuple(part.get("size", (H, W)))
            self.nets.append(ready(net))

    def page(self, gray: np.ndarray, boxes: list[Box]) -> np.ndarray:
        return self.look(gray, boxes)[0]

    def look(self, gray: np.ndarray, boxes: list[Box]) -> tuple[np.ndarray, np.ndarray | None]:
        """The chance of each role at each point of the page, and how far the left, top, right and bottom edges of a point's own table
        are (in shares of the page), then those of its own block of any kind (a paragraph, a heading, a picture), where the finder tells them."""
        seen = {size: picture(gray, boxes, *size) for size in {net.size for net in self.nets}}
        with torch.no_grad():
            maps = [net(seen[net.size])[0] for net in self.nets]
        roles = [torch.softmax(m[:len(NAMES)], 0).numpy() for m in maps]
        size = max(m.shape[1] for m in roles)
        edges = [F.softplus(m[len(NAMES):]).numpy() / 4 for m in maps if len(m) > len(NAMES)]
        return sum(m.repeat(size // m.shape[1], 1).repeat(size // m.shape[1], 2) for m in roles) / len(roles), sum(edges) / len(edges) if edges else None


def picture(gray: np.ndarray, boxes: list[Box], rows: int, cols: int) -> torch.Tensor:
    """What a finder sees: the page's ink and where its words are."""
    h, w = gray.shape
    x = np.zeros((2, rows, cols), np.float32)
    x[0] = (255 - np.asarray(Image.fromarray(gray).resize((cols, rows), Image.BILINEAR), np.float32)) / 255
    for x0, y0, x1, y1 in boxes:
        r0, r1 = int(y0 * rows / h), int(np.ceil(y1 * rows / h))
        c0, c1 = int(x0 * cols / w), int(np.ceil(x1 * cols / w))
        r0, c0 = min(max(0, r0), rows - 1), min(max(0, c0), cols - 1)
        x[1, r0:max(r0 + 1, min(rows, r1)), c0:max(c0 + 1, min(cols, c1))] = 1
    return torch.from_numpy(x)[None]


def own_tables(table: np.ndarray, edges: np.ndarray, least: float) -> list[Box]:
    """The tables of a page, in shares of the page, from the edges that each point of a table gives for its own table: points that
    give much the same box belong together."""
    rows, cols = table.shape
    ys, xs = (v.ravel() for v in np.mgrid[OWN_STEP // 2:rows:OWN_STEP, OWN_STEP // 2:cols:OWN_STEP])
    on = table[ys, xs] >= least
    ys, xs = ys[on], xs[on]
    x, y = (xs + 0.5) / cols, (ys + 0.5) / rows
    left, up, right, down = edges[:, ys, xs]
    box = np.stack([x - left, y - up, x + right, y + down], 1)
    size = (box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1])
    shared = np.clip(np.minimum(box[:, None, 2], box[None, :, 2]) - np.maximum(box[:, None, 0], box[None, :, 0]), 0, None) \
        * np.clip(np.minimum(box[:, None, 3], box[None, :, 3]) - np.maximum(box[:, None, 1], box[None, :, 1]), 0, None)
    same = shared >= OWN_SAME * (size[:, None] + size[None, :] - shared)
    free, out = np.ones(len(x), bool), []
    while free.any():
        votes = np.where(free, same[:, free].sum(1), 0)
        k = int(votes.argmax())
        if votes[k] < OWN_POINTS:
            break
        group = free & same[k]
        x0, y0, x1, y1 = (float(v) for v in np.median(box[group], 0))
        out.append((x0, y0, x1, y1))
        free &= ~group & ~((x > x0) & (x < x1) & (y > y0) & (y < y1))
    return out


def own_blocks(chance: np.ndarray, edges: np.ndarray, least: float) -> list[tuple[Box, float, float]]:
    """The blocks of one role on a page, in shares of the page: the boxes that points with at least this chance of the role give for their
    own block; for each how sure its points are, and how much of the box they fill."""
    rows, cols = chance.shape
    ys, xs = (v.ravel() for v in np.mgrid[1:rows:2, 1:cols:2])
    on = np.flatnonzero(chance[ys, xs] >= least)
    if not len(on):
        return []
    thin = max(1.0, len(on) / MOST_POINTS)
    on = on[np.linspace(0, len(on) - 1, int(len(on) / thin)).astype(int)]
    ys, xs = ys[on], xs[on]
    sure, x, y = chance[ys, xs], (xs + 0.5) / cols, (ys + 0.5) / rows
    left, up, right, down = edges[:, ys, xs]
    box = np.stack([x - left, y - up, x + right, y + down], 1)
    size = (box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1])
    shared = np.clip(np.minimum(box[:, None, 2], box[None, :, 2]) - np.maximum(box[:, None, 0], box[None, :, 0]), 0, None) \
        * np.clip(np.minimum(box[:, None, 3], box[None, :, 3]) - np.maximum(box[:, None, 1], box[None, :, 1]), 0, None)
    same = shared >= OWN_SAME * (size[:, None] + size[None, :] - shared)
    free, out = np.ones(len(x), bool), []
    while free.any():
        votes = np.where(free, (same[:, free] * sure[free]).sum(1), 0)
        group = free & same[int(votes.argmax())]
        x0, y0, x1, y1 = (float(v) for v in np.median(box[group], 0))
        points = max(1.0, (x1 - x0) * (y1 - y0) * rows * cols / 4 / thin)
        out.append(((x0, y0, x1, y1), float(sure[group].mean()), float(sure[group].sum() / points)))
        free &= ~group & ~((x > x0) & (x < x1) & (y > y0) & (y < y1))
    return out


def own_boxes(edges: np.ndarray, boxes: np.ndarray, height: int, width: int) -> np.ndarray:
    """For each box of a line on an height by width page: the box of the block it belongs to, as the points under the line tell it, in
    pixels, and how nearly they agree (1: all tell the same)."""
    _, gh, gw = edges.shape
    out = np.zeros((len(boxes), 5))
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        r0, r1 = int(y0 * gh / height), int(np.ceil(y1 * gh / height))
        c0, c1 = int(x0 * gw / width), int(np.ceil(x1 * gw / width))
        r0, c0 = min(max(0, r0), gh - 1), min(max(0, c0), gw - 1)
        ys, xs = (v.ravel() for v in np.mgrid[r0:max(r0 + 1, min(gh, r1)), c0:max(c0 + 1, min(gw, c1))])
        left, up, right, down = edges[:, ys, xs]
        x, y = (xs + 0.5) / gw, (ys + 0.5) / gh
        told = np.stack([x - left, y - up, x + right, y + down], 1)
        box = np.median(told, 0)
        both = np.clip(np.minimum(told[:, 2:], box[2:]) - np.maximum(told[:, :2], box[:2]), 0, None).prod(1)
        area = (told[:, 2:] - told[:, :2]).prod(1) + (box[2:] - box[:2]).prod() - both
        out[i] = *(box * (width, height, width, height)), float((both / np.maximum(area, 1e-9)).mean())
    return out


def joined(paths: list[str | Path], out: str | Path) -> None:
    """One finder file holding several, whose answers are averaged."""
    parts = [torch.load(p, map_location="cpu", weights_only=True) for p in paths]
    torch.save({"nets": [{k: v for k, v in part.items() if k in ("widths", "stride", "size", "edges", "attend", "state")} for part in parts]}, out)


def shares(chances: np.ndarray, box: Box, height: int, width: int) -> np.ndarray:
    """The mean chance of each role under a box of an height by width page."""
    _, gh, gw = chances.shape
    r0, r1 = int(box[1] * gh / height), int(np.ceil(box[3] * gh / height))
    c0, c1 = int(box[0] * gw / width), int(np.ceil(box[2] * gw / width))
    r0, c0 = min(max(0, r0), gh - 1), min(max(0, c0), gw - 1)
    return chances[:, r0:max(r0 + 1, min(gh, r1)), c0:max(c0 + 1, min(gw, c1))].mean((1, 2))


def share(chances: np.ndarray | None, box: Box, height: int, width: int, *names: str) -> float:
    """The mean chance of the named roles under a box of an height by width page."""
    if chances is None:
        return 0.0
    under = shares(chances, box, height, width)
    return float(sum(under[NAMES.index(n)] for n in names))
