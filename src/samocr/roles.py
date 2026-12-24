from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from samocr.detector import Box

H, W = 256, 192
NAMES = ("none", "caption", "footnote", "formula", "list", "footer", "header", "picture", "heading", "table", "text", "title")


def _block(a: int, b: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
                         nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))


class RoleNet(nn.Module):
    def __init__(self, widths: tuple[int, ...] = (24, 48, 64, 96, 128), classes: int = len(NAMES), layers: int = 2, stride: int = 2):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(layers, widths[0], 3, stride=stride, padding=1, bias=False),
                                  nn.BatchNorm2d(widths[0]), nn.ReLU(inplace=True))
        self.down = nn.ModuleList(_block(widths[max(0, i - 1)], b) for i, b in enumerate(widths))
        self.up = nn.ModuleList(_block(widths[i + 1] + widths[i], widths[i]) for i in range(len(widths) - 1))
        self.out = nn.Conv2d(widths[0], classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        skips = []
        for i, d in enumerate(self.down):
            x = d(F.max_pool2d(x, 2) if i else x)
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
            net = RoleNet(tuple(part["widths"]), stride=part.get("stride", 2))
            net.load_state_dict(part["state"])
            self.nets.append(net.eval())

    def page(self, gray: np.ndarray, boxes: list[Box]) -> np.ndarray:
        h, w = gray.shape
        x = np.zeros((2, H, W), np.float32)
        x[0] = (255 - np.asarray(Image.fromarray(gray).resize((W, H), Image.BILINEAR), np.float32)) / 255
        for x0, y0, x1, y1 in boxes:
            r0, r1 = int(y0 * H / h), int(np.ceil(y1 * H / h))
            c0, c1 = int(x0 * W / w), int(np.ceil(x1 * W / w))
            r0, c0 = min(max(0, r0), H - 1), min(max(0, c0), W - 1)
            x[1, r0:max(r0 + 1, min(H, r1)), c0:max(c0 + 1, min(W, c1))] = 1
        with torch.no_grad():
            maps = [torch.softmax(net(torch.from_numpy(x)[None]), 1)[0].numpy() for net in self.nets]
        size = max(m.shape[1] for m in maps)
        return sum(m.repeat(size // m.shape[1], 1).repeat(size // m.shape[1], 2) for m in maps) / len(maps)


def joined(paths: list[str | Path], out: str | Path) -> None:
    """One finder file holding several, whose answers are averaged."""
    parts = [torch.load(p, map_location="cpu", weights_only=True) for p in paths]
    torch.save({"nets": [{k: v for k, v in part.items() if k in ("widths", "stride", "state")} for part in parts]}, out)


def share(chances: np.ndarray | None, box: Box, height: int, width: int, *names: str) -> float:
    """The mean chance of the named roles under a box of an height by width page."""
    if chances is None:
        return 0.0
    _, gh, gw = chances.shape
    r0, r1 = int(box[1] * gh / height), int(np.ceil(box[3] * gh / height))
    c0, c1 = int(box[0] * gw / width), int(np.ceil(box[2] * gw / width))
    r0, c0 = min(max(0, r0), gh - 1), min(max(0, c0), gw - 1)
    part = chances[:, r0:max(r0 + 1, min(gh, r1)), c0:max(c0 + 1, min(gw, c1))]
    return float(sum(part[NAMES.index(n)].mean() for n in names))
