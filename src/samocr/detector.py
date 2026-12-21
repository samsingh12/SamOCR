from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

TRAIN_SCALE = 2.0
CORE = 0.4
INSET = 0.25
THRESHOLD = 0.5
MIN_AREA = 3
STRIDE = 4

Box = tuple[float, float, float, float]


def separable(cin: int, cout: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False),
        nn.BatchNorm2d(cin),
        nn.GELU(),
        nn.Conv2d(cin, cout, 1, bias=False),
        nn.BatchNorm2d(cout),
    )


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.branch = nn.Sequential(separable(channels, channels), nn.GELU(), separable(channels, channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x + self.branch(x))


class LineDetector(nn.Module):
    def __init__(self, width: int = 32, depth: int = 2, first_depth: int | None = None, head_width: int | None = None):
        super().__init__()
        first_depth = depth if first_depth is None else first_depth
        head_width = width if head_width is None else head_width
        self.config = {"width": width, "depth": depth, "first_depth": first_depth, "head_width": head_width}
        channels = [width // 2, width, 2 * width, 3 * width, 4 * width]
        self.stem = nn.Sequential(nn.Conv2d(1, channels[0], 3, 2, 1, bias=False), nn.BatchNorm2d(channels[0]), nn.GELU())
        stages = []
        for i, (cin, cout) in enumerate(zip(channels, channels[1:])):
            blocks = [ResidualBlock(cout) for _ in range(first_depth if i == 0 else depth)]
            stages.append(nn.Sequential(separable(cin, cout, 2), nn.GELU(), *blocks))
        self.stages = nn.ModuleList(stages)
        self.lateral = nn.ModuleList(nn.Conv2d(c, head_width, 1) for c in channels[1:])
        self.head = nn.Sequential(
            separable(head_width, head_width), nn.GELU(),
            separable(head_width, head_width), nn.GELU(),
            nn.Conv2d(head_width, 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        features = []
        for stage in self.stages:
            h = stage(h)
            features.append(h)
        y = self.lateral[-1](features[-1])
        for feature, lateral in zip(features[-2::-1], list(self.lateral)[-2::-1]):
            y = lateral(feature) + F.interpolate(y, size=feature.shape[-2:], mode="nearest")
        return self.head(y)

    @classmethod
    def from_file(cls, path: str | Path, device: str = "cpu") -> LineDetector:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        model = cls(**checkpoint["config"])
        model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in checkpoint["state_dict"].items()})
        return model.to(device).eval()


def components(mask: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    parent: list[int] = []

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    runs: list[tuple[int, int, int]] = []
    previous: list[int] = []
    for y, row in enumerate(mask):
        edges = np.flatnonzero(np.diff(np.concatenate([[0], row.astype(np.int8), [0]])))
        current = []
        for start, stop in zip(edges[::2], edges[1::2]):
            index = len(runs)
            runs.append((y, start, stop - 1))
            parent.append(index)
            for j in previous:
                _, left, right = runs[j]
                if left <= stop and right >= start - 1:
                    a, b = find(index), find(j)
                    if a != b:
                        parent[a] = b
            current.append(index)
        previous = current

    boxes: dict[int, list[int]] = {}
    for index, (y, start, end) in enumerate(runs):
        box = boxes.setdefault(find(index), [start, y, end, y, 0])
        box[0] = min(box[0], start)
        box[1] = min(box[1], y)
        box[2] = max(box[2], end)
        box[3] = max(box[3], y)
        box[4] += end - start + 1
    return [tuple(b) for b in boxes.values()]


def lines_from_maps(scores: np.ndarray, heights: np.ndarray, threshold: float = THRESHOLD) -> list[Box]:
    lines = []
    for x0, y0, x1, y1, area in components(scores >= threshold):
        if area < MIN_AREA:
            continue
        region = scores[y0:y1 + 1, x0:x1 + 1] >= threshold
        height = float(np.exp(np.median(heights[y0:y1 + 1, x0:x1 + 1][region]))) * STRIDE
        middle = (y0 + y1 + 1) * STRIDE / 2
        lines.append((
            max(0.0, x0 * STRIDE - INSET * height),
            max(0.0, middle - height / 2),
            (x1 + 1) * STRIDE + INSET * height,
            middle + height / 2,
        ))
    return sorted(lines, key=lambda b: (b[1], b[0]))


@torch.inference_mode()
def detect(model: LineDetector, page: np.ndarray, scale: float = TRAIN_SCALE) -> list[Box]:
    """Find text lines on a grayscale page image (dark text on white) rendered at `scale` pixels per point."""
    factor = TRAIN_SCALE / scale
    image = Image.fromarray(page)
    if abs(factor - 1) > 0.02:
        size = (max(32, round(image.width * factor)), max(32, round(image.height * factor)))
        image = image.resize(size, Image.BILINEAR)
    ink = 1.0 - np.asarray(image.convert("L"), np.float32) / 255.0
    h, w = ink.shape
    padded = np.zeros((-(-h // 32) * 32, -(-w // 32) * 32), np.float32)
    padded[:h, :w] = ink
    device = next(model.parameters()).device
    out = model(torch.from_numpy(padded)[None, None].to(device))[0].float().cpu()
    rows, cols = -(-h // STRIDE), -(-w // STRIDE)
    scores = torch.sigmoid(out[0]).numpy()[:rows, :cols]
    heights = out[1].numpy()[:rows, :cols]
    return [(x0 / factor, y0 / factor, min(w, x1) / factor, min(h, y1) / factor) for x0, y0, x1, y1 in lines_from_maps(scores, heights)]
