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
MIN_AREA = 2
SMALL_AREA = 3
SMALL_PEAK = 0.9
ALONE_ROWS = 4
ALONE_COLUMNS = 3
ALONE_SCORE = 0.25
STRIDE = 4
TILT_SPAN = 6
TILT_EVIDENCE = 0.55
DRIFT = 0.3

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


def components(mask: np.ndarray) -> list[tuple[int, int, int, int, int, float, float]]:
    """Connected regions as (x0, y0, x1, y1, area, slope, middle) with the slope and the height at half width of a line fitted through each."""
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
    sums: dict[int, np.ndarray] = {}
    for index, (y, start, end) in enumerate(runs):
        box = boxes.setdefault(find(index), [start, y, end, y, 0])
        box[0] = min(box[0], start)
        box[1] = min(box[1], y)
        box[2] = max(box[2], end)
        box[3] = max(box[3], y)
        n = end - start + 1
        box[4] += n
        sx = (start + end) * n / 2
        sxx = (end * (end + 1) * (2 * end + 1) - (start - 1) * start * (2 * start - 1)) / 6
        total = sums.setdefault(find(index), np.zeros(4))
        total += (sx, y * n, sxx, y * sx)
    out = []
    for key, box in boxes.items():
        n, (sx, sy, sxx, sxy) = box[4], sums[key]
        spread = sxx - sx * sx / n
        slope = float((sxy - sx * sy / n) / spread) if spread > 0 else 0.0
        out.append((*box, slope, float(sy / n + slope * ((box[0] + box[2]) / 2 - sx / n))))
    return out


def alone(scores: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> bool:
    """Whether a small region stands by itself, as a lone digit in a table cell does: no other patch of the score map reaching ALONE_SCORE within
    ALONE_ROWS rows above or below and ALONE_COLUMNS columns to either side. Pieces of text printed sideways, such as a copyright line up the
    margin, come in columns of such patches."""
    window = scores[max(0, y0 - ALONE_ROWS):y1 + ALONE_ROWS + 1, max(0, x0 - ALONE_COLUMNS):x1 + ALONE_COLUMNS + 1]
    return len(components(window >= ALONE_SCORE)) <= 1


def lines_from_maps(scores: np.ndarray, heights: np.ndarray, threshold: float = THRESHOLD) -> list[tuple[Box, float]]:
    """Each line's box as if it were level, and its slope (0 for lines that rise or fall by less than DRIFT of their height).

    A sloping line's box spans the same columns as the line; its vertical middle is the line's at half width. A region of fewer than
    SMALL_AREA cells, such as a lone digit in a table cell, is kept only where its score reaches SMALL_PEAK.
    """
    lines = []
    for x0, y0, x1, y1, area, slope, center in components(scores >= threshold):
        if area < MIN_AREA:
            continue
        if area < SMALL_AREA and (scores[y0:y1 + 1, x0:x1 + 1].max() < SMALL_PEAK or not alone(scores, x0, y0, x1, y1)):
            continue
        region = scores[y0:y1 + 1, x0:x1 + 1] >= threshold
        height = float(np.exp(np.median(heights[y0:y1 + 1, x0:x1 + 1][region]))) * STRIDE
        if abs(slope) * (x1 - x0 + 1) * STRIDE < DRIFT * height:
            slope, center = 0.0, (y0 + y1) / 2
        middle = (center + 0.5) * STRIDE
        lines.append(((
            max(0.0, x0 * STRIDE - INSET * height),
            max(0.0, middle - height / 2),
            (x1 + 1) * STRIDE + INSET * height,
            middle + height / 2,
        ), slope))
    return sorted(lines, key=lambda line: (line[0][1], line[0][0]))


def tilt_from_maps(scores: np.ndarray, threshold: float = THRESHOLD) -> float:
    """The angle in degrees by which the text lines fall to the right (positive) or rise; 0 unless the long line-shaped regions add up to
    TILT_EVIDENCE page widths (on a photograph a line or two of texture can look like slanted text)."""
    long = [(b[5], b[2] - b[0] + 1) for b in components(scores >= threshold) if b[2] - b[0] >= TILT_SPAN * (b[4] / (b[2] - b[0] + 1))]
    if not long:
        return 0.0
    slopes, widths = map(np.asarray, zip(*sorted(long)))
    if widths.sum() < TILT_EVIDENCE * scores.shape[1]:
        return 0.0
    half = np.searchsorted(np.cumsum(widths), widths.sum() / 2)
    return float(np.degrees(np.arctan(slopes[half])))


@torch.inference_mode()
def score_maps(model: LineDetector, page: np.ndarray, scale: float = TRAIN_SCALE) -> tuple[np.ndarray, np.ndarray, float]:
    """Text and height maps of a grayscale page image (dark text on white) rendered at `scale` pixels per point, and the resize factor."""
    factor = TRAIN_SCALE / scale
    image = Image.fromarray(page)
    if abs(factor - 1) > 0.02:
        size = (max(32, round(image.width * factor)), max(32, round(image.height * factor)))
        image = image.resize(size, Image.BILINEAR)
    else:
        factor = 1.0
    ink = 1.0 - np.asarray(image.convert("L"), np.float32) / 255.0
    h, w = ink.shape
    padded = np.zeros((-(-h // 32) * 32, -(-w // 32) * 32), np.float32)
    padded[:h, :w] = ink
    device = next(model.parameters()).device
    out = model(torch.from_numpy(padded)[None, None].to(device))[0].float().cpu()
    rows, cols = -(-h // STRIDE), -(-w // STRIDE)
    scores = torch.sigmoid(out[0]).numpy()[:rows, :cols]
    return scores, out[1].numpy()[:rows, :cols], factor


def text_height(scores: np.ndarray, heights: np.ndarray, threshold: float = THRESHOLD) -> float:
    """The usual line height in pixels of the image the maps were made from; 0 where no text was found."""
    found = heights[scores >= threshold]
    return float(np.exp(np.median(found))) * STRIDE if len(found) >= MIN_AREA else 0.0


def boxes_from_maps(scores: np.ndarray, heights: np.ndarray, factor: float, page: np.ndarray) -> list[tuple[Box, float]]:
    h, w = page.shape
    return [((x0 / factor, y0 / factor, min(w, x1 / factor), min(h, y1 / factor)), slope) for (x0, y0, x1, y1), slope in lines_from_maps(scores, heights)]


def detect(model: LineDetector, page: np.ndarray, scale: float = TRAIN_SCALE) -> list[tuple[Box, float]]:
    """Find text lines on a grayscale page image (dark text on white) rendered at `scale` pixels per point."""
    return boxes_from_maps(*score_maps(model, page, scale), page)
