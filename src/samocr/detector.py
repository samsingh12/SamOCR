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
SMALL_AREA = 3
SMALL_PEAK = 0.6
ALONE_ROWS = 4
STACK_IN_LINE = 0.8
STACK_REACH = 90
STACK_WIDTH = 5
ALONE_COLUMNS = 3
ALONE_SCORE = 0.25
STRIDE = 4
TILT_SPAN = 6
TILT_EVIDENCE = 0.55
DRIFT = 0.3
LINE_SHAPE = 1.0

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
    window = scores[max(0, y0 - ALONE_ROWS):y1 + ALONE_ROWS + 1, max(0, x0 - ALONE_COLUMNS):x1 + ALONE_COLUMNS + 1]
    return len(components(window >= ALONE_SCORE)) <= 1


def in_rows(patch: tuple, weak: list[tuple], patches: list[tuple]) -> bool:
    """Whether the small patches above and below this one stand level with lines beside them, as signs and digits in a table's column do
    and pieces of sideways text do not."""
    left, right = patch[0] - ALONE_COLUMNS, patch[2] + ALONE_COLUMNS
    column = [p for p in weak if p[0] <= right and p[2] >= left]
    stack, new = [], [patch]
    while new:
        p = new.pop()
        stack.append(p)
        new += [q for q in column if q not in stack and q not in new and q[1] <= p[3] + ALONE_ROWS + 1 and q[3] >= p[1] - ALONE_ROWS - 1]

    def level(p: tuple) -> bool:
        return any(abs(p[1] + p[3] - q[1] - q[3]) <= 2 and (ALONE_COLUMNS < q[0] - p[2] <= STACK_REACH or ALONE_COLUMNS < p[0] - q[2] <= STACK_REACH) for q in patches)

    small = [p for p in stack if p[2] - p[0] <= STACK_WIDTH]
    return sum(map(level, small)) >= STACK_IN_LINE * len(small)


def lines_from_maps(scores: np.ndarray, heights: np.ndarray, threshold: float = THRESHOLD) -> list[tuple[Box, float]]:
    lines, patches = [], components(scores >= threshold)
    weak = components(scores >= ALONE_SCORE) if any(p[4] < SMALL_AREA for p in patches) else []
    for patch in patches:
        x0, y0, x1, y1, area, slope, center = patch
        if area < SMALL_AREA and (scores[y0:y1 + 1, x0:x1 + 1].max() < SMALL_PEAK
                                  or not (area > 1 and alone(scores, x0, y0, x1, y1) or in_rows(patch, weak, patches))):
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


def line_shaped(scores: np.ndarray, heights: np.ndarray, threshold: float = THRESHOLD, shape: float = LINE_SHAPE) -> np.ndarray:
    """The marked points that belong to patches at least `shape` times as wide as their own text height.

    A textured picture (a pile of round crackers, a woven cloth) can light up as one patch about as tall as it is wide;
    left in, its many points would set the page's text height and shrink the page until real lines vanish."""
    mask = scores >= threshold
    keep = np.zeros_like(mask)
    for x0, y0, x1, y1, *_ in components(mask):
        region = mask[y0:y1 + 1, x0:x1 + 1]
        height = float(np.exp(np.median(heights[y0:y1 + 1, x0:x1 + 1][region])))
        if x1 - x0 + 1 >= shape * height:
            keep[y0:y1 + 1, x0:x1 + 1] |= region
    return keep


def text_height(scores: np.ndarray, heights: np.ndarray, threshold: float = THRESHOLD, shaped: bool = False) -> float:
    """The page's usual text height in map pixels times STRIDE; with `shaped`, from line-shaped patches where there are any."""
    mask = scores >= threshold
    if shaped:
        kept = line_shaped(scores, heights, threshold)
        if kept.sum() >= 2:
            mask = kept
    found = heights[mask]
    return float(np.exp(np.median(found))) * STRIDE if len(found) >= 2 else 0.0


def boxes_from_maps(scores: np.ndarray, heights: np.ndarray, factor: float, page: np.ndarray) -> list[tuple[Box, float]]:
    h, w = page.shape
    return [((x0 / factor, y0 / factor, min(w, x1 / factor), min(h, y1 / factor)), slope) for (x0, y0, x1, y1), slope in lines_from_maps(scores, heights)]


def detect(model: LineDetector, page: np.ndarray, scale: float = TRAIN_SCALE) -> list[tuple[Box, float]]:
    return boxes_from_maps(*score_maps(model, page, scale), page)
