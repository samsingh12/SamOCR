from __future__ import annotations

import math
import multiprocessing
import os
import re
import threading
import warnings
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps

from samocr import boxes as tick_boxes
from samocr import way_up
from samocr.detector import Box, LineDetector, boxes_from_maps, score_maps, text_height, tilt_from_maps
from samocr.gutters import parted
from samocr.models import cache_dir, fetch, manifest, model_dir
from samocr.order import reading_order
from samocr.ready import ready
from samocr.recognizer import Recognizer
from samocr.words import Glyphs, letter_map
from samocr.words import spans as word_spans

PDF_DPI = 200
PAGE_LENGTH = 11
TEXT_HEIGHT = 20
LARGE_TEXT_HEIGHT = 44
HEIGHT_RANGE = (10, 45)
MARGIN = 0.25
MIN_TILT = 1.0
TURNS = 4
UNSURE_BELOW = 0.4
UNSURE_WORDS = 0.6
UNSURE_DIGITS = 0.35
RULE_ROW = re.compile(r"[\s\-_=.*~·:]+")
RULE_MARKS = 8
RULE_WORDS = 4
RULE_SHARE = 0.8
SURE_WORD = 0.99
FOLIO_EDGE = 0.1
FOLIO_LENGTH = 6
EDGE_BAND = 0.1
EDGE_LENGTH = 8
EDGE_RUNS = 0.4
EDGE_WORD = 3.5
EDGE_LEAD = True
LEAD = re.compile(r"\d{1,2}[.)]?\s+")
EDGE_OF = True
OF = re.compile(r"(Page |page )?\d{1,3} ?(of|/) ?\d{1,3}")
COUNTISH = re.compile(r"\d{1,3} ?[0oO]?f? ?\d{1,3}")
SIGNS = (tick_boxes.TICKED, tick_boxes.EMPTY)
KEEP_FIRST = True
LINE_SHAPE = True
SHAPE_GAP = 2.0
LIGHT_PASS = True
LIGHT_GROUND = 0.05
LIGHT_SHAPE = 1.5
LIGHT_SURE = 0.9
DARK = 100
OVERLAP = 0.2
DOUBLE = 0.5
AMOUNT = re.compile(r"\(?(\d{1,3}(,\d{3})+(\.\d+)?|\d+\.\d\d?|\d+\))\)?")
ANY_AMOUNT = re.compile(r"[-–—]|\D.*\d.*|[\d.,]+\)?")
PRICE = re.compile(r"[Ss](?=\(?\d{1,3}(,\d{3})+(\.\d+)?\)?$)")
SIGN_REACH = 9
TURN_SETS = {"": (), "sideways": (-90, 90), "drawing": (-90, 90, -30, 30, -60, 60)}
TURNED_SURE = 0.8
TURNED_SHORT_SURE = 0.95
TURNED_LONG = 1.1
TURNED_TAKEN = 0.3
TURNED_INSIDE = 0.6
SPECK = 0.15
SPECK_INK = 0.02
SPECK_LENGTH = 3
SPECK_SURE = 0.9
LONE_AGAIN = True
LONE_WIDE = 2.0
LONE_MARGIN = 0.5
LONE_DARK = 1
LONE_INK = 200  # a crop whose darkest 1% is paler than this holds specks, not a digit: not read again
LONE_PAPER = 70
LONE_TEXT = re.compile(r"\d{1,2}")
LONE_SURE = 0.5

Point = tuple[float, float]


def corners(box: Box, slope: float = 0.0) -> list[Point]:
    x0, y0, x1, y1 = box
    if not slope:
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    cx, cy, half = (x0 + x1) / 2, (y0 + y1) / 2, (y1 - y0) / 2
    length = float(np.hypot(1, slope))
    dx, dy = -slope / length * half, half / length
    rise = slope * (x1 - x0) / 2
    left, right = (x0, cy - rise), (x1, cy + rise)
    return [(left[0] - dx, left[1] - dy), (right[0] - dx, right[1] - dy), (right[0] + dx, right[1] + dy), (left[0] + dx, left[1] + dy)]


def turn(page: np.ndarray, angle: float) -> np.ndarray:
    image = Image.fromarray(page).rotate(angle, Image.BICUBIC, expand=True, fillcolor=int(np.median(page)))
    return np.ascontiguousarray(image)


def turn_back(points: list[Point], angle: float, turned: tuple[int, ...], page: tuple[int, ...]) -> list[Point]:
    cos, sin = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    out = []
    for x, y in points:
        dx, dy = x - turned[1] / 2, y - turned[0] / 2
        out.append((float(cos * dx - sin * dy + page[1] / 2), float(sin * dx + cos * dy + page[0] / 2)))
    return out


def along(box: Box, slope: float, u: float, v: float) -> Point:
    x0, y0, x1, y1 = box
    margin = MARGIN * (y1 - y0)
    if not slope:
        return (u + max(0, int(x0 - margin)), y0 + v * (y1 - y0))
    length = float(np.hypot(1, slope))
    c, s = 1 / length, slope / length
    w, h = (x1 - x0) * length + 2 * margin, y1 - y0 + 2 * margin
    t = margin + v * (y1 - y0)
    return (c * u - s * t + (x0 + x1) / 2 - c * w / 2 + s * h / 2, s * u + c * t + (y0 + y1) / 2 - s * w / 2 - c * h / 2)


def page_text_height(scores: np.ndarray, heights: np.ndarray, shrink: float = 1.0) -> float:
    """The text height that sets the page's size: when the plain measure asks for another size, it is measured again on
    line-shaped patches only and, where the two differ SHAPE_GAP times or more, the second counts, so a textured picture (12-30: a pile of round crackers) cannot shrink the page until its real
    lines vanish; pages already at a good size are left as they were."""
    height = text_height(scores, heights)
    if height and LINE_SHAPE and not HEIGHT_RANGE[0] * shrink <= height <= HEIGHT_RANGE[1] * shrink:
        shaped = text_height(scores, heights, shaped=True)
        if shaped and max(height / shaped, shaped / height) >= SHAPE_GAP:
            height = shaped
    return height


def dark_ground(page: np.ndarray) -> bool:
    """Whether a page has enough dark ground (blocks of 16 by 16 pixels darker than DARK) to hold light print."""
    blocks = np.asarray(Image.fromarray(page).reduce(16)) if min(page.shape) >= 32 else page
    return float((blocks < DARK).mean()) >= LIGHT_GROUND


def light_print(page: np.ndarray, box: Box) -> bool:
    """Whether the print in a line box is lighter than its ground: the box's brightest pixels lie further from its middle grey
    than its darkest do. Dark print on a dim photo (a grey receipt) stays dark print however dark its paper is."""
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    region = page[max(0, y0):max(y0 + 1, y1), max(0, x0):max(x0 + 1, x1)]
    if region.size == 0:
        return False
    low, middle, high = np.percentile(region, (5, 50, 95))
    return high - middle > middle - low


def overlaps(a: Box, b: Box, share: float = OVERLAP) -> bool:
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return w > 0 and h > 0 and w * h > share * smaller


def share_inside(inner: list[Point], outer: list[Point]) -> float:
    """The share of polygon `inner`'s area that lies inside polygon `outer`, counted on a coarse grid."""
    xs, ys = zip(*inner)
    x0, y0 = min(xs), min(ys)
    size = max(max(xs) - x0, max(ys) - y0, 1.0)
    step = max(1.0, size / 64)
    w, h = int((max(xs) - x0) / step) + 2, int((max(ys) - y0) / step) + 2
    masks = []
    for polygon in (inner, outer):
        image = Image.new("1", (w, h), 0)
        ImageDraw.Draw(image).polygon([((x - x0) / step, (y - y0) / step) for x, y in polygon], fill=1)
        masks.append(np.asarray(image, bool))
    area = masks[0].sum()
    return float((masks[0] & masks[1]).sum() / area) if area else 0.0


def meet(a: list[Point], b: list[Point]) -> bool:
    """The boxes around two polygons touch."""
    ax, ay = zip(*a)
    bx, by = zip(*b)
    return min(ax) <= max(bx) and min(bx) <= max(ax) and min(ay) <= max(by) and min(by) <= max(ay)


def polygon_box(polygon: list[Point], shape: tuple[int, ...]) -> Box:
    xs, ys = zip(*polygon)
    return (max(0.0, min(xs)), max(0.0, min(ys)), min(float(shape[1]), max(xs)), min(float(shape[0]), max(ys)))


def line_words(text: str, glyphs: Glyphs, box: Box, slope: float, squares: list[dict]) -> list[tuple[str, list[Point], float]]:
    width, free, out = glyphs.scale * len(glyphs.ink), sorted(squares, key=lambda sq: sq["box"][0]), []
    for start, end, left, right, confidence in word_spans(glyphs, text):
        word = text[start:end]
        if left is None:
            left, right, confidence = width * start / len(text), width * end / len(text), 0.0
            if word in SIGNS and free:
                x = along(box, slope, (left + right) / 2, 0.5)[0]
                square = min(free, key=lambda sq: abs((sq["box"][0] + sq["box"][2]) / 2 - x))
                free.remove(square)
                out.append((word, corners(tuple(square["box"])), 1.0))
                continue
        out.append((word, [along(box, slope, left, 0), along(box, slope, right, 0), along(box, slope, right, 1), along(box, slope, left, 1)], confidence))
    return out


@dataclass
class Word:
    text: str
    box: Box
    confidence: float
    polygon: list[Point] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.polygon:
            self.polygon = corners(self.box)

    def to_dict(self) -> dict:
        return {"text": self.text, "box": [round(v, 1) for v in self.box], "confidence": round(self.confidence, 4),
                "polygon": [[round(v, 1) for v in point] for point in self.polygon]}


@dataclass
class Line:
    text: str
    box: Box
    confidence: float
    row: int = 0
    polygon: list[Point] = field(default_factory=list)
    words: list[Word] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.polygon:
            self.polygon = corners(self.box)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["box"] = [round(v, 1) for v in self.box]
        d["polygon"] = [[round(v, 1) for v in point] for point in self.polygon]
        d["confidence"] = round(self.confidence, 4)
        d["words"] = [word.to_dict() for word in self.words]
        return d


def eight_bit(model: torch.nn.Module) -> torch.nn.Module:
    """A copy of `model` whose Linear layers count in 8 bits; the model itself where this PyTorch can no longer do it."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    except (AttributeError, ImportError, NotImplementedError, RuntimeError):
        return model


def doubled(w: Word, i: int, v: Word, j: int) -> bool:
    if not overlaps(w.box, v.box, DOUBLE):
        return False
    if w.text in tick_boxes.SIGNS:
        states = (tick_boxes.TICKED, tick_boxes.EMPTY)
        return v.text in tick_boxes.SIGNS and (v.text in states, v.confidence, -j) > (w.text in states, w.confidence, -i)
    return (len(v.text), v.confidence, -j) > (len(w.text), w.confidence, -i)


def read_once(lines: list[Line]) -> list[Line]:
    gone: set[tuple[int, int]] = set()
    for i, a in enumerate(lines):
        for j, b in enumerate(lines):
            if i == j or a.row != b.row or not overlaps(a.box, b.box, 0.0):
                continue
            for k, w in enumerate(a.words):
                if (i, k) not in gone and any((j, m) not in gone and doubled(w, i, v, j) for m, v in enumerate(b.words)):
                    gone.add((i, k))
    out = []
    for i, line in enumerate(lines):
        kept = [w for k, w in enumerate(line.words) if (i, k) not in gone]
        if len(kept) < len(line.words) and kept and line.text == " ".join(w.text for w in line.words):
            box, polygon = line.box, line.polygon
            if polygon == corners(box):
                box = (min(w.box[0] for w in kept), box[1], max(w.box[2] for w in kept), box[3])
                polygon = corners(box)
            line = Line(" ".join(w.text for w in kept), box, line.confidence, line.row, polygon, kept)
        if kept or not line.words:
            out.append(line)
    rows = {r: k for k, r in enumerate(sorted({line.row for line in out}))}
    for line in out:
        line.row = rows[line.row]
    return out


def dollar_signs(lines: list[Line]) -> list[Line]:
    """The lines with each S that stands before an amount of money read as the dollar sign it is."""
    signs = [w.box for line in lines for w in line.words if w.text == "$"]
    starts = sorted((line.words[0] for line in lines if line.words), key=lambda w: w.box[0])

    def beside(word: Word) -> Word | None:
        x0, y0, x1, y1 = word.box
        return next((w for w in starts if w is not word and -0.2 * (y1 - y0) <= w.box[0] - x1 <= SIGN_REACH * (y1 - y0)
                     and min(w.box[3], y1) - max(w.box[1], y0) > 0.5 * min(y1 - y0, w.box[3] - w.box[1])), None)

    def money(word: Word, after: Word | None) -> bool:
        after = after or beside(word)
        if after is None:
            return False
        in_line = any(min(b[2], word.box[2]) > max(b[0], word.box[0]) for b in signs)
        return bool(AMOUNT.fullmatch(after.text) or in_line and ANY_AMOUNT.fullmatch(after.text))

    out = []
    for line in lines:
        words = [replace(w, text="$") if w.text in ("S", "s") and money(w, line.words[k + 1] if k + 1 < len(line.words) else None)
                 else replace(w, text=PRICE.sub("$", w.text)) if PRICE.match(w.text) else w for k, w in enumerate(line.words)]
        if any(a is not b for a, b in zip(words, line.words)) and line.text == " ".join(w.text for w in line.words):
            sure = max(line.confidence, UNSURE_BELOW) if len(words) == 1 else line.confidence
            line = replace(line, text=" ".join(w.text for w in words), words=words, confidence=sure)
        out.append(line)
    return out


def wordy(text: str) -> bool:
    """Two or more words with letters and few digits, the shape of what is read off a patterned or blurred background."""
    marks = [c for c in text if c.isalnum()]
    return len(text.split()) > 1 and any(c.isalpha() for c in marks) and sum(c.isdigit() for c in marks) <= UNSURE_DIGITS * len(marks)


def dashed(text: str) -> bool:
    """A rule printed as short dashes with spaces between them, as on receipts."""
    words = text.split()
    return len(words) >= RULE_WORDS and sum(set(w) <= {"-"} for w in words) >= RULE_SHARE * len(words)


def unsure(line: Line, height: int) -> bool:
    if RULE_ROW.fullmatch(line.text) and sum(line.text.count(c) for c in "-_=") >= RULE_MARKS or dashed(line.text):
        return True
    below = UNSURE_WORDS if wordy(line.text) else UNSURE_BELOW
    if line.confidence >= below or any(word.confidence >= SURE_WORD for word in line.words):
        return False
    _, y0, _, y1 = line.box
    folio = (y1 < FOLIO_EDGE * height or y0 > (1 - FOLIO_EDGE) * height) and len(line.text) <= FOLIO_LENGTH
    return not (folio and any(c.isdigit() for c in line.text))


def speck(page: np.ndarray, box: Box, height: float) -> bool:
    """Only a grain of dirt in the box: little ink, and no stretch of it as long as a stroke."""
    x0, y0, x1, y1 = (round(v) for v in box)
    part = page[max(0, y0):y1, max(0, x0):x1].astype(np.float32)
    if not part.size:
        return False
    ink = part < (np.percentile(part, 75) + part.min()) / 2
    if ink.sum() > SPECK_INK * height ** 2:
        return False
    stroke = max(2, math.ceil(SPECK * height))
    for side in (ink, ink.T):
        count = np.cumsum(np.pad(side, ((0, 0), (1, 0))), 1)
        if side.shape[1] >= stroke and (count[:, stroke:] - count[:, :-stroke] == stroke).any():
            return False
    return True


def specks(page: np.ndarray, boxes: list[Box], read: list[tuple]) -> set[int]:
    """The boxes where a grain of dirt was read as a letter or a digit."""
    if not boxes:
        return set()
    height = float(np.median([box[3] - box[1] for box in boxes]))
    return {i for i, (text, confidence, *_) in enumerate(read) if confidence < SPECK_SURE and len(text.strip()) <= SPECK_LENGTH
            and (not text.strip() or any(c.isalnum() for c in text)) and speck(page, boxes[i], height)}


def whitened(crop: np.ndarray) -> np.ndarray:
    """A short crop as the lone marks were practised: paper white, the darkest ink black, white at both ends."""
    lo, hi = np.percentile(crop, LONE_DARK), np.percentile(crop, LONE_PAPER)
    out = (np.clip((crop.astype(np.float32) - lo) / max(1.0, hi - lo), 0, 1) * 255).astype(np.uint8)
    side = round(LONE_MARGIN * crop.shape[0])
    return np.pad(out, ((0, 0), (side, side)), constant_values=255)


def to_gray(image: np.ndarray | Image.Image) -> np.ndarray:
    if isinstance(image, Image.Image):
        image = np.asarray(ImageOps.exif_transpose(image).convert("L"))
    elif image.ndim == 3:
        image = np.asarray(Image.fromarray(image).convert("L"))
    return np.ascontiguousarray(image)


def crop_line(page: np.ndarray, box: Box, slope: float = 0.0) -> np.ndarray | None:
    x0, y0, x1, y1 = box
    margin = MARGIN * (y1 - y0)
    if slope:
        length = float(np.hypot(1, slope))
        c, s = 1 / length, slope / length
        w, h = (x1 - x0) * length + 2 * margin, y1 - y0 + 2 * margin
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        place = (c, -s, cx - c * w / 2 + s * h / 2, s, c, cy - s * w / 2 - c * h / 2)
        size = (max(1, round(w)), max(1, round(h)))
        crop = np.asarray(Image.fromarray(page).transform(size, Image.AFFINE, place, Image.BICUBIC, fillcolor=int(np.median(page[::8, ::8]))))
    else:
        crop = page[max(0, int(y0 - margin)):int(y1 + margin) + 1, max(0, int(x0 - margin)):int(x1 + margin) + 1]
    if crop.shape[0] < 4 or crop.shape[1] < 4:
        return None
    return np.ascontiguousarray(crop)


def image_dpi(image: Image.Image) -> float | None:
    dpi = image.info.get("dpi")
    if dpi and 100 <= float(dpi[0]) <= 1200:
        return float(dpi[0])
    return None


def settle(text: str, glyphs: Glyphs, box: Box, slope: float, page: np.ndarray, tidy: bool) -> str:
    places, out = letter_map(glyphs.text, text), []
    for j, c in enumerate(text):
        if c != tick_boxes.OWN:
            out.append(c)
            continue
        state = None
        if places[j] is not None:
            x, y = along(box, slope, float(glyphs.centers[places[j]]) * glyphs.scale, 0.5)
            state = tick_boxes.look(page, x, y, box[3] - box[1])
        out.append("" if state is None else tick_boxes.TICKED if state else tick_boxes.EMPTY)
    text = " ".join("".join(out).split())
    return tick_boxes.tidy(text) if tidy else text


def mark_boxes(texts: list[str], boxes: list[Box], squares: list[dict]) -> tuple[list[str], dict[int, list[dict]]]:
    if not squares:
        return texts, {}
    groups: dict[int, list[dict]] = {}
    for square in squares:
        y = (square["box"][1] + square["box"][3]) / 2
        near = [i for i, box in enumerate(boxes) if tick_boxes.on_line(box, [square])]
        if near:
            groups.setdefault(min(near, key=lambda i: abs((boxes[i][1] + boxes[i][3]) / 2 - y)), []).append(square)
    out = list(texts)
    for i, group in groups.items():
        out[i] = tick_boxes.mark(out[i], boxes[i], group).strip()
    return out, groups


def runs(text: str) -> bool:
    pieces = text.split()
    ink = [c for c in text if not c.isspace()]
    return bool(pieces) and sum(c.isdigit() for c in ink) >= EDGE_RUNS * len(ink) and len(ink) / len(pieces) <= EDGE_WORD


def icons(text: str) -> str | None:
    tokens, words, cut = text.split(), [], 0
    for k, token in enumerate(tokens):
        if not any(c.isdigit() for c in token):
            words.append(token)
        elif LEAD.fullmatch(token + " ") and k + 1 < len(tokens) and not any(c.isdigit() for c in tokens[k + 1]) and sum(c.isalpha() for c in tokens[k + 1]) >= 2:
            cut += 1
        else:
            return None
    return " ".join(words) if cut else None


QUALITIES = ("light", "standard", "large")
RECOGNIZERS = {"light": "recognizer_light.pt", "standard": "recognizer.pt", "large": "recognizer_large.pt"}
# light (0.1.13: its own small reading network, under a second a page on one core): the line finder sees the page at SHRINK of its usual size (text heights and their range shrink with it), the
# reading networks' linear layers count in 8-bit integers on a processor, and the layout keeps only its smaller page finder
SHRINK = {"light": 0.6}
EIGHT_BIT = {"light"}
ONE_PAGE_FINDER = {"light"}
# A second line finder, taught on receipt photos, for pages that are photographs: little white paper and a paper brightness that changes
# across the picture (light, shadow, background). Scanned and rendered pages keep the first finder. 0 turns it off.
PHOTO_FINDER = 1
PHOTO_FILE = "detector_photo.pt"
PHOTO_WHITE = 0.5
PHOTO_SPREAD = 10.0


def is_photo(page: np.ndarray) -> bool:
    """Whether a grey page looks like a photograph rather than a scan: under PHOTO_WHITE of it near white, and the paper's brightness
    (the light end of each of 16 by 16 blocks) spread by more than PHOTO_SPREAD across the picture."""
    step = max(1, max(page.shape) // 800)
    small = page[::step, ::step].astype(np.float32)
    if (small >= 200).mean() >= PHOTO_WHITE:
        return False
    n = 16
    h, w = small.shape[0] // n, small.shape[1] // n
    if not h or not w:
        return False
    blocks = small[: h * n, : w * n].reshape(n, h, n, w).transpose(0, 2, 1, 3).reshape(n, n, -1)
    return float(np.percentile(blocks, 90, axis=2).std()) > PHOTO_SPREAD


SECOND_LOOKS = {"standard": "recognizer_tall.pt", "large": "recognizer_large_tall.pt"}


class OCR:
    """Line detection and recognition for page images and PDFs."""

    def __init__(self, models: str | Path | None = None, device: str = "cpu", tick_boxes: bool = True, keep_unsure: bool = False,
                 edge_check: bool = True, quality: str = "standard", turned: str = "", turn_pages: bool = True):
        if quality not in QUALITIES:
            raise ValueError(f"quality must be one of: {', '.join(QUALITIES)}")
        if turned not in TURN_SETS:
            raise ValueError(f"turned must be one of: {', '.join(k for k in TURN_SETS if k)}")
        self.options = {"models": models, "device": device, "tick_boxes": tick_boxes, "keep_unsure": keep_unsure, "edge_check": edge_check,
                        "quality": quality, "turned": turned, "turn_pages": turn_pages}
        self.turn_pages = turn_pages
        self.turns = TURN_SETS[turned]
        root = Path(models) if models else model_dir()
        self.detector = ready(LineDetector.from_file(root / "detector.pt", device))
        photo = root / PHOTO_FILE
        if PHOTO_FINDER and not photo.exists() and root == cache_dir() and PHOTO_FILE in manifest():
            photo = fetch(PHOTO_FILE)
        self.photo_detector = ready(LineDetector.from_file(photo, device)) if PHOTO_FINDER and photo.is_file() else None
        self._local = threading.local()
        self.tick_boxes = tick_boxes
        self.keep_unsure = keep_unsure
        name = RECOGNIZERS[quality]
        recognizer = root / name
        if not recognizer.exists() and root == cache_dir():
            recognizer = fetch(name)
        if not recognizer.exists():
            raise FileNotFoundError(f"quality='{quality}' needs {name} in {root}")
        second = root / SECOND_LOOKS.get(quality, "-")
        if not second.exists() and root == cache_dir() and second.name in manifest():
            second = fetch(second.name)
        self.recognizer = Recognizer(recognizer, root / "char_counts.npz", root / "words.npz", device, second=second if second.is_file() else None)
        edges = root / "edges.pt"
        if edge_check and not edges.exists() and root == cache_dir():
            edges = fetch("edges.pt")
        self.edges = Recognizer(edges, root / "char_counts.npz", root / "words.npz", device) if edge_check and edges.exists() else None
        self.shrink = SHRINK.get(quality, 1.0)
        if quality in EIGHT_BIT and str(device) == "cpu":
            for reader in (self.recognizer, self.recognizer.second, self.edges):
                if reader is not None:  # a copy: networks loaded once may serve other readers too
                    reader.model = eight_bit(reader.model)

    def _maps(self, page: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray, float]:
        """The line finder's maps of a page, seen at SHRINK of the size `scale` asks for."""
        return score_maps(self.finder, page, scale / self.shrink)

    def _in_range(self, height: float) -> bool:
        return HEIGHT_RANGE[0] * self.shrink <= height <= HEIGHT_RANGE[1] * self.shrink

    def _target(self, height: float) -> float:
        """The text height the finder is to see when `height` lies outside its range."""
        return (TEXT_HEIGHT if height < HEIGHT_RANGE[0] * self.shrink else LARGE_TEXT_HEIGHT) * self.shrink

    @property
    def finder(self) -> LineDetector:
        """The line finder for the page being read: the photo finder for a photograph, else the first one."""
        return getattr(self._local, "finder", self.detector)

    def turned_lines(self, page: np.ndarray, scale: float, polygons: list[list[Point]], texts: list[str]) -> tuple[list[tuple], set[int]]:
        """Lines running sideways or slanted, found on turned copies of the page and read upright.

        Returns (text, confidence, polygon, words) for each new line, in the page's coordinates, and the lines of the upright
        pass that they replace: shorter readings lying mostly inside a new line."""
        candidates = []
        for turn_by in self.turns:
            turned = turn(page, turn_by)
            scores, heights, factor = self._maps(turned, scale)
            for box, slope in boxes_from_maps(scores, heights, factor, turned):
                polygon = turn_back(corners(box, slope), turn_by, turned.shape, page.shape)
                if any(meet(polygon, q) and share_inside(polygon, q) > TURNED_TAKEN and len(texts[j].strip()) > 3
                       for j, q in enumerate(polygons)):
                    continue
                crop = crop_line(turned, box, slope)
                if crop is not None:
                    candidates.append((turn_by, turned.shape, box, slope, crop, polygon))
        if not candidates:
            return [], set()
        read = self.recognizer.read([c[4] for c in candidates])
        taken: list[list[Point]] = []
        out, replaced = [], set()
        for i in sorted(range(len(candidates)), key=lambda k: -read[k][1]):
            text, confidence, glyphs = read[i]
            letters = text.replace(" ", "")
            if not any(c.isalnum() for c in letters) or confidence < (TURNED_SURE if len(letters) > 2 else TURNED_SHORT_SURE):
                continue
            turn_by, shape, box, slope, _, polygon = candidates[i]
            if len(letters) < 2 or box[2] - box[0] < TURNED_LONG * (box[3] - box[1]):
                continue
            if any(meet(polygon, q) and (share_inside(polygon, q) > TURNED_TAKEN or share_inside(q, polygon) > TURNED_TAKEN) for q in taken):
                continue
            covers, blocked = set(), False
            for j, q in enumerate(polygons):
                if j in replaced or not meet(polygon, q):
                    continue
                if share_inside(q, polygon) >= TURNED_INSIDE and len(texts[j].replace(" ", "")) < len(letters):
                    covers.add(j)
                elif share_inside(polygon, q) > TURNED_TAKEN:
                    blocked = True
                    break
            if blocked:
                continue
            replaced |= covers
            taken.append(polygon)
            words = [(w, turn_back(p, turn_by, shape, page.shape), c) for w, p, c in line_words(text, glyphs, box, slope, [])]
            out.append((text, confidence, polygon, words))
        return out, replaced

    def lone_again(self, crops: list[np.ndarray], read: list[tuple]) -> list[tuple]:
        """Short crops read as nothing, read again whitened: a lone 0 or 1 on grey paper."""
        again = [i for i, (crop, r) in enumerate(zip(crops, read)) if not r[0].strip() and crop.shape[1] <= LONE_WIDE * crop.shape[0]
                 and np.percentile(crop, LONE_DARK) <= LONE_INK]
        if not again:
            return read
        read = list(read)
        for i, (text, confidence, glyphs) in zip(again, self.recognizer.read([whitened(crops[i]) for i in again])):
            if LONE_TEXT.fullmatch(text.strip()) and confidence >= LONE_SURE:
                old, side = read[i][2], round(LONE_MARGIN * crops[i].shape[0])
                centers = np.clip((glyphs.centers * glyphs.scale - side) / old.scale, 0, max(0, len(old.ink) - 1))
                read[i] = (text, confidence, Glyphs(text, centers, glyphs.probs, old.ink, old.scale))
        return read

    def decoration(self, crops: list[np.ndarray], boxes: list[Box], read: list[tuple], height: int) -> tuple[set[int], dict[int, str]]:
        if self.edges is None:
            return set(), {}
        band = [i for i, box in enumerate(boxes) if not EDGE_BAND * height <= (box[1] + box[3]) / 2 <= (1 - EDGE_BAND) * height]
        near = [i for i in band if (len(read[i][0]) <= EDGE_LENGTH or runs(read[i][0])) and any(c.isdigit() for c in read[i][0])]
        front = [i for i in band if EDGE_LEAD and i not in near and icons(read[i][0])]
        if not near and not front:
            return set(), {}
        drop, trim = set(), {}
        for i, (text, *_) in zip(near + front, self.edges.read([crops[i] for i in near + front])):
            words = icons(read[i][0]) if EDGE_LEAD else None
            if words and not any(c.isdigit() for c in text) and sum(c.isalpha() for c in text) >= 2:
                trim[i] = words
            elif EDGE_OF and i in near and COUNTISH.fullmatch(read[i][0].strip()) and OF.fullmatch(text.strip()) and text.strip() != read[i][0].strip():
                trim[i] = text.strip()
            elif i in near and not any(c.isdigit() for c in text):
                drop.add(i)
        return drop, trim

    def read(self, image: np.ndarray | Image.Image, dpi: float | None = None) -> list[Line]:
        """Read one page image; `dpi` is the resolution it was scanned or rendered at, if known.

        A page that lies on its side or upside down is read the right way up; the places of its lines and words are those on the page as it
        lies, and each polygon starts at the text's own upper left corner."""
        page = to_gray(image)
        self._local.finder = self.photo_detector if self.photo_detector is not None and is_photo(page) else self.detector
        lines, seen = self.read_as_it_lies(page, dpi)
        quarters = self.quarters(page, *seen, dpi) if self.turn_pages else 0
        if quarters:
            turned = np.ascontiguousarray(np.rot90(page, quarters))
            again = self.read_as_it_lies(turned, dpi)[0]
            if way_up.sure_letters([(line.text, line.confidence) for line in again]) > way_up.sure_letters([(line.text, line.confidence) for line in lines]):
                return [way_up.laid_line(line, quarters, page.shape) for line in again]
        return lines

    def quarters(self, page: np.ndarray, crops: list[np.ndarray], read: list[tuple], dpi: float | None = None) -> int:
        """The quarter turns to the left that bring the page upright: 0 for nearly every page, which its own reading shows. For a page
        read badly, or with hardly a line on it, the longest lines are read the other ways up too."""
        long = way_up.longest([(0, 0, crop.shape[1], crop.shape[0]) for crop in crops])
        head, side = way_up.ways(read)
        others = {2: [crops[i] for i in long]} if head else {}
        if side:
            turned = np.ascontiguousarray(np.rot90(page))
            found = self.find(turned, (dpi or max(page.shape) / PAGE_LENGTH) / 72)
            cut = [crop_line(turned, *found[i]) for i in way_up.longest([box for box, _ in found])]
            others[1] = others[3] = [crop for crop in cut if crop is not None]
        best, least = 0, max(way_up.LETTERS, way_up.TIMES * way_up.sure_letters([read[i] for i in long]))
        for quarters, lines in others.items():
            over = lines if quarters == 1 else [np.ascontiguousarray(crop[::-1, ::-1]) for crop in lines]
            sure = way_up.reads(self.recognizer.read(over)) if over else 0
            if sure >= least:
                best, least = quarters, sure
        return best

    def find(self, page: np.ndarray, scale: float) -> list[tuple[Box, float]]:
        """The boxes and slopes of the lines on a page, seen at the size its text needs."""
        scores, heights, factor = self._maps(page, scale)
        height = page_text_height(scores, heights, self.shrink)
        if height and not self._in_range(height):
            scores, heights, factor = self._maps(page, scale * height / self._target(height))
        return boxes_from_maps(scores, heights, factor, page)

    def light_lines(self, flipped: np.ndarray, scale: float, found: list[tuple[Box, float]]) -> list[tuple[Box, float]]:
        """Lines of light print on dark ground, found on the inverted page at the size its own light print needs.

        Kept: line-shaped boxes (LIGHT_SHAPE times as wide as tall) whose print is lighter than its ground and which no line
        of dark print found as drawn touches (found lines of light print are its pieces and give way); a dark picture (a flock of sheep)
        can light up as one tall patch on the inverted page."""
        scores, heights, factor = self._maps(flipped, scale)
        height = page_text_height(scores, heights, self.shrink)
        if height and not self._in_range(height):
            scale *= height / self._target(height)
            scores, heights, factor = self._maps(flipped, scale)
        page = 255 - flipped
        return [(box, slope) for box, slope in boxes_from_maps(scores, heights, factor, flipped) if box[2] - box[0] >= LIGHT_SHAPE * (box[3] - box[1])
                and light_print(page, box) and not any(overlaps(box, other, 0.0) and not light_print(page, other) for other, _ in found)]

    def read_as_it_lies(self, page: np.ndarray, dpi: float | None = None) -> tuple[list[Line], tuple[list[np.ndarray], list[tuple]]]:
        """The lines of a grey page read as it lies, and what was read: the line pictures and their readings."""
        original = page
        scale = (dpi or max(page.shape) / PAGE_LENGTH) / 72
        scores, heights, factor = self._maps(page, scale)
        height, first = page_text_height(scores, heights, self.shrink), None
        if height and not self._in_range(height):
            first = scores, heights, factor
            scale *= height / self._target(height)
            scores, heights, factor = self._maps(page, scale)
        angle = 0.0
        for _ in range(TURNS):
            tilt = tilt_from_maps(scores)
            if abs(tilt) < MIN_TILT:
                break
            angle += tilt
            page = turn(original, angle)
            scores, heights, factor = self._maps(page, scale)
        found = boxes_from_maps(scores, heights, factor, page)
        if first is not None and not angle and KEEP_FIRST:
            taken = [box for box, _ in found]
            found += [(box, slope) for box, slope in boxes_from_maps(*first, page)
                      if self._in_range((box[3] - box[1]) * first[2]) and not any(overlaps(box, other) for other in taken)]
        light, flipped = [], None
        if LIGHT_PASS and dark_ground(page):
            flipped = 255 - page
            light = self.light_lines(flipped, scale, found)
            found = [(box, slope) for box, slope in found if not any(overlaps(box, other) for other, _ in light)]
        crops, boxes, slopes, first_light = [], [], [], 0
        for source, lines in ((page, found), (flipped, light)):
            first_light = len(crops)
            for box, slope in parted(source, lines) if lines else ():
                crop = crop_line(source, box, slope)
                if crop is not None:
                    crops.append(crop)
                    boxes.append(box)
                    slopes.append(slope)
        if not crops and not self.turns:
            return [], ([], [])
        read = self.recognizer.read(crops) if crops else []
        seen = crops, read
        if LONE_AGAIN and crops:
            read = self.lone_again(crops, read)
        drop, trim = self.decoration(crops, boxes, read, page.shape[0]) if crops else (set(), {})
        drop |= specks(page, boxes, read)
        drop |= {i for i in range(first_light, len(crops)) if read[i][1] < LIGHT_SURE}
        texts = [trim.get(i, text) for i, (text, *_) in enumerate(read)]
        if drop:
            keep = [i for i in range(len(crops)) if i not in drop]
            crops, boxes, slopes, read, texts = ([part[i] for i in keep] for part in (crops, boxes, slopes, read, texts))
            if not crops and not self.turns:
                return [], seen
        extra: list[tuple] = []
        replaced: set[int] = set()
        if self.turns:
            extra, replaced = self.turned_lines(page, scale, [corners(b, sl) for b, sl in zip(boxes, slopes)], texts)
            if not crops and not extra:
                return [], seen
        squares: dict[int, list[dict]] = {}
        if self.tick_boxes and crops:
            texts = [text.translate(tick_boxes.OWNED) for text in texts]
            texts, squares = mark_boxes(texts, boxes, tick_boxes.find(page, scale))
            texts = [settle(text, read[i][2], boxes[i], slopes[i], page, i in squares) if tick_boxes.OWN in text else text
                     for i, text in enumerate(texts)]
        lines = []
        n = len(boxes)
        everything = (boxes + [polygon_box(e[2], page.shape) for e in extra], slopes + [0.0] * len(extra), texts + [e[0] for e in extra])
        for r, group in enumerate(reading_order(everything[0], page.shape[1], everything[1], everything[2])):
            for i in group:
                if i in replaced:
                    continue
                if i >= n:
                    text, confidence, polygon, found = extra[i - n]
                    if angle:
                        polygon = turn_back(polygon, angle, page.shape, original.shape)
                        found = [(w, turn_back(p, angle, page.shape, original.shape), c) for w, p, c in found]
                    words = [Word(w, polygon_box(p, original.shape), c, p) for w, p, c in found]
                    lines.append(Line(text, polygon_box(polygon, original.shape), confidence, r, polygon, words))
                    continue
                polygon = corners(boxes[i], slopes[i])
                found = line_words(texts[i], read[i][2], boxes[i], slopes[i], squares.get(i, []))
                if angle:
                    polygon = turn_back(polygon, angle, page.shape, original.shape)
                    found = [(w, turn_back(p, angle, page.shape, original.shape), c) for w, p, c in found]
                box = polygon_box(polygon, original.shape) if angle or slopes[i] else boxes[i]
                words = [Word(w, polygon_box(p, original.shape), c, p) for w, p, c in found]
                lines.append(Line(texts[i], box, read[i][1], r, polygon, words))
        lines = dollar_signs(read_once(lines))
        return lines if self.keep_unsure else [line for line in lines if not unsure(line, original.shape[0])], seen

    def read_files(self, paths: list[str | Path], dpi: float | None = None, pages: list[int] | None = None,
                   cores: int | None = None) -> list[list[list[Line]]]:
        """Read image files and PDFs, the pages of each; with `cores`, that many pages are read at the same time."""
        if not cores:
            return [self.read_file(path, dpi, pages) for path in paths]
        numbers = [page_numbers(Path(path), pages) for path in paths]
        jobs = [(str(path), n, dpi) for path, ns in zip(paths, numbers) for n in ns]
        processes = max(1, min(cores, len(jobs)))
        if processes == 1:
            with threads(cores):
                done = [self.read_file(path, dpi, [n])[0] for path, n, dpi in jobs]
        else:
            spawn = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(processes, mp_context=spawn, initializer=start_worker, initargs=(self.options, max(1, cores // processes))) as pool:
                done = list(pool.map(read_job, jobs))
        out, k = [], 0
        for ns in numbers:
            out.append(done[k:k + len(ns)])
            k += len(ns)
        return out

    def read_file(self, path: str | Path, dpi: float | None = None, pages: list[int] | None = None) -> list[list[Line]]:
        """Read an image file or the pages of a PDF (`pages` counts from 1)."""
        path = Path(path)
        if path.suffix.lower() == ".pdf":
            import pypdfium2 as pdfium

            pdf = pdfium.PdfDocument(str(path))
            try:
                numbers = pages or list(range(1, len(pdf) + 1))
                dpi = dpi or PDF_DPI
                results = []
                for n in numbers:
                    bitmap = pdf[n - 1].render(scale=dpi / 72, grayscale=True)
                    results.append(self.read(bitmap.to_pil(), dpi))
                return results
            finally:
                pdf.close()
        with Image.open(path) as image:
            frames = []
            for i in range(getattr(image, "n_frames", 1)):
                if pages and i + 1 not in pages:
                    continue
                image.seek(i)
                frames.append(self.read(image, dpi or image_dpi(image)))
            return frames


def page_numbers(path: Path, pages: list[int] | None = None) -> list[int]:
    if path.suffix.lower() == ".pdf":
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(str(path))
        try:
            count = len(pdf)
        finally:
            pdf.close()
    else:
        with Image.open(path) as image:
            count = getattr(image, "n_frames", 1)
    return [n for n in range(1, count + 1) if not pages or n in pages]


WORKER: OCR | None = None


@contextmanager
def threads(count: int | None) -> Iterator[None]:
    """Computes with `count` threads meanwhile; None leaves their number as it is."""
    import torch

    before = torch.get_num_threads()
    if count:
        torch.set_num_threads(count)
    try:
        yield
    finally:
        torch.set_num_threads(before)


def with_parent(threads: int) -> None:
    """Makes a process of a pool compute with `threads` threads, and end when the program that started it is gone, even one that was
    killed: its processes would wait for work forever and hold their memory."""
    import torch

    def end() -> None:
        parent.join()
        os._exit(1)

    torch.set_num_threads(threads)
    if parent := multiprocessing.parent_process():
        threading.Thread(target=end, daemon=True).start()


def start_worker(options: dict, threads: int) -> None:
    global WORKER
    with_parent(threads)
    WORKER = OCR(**options)


def read_job(job: tuple[str, int, float | None]) -> list[Line]:
    path, number, dpi = job
    return WORKER.read_file(path, dpi, [number])[0]
