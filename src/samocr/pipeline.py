from __future__ import annotations

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from samocr import boxes as tick_boxes
from samocr.detector import Box, LineDetector, boxes_from_maps, score_maps, text_height, tilt_from_maps
from samocr.models import fetch, model_dir
from samocr.order import reading_order
from samocr.recognizer import Recognizer
from samocr.words import Glyphs
from samocr.words import spans as word_spans

PDF_DPI = 200
PAGE_LENGTH = 11
TEXT_HEIGHT = 20
HEIGHT_RANGE = (10, 45)
MARGIN = 0.25
MIN_TILT = 1.0
TURNS = 4
QUALITIES = ("standard", "high")
HIGH = "recognizer_high.pt"
SIGNS = (tick_boxes.TICKED, tick_boxes.EMPTY)

Point = tuple[float, float]


def corners(box: Box, slope: float = 0.0) -> list[Point]:
    """The corners from the top left, clockwise, of a line's box turned to its slope."""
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
    """Turn a page counterclockwise by `angle` degrees; the new corners take the color of the paper."""
    image = Image.fromarray(page).rotate(angle, Image.BICUBIC, expand=True, fillcolor=int(np.median(page)))
    return np.ascontiguousarray(image)


def turn_back(points: list[Point], angle: float, turned: tuple[int, ...], page: tuple[int, ...]) -> list[Point]:
    """Points of a turned page (shape `turned`) in the coordinates of the page before `turn` (shape `page`)."""
    cos, sin = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    out = []
    for x, y in points:
        dx, dy = x - turned[1] / 2, y - turned[0] / 2
        out.append((float(cos * dx - sin * dy + page[1] / 2), float(sin * dx + cos * dy + page[0] / 2)))
    return out


def along(box: Box, slope: float, u: float, v: float) -> Point:
    """A point of the line image `crop_line` cut for `box` (u: its column; v: 0 at the line's top, 1 at its bottom) on the page."""
    x0, y0, x1, y1 = box
    margin = MARGIN * (y1 - y0)
    if not slope:
        return (u + max(0, int(x0 - margin)), y0 + v * (y1 - y0))
    length = float(np.hypot(1, slope))
    c, s = 1 / length, slope / length
    w, h = (x1 - x0) * length + 2 * margin, y1 - y0 + 2 * margin
    t = margin + v * (y1 - y0)
    return (c * u - s * t + (x0 + x1) / 2 - c * w / 2 + s * h / 2, s * u + c * t + (y0 + y1) / 2 - s * w / 2 - c * h / 2)


def polygon_box(polygon: list[Point], shape: tuple[int, ...]) -> Box:
    xs, ys = zip(*polygon)
    return (max(0.0, min(xs)), max(0.0, min(ys)), min(float(shape[1]), max(xs)), min(float(shape[0]), max(ys)))


def line_words(text: str, glyphs: Glyphs, box: Box, slope: float, squares: list[dict]) -> list[tuple[str, list[Point], float]]:
    """The words of a line's final text with their corners on the page and their confidence: a read word where its letters were read,
    a tick-box sign on its box, anything else spread evenly along the line."""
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


def mark_boxes(texts: list[str], boxes: list[Box], squares: list[dict]) -> tuple[list[str], dict[int, list[dict]]]:
    """Each tick box written into the text of the line whose row it stands in, as a ticked or empty box sign; also the boxes of each line."""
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


class OCR:
    """Line detection and recognition for page images and PDFs."""

    def __init__(self, models: str | Path | None = None, device: str = "cpu", tick_boxes: bool = True, quality: str = "standard"):
        if quality not in QUALITIES:
            raise ValueError(f"quality must be one of: {', '.join(QUALITIES)}")
        self.options = {"models": models, "device": device, "tick_boxes": tick_boxes, "quality": quality}
        root = Path(models) if models else model_dir()
        self.detector = LineDetector.from_file(root / "detector.pt", device)
        self.tick_boxes = tick_boxes
        recognizer = root / "recognizer.pt"
        if quality == "high":
            recognizer = root / HIGH
            if not recognizer.exists() and not models and not os.environ.get("SAMOCR_MODELS"):
                recognizer = fetch(HIGH)
        self.recognizer = Recognizer(recognizer, root / "char_counts.npz", root / "words.npz", device)

    def read(self, image: np.ndarray | Image.Image, dpi: float | None = None) -> list[Line]:
        """Read one page image; `dpi` is the resolution it was scanned or rendered at, if known."""
        original = page = to_gray(image)
        scale = (dpi or max(page.shape) / PAGE_LENGTH) / 72
        scores, heights, factor = score_maps(self.detector, page, scale)
        height = text_height(scores, heights)
        if height and not HEIGHT_RANGE[0] <= height <= HEIGHT_RANGE[1]:
            scale *= height / TEXT_HEIGHT
            scores, heights, factor = score_maps(self.detector, page, scale)
        angle = 0.0
        for _ in range(TURNS):
            tilt = tilt_from_maps(scores)
            if abs(tilt) < MIN_TILT:
                break
            angle += tilt
            page = turn(original, angle)
            scores, heights, factor = score_maps(self.detector, page, scale)
        crops, boxes, slopes = [], [], []
        for box, slope in boxes_from_maps(scores, heights, factor, page):
            crop = crop_line(page, box, slope)
            if crop is not None:
                crops.append(crop)
                boxes.append(box)
                slopes.append(slope)
        if not crops:
            return []
        read = self.recognizer.read(crops)
        texts = [text for text, *_ in read]
        squares: dict[int, list[dict]] = {}
        if self.tick_boxes:
            texts, squares = mark_boxes(texts, boxes, tick_boxes.find(page, scale))
        lines = []
        for r, group in enumerate(reading_order(boxes, page.shape[1], slopes, texts)):
            for i in group:
                polygon = corners(boxes[i], slopes[i])
                found = line_words(texts[i], read[i][2], boxes[i], slopes[i], squares.get(i, []))
                if angle:
                    polygon = turn_back(polygon, angle, page.shape, original.shape)
                    found = [(w, turn_back(p, angle, page.shape, original.shape), c) for w, p, c in found]
                box = polygon_box(polygon, original.shape) if angle or slopes[i] else boxes[i]
                words = [Word(w, polygon_box(p, original.shape), c, p) for w, p, c in found]
                lines.append(Line(texts[i], box, read[i][1], r, polygon, words))
        return lines

    def read_files(self, paths: list[str | Path], dpi: float | None = None, pages: list[int] | None = None,
                   cores: int | None = None) -> list[list[list[Line]]]:
        """Read image files and PDFs: for each file, its pages (`pages` counts from 1 in every file). With `cores`, that many cores are used:
        pages are read at the same time, each in its own process, and with fewer pages than cores each page gets more threads. Without it,
        one page at a time with PyTorch's own number of threads."""
        if not cores:
            return [self.read_file(path, dpi, pages) for path in paths]
        numbers = [page_numbers(Path(path), pages) for path in paths]
        jobs = [(str(path), n, dpi) for path, ns in zip(paths, numbers) for n in ns]
        processes = max(1, min(cores, len(jobs)))
        threads = max(1, cores // processes)
        if processes == 1:
            import torch

            before = torch.get_num_threads()
            torch.set_num_threads(threads)
            try:
                done = [self.read_file(path, dpi, [n])[0] for path, n, dpi in jobs]
            finally:
                torch.set_num_threads(before)
        else:
            spawn = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(processes, mp_context=spawn, initializer=start_worker, initargs=(self.options, threads)) as pool:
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
    """The pages of an image file or PDF that are read, counting from 1."""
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


def start_worker(options: dict, threads: int) -> None:
    global WORKER
    import torch

    torch.set_num_threads(threads)
    WORKER = OCR(**options)


def read_job(job: tuple[str, int, float | None]) -> list[Line]:
    path, number, dpi = job
    return WORKER.read_file(path, dpi, [number])[0]
