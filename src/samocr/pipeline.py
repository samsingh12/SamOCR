from __future__ import annotations

import multiprocessing
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from samocr import boxes as tick_boxes
from samocr.detector import Box, LineDetector, boxes_from_maps, score_maps, text_height, tilt_from_maps
from samocr.models import cache_dir, fetch, model_dir
from samocr.order import reading_order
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
OVERLAP = 0.2
DOUBLE = 0.5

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


def overlaps(a: Box, b: Box, share: float = OVERLAP) -> bool:
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return w > 0 and h > 0 and w * h > share * smaller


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


def unsure(line: Line, height: int) -> bool:
    if line.confidence >= UNSURE_BELOW or any(word.confidence >= SURE_WORD for word in line.words):
        return False
    _, y0, _, y1 = line.box
    folio = (y1 < FOLIO_EDGE * height or y0 > (1 - FOLIO_EDGE) * height) and len(line.text) <= FOLIO_LENGTH
    return not (folio and any(c.isdigit() for c in line.text))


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


class OCR:
    """Line detection and recognition for page images and PDFs."""

    def __init__(self, models: str | Path | None = None, device: str = "cpu", tick_boxes: bool = True, keep_unsure: bool = False,
                 edge_check: bool = True, quality: str = "standard"):
        if quality not in QUALITIES:
            raise ValueError(f"quality must be one of: {', '.join(QUALITIES)}")
        self.options = {"models": models, "device": device, "tick_boxes": tick_boxes, "keep_unsure": keep_unsure, "edge_check": edge_check,
                        "quality": quality}
        root = Path(models) if models else model_dir()
        self.detector = LineDetector.from_file(root / "detector.pt", device)
        self.tick_boxes = tick_boxes
        self.keep_unsure = keep_unsure
        name = RECOGNIZERS[quality]
        recognizer = root / name
        if not recognizer.exists() and root == cache_dir():
            recognizer = fetch(name)
        if not recognizer.exists():
            raise FileNotFoundError(f"quality='{quality}' needs {name} in {root}")
        self.recognizer = Recognizer(recognizer, root / "char_counts.npz", root / "words.npz", device)
        edges = root / "edges.pt"
        if edge_check and not edges.exists() and root == cache_dir():
            edges = fetch("edges.pt")
        self.edges = Recognizer(edges, root / "char_counts.npz", root / "words.npz", device) if edge_check and edges.exists() else None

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
        """Read one page image; `dpi` is the resolution it was scanned or rendered at, if known."""
        original = page = to_gray(image)
        scale = (dpi or max(page.shape) / PAGE_LENGTH) / 72
        scores, heights, factor = score_maps(self.detector, page, scale)
        height, first = text_height(scores, heights), None
        if height and not HEIGHT_RANGE[0] <= height <= HEIGHT_RANGE[1]:
            first = scores, heights, factor
            scale *= height / (TEXT_HEIGHT if height < HEIGHT_RANGE[0] else LARGE_TEXT_HEIGHT)
            scores, heights, factor = score_maps(self.detector, page, scale)
        angle = 0.0
        for _ in range(TURNS):
            tilt = tilt_from_maps(scores)
            if abs(tilt) < MIN_TILT:
                break
            angle += tilt
            page = turn(original, angle)
            scores, heights, factor = score_maps(self.detector, page, scale)
        found = boxes_from_maps(scores, heights, factor, page)
        if first is not None and not angle and KEEP_FIRST:
            taken = [box for box, _ in found]
            found += [(box, slope) for box, slope in boxes_from_maps(*first, page)
                      if HEIGHT_RANGE[0] <= (box[3] - box[1]) * first[2] <= HEIGHT_RANGE[1] and not any(overlaps(box, other) for other in taken)]
        crops, boxes, slopes = [], [], []
        for box, slope in found:
            crop = crop_line(page, box, slope)
            if crop is not None:
                crops.append(crop)
                boxes.append(box)
                slopes.append(slope)
        if not crops:
            return []
        read = self.recognizer.read(crops)
        drop, trim = self.decoration(crops, boxes, read, page.shape[0])
        texts = [trim.get(i, text) for i, (text, *_) in enumerate(read)]
        if drop:
            keep = [i for i in range(len(crops)) if i not in drop]
            crops, boxes, slopes, read, texts = ([part[i] for i in keep] for part in (crops, boxes, slopes, read, texts))
            if not crops:
                return []
        squares: dict[int, list[dict]] = {}
        if self.tick_boxes:
            texts = [text.translate(tick_boxes.OWNED) for text in texts]
            texts, squares = mark_boxes(texts, boxes, tick_boxes.find(page, scale))
            texts = [settle(text, read[i][2], boxes[i], slopes[i], page, i in squares) if tick_boxes.OWN in text else text
                     for i, text in enumerate(texts)]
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
        lines = read_once(lines)
        return lines if self.keep_unsure else [line for line in lines if not unsure(line, original.shape[0])]

    def read_files(self, paths: list[str | Path], dpi: float | None = None, pages: list[int] | None = None,
                   cores: int | None = None) -> list[list[list[Line]]]:
        """Read image files and PDFs, the pages of each; with `cores`, that many pages are read at the same time."""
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
