from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from samocr.detector import Box, LineDetector, detect
from samocr.models import model_dir
from samocr.order import reading_order
from samocr.recognizer import Recognizer

PDF_DPI = 200
IMAGE_DPI = 300
MARGIN = 0.25


@dataclass
class Line:
    text: str
    box: Box
    confidence: float
    row: int = 0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["box"] = [round(v, 1) for v in self.box]
        d["confidence"] = round(self.confidence, 4)
        return d


def to_gray(image: np.ndarray | Image.Image) -> np.ndarray:
    if isinstance(image, Image.Image):
        image = np.asarray(image.convert("L"))
    elif image.ndim == 3:
        image = np.asarray(Image.fromarray(image).convert("L"))
    return np.ascontiguousarray(image)


def crop_line(page: np.ndarray, box: Box) -> np.ndarray | None:
    x0, y0, x1, y1 = box
    margin = MARGIN * (y1 - y0)
    crop = page[max(0, int(y0 - margin)):int(y1 + margin) + 1, max(0, int(x0 - margin)):int(x1 + margin) + 1]
    if crop.shape[0] < 4 or crop.shape[1] < 4:
        return None
    return np.ascontiguousarray(crop)


def image_dpi(image: Image.Image) -> float:
    dpi = image.info.get("dpi")
    if dpi and 100 <= float(dpi[0]) <= 1200:
        return float(dpi[0])
    return IMAGE_DPI


class OCR:
    """Line detection and recognition for page images and PDFs."""

    def __init__(self, models: str | Path | None = None, device: str = "cpu"):
        root = Path(models) if models else model_dir()
        self.detector = LineDetector.from_file(root / "detector.pt", device)
        self.recognizer = Recognizer(root / "recognizer.pt", root / "char_counts.npz", root / "words.npz", device)

    def read(self, image: np.ndarray | Image.Image, dpi: float = IMAGE_DPI) -> list[Line]:
        """Read one page image; `dpi` is the resolution it was scanned or rendered at."""
        page = to_gray(image)
        crops, boxes = [], []
        for box in detect(self.detector, page, dpi / 72):
            crop = crop_line(page, box)
            if crop is not None:
                crops.append(crop)
                boxes.append(box)
        if not crops:
            return []
        read = self.recognizer.recognize(crops)
        return [Line(read[i][0], boxes[i], read[i][1], r) for r, group in enumerate(reading_order(boxes, page.shape[1])) for i in group]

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
                frames.append(self.read(image.convert("L"), dpi or image_dpi(image)))
            return frames
