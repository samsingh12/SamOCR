import numpy as np
import pytest
import torch
from PIL import Image

from samocr import OCR, Line, Word
from samocr import html as H
from samocr import pipeline as P
from samocr import way_up as W
from samocr.detector import LineDetector
from samocr.recognizer import LineRecognizer

TEXT = "a line of text long enough"


def toy_page(lines=14, height=600, width=400):
    """White paper with black lines of text; the dark end of a line is its beginning."""
    page = np.full((height, width), 255, np.uint8)
    for k in range(lines):
        page[40 + 36 * k:50 + 36 * k, 40:width - 40] = 100
        page[40 + 36 * k:50 + 36 * k, 40:60] = 0
    return page


def boxes_on(page):
    """The toy finder: runs of rows that hold ink; on a page lying on its side each row holds a speck of every line."""
    ink = page < 200
    if ink[:, ink.any(0)].mean() > 0 and ink.any(1).sum() > page.shape[0] / 2:
        columns = np.flatnonzero(np.diff(np.concatenate([[0], ink.any(0).astype(int), [0]])))
        return [((float(x0), float(y), float(x1), float(y + 10)), 0.0) for x0, x1 in zip(columns[::2], columns[1::2]) for y in range(50, 100, 10)]
    rows = np.flatnonzero(np.diff(np.concatenate([[0], ink.any(1).astype(int), [0]])))
    out = []
    for y0, y1 in zip(rows[::2], rows[1::2]):
        x = np.flatnonzero(ink[y0:y1].any(0))
        out.append(((float(x[0]), float(y0), float(x[-1] + 1), float(y1)), 0.0))
    return out


def toy_read(crops):
    """The toy reader: a line that begins at its dark end is read, one upside down is garbled, a speck is a letter."""
    out = []
    for crop in crops:
        if crop.shape[1] < 4 * crop.shape[0]:
            text, sure = "l", 0.6
        else:
            left, right = crop[:, :crop.shape[1] // 2].min(), crop[:, crop.shape[1] // 2:].min()
            text, sure = (TEXT, 0.99) if left < right else ("uoneɹƃ puɐ sʇɐǝɥʍ ɟo", 0.65)
        out.append((text, sure, P.Glyphs(text, np.linspace(1, max(2, len(text)), len(text)), np.full(len(text), sure), np.ones(max(4, len(text) + 2)), crop.shape[1] / max(4, len(text) + 2))))
    return out


@pytest.fixture
def ocr(tmp_path, monkeypatch):
    torch.manual_seed(0)
    detector = LineDetector(width=16, depth=1)
    torch.save({"config": detector.config, "state_dict": detector.state_dict()}, tmp_path / "detector.pt")
    recognizer = LineRecognizer(num_classes=3, dim=32, depth=1, heads=2, dropout=0.0)
    torch.save({"config": recognizer.config, "state_dict": recognizer.state_dict(), "alphabet": "abc"}, tmp_path / "recognizer.pt")
    monkeypatch.setattr(P, "score_maps", lambda model, page, scale: (page, None, 1.0))
    monkeypatch.setattr(P, "text_height", lambda scores, heights: 0.0)
    monkeypatch.setattr(P, "tilt_from_maps", lambda scores: 0.0)
    monkeypatch.setattr(P, "boxes_from_maps", lambda scores, heights, factor, page: boxes_on(page))
    monkeypatch.setattr(P, "parted", lambda page, found: found)
    monkeypatch.setattr(P, "specks", lambda page, boxes, read: set())
    out = OCR(tmp_path, tick_boxes=False, edge_check=False)
    out.looks = []
    monkeypatch.setattr(out.recognizer, "read", lambda crops: out.looks.append(len(crops)) or toy_read(crops))
    return out


def test_an_upright_page_is_read_once(ocr):
    lines = ocr.read(toy_page(), 200)
    assert [line.text for line in lines] == [TEXT] * 14 and len(ocr.looks) == 1
    assert lines[0].box == (40, 40, 360, 50) and W.lies(lines) == 0


@pytest.mark.parametrize("quarters", [1, 2, 3])
def test_a_page_lying_on_its_side_or_upside_down_is_read_the_right_way_up(ocr, quarters):
    upright = toy_page()
    lying = np.ascontiguousarray(np.rot90(upright, quarters))
    lines = ocr.read(lying, 200)
    assert [line.text for line in lines] == [TEXT] * 14 and W.lies(lines) == 4 - quarters
    for line in lines:  # the places are those on the page as it lies
        x0, y0, x1, y1 = (round(v) for v in line.box)
        assert lying[y0:y1, x0:x1].max() < 200 and lying[y0:y1, x0:x1].min() == 0
        assert len(line.words) == 6 and all(x0 - 6 <= w.box[0] and w.box[2] <= x1 + 6 and y0 - 6 <= w.box[1] and w.box[3] <= y1 + 6 for w in line.words)
    image, stood, turns = H.set_upright(Image.fromarray(lying), lines)
    assert np.array_equal(np.asarray(image), upright) and W.lies(stood) == 0 and turns == 4 - quarters
    assert [tuple(round(v) for v in line.box) for line in stood] == [(40, 40 + 36 * k, 360, 50 + 36 * k) for k in range(14)]
    ocr.turn_pages = False
    assert not any(line.text == TEXT for line in ocr.read(lying, 200))


def test_a_page_with_few_lines_is_looked_at_and_stays(ocr):
    page = toy_page(lines=2)
    assert [line.text for line in ocr.read(page, 200)] == [TEXT] * 2
    assert len(ocr.looks) == 3  # its own lines, and the page on its side both ways


def test_a_badly_read_page_stays_when_no_way_up_reads_better(ocr, monkeypatch):
    monkeypatch.setattr(ocr.recognizer, "read", lambda crops: [(t, 0.7, g) for t, _, g in toy_read(crops)])
    lines = ocr.read(toy_page(), 200)
    assert len(lines) == 14 and W.lies(lines) == 0


def test_a_line_running_up_the_margin_does_not_turn_the_page():
    margin = [("This publication is available free of charge", 0.99), ("l", 0.95), ("i", 0.99)]
    assert W.reads(margin) == 0 and W.reads(margin + [("Table 2", 0.97), ("Name", 0.98)]) == 50


def test_points_go_back_to_the_page_they_were_turned_from():
    page = np.arange(12).reshape(3, 4)
    for quarters in range(4):
        turned = np.rot90(page, quarters)
        for (i, j), value in np.ndenumerate(turned):
            (x, y), = W.laid([(j + 0.5, i + 0.5)], quarters, page.shape)
            assert page[int(y), int(x)] == value
            (u, v), = W.laid([(x, y)], 4 - quarters, turned.shape)
            assert (u, v) == (j + 0.5, i + 0.5)


def test_a_page_with_some_lines_read_whole_and_for_sure_stands():
    faint = [("l1", 0.3)] * 20
    assert W.stands(faint + [("Total amount", 0.95)] * 3) and W.ways(faint + [("Total amount", 0.95)] * 3) == (False, False)
    assert not W.stands(faint + [("Total amount", 0.95)] * 2) and not W.stands(faint * 3 + [("Total amount", 0.95)] * 3) and not W.stands(faint + [("0.6009 0.0068", 0.99)] * 9)
    assert W.ways(faint + [("Total amount", 0.95)] * 2) == (True, True)


def test_the_way_a_page_lies_is_that_of_most_of_its_letters():
    side = [Line(TEXT, (10, 10, 20, 200), 0.9, polygon=[(20, 10), (20, 200), (10, 200), (10, 10)]) for _ in range(3)]
    level = [Line("12", (10, 300, 30, 310), 0.9)]
    assert W.lies(side + level) == 1 and W.lies(level) == 0 and W.lies([]) == 0
    drawing = side + [Line(TEXT, (10, 300 + 20 * k, 200, 310 + 20 * k), 0.9) for k in range(2)]
    assert W.lies(drawing) == 0
    line = W.laid_line(Line(TEXT, (10, 20, 110, 30), 0.9, words=[Word("a", (10, 20, 15, 30), 0.9)]), 2, (400, 300))
    assert line.box == (190, 370, 290, 380) and line.polygon[0] == (290, 380) and line.words[0].box == (285, 370, 290, 380)
