import json

import numpy as np
import pytest
import torch
from PIL import Image

from samocr import OCR
from samocr import models as M
from samocr import pipeline as P
from samocr.cli import parse_pages
from samocr.detector import LineDetector
from samocr.recognizer import LineRecognizer


@pytest.fixture
def model_folder(tmp_path):
    torch.manual_seed(0)
    detector = LineDetector(width=16, depth=1)
    torch.save({"config": detector.config, "state_dict": detector.state_dict()}, tmp_path / "detector.pt")
    recognizer = LineRecognizer(num_classes=3, dim=32, depth=1, heads=2, dropout=0.0)
    torch.save({"config": recognizer.config, "state_dict": recognizer.state_dict(), "alphabet": "abc"}, tmp_path / "recognizer.pt")
    return tmp_path


def test_ocr_reads_an_image_file(model_folder, tmp_path):
    page = np.full((200, 300), 255, np.uint8)
    page[50:70, 20:280] = 0
    Image.fromarray(page).save(tmp_path / "page.png", dpi=(144, 144))
    pages = OCR(model_folder).read_file(tmp_path / "page.png")
    assert len(pages) == 1
    for line in pages[0]:
        assert set(line.to_dict()) == {"text", "box", "confidence", "row", "polygon", "words"}


def test_pages_read_on_several_cores_match_one_at_a_time(model_folder, tmp_path):
    paths = []
    for k in range(3):
        page = np.full((120, 240), 255, np.uint8)
        page[40:60, 20 + 10 * k:200] = 0
        Image.fromarray(page).save(tmp_path / f"p{k}.png", dpi=(144, 144))
        paths.append(tmp_path / f"p{k}.png")
    ocr = OCR(model_folder)
    one = ocr.read_files(paths)
    many = ocr.read_files(paths, cores=2)
    assert [[[(line.text, line.box) for line in page] for page in pages] for pages in many] == \
        [[[(line.text, line.box) for line in page] for page in pages] for pages in one]
    assert len(many) == 3 and all(len(pages) == 1 for pages in many)


def test_parse_pages():
    assert parse_pages("1,3-5") == [1, 3, 4, 5]
    assert parse_pages(None) is None


def test_model_files_are_checked_after_download(tmp_path, monkeypatch):
    source = tmp_path / "release"
    source.mkdir()
    for name in M.FILES:
        (source / name).write_bytes(name.encode())
    sums = {name: M.sha256(source / name) for name in M.FILES}
    monkeypatch.setenv("SAMOCR_MODEL_URL", source.as_uri())
    monkeypatch.setenv("SAMOCR_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("SAMOCR_MODELS", raising=False)
    monkeypatch.setattr(M, "manifest", lambda: sums)
    monkeypatch.setattr(M, "__file__", str(tmp_path / "pkg" / "models.py"))
    folder = M.model_dir()
    assert all((folder / n).read_bytes() == n.encode() for n in M.FILES)
    (source / "words.npz").write_bytes(b"changed")
    (folder / "words.npz").unlink()
    with pytest.raises(RuntimeError):
        M.model_dir()
    json.dumps(sums)


def test_unchanged_files_come_from_an_older_model_set(tmp_path, monkeypatch):
    old = tmp_path / "cache" / "samocr" / "models-v0"
    old.mkdir(parents=True)
    for name in M.FILES:
        (old / name).write_bytes(name.encode())
    sums = {name: M.sha256(old / name) for name in M.FILES}
    fetched = []
    monkeypatch.setenv("SAMOCR_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("SAMOCR_MODELS", raising=False)
    monkeypatch.setattr(M, "manifest", lambda: sums)
    monkeypatch.setattr(M, "__file__", str(tmp_path / "pkg" / "models.py"))
    monkeypatch.setattr(M, "download", lambda name, target, expected: fetched.append(name))
    folder = M.model_dir()
    assert folder.name == M.MODEL_VERSION and fetched == []
    assert all((folder / n).read_bytes() == n.encode() for n in M.FILES)


def test_points_of_a_turned_page_come_back_to_where_they_were():
    page = np.full((300, 500), 255, np.uint8)
    page[90:94, 400:404] = 0
    for angle in (7.0, -12.0):
        turned = P.turn(page, angle)
        ys, xs = np.where(turned < 128)
        (x, y), = P.turn_back([(xs.mean() + 0.5, ys.mean() + 0.5)], angle, turned.shape, page.shape)
        assert abs(x - 402) < 1.5 and abs(y - 92) < 1.5


def test_a_sloping_line_is_cut_level():
    page = np.full((300, 600), 255, np.uint8)
    for x in range(100, 500):
        y = round(150 - 0.2 * (x - 300))
        page[y - 4:y + 5, x] = 0
    crop = P.crop_line(page, (100, 135, 500, 165), -0.2)
    dark = crop < 128
    assert dark[crop.shape[0] // 2 - 1, 20:-20].mean() > 0.98
    assert not dark[:8].any() and not dark[-8:].any()


def test_corners_follow_the_slope():
    a, b, c, d = P.corners((0, 0, 100, 20), 0.5)
    assert abs((b[1] - a[1]) / (b[0] - a[0]) - 0.5) < 1e-6
    assert abs(np.hypot(d[0] - a[0], d[1] - a[1]) - 20) < 1e-6
    assert P.corners((0, 0, 100, 20)) == [(0, 0), (100, 0), (100, 20), (0, 20)]


def test_photos_are_turned_upright():
    image = Image.new("L", (40, 20), 255)
    exif = image.getexif()
    exif[0x0112] = 6
    image.info["exif"] = exif.tobytes()
    assert P.to_gray(image).shape == (40, 20)


def test_unsure_lines_are_left_out_and_page_numbers_kept():
    from samocr.pipeline import Line, Word, unsure
    sure = Line("Chapter one", (0, 500, 300, 530), 0.95)
    texture = Line("0000 0000", (0, 0, 300, 30), 0.3, words=[Word("0000", (0, 0, 140, 30), 0.6), Word("0000", (160, 0, 300, 30), 0.5)])
    one_sure_word = Line("Name: Ana", (0, 600, 300, 630), 0.3,
                         words=[Word("Name:", (0, 600, 140, 630), 0.995), Word("Ana", (160, 600, 300, 630), 0.2)])
    page_number = Line("17", (900, 1960, 940, 1990), 0.3)
    number_mid_page = Line("17", (900, 1000, 940, 1030), 0.3)
    assert not unsure(sure, 2000) and unsure(texture, 2000) and not unsure(one_sure_word, 2000)
    assert not unsure(page_number, 2000) and unsure(number_mid_page, 2000)


def test_numbers_at_the_edges_that_a_second_reading_finds_no_digit_in_are_left_out():
    class Second:
        def __init__(self, texts):
            self.texts, self.asked = texts, 0

        def read(self, crops):
            self.asked += len(crops)
            return [(text, 0.9, None) for text in self.texts[:len(crops)]]

    ocr = OCR.__new__(OCR)
    ocr.edges = Second(["", "12"])
    boxes = [(10, 2, 60, 12), (10, 188, 40, 198), (10, 90, 60, 100), (10, 4, 300, 14), (10, 6, 50, 16)]
    read = [("01010)", 0.9, None), ("12", 0.9, None), ("7", 0.9, None), ("Unit 1 Lesson 2", 0.9, None), ("Name", 0.9, None)]
    assert ocr.decoration([None] * 5, boxes, read, 200) == ({0}, {})
    assert ocr.edges.asked == 2
    ocr.edges = None
    assert ocr.decoration([None] * 5, boxes, read, 200) == (set(), {})


def test_rows_of_ornaments_and_icons_in_front_of_words_at_the_edges_are_read_again():
    class Second:
        def read(self, crops):
            return [(text, 0.9, None) for text in ("", "PRESENT", "4 Fractions", "")[:len(crops)]]

    ocr = OCR.__new__(OCR)
    ocr.edges = Second()
    boxes = [(10, 2, 300, 12), (10, 8, 120, 18), (10, 190, 200, 199), (10, 100, 300, 110)]
    read = [("0 0 0 3 0 0 0 3", 0.9, None), ("3 PRESENT", 0.9, None), ("4 Fractions", 0.9, None), ("0 0 0 3 0 0 0 3", 0.9, None)]
    assert ocr.decoration([None] * 4, boxes, read, 200) == ({0}, {1: "PRESENT"})


def test_a_page_count_at_the_edge_read_as_one_number_takes_the_second_reading():
    class Second:
        def read(self, crops):
            return [(text, 0.9, None) for text in ("2 of 3", "2013", "1 of 2")[:len(crops)]]

    ocr = OCR.__new__(OCR)
    ocr.edges = Second()
    boxes = [(90, 190, 120, 199), (10, 188, 40, 198), (10, 2, 60, 12)]
    read = [("2013", 0.9, None), ("2013", 0.9, None), ("1 of 2", 0.9, None)]
    assert ocr.decoration([None] * 3, boxes, read, 200) == (set(), {0: "2 of 3"})


def test_the_edge_reader_is_fetched_only_into_the_download_folder(model_folder, monkeypatch):
    fetched = []

    def fetch(name):
        fetched.append(name)
        (model_folder / name).write_bytes((model_folder / "recognizer.pt").read_bytes())
        return model_folder / name

    monkeypatch.setattr(P, "fetch", fetch)
    monkeypatch.setattr(P, "cache_dir", lambda: model_folder / "elsewhere")
    assert OCR(model_folder).edges is None and fetched == []
    monkeypatch.setattr(P, "cache_dir", lambda: model_folder)
    assert OCR(model_folder, edge_check=False).edges is None and fetched == []
    assert OCR(model_folder).edges is not None and fetched == ["edges.pt"]


def test_icon_buttons_read_as_numbers_in_front_of_their_words():
    assert P.icons("3 VIDEO 2 ACTIVITY") == "VIDEO ACTIVITY"
    assert P.icons("6. ACTIVITY") == "ACTIVITY"
    assert P.icons("1 of 2") is None
    assert P.icons("3 Lesson 4") is None
    assert P.icons("PRESENT") is None


@pytest.mark.parametrize("quality", ["light", "large"])
def test_light_and_large_recognizers_are_read_from_their_own_files_and_fetched_only_into_the_download_folder(model_folder, monkeypatch, quality):
    fetched = []

    def fetch(name):
        fetched.append(name)
        (model_folder / name).write_bytes((model_folder / "recognizer.pt").read_bytes())
        return model_folder / name

    monkeypatch.setattr(P, "fetch", fetch)
    monkeypatch.setattr(P, "cache_dir", lambda: model_folder / "elsewhere")
    with pytest.raises(FileNotFoundError):
        OCR(model_folder, edge_check=False, quality=quality)
    assert fetched == []
    monkeypatch.setattr(P, "cache_dir", lambda: model_folder)
    ocr = OCR(model_folder, edge_check=False, quality=quality)
    assert fetched == [P.RECOGNIZERS[quality]] and ocr.options["quality"] == quality
    assert OCR(model_folder, edge_check=False).options["quality"] == "standard" and fetched == [P.RECOGNIZERS[quality]]


def test_the_large_recognizer_is_copied_from_an_older_set_that_had_it_as_recognizer_pt(tmp_path, monkeypatch):
    old = tmp_path / "cache" / "samocr" / "models-v0"
    old.mkdir(parents=True)
    (old / "recognizer.pt").write_bytes(b"large")
    monkeypatch.setenv("SAMOCR_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(M, "manifest", lambda: {"recognizer_large.pt": M.sha256(old / "recognizer.pt")})
    monkeypatch.setattr(M, "download", lambda name, target, expected: pytest.fail(f"{name} was downloaded"))
    assert M.fetch("recognizer_large.pt").read_bytes() == b"large"


def test_an_unknown_quality_is_refused(model_folder):
    with pytest.raises(ValueError):
        OCR(model_folder, quality="high")
