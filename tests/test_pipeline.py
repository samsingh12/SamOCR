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
