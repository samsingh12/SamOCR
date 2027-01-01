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


def test_unsure_runs_of_words_and_rule_rows_are_left_out_but_marks_and_figures_kept():
    from samocr.pipeline import Line, unsure
    background = Line("the with was test one", (0, 900, 600, 930), 0.5)
    dash_cell = Line("-", (500, 900, 520, 930), 0.5)
    rule_row = Line("- - - - - - - - - -", (0, 950, 600, 970), 0.9)
    em_dashes = Line("— — —", (300, 990, 600, 1020), 0.5)
    assert unsure(background, 2000) and not unsure(dash_cell, 2000) and unsure(rule_row, 2000) and not unsure(em_dashes, 2000)
    assert not unsure(Line("Total due", (0, 1100, 300, 1130), 0.65), 2000)
    assert unsure(Line("- - - - - P - -", (0, 1050, 400, 1080), 0.9), 2000) and not unsure(Line("- - 5,000", (0, 1050, 300, 1080), 0.9), 2000)
    assert not unsure(Line("2.06 11 h", (0, 1200, 300, 1230), 0.5), 2000) and unsure(Line("2.06 11 h", (0, 1200, 300, 1230), 0.3), 2000)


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
        source = "detector.pt" if name.startswith("detector") else "recognizer.pt"
        (model_folder / name).write_bytes((model_folder / source).read_bytes())
        return model_folder / name

    monkeypatch.setattr(P, "fetch", fetch)
    monkeypatch.setattr(P, "cache_dir", lambda: model_folder / "elsewhere")
    assert OCR(model_folder).edges is None and fetched == []
    monkeypatch.setattr(P, "cache_dir", lambda: model_folder)
    second, photo = P.SECOND_LOOKS["standard"], P.PHOTO_FILE
    ocr = OCR(model_folder, edge_check=False)
    assert ocr.edges is None and ocr.photo_detector is not None and fetched == [photo, second]
    assert OCR(model_folder).edges is not None and fetched == [photo, second, "edges.pt"]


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
        source = "detector.pt" if name.startswith("detector") else "recognizer.pt"
        (model_folder / name).write_bytes((model_folder / source).read_bytes())
        return model_folder / name

    monkeypatch.setattr(P, "fetch", fetch)
    monkeypatch.setattr(P, "cache_dir", lambda: model_folder / "elsewhere")
    with pytest.raises(FileNotFoundError):
        OCR(model_folder, edge_check=False, quality=quality)
    assert fetched == []
    monkeypatch.setattr(P, "cache_dir", lambda: model_folder)
    ocr = OCR(model_folder, edge_check=False, quality=quality)
    own = [P.PHOTO_FILE, P.RECOGNIZERS[quality]] + [P.SECOND_LOOKS[q] for q in [quality] if q in P.SECOND_LOOKS]
    assert fetched == own and ocr.options["quality"] == quality
    assert OCR(model_folder, edge_check=False).options["quality"] == "standard" and fetched == own + [P.SECOND_LOOKS["standard"]]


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


def test_a_piece_read_twice_where_two_lines_of_a_row_overlap_is_kept_once():
    item = P.Line("Item", (59, 390, 136, 434), 1.0, 3, words=[P.Word("Item", (59, 390, 136, 430), 1.0)])
    qty = P.Line("Qty Pr", (128, 383, 281, 433), 0.99, 3, words=[P.Word("Qty", (150, 390, 210, 430), 0.99), P.Word("Pr", (262, 390, 281, 430), 0.6)])
    price = P.Line("Price", (262, 387, 343, 433), 1.0, 3, words=[P.Word("Price", (262, 390, 343, 430), 1.0)])
    out = P.read_once([item, qty, price])
    assert [line.text for line in out] == ["Item", "Qty", "Price"]
    assert out[1].box == (150, 383, 210, 433) and [w.text for w in out[1].words] == ["Qty"]
    paper = P.Line("Paper", (59, 500, 163, 543), 1.0, 4, words=[P.Word("Paper", (59, 500, 163, 540), 1.0)])
    tail = P.Line("or", (144, 495, 163, 543), 0.9, 4, words=[P.Word("or", (144, 500, 163, 540), 0.9)])
    assert [line.text for line in P.read_once([paper, tail])] == ["Paper"]
    assert P.read_once([item, price]) == [item, price]
    below = P.Line("Pr", (262, 405, 281, 445), 0.6, 4, words=[P.Word("Pr", (262, 410, 281, 445), 0.6)])
    assert [line.text for line in P.read_once([price, below])] == ["Price", "Pr"]


def test_a_box_sign_inside_a_word_of_the_line_beside_it_is_not_a_piece_read_twice():
    def wire() -> P.Line:
        return P.Line("\u2610 Wire", (426, 919, 526, 942), 0.9, 34, words=[P.Word("\u2610", (426, 919, 432, 942), 0.61), P.Word("Wire", (488, 919, 526, 942), 0.97)])

    ach = P.Line("Method ACH", (279, 920, 431, 941), 1.0, 34, words=[P.Word("Method", (279, 920, 345, 941), 1.0), P.Word("ACH", (365, 920, 431, 941), 1.0)])
    assert [line.text for line in P.read_once([ach, wire()])] == ["Method ACH", "\u2610 Wire"]
    again = P.Line("\u2610", (426, 919, 434, 942), 0.5, 34, words=[P.Word("\u2610", (426, 919, 434, 942), 0.5)])
    assert [line.text for line in P.read_once([wire(), again])] == ["\u2610 Wire"]
    junk = P.Line("Type \ufffd", (150, 602, 231, 629), 1.0, 17, words=[P.Word("Type", (150, 602, 194, 629), 1.0), P.Word("\ufffd", (217, 602, 231, 629), 0.37)])
    ticked = P.Line("\u2611 Corporation", (217, 603, 361, 628), 1.0, 17,
                    words=[P.Word("\u2611", (217, 603, 238, 628), 0.31), P.Word("Corporation", (250, 603, 361, 628), 1.0)])
    assert [line.text for line in P.read_once([junk, ticked])] == ["Type", "\u2611 Corporation"]


def test_a_box_sign_with_no_square_found_takes_its_state_from_the_page_or_is_left_out():
    from samocr.boxes import EMPTY, OWN, TICKED
    from samocr.pipeline import settle
    from samocr.words import Glyphs

    def page(ticked):
        out = np.full((300, 600), 255, np.uint8)
        if ticked is not None:
            out[104:136, 114:117] = out[104:136, 143:146] = out[104:107, 114:146] = out[133:136, 114:146] = 0
            if ticked:
                out[110:130, 120:140] = 0
        return out

    glyphs = Glyphs("\u2610 Yes", np.array([40.0, 52, 60, 68, 76]), np.ones(5), np.zeros(320, bool))
    box = (100, 100, 400, 140)
    assert settle(OWN + " Yes", glyphs, box, 0.0, page(True), False) == TICKED + " Yes"
    assert settle(OWN + " Yes", glyphs, box, 0.0, page(False), False) == EMPTY + " Yes"
    assert settle(OWN + " Yes", glyphs, box, 0.0, page(None), False) == "Yes"


def test_an_s_before_an_amount_is_a_dollar_sign():
    def piece(text: str, x: float, y: float) -> P.Line:
        words = [P.Word(t, (x + 60 * k, y, x + 60 * k + 10 * len(t), y + 20), 0.9) for k, t in enumerate(text.split())]
        return P.Line(text, (x, y, words[-1].box[2], y + 20), 0.9, 0, None, words)

    lines = [piece("Sales", 0, 0), piece("S", 300, 0), piece("1,250", 340, 0), piece("$", 300, 40), piece("90", 340, 40), piece("S", 300, 80), piece("77", 340, 80),
             piece("S 4", 600, 0), piece("S1,300", 700, 0), piece("S", 900, 120)]
    assert [line.text for line in P.dollar_signs(lines)] == ["Sales", "$", "1,250", "$", "90", "$", "77", "S 4", "$1,300", "S"]


def test_a_grain_of_dirt_is_not_a_digit():
    from samocr.pipeline import specks

    page = np.full((400, 400), 235, np.uint8)
    page[50:53, 50:52] = 90
    page[120:122, 60:70] = 90
    page[190:210, 64:68] = 90
    page[260:264, 60:63] = 90
    boxes = [(40, 40, 62, 62), (55, 110, 75, 132), (55, 190, 75, 210), (55, 250, 75, 272), (100, 40, 300, 62)]
    read = [("2", 0.5), ("-", 0.6), ("1", 0.6), (".", 0.5), ("A line of its own", 0.99)]
    assert specks(page, boxes, read) == {0}
    assert specks(page, boxes, [("2", 0.95), *read[1:]]) == set()


class LoneReader:
    def __init__(self, text: str):
        self.text, self.seen = text, []

    def read(self, images):
        self.seen += [im.shape for im in images]
        return [(self.text, 0.9, P.Glyphs(self.text, np.array([im.shape[1] / 2]), np.array([0.9]), np.zeros(im.shape[1], bool)))
                for im in images]


def test_a_short_crop_read_as_nothing_is_read_again_with_white_paper():
    crop = np.full((30, 24), 170, np.uint8)
    crop[6:24, 8:16] = 60
    white = P.whitened(crop)
    assert white.shape == (30, 24 + 2 * round(P.LONE_MARGIN * 30))
    assert white[0, 0] == 255 and white[10, 15 + 10] == 0
    nothing = ("", 0.0, P.Glyphs("", np.zeros(0), np.zeros(0), np.zeros(24, bool)))
    wide = np.full((30, 90), 170, np.uint8)
    reader = LoneReader("0")
    read = P.OCR.lone_again(type("Page", (), {"recognizer": reader})(), [crop, wide], [nothing, nothing])
    assert reader.seen == [white.shape]
    assert read[0][0] == "0" and abs(float(read[0][2].centers[0]) - 12) < 1e-6
    assert read[1][0] == ""


def test_letters_from_a_second_reading_of_a_short_crop_are_not_kept():
    crop = np.full((30, 24), 170, np.uint8)
    nothing = ("", 0.0, P.Glyphs("", np.zeros(0), np.zeros(0), np.zeros(24, bool)))
    read = P.OCR.lone_again(type("Page", (), {"recognizer": LoneReader("eth")})(), [crop], [nothing])
    assert read[0][0] == ""


def test_a_short_crop_with_only_specks_is_not_read_again():
    crop = np.full((30, 24), 250, np.uint8)
    crop[14, 11] = 148
    nothing = ("", 0.0, P.Glyphs("", np.zeros(0), np.zeros(0), np.zeros(24, bool)))
    reader = LoneReader("1")
    read = P.OCR.lone_again(type("Page", (), {"recognizer": reader})(), [crop], [nothing])
    assert reader.seen == [] and read[0][0] == ""


def strokes(page, box, value):
    x0, y0, x1, y1 = box
    for x in range(x0 + 2, x1 - 2, 8):
        page[y0 + 4:y1 - 4, x:x + 2] = value


def test_dark_ground_and_light_print_on_it():
    page = np.full((320, 320), 250, np.uint8)
    assert not P.dark_ground(page)
    page[:120, :] = 30
    assert P.dark_ground(page)
    page[150:200, :] = 110
    strokes(page, (10, 10, 200, 60), 240)
    strokes(page, (10, 150, 200, 200), 20)
    assert P.light_print(page, (10, 10, 200, 60))
    assert not P.light_print(page, (10, 150, 200, 200))


def test_light_lines_keep_line_shapes_of_light_print_and_give_way_to_dark_lines(monkeypatch):
    """12-30: a dark flock of sheep lit up as one tall box on the inverted page; dim receipts hold dark print on grey paper."""
    page = np.full((400, 400), 250, np.uint8)
    page[:200, :] = 30
    title, flock, piece, below, beside = (20, 20, 300, 60), (20, 80, 150, 190), (40, 25, 90, 55), (20, 300, 300, 340), (20, 120, 380, 160)
    strokes(page, title, 240)
    strokes(page, flock, 240)
    strokes(page, below, 20)
    strokes(page, beside, 240)
    page[125:155, 25:205] = 120
    dark_line = (25, 125, 205, 155)
    strokes(page, dark_line, 10)
    monkeypatch.setattr(P, "score_maps", lambda finder, image, scale: (None, None, 1.0))
    monkeypatch.setattr(P, "page_text_height", lambda scores, heights, shrink=1.0: 0.0)
    monkeypatch.setattr(P, "boxes_from_maps", lambda s, h, f, image: [(title, 0.0), (flock, 0.0), (below, 0.0), (beside, 0.0)])
    got = [box for box, _ in P.OCR.light_lines(type("S", (), {"finder": None, "shrink": 1.0, "_maps": P.OCR._maps, "_in_range": P.OCR._in_range, "_target": P.OCR._target})(), 255 - page, 1.0, [(piece, 0.0), (dark_line, 0.0)])]
    assert got == [title]


def test_page_text_height_measures_line_shapes_only_when_the_size_would_change():
    scores = np.zeros((120, 120), np.float32)
    heights = np.zeros_like(scores)
    scores[100:102, 10:110] = 1.0
    heights[100:102, 10:110] = np.log(5.0)
    assert abs(P.page_text_height(scores, heights) - 20.0) < 1e-3
    scores[5:85, 5:85] = 1.0
    heights[5:85, 5:85] = np.log(300.0)
    assert abs(P.page_text_height(scores, heights) - 20.0) < 1e-3


def can_count_in_8_bit():
    import torch

    net = torch.nn.Sequential(torch.nn.Linear(4, 3))
    return P.eight_bit(net) is not net


def test_light_sees_the_page_smaller_and_counts_in_8_bit_while_standard_stays_as_it_was(model_folder):
    import torch
    (model_folder / "recognizer_light.pt").write_bytes((model_folder / "recognizer.pt").read_bytes())
    eight_bit = lambda ocr: any(isinstance(m, torch.ao.nn.quantized.dynamic.Linear) for m in ocr.recognizer.model.modules())
    small = OCR(model_folder, edge_check=False, quality="light")
    assert small.shrink == P.SHRINK["light"] < 1 and eight_bit(small) == can_count_in_8_bit()
    assert small._in_range(P.HEIGHT_RANGE[0] * small.shrink) and not small._in_range(P.HEIGHT_RANGE[0] * small.shrink - 0.5)
    assert small._target(1.0) == P.TEXT_HEIGHT * small.shrink
    plain = OCR(model_folder, edge_check=False, quality="standard")
    assert plain.shrink == 1.0 and not eight_bit(plain) and plain._target(50.0) == P.LARGE_TEXT_HEIGHT


def test_eight_bit_is_quiet_and_falls_back(monkeypatch):
    import warnings

    import torch

    from samocr import pipeline

    net = torch.nn.Sequential(torch.nn.Linear(4, 3))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        small = pipeline.eight_bit(net)
    assert (small is not net) == can_count_in_8_bit()
    assert torch.allclose(small(torch.ones(1, 4)), net(torch.ones(1, 4)), atol=0.05)

    def gone(*a, **k):
        raise NotImplementedError

    monkeypatch.setattr(torch.ao.quantization, "quantize_dynamic", gone)
    assert pipeline.eight_bit(net) is net
