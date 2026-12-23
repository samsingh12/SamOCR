import numpy as np

from samocr.boxes import EMPTY, TICKED, find, mark, tidy


def page_with_boxes(ticked: list[bool]) -> np.ndarray:
    page = np.full((300, 600), 255, np.uint8)
    for k, on in enumerate(ticked):
        x0, y0, s = 60 + 150 * k, 120, 28
        page[y0:y0 + s + 1, x0:x0 + 2] = page[y0:y0 + s + 1, x0 + s - 1:x0 + s + 1] = 0
        page[y0:y0 + 2, x0:x0 + s + 1] = page[y0 + s - 1:y0 + s + 1, x0:x0 + s + 1] = 0
        if on:
            for d in range(6, s - 6):
                page[y0 + d, x0 + d:x0 + d + 3] = page[y0 + d, x0 + s - d - 3:x0 + s - d] = 0
    return page


def test_boxes_and_their_marks_are_found():
    found = sorted(find(page_with_boxes([False, True, False]), 200 / 72), key=lambda b: b["box"][0])
    assert [b["checked"] for b in found] == [False, True, False]
    assert all(b["twin"] for b in found)


def test_a_box_read_as_a_sign_gets_its_state():
    square = {"box": (60, 120, 88, 148), "checked": True, "twin": False}
    assert mark("\ufffd Yes", (55, 115, 160, 150), [square]) == TICKED + " Yes"


def test_a_lone_box_without_a_sign_is_left_out():
    square = {"box": (60, 120, 88, 148), "checked": True, "twin": False}
    assert mark("Yes", (95, 115, 160, 150), [square]) == "Yes"


def test_a_box_beside_others_is_written_before_its_word():
    square = {"box": (60, 120, 88, 148), "checked": False, "twin": True}
    assert mark("Male", (95, 115, 160, 150), [square]) == EMPTY + " Male"


def test_stray_marks_of_a_tick_are_dropped():
    assert tidy(f"{EMPTY} Diabetes {TICKED} 6 Asthma") == f"{EMPTY} Diabetes {TICKED} Asthma"
    assert tidy(f"Rate it {EMPTY} 1 {TICKED} 2") == f"Rate it {EMPTY} 1 {TICKED} 2"


def test_the_thick_bowl_of_a_bold_letter_is_not_a_box():
    page = np.full((300, 600), 255, np.uint8)
    yy, xx = np.mgrid[0:300, 0:600]
    for r, ink in ((24, 0), (13, 255)):
        page[(np.abs(xx - 110) / r) ** 6 + (np.abs(yy - 150) / r) ** 6 <= 1] = ink
    page[80:174, 86:96] = 0
    x0, y0, s, w = 300, 128, 44, 7
    page[y0:y0 + s + 1, x0:x0 + s + 1] = 0
    page[y0 + w:y0 + s + 1 - w, x0 + w:x0 + s + 1 - w] = 255
    found = find(page, 200 / 72)
    assert len(found) == 1 and found[0]["box"][0] > 250
