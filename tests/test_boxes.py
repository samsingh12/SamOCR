import numpy as np

from samocr.boxes import EMPTY, TICKED, find, look, mark, tidy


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


def test_the_loop_of_a_digit_is_not_a_box_before_its_word():
    square = {"box": (98, 125, 108, 135), "checked": False, "twin": True}
    assert mark("89.100", (95, 115, 190, 152), [square]) == "89.100"


def test_a_box_sign_is_followed_by_one_space():
    square = {"box": (60, 120, 88, 148), "checked": False, "twin": True}
    assert mark(" Male", (95, 115, 160, 150), [square]) == EMPTY + " Male"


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


def page_with_one_box(style: str) -> np.ndarray:
    page = np.full((200, 300), 255, np.uint8)
    x0, y0, s, w = 120, 80, 40, 12 if style == "thick" else 3
    page[y0:y0 + s, x0:x0 + w] = page[y0:y0 + s, x0 + s - w:x0 + s] = 0
    page[y0:y0 + w, x0:x0 + s] = page[y0 + s - w:y0 + s, x0:x0 + s] = 0
    if style == "double":
        a, b = x0 + 7, x0 + s - 7
        page[a - x0 + y0:b - x0 + y0, a:a + 2] = page[a - x0 + y0:b - x0 + y0, b - 2:b] = 0
        page[a - x0 + y0:a - x0 + y0 + 2, a:b] = page[b - x0 + y0 - 2:b - x0 + y0, a:b] = 0
    elif style == "fill":
        page[y0 + 3:y0 + s - 3, x0 + 3:x0 + s - 3] = 0
    elif style == "tick":
        for d in range(0, 14):
            page[y0 + 18 + d:y0 + 22 + d, x0 + 6 + d:x0 + 10 + d] = 0
        for d in range(0, 48):
            y, x = y0 + 32 - d, x0 + 20 + d // 2 + d // 3
            page[max(0, y - 2):y + 2, x:x + 4] = 0
    return page


def test_a_box_the_finder_missed_is_judged_by_its_ink():
    assert look(page_with_one_box("empty"), 140, 100, 50) is False
    assert look(page_with_one_box("tick"), 140, 100, 50) is True
    assert look(page_with_one_box("fill"), 140, 100, 50) is True


def test_double_and_thick_borders_are_not_ticks():
    assert look(page_with_one_box("double"), 140, 100, 50) is False
    assert look(page_with_one_box("thick"), 140, 100, 50) is False


def test_no_box_under_the_sign_gives_no_state():
    assert look(np.full((200, 300), 255, np.uint8), 140, 100, 50) is None
    assert look(page_with_one_box("empty"), 40, 100, 50) is None


def test_the_holes_of_letters_beside_each_other_are_no_boxes():
    hole = {"box": (144, 110, 157, 123), "checked": False, "twin": True}
    assert mark("Total Rp. 0", (0, 100, 220, 132), [hole]) == "Total Rp. 0"
    box = {"box": (102, 104, 126, 128), "checked": False, "twin": True}
    assert mark("Paid O", (0, 100, 120, 132), [box]) == "Paid " + EMPTY
