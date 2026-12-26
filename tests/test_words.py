import numpy as np
import pytest

from samocr import pipeline as P
from samocr.words import Glyphs, ink_columns, letter_map, spans


def glyphs() -> Glyphs:
    ink = np.zeros(80, bool)
    ink[5:26] = True
    ink[45:66] = True
    return Glyphs("ab cd", np.array([10.0, 20, 30, 50, 60]), np.array([0.9, 0.7, 0.99, 0.8, 0.6]), ink, 2.0)


def test_each_word_reaches_from_its_first_to_its_last_ink():
    assert spans(glyphs(), "ab cd") == [(0, 2, 10.0, 52.0, pytest.approx(0.8)), (3, 5, 90.0, 132.0, pytest.approx(0.7))]


def test_a_letter_read_late_does_not_pull_its_word_into_the_next():
    late = glyphs()
    late.centers = np.array([10.0, 47, 30, 50, 60])
    assert [s[2:4] for s in spans(late, "ab cd")] == [(10.0, 52.0), (90.0, 132.0)]


def test_a_sign_whose_ink_touches_the_next_word_stays_before_it():
    ink = np.zeros(80, bool)
    ink[5:66] = True
    sign, number = spans(Glyphs("$ (43", np.array([10.0, 20, 30, 45, 60]), np.full(5, 0.9), ink), "$ (43")
    assert sign[2:4] == (5.0, 20.0) and number[2:4] == (20.0, 66.0)


def test_a_tick_sign_added_after_reading_has_no_place_of_its_own():
    out = spans(glyphs(), "\u2610 ab cd")
    assert out[0] == (0, 1, None, None, None)
    assert out[1][:4] == (2, 4, 10.0, 52.0)
    assert letter_map("ab", "\u2610 ab") == [None, None, 0, 1]


def test_ink_is_looked_for_between_the_lines_above_and_below():
    image = np.zeros((40, 30), np.float32)
    image[15:25, 10:20] = 1.0
    image[0:5, 0:30] = 1.0
    columns = ink_columns(image)
    assert columns[10:20].all() and not columns[:10].any() and not columns[20:].any()


def test_points_of_a_sloping_line_image_land_on_its_corners():
    box, slope = (100.0, 100.0, 300.0, 120.0), 0.1
    margin = P.MARGIN * 20
    corners = P.corners(box, slope)
    assert P.along(box, slope, margin, 0) == pytest.approx(corners[0], abs=0.01)
    assert P.along(box, slope, margin + 200 * np.hypot(1, slope), 1) == pytest.approx(corners[2], abs=0.01)
    assert P.along(box, 0.0, 10, 0.5) == (105, 110.0)
