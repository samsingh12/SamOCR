"""The photo check that picks the receipt-photo line finder."""
import numpy as np

from samocr.pipeline import is_photo


def test_a_white_scan_is_no_photo():
    page = np.full((1100, 850), 250, np.uint8)
    page[100:110, 100:700] = 20
    assert not is_photo(page)


def test_a_shaded_dim_picture_is_a_photo():
    y, x = np.mgrid[0:1000, 0:700]
    page = (60 + 120 * x / 700 + 40 * np.sin(y / 90)).astype(np.uint8)
    assert is_photo(page)


def test_a_grey_page_with_even_light_is_no_photo():
    page = np.full((1100, 850), 170, np.uint8)
    assert not is_photo(page)
