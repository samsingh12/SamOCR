import numpy as np

from samocr.gutters import ink, parted

HIGH = 20


def page(columns, rows=12, ground=240, letters=30):
    out = np.full((40 + rows * 26, 900), ground, np.uint8)
    for x0, x1 in columns:
        for r in range(rows):
            for x in range(x0, x1 - 6, 11):
                out[24 + 26 * r:38 + 26 * r, x:x + 6] = letters
    return out


def lines(x0, x1, rows):
    return [((float(x0), 20.0 + 26 * r, float(x1), 40.0 + 26 * r), 0.0) for r in rows]


def test_lines_across_two_columns_are_cut():
    found = lines(50, 440, range(8)) + lines(460, 850, range(8)) + lines(50, 850, range(8, 12))
    out = parted(page([(50, 440), (460, 850)]), found)
    assert len(out) == 24
    assert all(box[2] <= 460 or box[0] >= 436 for box, _ in out)


def test_light_letters_on_a_dark_ground():
    found = lines(50, 850, range(12))
    assert parted(page([(50, 850)], ground=60, letters=220), found) == found
    assert len(parted(page([(50, 440), (460, 850)], ground=60, letters=220), found)) == 24


def test_one_wide_column_stays_whole():
    found = lines(50, 850, range(12))
    assert parted(page([(50, 850)]), found) == found


def test_rows_of_dots_stay_whole():
    out = page([(50, 300), (820, 850)])
    for r in range(12):
        for x in range(310, 810, 14):
            out[36 + 26 * r:39 + 26 * r, x:x + 3] = 30
    found = lines(50, 850, range(12))
    assert parted(out, found) == found


def test_single_specks_are_no_ink():
    out = np.full((60, 60), 240, np.uint8)
    out[30, 30] = 0
    assert not ink(out, 20).any()


def test_a_centred_title_over_the_columns_stays_whole():
    out = page([(50, 440), (460, 850)])
    title = [((250.0, 20.0, 660.0, 40.0), 0.0)]
    found = title + lines(50, 440, range(1, 12)) + lines(460, 850, range(1, 12))
    assert parted(out, found)[0] == title[0]
