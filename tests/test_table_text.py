from samocr.table_text import decimal_points


def test_a_dropped_point_comes_back_from_the_column(monkeypatch):
    import samocr.table_text as T
    monkeypatch.setattr(T, "JOIN_DIGITS", True)
    grid = [["", "2010"], ["A", "12.5"], ["B", "26 4"], ["C", "(214)"], ["D", "3.0"], ["E", "8.1%"], ["F", "—"]]
    out = decimal_points(grid, 1)
    assert [row[1] for row in out] == ["2010", "12.5", "26.4", "(21.4)", "3.0", "8.1%", "—"]


def test_columns_of_whole_numbers_and_mixed_columns_stay():
    whole = [["", "2010"], ["A", "1,250"], ["B", "194"], ["C", "33"]]
    assert decimal_points(whole, 1) == whole
    mixed = [["", "x"], ["A", "1.5"], ["B", "194"], ["C", "33"], ["D", "2.25"]]
    assert decimal_points(mixed, 1) == mixed


def test_by_default_only_a_gap_where_the_point_was_is_mended():
    grid = [["", "2010"], ["A", "12.5"], ["B", "26 4"], ["C", "(214)"], ["D", "3.0"], ["E", "8.1%"]]
    assert [row[1] for row in decimal_points(grid, 1)] == ["2010", "12.5", "26.4", "(214)", "3.0", "8.1%"]


def test_one_printed_dash_in_an_empty_cell_is_read():
    import numpy as np
    from samocr.table_text import ink_dashes
    gray = np.full((100, 300), 255, np.uint8)
    gray[48:51, 200:216] = 0
    grid = [["", "2017"], ["Benefit asset", ""], ["Other", "6"]]
    boxes = {(1, 0): (10, 40, 120, 60), (2, 0): (10, 70, 60, 90), (2, 1): (200, 70, 215, 90)}
    assert ink_dashes(gray, grid, {}, boxes, [(10, 120), (190, 230)], 1)[1][1] == "—"
    gray[44:47, 150:290] = 0
    assert ink_dashes(gray, grid, {}, boxes, [(10, 120), (190, 230)], 1)[1][1] == ""
