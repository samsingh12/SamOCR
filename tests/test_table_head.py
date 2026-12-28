import numpy as np

from samocr.table_head import shape_head, stub_rows

BODY = [[0, 12, 9, 13], [15, 12, 17, 13], [25, 12, 27, 13], [35, 12, 37, 13]]
ROW = [(2, 3, c, c + 1) for c in range(4)]


def votes(n, sure=()):
    v = np.full((n, n), 0.3)
    for a, b, p in sure:
        v[a, b] = v[b, a] = p
    return v


def test_a_heading_covers_the_columns_the_votes_name():
    spots = np.array([[18, 1, 34, 2], [0, 4, 9, 5], [15, 4, 17, 5], [25, 4, 27, 5], [35, 4, 37, 5], *BODY], float)
    place = [(0, 1, 2, 3), (0, 2, 0, 1), (0, 2, 1, 2), (1, 2, 2, 3), (0, 2, 3, 4), *ROW]
    wide = votes(9, [(0, 5, 0.02), (0, 6, 0.6), (0, 7, 0.9), (0, 8, 0.6)])
    made, blank = shape_head(place, spots, [True] * 5 + [False] * 4, [], 1.0, votes(9), wide)
    assert made[:5] == [(0, 1, 1, 4), (0, 2, 0, 1), (1, 2, 1, 2), (1, 2, 2, 3), (1, 2, 3, 4)] and made[5] == (2, 3, 0, 1) and blank == {}


def test_a_rule_in_pieces_under_a_heading_tells_which_columns_it_covers():
    spots = np.array([[15, 1, 22, 2], [15, 4, 17, 5], [25, 4, 27, 5], [35, 1, 37, 2], *BODY], float)
    place = [(0, 1, 1, 2), (1, 2, 1, 2), (1, 2, 2, 3), (0, 1, 3, 4), *ROW]
    made, blank = shape_head(place, spots, [True] * 4 + [False] * 4, [(2.4, 14.5, 23.0), (2.5, 23.2, 28.0)], 1.0, votes(8), votes(8))
    assert made[:4] == [(0, 1, 1, 3), (1, 2, 1, 2), (1, 2, 2, 3), (0, 2, 3, 4)] and blank == {(0, 0): 2}


def test_a_header_of_one_row_stays_as_it_is():
    spots = np.array([[0, 4, 9, 5], [15, 4, 17, 5], [25, 4, 27, 5], [35, 4, 37, 5], *BODY], float)
    place = [(r, r + 1, c, c + 1) for r in range(2) for c in range(4)]
    assert shape_head(place, spots, [True] * 4 + [False] * 4, [], 1.0, votes(8), votes(8)) == (place, {})


def test_a_row_label_covers_the_empty_places_the_votes_give_it():
    place = [(0, 1, 0, 1), (0, 1, 1, 2), (1, 2, 1, 2), (2, 3, 1, 2), (3, 4, 0, 1), (3, 4, 1, 2)]
    tall = votes(6, [(0, 2, 0.4), (0, 3, 0.05)])
    assert stub_rows(place, [False] * 6, tall)[0] == (0, 2, 0, 1)


def test_lone_title_spreads_over_the_value_columns():
    from samocr.table_heads import lone_titles
    grid = [["", "", "", "Year Ended December 31"], ["", "2005", "2004", "2003"], ["Sales", "10", "9", "8"]]
    cells, spans = lone_titles(grid, {}, 2)
    assert cells[0] == ["", "Year Ended December 31", "", ""] and spans == {(0, 1): (1, 3)}
    assert lone_titles([["", "2005", "", "2004"], ["Sales", "1", "", "2"]], {}, 1) == ([["", "2005", "", "2004"], ["Sales", "1", "", "2"]], {})


def test_top_left_cell_runs_down_the_header_rows():
    from samocr.table_heads import stub_down
    cells, spans = stub_down([["(In millions)", "Year", ""], ["", "2005", "2004"], ["Sales", "10", "9"]], {(0, 1): (1, 2)}, 2)
    assert cells[0][0] == "(In millions)" and spans[(0, 0)] == (2, 1)
    assert stub_down([["A", "x"], ["B", "y"], ["C", "1"]], {}, 2) == ([["A", "x"], ["B", "y"], ["C", "1"]], {})
