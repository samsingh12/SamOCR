import numpy as np
import torch

import samocr.html as layout
from samocr.line_net import LineNet, Nets, load
from samocr.order_net import OrderNet, amount_rows, by_blocks, cut_order, ends, far_pairs, in_rows, tell, told_order
from samocr.pipeline import Line
from samocr.roles import NAMES


def ahead(order: list[int], sure: float = 5.0) -> np.ndarray:
    """What a network says that is sure of one order."""
    place = np.empty(len(order))
    place[order] = np.arange(len(order))
    return sure * np.sign(place[None, :] - place[:, None])


def two_columns(rows: int = 4) -> list[tuple[float, float, float, float]]:
    """Short lines in two columns, row by row."""
    return [(x, 100 + 30 * r, x + 200, 120 + 30 * r) for r in range(rows) for x in (50, 300)]


def test_columns_and_rows_as_the_network_says():
    boxes = two_columns()
    down, across = [0, 2, 4, 6, 1, 3, 5, 7], list(range(8))
    assert cut_order(ahead(down), boxes, 20) == down
    assert cut_order(ahead(across), boxes, 20) == across
    right_first = [1, 3, 5, 7, 0, 2, 4, 6]
    assert cut_order(ahead(right_first), boxes, 20) == right_first


def test_a_few_wrong_pairs_do_not_break_a_column():
    boxes, down = two_columns(6), [0, 2, 4, 6, 8, 10, 1, 3, 5, 7, 9, 11]
    said = ahead(down)
    said[2, 7], said[7, 2] = -2, 2
    assert cut_order(said, boxes, 20) == down


def test_the_lines_of_a_block_are_told_together():
    boxes, down, torn = two_columns(3), [0, 2, 4, 1, 3, 5], [0, 2, 1, 3, 4, 5]
    said, side = ahead(torn), np.arange(6) % 2
    columns = np.equal.outer(side, side).astype(float)
    assert cut_order(by_blocks(said, boxes, np.eye(6)), boxes, 20) == torn
    together = by_blocks(said, boxes, columns)
    assert cut_order(together, boxes, 20) == down and np.allclose(together, -together.T)
    assert [row[0] for row in told_order(said, boxes, ["w"] * 6, [], 20, columns)] == down


def test_a_cut_leaves_a_paragraph_whole():
    left, right = [(50, y, 250, y + 20) for y in (100, 130, 175, 205)], [(300, y, 500, y + 20) for y in (100, 130, 160, 190, 230, 260)]
    block = np.array([0, 0, 1, 1, 2, 2, 2, 2, 3, 3])  # two short paragraphs on the left; the long one beside them goes on past the gap between them
    said = ahead([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    said[2:4, 4:8], said[4:8, 2:4] = -1, 1  # the network leans towards the long one first
    same = np.equal.outer(block, block).astype(float)
    assert [row[0] for row in told_order(said, left + right, ["w"] * 10, [], 20, same)] == list(range(10))


def test_no_cut_runs_through_a_picture():
    boxes = [(50, y, 250, y + 20) for y in (310, 340)] + [(300, y, 500, y + 20) for y in (100, 130, 160, 190, 250, 280, 310, 340)]
    said = ahead([2, 3, 4, 5, 0, 1, 6, 7, 8, 9])
    read = lambda *pictures: [row[0] for row in told_order(said, boxes, ["w"] * 10, [], 20, pictures=pictures)]
    assert read() == [2, 3, 4, 5, 0, 1, 6, 7, 8, 9]
    assert read((50, 100, 250, 300)) == [2, 3, 4, 5, 6, 7, 0, 1, 8, 9], "all lines beside the picture above the two are read before them"


def test_what_no_cut_divides_is_read_by_votes():
    boxes = [(0, 0, 100, 60), (80, 20, 200, 80), (60, 40, 150, 100)]
    assert cut_order(ahead([1, 0, 2]), boxes, 20) == [1, 0, 2]


def test_tables_stay_in_one_piece():
    boxes = [(50, 50, 400, 70)] + [(x, 100 + 30 * r, x + 80, 120 + 30 * r) for r in range(3) for x in (50, 200)] + [(50, 220, 400, 240)]
    order = [0, 1, 3, 5, 7, 2, 4, 6]
    rows = told_order(ahead(order), boxes, ["w"] * 8, [(40, 95, 300, 185)], 20)
    assert rows[0] == [0] and rows[-1] == [7]
    assert sorted(i for row in rows[1:-1] for i in row) == [1, 2, 3, 4, 5, 6]


def test_page_headers_come_first_and_footers_last():
    boxes = [(50, 20, 200, 40), (50, 100, 400, 120), (50, 130, 400, 150), (450, 900, 480, 920)]  # a header, two lines and right of them the number
    sure = lambda k: np.array([0.9 if i == k else 0.1 for i in range(4)])
    place = ends(sure(0), sure(3))
    assert place.tolist() == [-1, 0, 0, 1]
    assert [row[0] for row in told_order(ahead([3, 0, 1, 2]), boxes, ["w"] * 4, [], 20)] == [3, 0, 1, 2]
    assert [row[0] for row in told_order(ahead([3, 0, 1, 2]), boxes, ["w"] * 4, [], 20, None, place)] == [0, 1, 2, 3]


def test_neighbours_on_one_height_make_a_row():
    boxes = [(50, 100, 120, 120), (200, 101, 300, 121), (50, 130, 120, 150), (50, 160, 120, 180)]
    assert in_rows([0, 1, 2, 3], boxes) == [[0, 1], [2], [3]]
    assert in_rows([1, 0, 2, 3], boxes) == [[1], [0], [2], [3]]


def by_columns(boxes: list[tuple[float, float, float, float]]) -> np.ndarray:
    """What a network says that takes all that stands on the left for a column of its own."""
    return ahead(sorted(range(len(boxes)), key=lambda i: (boxes[i][0] > 300, boxes[i][1])))


def says(count: int) -> list[str]:
    return [f"line {k}" for k in range(count)]


def test_a_name_and_its_address_at_the_far_edge_are_read_together():
    names = [(50, 100 + 30 * k, 140 + 9 * k, 120 + 30 * k) for k in range(4)]
    codes = [(at, 100 + 30 * k, 500, 120 + 30 * k) for k, at in enumerate((420, 400, 190, 440))]
    text = [(80, 220 + 30 * k, 500, 240 + 30 * k) for k in range(3)]
    boxes = [*names, *codes, *text]
    pairs = [[k, k + 4] for k in range(4)]
    assert far_pairs(boxes, says(11), list(range(11))) == pairs
    assert told_order(by_columns(boxes), boxes, says(11), [], 20) == [*pairs, [8], [9], [10]]
    assert far_pairs(boxes[:8], says(8), list(range(8))) == [], "no text that runs across the white space"
    same = [(50, 100, 215, 120), (50, 130, 300, 150), (50, 160, 180, 180), (330, 100, 700, 120), (330, 130, 700, 150), (640, 160, 700, 180), (80, 190, 700, 210)]
    assert far_pairs(same, ["Ann", "Bob", "Cid", "University", "University", "UAH", "text"], list(range(7))) == [[0, 3], [1, 4], [2, 5]]
    wide = [(80, 220 + 30 * k, 700, 240 + 30 * k) for k in range(3)]
    assert far_pairs([*names, *codes, *wide], says(11), list(range(11))) == [], "the text ends somewhere else"


def test_the_lines_of_two_columns_are_no_pairs():
    left = [(50, 100 + 30 * k, 440, 120 + 30 * k) for k in range(5)] + [(50, 250, 120, 270)]
    right = [(510, 100 + 30 * k, 900, 120 + 30 * k) for k in range(6)]
    under = [(50, 290, 900, 310), (50, 320, 900, 340)]
    boxes = [*left, *right, *under]
    assert far_pairs(boxes, says(14), list(range(14))) == []
    ends = [*boxes[:12], (510, 290, 640, 310), (830, 290, 900, 310)]  # the right column's text ends "... Author"
    assert far_pairs(ends, says(14), list(range(14))) == [[12, 13]]


def test_no_cut_runs_through_a_drawn_line():
    boxes = [(50, 100, 440, 120), (50, 130, 440, 150), (50, 200, 440, 220), (460, 100, 900, 120), (460, 130, 900, 150), (460, 200, 900, 220)]
    halves = ahead([0, 1, 3, 4, 2, 5])  # the network reads the page's upper half first
    texts = ["x"] * 6
    assert [i for row in told_order(halves, boxes, texts, [], 20) for i in row] == [0, 1, 3, 4, 2, 5]
    assert [i for row in told_order(halves, boxes, texts, [], 20, rules=[(449, 90, 451, 230)]) for i in row] == [0, 1, 2, 3, 4, 5]


def lines_of(boxes: list[tuple[float, float, float, float]]) -> list[Line]:
    return [Line(f"some words of line {k}", tuple(map(float, b)), 0.95, k, words=[]) for k, b in enumerate(boxes)]


def test_a_pair_is_told_the_same_from_both_sides_and_from_a_file(tmp_path):
    torch.manual_seed(0)
    net, two = OrderNet(d=32, layers=2, heads=2, text=8).eval(), LineNet(d=32, layers=1, heads=2, text=8)
    lines = lines_of(two_columns())
    known = np.full((8, len(NAMES)), 1 / len(NAMES), np.float32), np.tile(np.array([[3.0, 11.0]], np.float32), (8, 1)), 1100, 850
    said = tell([net], lines, *known)
    assert said.shape == (8, 8) and np.allclose(said, -said.T, atol=1e-5)
    torch.save({"nets": [{"config": two.config, "state": two.state_dict()}], "order": [{"config": net.config, "state": net.state_dict()}]}, tmp_path / "lines.pt")
    nets = load(tmp_path / "lines.pt")
    assert len(nets) == 1 and len(nets.order) == 1
    assert np.allclose(tell(nets.order, lines, *known), said, atol=1e-5)
    torch.save({"config": two.config, "state": two.state_dict()}, tmp_path / "old.pt")
    assert load(tmp_path / "old.pt").order == []
    assert tell([net], lines[:1], *known) is None


def test_the_page_is_read_in_the_order_the_network_tells(monkeypatch):
    boxes, texts = two_columns(), ["Ann Lee", "Bob Ray", "Chair", "Vice President", "Carl Moe", "Dora Fox", "Partner", "Controller"]
    lines = [Line(t, b, 0.95, k // 2, words=[]) for k, (t, b) in enumerate(zip(texts, boxes))]

    class Finder:
        def look(self, gray, boxes):
            chances = np.zeros((len(NAMES), 64, 48), np.float32)
            chances[NAMES.index("text")] = 1
            return chances, np.zeros((8, 64, 48), np.float32)

    def read(order):
        nets = Nets([None])
        nets.order = [None]
        monkeypatch.setattr(layout, "tell_order", lambda nets, lines, *more: ahead([next(i for i, x in enumerate(lines) if x.text == texts[k]) for k in order]))
        monkeypatch.setattr(layout, "Known", lambda *more: None)
        blocks = layout.level_layout(lambda box: "", np.full((400, 600), 255, np.uint8), list(lines), None, Finder(), None, nets)
        return " ".join(x.text for b in blocks for x in b.lines)

    assert read([0, 2, 4, 6, 1, 3, 5, 7]) == "Ann Lee Chair Carl Moe Partner Bob Ray Vice President Dora Fox Controller"
    assert read([1, 3, 5, 7, 0, 2, 4, 6]) == "Bob Ray Vice President Dora Fox Controller Ann Lee Chair Carl Moe Partner"


def receipt(slope=0.0, step=40):
    """Items on the left and prices on the right; with a slope each price stands higher than its item."""
    said = [("2", 40, 60), ("LYCHEE ICE TEA", 80, 260), ("77,000", 520, 600), ("CARBONARA", 80, 210), ("70,500", 520, 600),
            ("SUBTOTAL", 80, 200), ("147,500", 505, 600), ("TOTAL", 80, 150), ("147,500", 505, 600)]
    rows = [0, 0, 0, 1, 1, 2, 2, 3, 3]
    return [(x0, 100 + step * r - slope * x0, x1, 130 + step * r - slope * x0) for r, (_, x0, x1) in zip(rows, said)], [text for text, _, _ in said], rows


def test_amounts_are_read_with_the_text_on_their_left():
    boxes, texts, rows = receipt()
    assert amount_rows(boxes, texts, list(range(9))) == [[0, 1, 2], [3, 4], [5, 6], [7, 8]]
    read = lambda said: [i for row in told_order(ahead(names_then_prices), boxes, said, [], 30) for i in row]
    names_then_prices = [0, 1, 3, 5, 7, 2, 4, 6, 8]
    assert read(texts) == list(range(9))
    assert read(["text"] * 9) == names_then_prices


def test_rows_of_a_crooked_receipt_are_those_it_was_read_in():
    boxes, texts, rows = receipt(slope=0.055, step=32)
    assert amount_rows(boxes, texts, list(range(9)), rows) == [[0, 1, 2], [3, 4], [5, 6], [7, 8]]
    assert amount_rows(boxes, texts, list(range(9))) != [[0, 1, 2], [3, 4], [5, 6], [7, 8]]


def test_numbers_beside_running_text_are_no_amounts():
    side = [(x, 100 + 40 * k, x + w, 130 + 40 * k) for k in range(3) for x, w in ((40, 440), (520, 60))]
    text = ["A. Author, Phys. Rev. Lett. 95, 066801", "2005", "B. Writer and C. Other, Nature 401", "1999", "D. Third, Science 12, 40", "2001"]
    assert amount_rows(side, text, list(range(6))) == []  # the lines fill the way to the numbers
    short = [(40, y, 160, y + 30) if x == 40 else (x, y, 580, y + 30) for x, y, _, _ in side]
    assert len(amount_rows(short, text, list(range(6)))) == 3
    for years in ("(2005).", "(3)", "12:30", "PEP 498", "[11]", "10/12/2017"):
        assert amount_rows(short, [years if k % 2 else t for k, t in enumerate(text)], list(range(6))) == []
    assert amount_rows(short[:4], text[:4], list(range(4))) == []  # two bare numbers: pages of a contents list
    assert len(amount_rows(short[:4], ["Tea", "2.50", "Cake", "Rp 4.000"], list(range(4)))) == 2


def test_a_paragraph_beside_a_table_has_no_amounts():
    """The left column's lines stand at the height of a table's rows in the right column by chance."""
    lines = ["was measured by both Bourdon and inductance gages while the", "pressure in the reference tank of the gages was held there"]
    text = [(40, 100 + 25 * k, 440, 120 + 25 * k) for k in range(6)]
    numbers = [(560, 100 + 50 * k, 590, 120 + 50 * k) for k in range(3)]
    assert amount_rows(text + numbers, lines * 3 + ["0.910", "0.694", "0.468"], list(range(9))) == []
    contents = [(40, 100 + 50 * k, 440, 120 + 50 * k) for k in range(3)]
    assert amount_rows(contents + numbers, [lines[0]] * 3 + ["4", "7", "12"], list(range(6))) == [[0, 3], [1, 4], [2, 5]]  # a contents list has a number in each row


def test_amounts_stay_columns_where_other_lines_stand_between_them():
    boxes, texts, _ = receipt()
    between = [(505.0, 100.0 + 40 * k, 600.0, 130.0 + 40 * k) for k in range(4, 9)]
    boxes = boxes + between + [(505.0, 460.0, 600.0, 490.0), (80.0, 460.0, 150.0, 490.0)]
    words = texts + ["a second column"] * 5 + ["12,000", "TIP"]
    assert amount_rows(boxes, words, list(range(len(boxes)))) == [[0, 1, 2], [3, 4], [5, 6], [7, 8]]  # the last one lies too far below
    assert amount_rows([b if k != 6 else (300.0, b[1], 395.0, b[3]) for k, b in enumerate(boxes[:9])], texts, list(range(9)))[-1] != [5, 6]


def test_rows_that_end_in_an_amount_stay_whole_inside_a_frame():
    boxes, texts, _ = receipt()
    frame = (30.0, 90.0, 620.0, 270.0)
    names_then_prices = [0, 1, 3, 5, 7, 2, 4, 6, 8]
    assert told_order(ahead(names_then_prices), boxes, texts, [frame], 30) == [[0, 1, 2], [3, 4], [5, 6], [7, 8]]


def test_a_receipt_is_written_row_by_row(monkeypatch):
    """The network that reads the names downwards and then the prices has no say over rows that end in an amount."""
    boxes, texts, rows = receipt()
    lines = [Line(t, tuple(map(float, b)), 0.95, r, words=[]) for t, b, r in zip(texts, boxes, rows)]

    class Finder:
        def look(self, gray, boxes):
            chances = np.zeros((len(NAMES), 64, 48), np.float32)
            chances[NAMES.index("text")] = 1
            return chances, np.zeros((8, 64, 48), np.float32)

    nets = Nets([None])
    nets.order = [None]
    order = [texts[k] + str(boxes[k][1]) for k in (0, 1, 3, 5, 7, 2, 4, 6, 8)]
    monkeypatch.setattr(layout, "tell_order", lambda nets, lines, *more: ahead([next(i for i, x in enumerate(lines) if x.text + str(x.box[1]) == t) for t in order]))
    monkeypatch.setattr(layout, "Known", lambda *more: None)
    blocks = layout.level_layout(lambda box: "", np.full((400, 700), 255, np.uint8), lines, None, Finder(), None, nets)
    assert [(b.kind, b.text) for b in blocks] == [("row", "2 LYCHEE ICE TEA 77,000"), ("row", "CARBONARA 70,500"), ("row", "SUBTOTAL 147,500"), ("row", "TOTAL 147,500")]


def test_a_receipt_is_no_picture():
    boxes, texts, rows = receipt()
    lines = [Line(t, tuple(map(float, b)), 0.95, r, words=[]) for t, b, r in zip(texts, boxes, rows)]
    prices, whole, logo = (500.0, 95.0, 610.0, 260.0), (30.0, 90.0, 620.0, 260.0), (200.0, 10.0, 400.0, 80.0)
    assert layout.no_receipts([prices, whole, logo], lines) == [logo]
    words = [Line("many words of running text " * 3, (40.0, 400.0 + 40 * k, 600.0, 430.0 + 40 * k), 0.95, 9 + k, words=[]) for k in range(4)]
    assert layout.no_receipts([prices, whole, logo], lines + words) == [whole, logo]  # a chart with names and numbers on a page of text stays one
