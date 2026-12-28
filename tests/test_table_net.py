import numpy as np
import pytest
import torch

from samocr import table_net
from samocr.pipeline import Line, Word
from samocr.table_net import (FEATURES, PITCH_FEATURES, ROOM_FEATURES, TEXT_FEATURES, TableNet, decode, grid_look, inputs, next_amount, own_lines, part_columns, part_rows, pieces,
                              pitch_features, room_features, straightened, structure, table_lines, tables_among, visual_lines)


def grid_lines(rows: int, cols: int) -> list[Line]:
    lines = []
    for r in range(rows):
        y = 100 + 30 * r
        for c in range(cols):
            x = 20 + 150 * c
            word = Word(f"r{r}c{c}", (x, y, x + 60, y + 20), 0.9)
            lines.append(Line(word.text, word.box, 0.9, words=[word]))
    return lines


def test_lines_side_by_side_make_one_visual_line():
    rows = visual_lines(grid_lines(3, 4))
    assert [len(row) for row in rows] == [4, 4, 4]
    assert [line.text for line in rows[1]] == ["r1c0", "r1c1", "r1c2", "r1c3"]


def test_pieces_cut_at_wide_gaps_and_drawn_lines():
    words = [Word("Net", (10, 0, 40, 20), 0.9), Word("sales", (46, 0, 90, 20), 0.9), Word("1,234", (200, 0, 250, 20), 0.9)]
    line = Line("Net sales 1,234", (10, 0, 250, 20), 0.9, words=words)
    ps, line_of = pieces([line], [], 20.0)
    assert [[w.text for w in p] for p in ps] == [["Net", "sales"], ["1,234"]] and line_of == [0, 0]
    ps, _ = pieces([line], [(43, -5, 25)], 20.0)
    assert len(ps) == 3


def test_pieces_cut_between_reading_lines():
    cells = [Line(t, (x, 0, x + 50, 20), 0.9, words=[Word(t, (x, 0, x + 50, 20), 0.9)]) for t, x in (("ARC", 10), ("MMLU", 68))]
    ps, _ = pieces(cells, [], 20.0)
    assert [[w.text for w in p] for p in ps] == [["ARC"], ["MMLU"]]


def test_decode_places_cells():
    n = 4
    probs = np.zeros((n, n, 3))
    probs[:, :, 0] = np.eye(n)
    for a, b in ((0, 1), (2, 3)):
        probs[a, b, 1] = probs[b, a, 1] = 1
    for a, b in ((0, 2), (1, 3)):
        probs[a, b, 2] = probs[b, a, 2] = 1
    boxes = np.array([[0, 0, 10, 10], [50, 0, 60, 10], [0, 30, 10, 40], [50, 30, 60, 40]], float)
    cells, place, heads = decode(probs, boxes, np.zeros(n))
    got = {tuple(g): p for g, p in zip(cells, place)}
    assert got == {(0,): (0, 1, 0, 1), (1,): (0, 1, 1, 2), (2,): (1, 2, 0, 1), (3,): (1, 2, 1, 2)} and not any(heads)


def test_structure_runs_with_any_network():
    torch.manual_seed(0)
    lines = grid_lines(4, 3)
    ps, line_of, feats, boxes, v, h, looks, steps, room, ids = inputs(lines, [], [], 20.0)
    assert feats.shape == (12, FEATURES) and v.shape == (12, 12)
    assert looks.shape == (12, TEXT_FEATURES) and steps.shape == (12, PITCH_FEATURES) and room.shape == (12, ROOM_FEATURES) and ids.shape == (12, 2)
    for net in (TableNet(), TableNet(text=16, near=1, pitch=1, room=1)):
        made = structure([net.eval()], lines, [], [], 20.0, keep_all=True)
        assert made is None or all(len(row) == len(made[0][0]) for row in made[0])


def test_pairs_taken_a_few_rows_at_a_time_give_the_same_numbers(monkeypatch):
    torch.manual_seed(0)
    net, n = TableNet(d=16, layers=1, heads=2).eval(), 37
    boxes = torch.rand(1, n, 4) * 300
    boxes[..., 2:] += boxes[..., :2]
    given = (torch.randn(1, n, FEATURES), boxes, torch.arange(n)[None] // 4, torch.tensor([20.0]), torch.zeros(1, n, n), torch.zeros(1, n, n), torch.ones(1, n, dtype=torch.bool))
    seen = []
    for most in (10 ** 9, 200, 1):
        monkeypatch.setattr(table_net, "PAIRS_AT_ONCE", most)
        with torch.no_grad():
            seen.append(net(*given))
    assert seen[0][0].shape == (1, n, n, 3)
    assert all(torch.allclose(a, b, atol=1e-5) for other in seen[1:] for a, b in zip(seen[0], other))


def test_even_lines_look_like_rows():
    boxes = np.array([[0, y, 50, y + 10] for y in (0, 30, 42, 72)], float)
    steps = pitch_features(boxes, np.arange(4))
    assert steps[1, 2] < steps[0, 2] and steps[2, 0] < steps[3, 0]


def test_a_leaning_table_keeps_its_rows():
    lines = []
    for line in grid_lines(6, 5):
        x0, y0, x1, y1 = line.box
        drop = 0.03 * (x0 + x1) / 2
        lines.append(Line(line.text, (x0, y0 + drop, x1, y1 + drop), 0.9, words=[Word(line.text, (x0, y0 + drop, x1, y1 + drop), 0.9)]))
    rows = table_lines(lines)
    assert [len(row) for row in rows] == [5] * 6 and all(line in lines for row in rows for line in row)
    level, across, _, slope, _ = straightened(lines, [(130.0, 20.0, 700.0)], [])
    assert abs(slope - 0.03) < 0.003 and len(across) == 1
    assert all(max(x.box[1] for x in row) - min(x.box[1] for x in row) < 2 for row in visual_lines(level))


def test_lines_broken_early_stand_apart_from_lines_broken_to_fit():
    def column(texts: list[str]) -> np.ndarray:
        ps, boxes = [], []
        for k, text in enumerate(texts):
            x, words = 0.0, []
            for w in text.split():
                words.append(Word(w, (x, 30.0 * k, x + 10 * len(w), 30.0 * k + 20), 0.9))
                x += 10 * len(w) + 6
            ps.append(words)
            boxes.append([0.0, 30.0 * k, words[-1].box[2], 30.0 * k + 20])
        return room_features(ps, np.array(boxes), np.arange(len(texts)))[:, 4]

    listed, broken = column(["Unknown", "Lung", "Thyroid gland, undifferentiated"]), column(["Interest expense on", "outstanding long-term", "debt"])
    assert listed[0] > 0.5 and broken[0] < 0


def test_the_lines_of_two_tables_come_apart():
    line_of = np.repeat(np.arange(6), 2)
    own = (line_of[:, None] < 3) == (line_of[None, :] < 3)
    assert own_lines(own.astype(float), np.ones(12), line_of) == [[0, 1, 2], [3, 4, 5]]
    unsure, areas = np.full((12, 12), 0.7), np.where(line_of < 3, 0, 1)
    assert own_lines(unsure, np.ones(12), line_of, areas) == [[0, 1, 2, 3, 4, 5]]
    assert own_lines(unsure, np.ones(12), line_of, areas, trust=0.7) == [[0, 1, 2], [3, 4, 5]]
    assert own_lines(own.astype(float), np.where(line_of == 5, 0.1, 0.9), line_of) == [[0, 1, 2], [3, 4]]


class Told:
    """Stands in for a network that also tells tables apart."""
    config = {"own": 1}


@pytest.fixture
def says(monkeypatch):
    def set_answers(cell=None, own=None, member=None):
        def guess(nets, feats, boxes, line_of, *rest):
            at, n = np.asarray(line_of), len(line_of)
            probs = np.zeros((n, n, 4))
            probs[:, :, 0] = np.eye(n) if cell is None else cell(boxes)
            probs[:, :, 3] = 1.0 if own is None else own(at)
            return probs, np.ones(n) if member is None else member(boxes), np.zeros(n)
        monkeypatch.setattr(table_net, "guess", guess)
    return set_answers


def test_tables_are_told_apart_with_the_lines_that_were_read(says):
    lines = grid_lines(6, 3)
    says(own=lambda at: (at[:, None] < 3) == (at[None, :] < 3))
    found = tables_among([Told()], lines, [], [], 20.0)
    assert [[line.text for line in row] for row in found[1]] == [[f"r{r}c{c}" for c in range(3)] for r in (3, 4, 5)]
    assert all(line in lines for table in found for row in table for line in row)
    assert tables_among([TableNet()], lines, [], [], 20.0) is None


def test_a_line_that_no_one_sees_in_a_table_is_left_out(says):
    lines, box = grid_lines(4, 3), (480, 190, 530, 210)
    stray = Line("aside", box, 0.9, words=[Word("aside", box, 0.9)])
    says(member=lambda boxes: np.where(boxes[:, 0] >= 480, 0.1, 0.9))
    seen = {id(line): 1.0 for line in lines} | {id(stray): 0.0}
    held = lambda least: [line.text for table in tables_among([Told()], lines + [stray], [], [], 20.0, seen, trust=0.5, least=least) for row in table for line in row]
    assert "aside" in held(0.0) and "aside" not in held(0.3) and len(held(0.3)) == 12


def test_numbers_that_share_a_drawn_cell_are_noticed(says):
    lines = [Line(t, (x, y, x + 50, y + 20), 0.9, words=[Word(t, (x, y, x + 50, y + 20), 0.9)])
             for r, y in enumerate((10, 40, 70, 100, 130)) for t, x in ((f"{r}1", 10), (f"{r}2", 210))]
    grid = [0.0, 200.0, 400.0], [0.0, 160.0]
    says()
    assert grid_look([Told()], lines, [], [], 20.0, *grid)[0]
    says(cell=lambda boxes: (boxes[:, None, 0] == boxes[None, :, 0]).astype(float))
    assert not grid_look([Told()], lines, [], [], 20.0, *grid)[0]


def test_two_cells_in_one_place_make_two_rows_and_the_label_between_them_fills_both():
    spots = np.array([[0, 5, 4, 6], [8, 2, 14, 3], [5, 8, 6, 9], [10, 8, 11, 9], [15, 7, 16, 9], [0, 12, 4, 13], [5, 12, 6, 13], [10, 12, 11, 13], [15, 12, 16, 13]], float)
    place = [(0, 1, 0, 1), (0, 1, 2, 3), (0, 1, 1, 2), (0, 1, 2, 3), (0, 1, 3, 4), (1, 2, 0, 1), (1, 2, 1, 2), (1, 2, 2, 3), (1, 2, 3, 4)]
    assert part_rows(place, spots) == [(0, 2, 0, 1), (0, 1, 2, 3), (1, 2, 1, 2), (1, 2, 2, 3), (1, 2, 3, 4), (2, 3, 0, 1), (2, 3, 1, 2), (2, 3, 2, 3), (2, 3, 3, 4)]


def test_a_cell_over_several_rows_ends_where_the_one_below_it_begins():
    spots = np.array([[0, 2, 4, 3], [0, 7, 4, 8], [9, 2, 11, 3], [9, 7, 11, 8], [9, 12, 11, 13]], float)
    assert part_rows([(0, 3, 0, 1), (1, 2, 0, 1), (0, 1, 1, 2), (1, 2, 1, 2), (2, 3, 1, 2)], spots)[:2] == [(0, 1, 0, 1), (1, 2, 0, 1)]


def test_two_cells_beside_each_other_in_one_place_make_two_columns():
    spots = np.array([[0, 0, 50, 10], [100, 0, 130, 10], [140, 0, 170, 10], [100, 20, 130, 30], [140, 20, 170, 30]], float)
    assert part_columns([(0, 1, 0, 1), (0, 1, 1, 3), (0, 1, 2, 3), (1, 2, 1, 2), (1, 2, 2, 3)], spots)[1:3] == [(0, 1, 1, 2), (0, 1, 2, 3)]
    assert part_columns([(0, 1, 0, 1), (0, 1, 1, 3), (0, 1, 1, 3), (1, 2, 1, 2), (1, 2, 2, 3)], spots)[1:3] == [(0, 1, 1, 2), (0, 1, 2, 3)]


def test_a_cell_without_a_place_of_its_own_joins_the_one_that_has_it(monkeypatch):
    lines = grid_lines(3, 2)
    monkeypatch.setattr(table_net, "chances", lambda *a, **k: None, raising=False)
    cells = [[i] for i in range(6)]
    place = [(0, 1, 0, 1), (0, 1, 1, 2), (1, 2, 0, 1), (1, 2, 0, 1), (2, 3, 0, 1), (2, 3, 1, 2)]
    monkeypatch.setattr(table_net, "decode", lambda *a, **k: (cells, place, [False] * 6))
    torch.manual_seed(0)
    made = structure([TableNet().eval()], lines, [], [], 20.0, keep_all=True)
    assert [row for row in made[0]] == [["r0c0", "r0c1"], ["r1c0 r1c1", ""], ["r2c0", "r2c1"]]


def test_a_new_amount_begins_at_its_currency_sign():
    put = lambda y, *cells: [(Word(text, (x, y, x + 9.0 * len(text), y + 20.0), 0.9), 0) for text, x in cells]
    total = put(60.0, ("100.0%", 0.0), ("$24,775,002", 60.0), ("$", 164.0), ("46", 178.0))
    rows = [put(0.0, ("16.9%", 9.0), ("4,192,304", 78.0), ("9", 187.0)), put(30.0, ("7.1%", 18.0), ("1,734,250", 78.0), ("37", 178.0)), total]
    a, b, c, d = (w for w, _ in total)
    assert next_amount(a, b, total[2:3], rows, 20.0) and next_amount(b, c, total[3:4], rows, 20.0)
    assert not next_amount(c, d, [], rows, 20.0) and not next_amount(a, b, total[2:3], rows[1:], 20.0)
    assert not next_amount(Word("total", a.box, 0.9), b, total[2:3], rows, 20.0)
    far = put(60.0, ("3,414", 0.0), ("$", 50.0), ("3,115", 100.0))  # its figure stands in the next column
    assert not next_amount(far[0][0], far[1][0], far[2:3], [put(30.0 * n, ("227", 9.0), ("143", 109.0)) for n in range(3)], 20.0)
    again = [put(30.0 * n, ("$", 0.0), ("3,624", 14.0), ("$", 65.0), ("3,297", 79.0)) for n in range(4)]  # whole rows printed into one cell
    assert not next_amount(again[1][1][0], again[1][2][0], again[1][3:4], again, 20.0)
    lines = [Line(" ".join(w.text for w, _ in row), (0.0, row[0][0].box[1], 200.0, row[0][0].box[3]), 0.9, words=[w for w, _ in row]) for row in rows]
    assert [[w.text for w in p] for p in pieces(lines, [], 20.0)[0]][-3:] == [["100.0%"], ["$24,775,002"], ["$", "46"]]
