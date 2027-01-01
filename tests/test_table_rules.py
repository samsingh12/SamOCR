import numpy as np
import pytest
from PIL import Image

import samocr.html as layout
from samocr import grid
from samocr.pipeline import Line, Word
from samocr.roles import NAMES, own_tables
from samocr.table_heads import head_count, join_heads, reach_down
from samocr.table_marks import BoxMeans, dashes, only_dots, with_dashes


def word(text: str, x0: float, y0: float, x1: float, h: float = 20, sure: float = 0.99) -> Word:
    return Word(text, (float(x0), float(y0), float(x1), float(y0 + h)), sure)


def line(text: str, x0: float, y0: float, x1: float, h: float = 20, row: int = 0, sure: float = 0.99) -> Line:
    parts, step = text.split(), (x1 - x0) / max(1, len(text))
    words, at = [], 0
    for part in parts:
        words.append(word(part, x0 + at * step, y0, x0 + (at + len(part)) * step, h, sure))
        at += len(part) + 1
    return Line(text, (float(x0), float(y0), float(x1), float(y0 + h)), sure, row, words=words)


def table(rows: list[list[str]], xs: list[float], y: float = 100, step: float = 30, wide: float = 80) -> list[list[Line]]:
    return [[line(text, x, y + r * step, x + min(wide, 12 * len(text)), row=r) for x, text in zip(xs, row) if text] for r, row in enumerate(rows)]


def paper(height: int = 600, width: int = 800) -> np.ndarray:
    return np.full((height, width), 250, np.uint8)


def test_a_header_over_two_columns_spans_them():
    cells = [["", "2024", "", "2023", ""], ["", "Plan", "Actual", "Plan", "Actual"], ["Sales", "10", "12", "9", "8"], ["Costs", "7", "6", "5", "4"]]
    xs = [0, 100, 200, 300, 400]
    boxes = {(r, c): (xs[c], 30.0 * r, xs[c] + 60, 30.0 * r + 20) for r, row in enumerate(cells) for c, text in enumerate(row) if text}
    boxes[0, 1], boxes[0, 3] = (150.0, 0.0, 210.0, 20.0), (350.0, 0.0, 410.0, 20.0)
    assert head_count(cells) == 2
    grid_, spans = join_heads(cells, {}, boxes, [])
    assert grid_[0] == ["", "2024", "", "2023", ""] and spans[0, 1] == (1, 2) and spans[0, 3] == (1, 2)


def test_row_labels_reach_down_over_the_rows_they_stand_for():
    cells = [["Group", "Drug", "Dose"], ["A", "Aspirin", "10"], ["", "Ibuprofen", "20"], ["B", "Aspirin", "15"], ["", "Ibuprofen", "25"]]
    spans = reach_down(cells, {}, 1)
    assert spans == {(1, 0): (2, 1), (3, 0): (2, 1)}
    assert reach_down([["Item", "Qty"], ["Pens", "4"], ["Ink", "2"]], {}, 1) == {}


def test_dots_that_lead_to_a_number_are_left_out():
    row = Line("Rent ........ 120", (0.0, 0.0, 300.0, 20.0), 0.9, words=[word("Rent", 0, 0, 50), word("........", 60, 0, 240), word("120", 260, 0, 300)])
    kept = layout.without_leaders(row)
    assert kept.text == "Rent 120" and [w.text for w in kept.words] == ["Rent", "120"]
    lone = Line("Land . 27", (0.0, 0.0, 300.0, 20.0), 0.9, words=[word("Land", 0, 0, 50), word(".", 200, 0, 206), word("27", 260, 0, 300)])
    assert layout.without_leaders(lone).text == "Land 27"
    alone = Line("......", (0.0, 0.0, 100.0, 20.0), 0.9, words=[word("......", 0, 0, 100)])
    assert layout.without_leaders(alone) is None


def test_a_row_of_dots_is_told_from_letters():
    gray = paper(40, 200)
    for x in range(10, 190, 12):
        gray[28:31, x:x + 3] = 30
    assert only_dots(gray, (5, 8, 195, 34))
    gray[8:30, 20:24] = 30
    assert not only_dots(gray, (5, 8, 60, 34))


def test_box_means_are_the_means_of_the_boxes():
    values = np.random.default_rng(0).normal(0, 5, (30, 40)).astype(np.float32)
    means = BoxMeans(values, 7)
    padded = np.pad(values, 8)
    for tall, wide in ((1, 1), (2, 7), (5, 4)):
        want = np.array([[padded[8 + y - tall // 2:8 + y - tall // 2 + tall, 8 + x - wide // 2:8 + x - wide // 2 + wide].mean() for x in range(40)] for y in range(30)])
        assert np.allclose(means(tall, wide), want, atol=1e-3)


def page_of_numbers() -> tuple[np.ndarray, list[Line]]:
    gray, lines = paper(400, 700), []
    for r in range(6):
        for c, x in enumerate((40, 300, 420, 540)):
            y = 60 + 40 * r
            if (r, c) in ((2, 2), (4, 3)):
                gray[y + 10:y + 12, x + 20:x + 34] = 20
                continue
            text = f"Item {r}" if c == 0 else f"{r}{c}5"
            for k in range(len(text)):
                gray[y + 2:y + 18, x + 12 * k:x + 12 * k + 4] = 20
            lines.append(line(text, x, y, x + 12 * len(text), row=r))
    return gray, lines


def test_lone_dashes_in_a_table_are_found():
    gray, lines = page_of_numbers()
    found = dashes(gray, lines)
    assert [(round(d.box[0] / 10), round(d.box[1] / 40)) for d in sorted(found, key=lambda d: d.box[1])] == [(44, 4), (56, 6)]
    assert len(with_dashes(gray, lines)) == len(lines) + 2


def test_the_double_rule_under_a_total_is_no_row_of_dashes():
    gray, lines = page_of_numbers()
    for x in (300, 420, 540):
        gray[281:283, x + 2:x + 30] = gray[287:289, x + 2:x + 30] = 20
    lines[-4:] = [line(row.text, *row.box[:3], h=26, row=5) for row in lines[-4:]]
    assert len(dashes(gray, lines)) == 2


def test_a_drawn_line_under_numbers_is_no_dash():
    gray, lines = page_of_numbers()
    gray[325:327, 300:360] = 20
    assert len(dashes(gray, lines)) == 2


def test_two_tables_stand_apart_by_the_edges_their_points_give():
    share, edges = np.zeros((64, 48), np.float32), np.zeros((4, 64, 48), np.float32)
    for y0, y1 in ((4, 28), (30, 60)):
        share[y0:y1, 6:42] = 1
        ys, xs = np.mgrid[y0:y1, 6:42]
        x, y = (xs + 0.5) / 48, (ys + 0.5) / 64
        edges[:, y0:y1, 6:42] = np.stack([x - 6 / 48, y - y0 / 64, 42 / 48 - x, y1 / 64 - y])
    found = sorted(own_tables(share, edges, 0.5), key=lambda box: box[1])
    assert [tuple(round(v * s) for v, s in zip(box, (48, 64, 48, 64))) for box in found] == [(6, 4, 42, 28), (6, 30, 42, 60)]


def chances(height: int, width: int, marks: dict[str, list[tuple[float, float, float, float]]]) -> np.ndarray:
    out = np.zeros((len(NAMES), height // 10, width // 10), np.float32)
    for name, boxes in marks.items():
        for x0, y0, x1, y1 in boxes:
            out[NAMES.index(name), int(y0 // 10):int(y1 // 10), int(x0 // 10):int(x1 // 10)] = 1
    return out


def test_a_table_area_takes_in_a_column_it_missed():
    rows = table([["Item", "Qty", "Price", "x"], ["Paper", "12", "3.50", "y"], ["Pens", "4", "1.20", "z"], ["Ink", "2", "9.00", "w"]], [100, 300, 420, 560])
    lines = [cell for row in rows for cell in row]
    seen = chances(600, 800, {"table": [(90, 90, 520, 230)]})
    seen[NAMES.index("table"), 9:23, 56:58] = 0.3
    area, = layout.table_areas(lines, seen, 600, 800)
    assert [[cell.text for cell in row] for row in area] == [["Item", "Qty", "Price", "x"], ["Paper", "12", "3.50", "y"], ["Pens", "4", "1.20", "z"], ["Ink", "2", "9.00", "w"]]


def test_notes_and_page_numbers_under_a_table_stay_out():
    rows = table([["Item", "Qty"], ["Paper", "12"], ["Pens", "4"], ["Ink", "2"]], [100, 300])
    for text in ("Source: our own count", "* not counted", "BMI, body mass index; CI, confidence interval"):
        assert len(layout.without_notes(rows + [[line(text, 100, 225, 500)]])) == 4
    assert len(layout.without_notes(rows + [[line("12", 290, 300, 310)]])) == 4
    assert len(layout.without_notes(rows + [[line("Total", 100, 225, 150), line("18", 300, 225, 320)]])) == 5


def test_an_area_is_cut_where_its_header_comes_again_after_a_row_of_totals():
    head, body = ["Year", "Units", "Cost"], [["1", "10", "5"], ["2", "11", "6"], ["3", "12", "7"]]
    closed = [*body, ["Total", "33", "18"]]
    rows = table([head, *closed], [100, 300, 420]) + table([head, *closed], [100, 300, 420], y=300)
    assert [len(part) for part in layout.split_repeats(rows)] == [5, 5]
    assert [len(part) for part in layout.split_repeats(table([head, *body, *body], [100, 300, 420]))] == [7]


def test_sections_under_a_repeated_header_without_totals_stay_one_table(monkeypatch):
    head, body = ["Year", "Units", "Cost"], [["1", "10", "5"], ["2", "11", "6"], ["3", "12", "7"]]
    rows = table([head, *body], [100, 300, 420]) + table([head, *body], [100, 300, 420], y=300)
    assert [len(part) for part in layout.split_repeats(rows)] == [8]
    monkeypatch.setattr(layout, "SPLIT_REPEATS", 1)
    assert [len(part) for part in layout.split_repeats(rows)] == [4, 4]


def test_numbered_paragraphs_are_no_table_unless_the_page_finder_is_sure():
    rows = table([["1.", "First clause"], ["2.", "Second clause"], ["3.", "Third clause"]], [100, 150], wide=300)
    sure = lambda value: {id(cell): value for row in rows for cell in row}
    assert not layout.real_table(rows, sure(0.6)) and layout.real_table(rows, sure(0.95))


def test_a_lone_currency_sign_joins_its_number():
    row = layout.with_signs([line("Sales", 0, 0, 50), line("$", 100, 0, 110), line("1,250", 120, 0, 170), line("12", 200, 0, 220), line("%", 226, 0, 236)])
    assert [cell.text for cell in row] == ["Sales", "$ 1,250", "12 %"]


def test_a_letter_read_for_a_dollar_sign_becomes_one():
    assert layout.with_dollars([["Sales", "$ 1,250", "S 980"], ["Costs", "5 1,100", "5 12.40"]]) == [["Sales", "$ 1,250", "$ 980"], ["Costs", "$ 1,100", "$ 12.40"]]
    assert layout.with_dollars([["Grade", "S 12"], ["Rows", "5 12"]]) == [["Grade", "S 12"], ["Rows", "5 12"]]


def test_a_drawn_part_of_a_larger_table_is_no_table_of_its_own(monkeypatch):
    rows = table([["Item", "Qty", "Price"], ["Paper", "12", "3.50"], ["Pens", "4", "1.20"], ["Ink", "2", "9.00"], ["Glue", "1", "2.10"], ["Tape", "6", "4.40"]], [100, 300, 420])
    lines = [cell for row in rows for cell in row]
    gray = np.full((600, 800), 250, np.uint8)
    y0, y1 = int(rows[0][0].box[1]) - 5, int(rows[1][0].box[3]) + 5
    for y in (y0, (int(rows[0][0].box[3]) + int(rows[1][0].box[1])) // 2, y1):
        gray[y:y + 2, 90:502] = 0
    for x in (90, 290, 410, 500):
        gray[y0:y1 + 2, x:x + 2] = 0
    seen = chances(600, 800, {"table": [(80, y0 - 10, 520, rows[-1][0].box[3] + 10)]})

    class Finder:
        def look(self, gray, boxes):
            return seen, None

    tables = lambda: [len(b.cells) for b in layout.layout(gray, lines, roles=Finder()) if b.kind == "table"]
    assert tables() == [6]
    monkeypatch.setattr(layout, "GRID_PART", 0.0)
    assert tables()[0] == 2


def test_notes_between_rules_make_no_table_where_the_finder_sees_none():
    words = "a sentence that runs over the whole width of the page and goes on"
    lines = [line(words, 100, y, 700, row=k) for k, y in enumerate((100, 160, 220, 280, 340, 400))]
    lines += [line(words, 100, 460, 380, row=6), line("page 12", 420, 460, 700, row=6), line("see", 100, 520, 200, row=7), line("page 14", 420, 520, 700, row=7)]
    gray = np.full((800, 800), 250, np.uint8)
    for y in (140, 200, 380, 560):
        gray[y:y + 2, 100:700] = 0

    def kinds(boxes: dict) -> list[str]:
        class Finder:
            def look(self, gray, boxes_):
                return chances(800, 800, boxes), None
        return [b.kind for b in layout.layout(gray, lines, roles=Finder())]

    assert "table" not in kinds({})
    assert "table" in kinds({"table": [(90, 145, 710, 555)]})


def test_a_blank_form_is_a_table_where_the_page_finder_is_not_quite_sure_of_a_picture():
    form = [line(text, x, y, x + 90, row=r) for text, x, y, r in (("Name of the firm", 120, 210, 0), ("Street and town", 320, 210, 0), ("Date signed", 520, 210, 0),
                                                                  ("Telephone", 120, 310, 1))]  # the other boxes are still to be filled in
    drawn = np.full((800, 800), 250, np.uint8)
    for y in (180, 280, 380, 480):
        drawn[y:y + 3, 100:703] = 0
    for x in (100, 300, 500, 700):
        drawn[180:483, x:x + 3] = 0

    def kinds(sure: float, seen_table: float = 0.0) -> list[str]:
        seen = chances(800, 800, {"picture": [(100, 180, 703, 483)]}) * 1.0
        seen[NAMES.index("picture")] *= sure
        edges = np.zeros((4, *seen.shape[1:]))
        if seen_table:  # a few places tell of a table twice as high as the drawn one
            ys, xs = np.mgrid[:seen.shape[1], :seen.shape[2]]
            x, y = (xs + 0.5) / seen.shape[2], (ys + 0.5) / seen.shape[1]
            seen[NAMES.index("table"), 20:46, 12:20] = seen_table
            edges[:] = x - 100 / 800, y - 180 / 800, 703 / 800 - x, 790 / 800 - y

        class Finder:
            def look(self, gray, boxes):
                return seen, edges
        return [b.kind for b in layout.layout(drawn, form, roles=Finder())]

    assert "table" in kinds(0.9) and "table" not in kinds(1.0) and "table" in kinds(0.9, seen_table=0.6)


def test_an_invoice_with_one_row_filled_in_is_a_table_where_the_page_finder_sees_a_picture(monkeypatch):
    names = [line(text, x, 250, x + 80, row=0) for text, x in (("Item", 110), ("Size", 260), ("Price", 410), ("Amount", 560))]
    filled = [line("Fried rice", 110, 310, 200, row=1), line("60", 560, 310, 600, row=1)]
    drawn, ys, xs = np.full((800, 800), 250, np.uint8), (215, 235, 295, 355, 415, 475, 535, 595), (100, 250, 400, 550, 700)
    for y in ys:  # the first line is one that belongs to the text above the table
        drawn[y:y + 3, 100:703] = 0
    for x in xs:
        drawn[215:598, x:x + 3] = 0
    cells = [["Item", "Size", "Price", "Amount"], ["Fried rice", "", "", "60"]]
    monkeypatch.setattr(layout, "net_cells", lambda nets, lines, drawn, body: (cells, {}, 1, {(0, c): (x + 10, 250, x + 90, 270) for c, x in enumerate(xs[:4])}))
    monkeypatch.setattr(layout, "heading_rows", lambda *a: None)

    def blocks(sure: float, lines: list[Line]) -> list:
        seen = chances(800, 800, {"picture": [(100, 215, 703, 598)]}) * 1.0
        seen[NAMES.index("picture")] *= sure

        class Finder:
            def look(self, gray, boxes):
                return seen, None
        return layout.layout(drawn, lines, roles=Finder(), nets=[object()])

    made = blocks(0.9, names + filled)
    assert [b.cells for b in made if b.kind == "table"] == [cells] and not any(b.kind == "figure" for b in made)
    assert not any(b.kind == "table" for b in blocks(1.0, names + filled))  # a sure picture, a chart with grid lines
    assert not any(b.kind == "table" for b in blocks(0.9, [names[0]] + filled))  # no heading row
    monkeypatch.setattr(layout, "FORM_TABLES", 0)
    assert not any(b.kind == "table" for b in blocks(0.9, names + filled))


def test_pictures_text_boxes_and_blank_forms():
    def page(texts: list[str]) -> list[Line]:
        places = [(x, y, r) for r, y in enumerate((210, 310, 410)) for x in (120, 320, 520)]
        return [line(text, x, y, x + 90, row=r) for text, (x, y, r) in zip(texts, places)]
    names = page(["main server", "second node", "third node"] * 3)
    form = page(["Name of the firm", "Street and town", "Date signed", "Telephone"])  # the other boxes are still to be filled in
    drawn, level = np.full((800, 800), 250, np.uint8), np.full((800, 800), 250, np.uint8)
    for y in (180, 280, 380, 480):
        drawn[y:y + 3, 100:703] = 0
    for x in (100, 300, 500, 700):
        drawn[180:483, x:x + 3] = 0
    level[180:480, 100:700] = 225

    def kinds(gray: np.ndarray, sure: float, lines: list[Line] = names, seen_table: float = 0.0) -> list[str]:
        seen = chances(800, 800, {"picture": [(100, 180, 703, 483)]}) * 1.0
        seen[NAMES.index("picture")] *= sure
        edges = np.zeros((8, *seen.shape[1:]))
        ys, xs = np.mgrid[:seen.shape[1], :seen.shape[2]]
        x, y = (xs + 0.5) / seen.shape[2], (ys + 0.5) / seen.shape[1]
        edges[4:] = x - 100 / 800, y - 180 / 800, 703 / 800 - x, 483 / 800 - y
        if seen_table:  # a few places tell of a table twice as high as the drawn one
            seen[NAMES.index("table"), 20:46, 12:20] = seen_table
            edges[:4] = x - 100 / 800, y - 180 / 800, 703 / 800 - x, 790 / 800 - y

        class Finder:
            def look(self, gray, boxes):
                return seen, edges
        return [b.kind for b in layout.layout(gray, lines, roles=Finder())]

    assert kinds(drawn, 0.95) == ["table"]
    assert kinds(level, 0.95) == ["figure"] and "figure" not in kinds(level, 0.6)
    assert "figure" not in kinds(level, 0.95, page(["text that goes on and on over many lines of a page " * 3] * 9))
    assert kinds(drawn, 0.9, form) == ["table"] and kinds(drawn, 1.0, form) == ["figure"]
    assert kinds(drawn, 0.9, form, seen_table=0.6) == ["table"]


def test_the_middle_line_of_a_taller_cell_joins_its_row():
    cols = [[0, 60], [100, 260], [300, 340]]
    run = [[line("Asthma and", 100, 100, 220)], [line("A", 0, 111, 12), line("7", 300, 111, 312)], [line("bronchitis", 100, 122, 210)],
           [line("B", 0, 160, 12), line("Flu", 100, 160, 140), line("9", 300, 160, 312)]]
    assert [len(row) for row in layout.centred(run, cols, 20)] == [4, 3]


def test_a_picture_gives_way_to_the_table_in_it():
    seen = chances(600, 800, {"table": [(100, 300, 700, 500)], "picture": [(100, 100, 700, 290)]})
    x0, y0, x1, y1 = layout.beside_tables((100, 100, 700, 500), [(100, 300, 700, 500)], seen, 600, 800)
    assert (x0, y0, x1, y1) == (100, 100, 700, 300)
    assert layout.beside_tables((100, 300, 700, 500), [(100, 300, 700, 500)], seen, 600, 800) is None
    assert layout.beside_tables((100, 100, 700, 280), [(100, 300, 700, 500)], seen, 600, 800) == (100, 100, 700, 280)


def test_a_drawn_table_open_at_its_sides_gets_its_outer_columns():
    across = [(y, 100.0, 700.0) for y in (50.0, 100.0, 150.0)]
    assert grid.with_sides([300.0, 500.0], across, 20.0) == [100.0, 300.0, 500.0, 700.0]
    assert grid.with_sides([102.0, 300.0, 698.0], across, 20.0) == [102.0, 300.0, 698.0]


@pytest.fixture
def leaning() -> tuple[np.ndarray, list[Line]]:
    gray, lines = paper(1100, 850), []
    for r in range(12):
        y = 100 + 60 * r
        for x in range(80, 760, 14):
            gray[y:y + 16, x:x + 5] = 20
        lines.append(line("a line of plain words that fills the width of the page", 80, y, 760, h=16, row=r))
    angle = -0.5
    turned = np.asarray(Image.fromarray(gray).rotate(angle, Image.BICUBIC, fillcolor=250))
    drop = np.tan(np.radians(0.5))
    out = []
    for own in lines:
        moved = lambda box: [(x, y + drop * (x - 425)) for x, y in ((box[0], box[1]), (box[2], box[1]), (box[2], box[3]), (box[0], box[3]))]
        words = [Word(w.text, w.box, w.confidence, moved(w.box)) for w in own.words]
        points = moved(own.box)
        out.append(Line(own.text, layout.around(points), 0.99, own.row, points, words))
    return turned, out


def test_the_lean_of_a_page_is_measured(leaning):
    gray, lines = leaning
    assert abs(layout.page_lean(gray, lines) - np.tan(np.radians(0.5))) < 0.001


def test_blocks_of_a_leaning_page_keep_their_place_on_the_scan(leaning):
    gray, lines = leaning
    blocks = layout.layout(gray, lines)
    held = [own for b in blocks for own in b.lines]
    assert {id(own) for own in held} == {id(own) for own in lines}
    for b in blocks:
        inner = layout.span(b.lines)
        assert all(abs(p - q) < 12 for p, q in zip(b.box, inner))


def test_units_row_stands_over_the_values_beside_it():
    from samocr.table_heads import units_rows
    grid = [["", "2012", "2013", "Total"], ["", "", "(millions)", ""], ["Debt", "$ 5", "$ 6", "$ 11"]]
    spans = {(0, 0): (2, 1), (0, 1): (2, 1), (0, 3): (2, 1)}
    grid, spans = units_rows(grid, spans, 2)
    assert grid[1] == ["", "(millions)", "", ""]
    assert spans == {(0, 0): (2, 1), (1, 1): (1, 3)}


def test_units_row_leaves_percent_columns_with_their_own_heading():
    from samocr.table_heads import units_rows
    grid = [["", "2016", "2015", "16 vs 15"], ["", "(in thousands)", "", ""], ["Sales", "$ 5", "$ 6", "29%"]]
    spans = {(0, 0): (2, 1), (0, 3): (2, 1)}
    grid, spans = units_rows(grid, spans, 2)
    assert spans == {(0, 0): (2, 1), (0, 3): (2, 1), (1, 1): (1, 2)}


def test_row_lines_mixes_the_line_head_into_rows():
    import numpy as np
    from samocr.table_net import row_lines
    row = np.full((3, 3), 0.2)
    line_of = np.array([0, 1, 2])
    out = row_lines(row, np.array([0.9, 0.1, 0.5]), line_of)
    assert abs(out[0, 1] - (0.5 * 0.2 + 0.5 * 0.9)) < 1e-9
    assert abs(out[0, 2] - (0.5 * 0.2 + 0.5 * 0.09)) < 1e-9
    assert out[1, 1] == 0.2


def test_table_net_line_head_gives_one_logit_per_line_and_next():
    import torch
    from samocr.table_net import TableNet, FEATURES
    net = TableNet(d=32, layers=1, heads=2, lines=1).eval()
    n = 5
    boxes = torch.rand(1, n, 4) * 100
    line = torch.tensor([[0, 0, 1, 2, 2]])
    net(torch.rand(1, n, FEATURES), boxes, line, torch.tensor([10.0]), torch.zeros(1, n, n), torch.zeros(1, n, n), torch.ones(1, n, dtype=torch.bool))
    assert net.line_logits.shape == (1, 3)
    assert TableNet(**net.config).lines == 1


def test_thin_label_column_goes_back_to_the_labels():
    from samocr.table_heads import thin_label_column
    grid = [["", "", "2009", "2008"],
            ["Intrinsic value", "", "$ 16.4", "$ 21.4"],
            ["Stock compensation", "Awards (in millions)", "$ 11.8", "$ 11.3"],
            ["Issued options", "", "710", "671"],
            ["Weighted average", "...", "$14.83", "$16.55"],
            ["Fair value", "", "$ 10.5", "$ 11.1"], ["Vested", "", "12", "13"], ["Forfeited", "", "3", "4"]]
    out, spans = thin_label_column(grid, {}, 1)
    assert [row[0] for row in out[1:3]] == ["Intrinsic value", "Stock compensation Awards (in millions)"]
    assert out[4] == ["Weighted average", "$14.83", "$16.55"]
    assert len(out[0]) == 3 and spans == {}


def test_thin_label_column_keeps_a_real_column():
    from samocr.table_heads import thin_label_column
    grid = [["", "Rate", "2009"], ["A", "5%", "10"], ["B", "6%", "12"], ["C", "", "14"]]
    assert thin_label_column(grid, {}, 1)[0] == grid


def test_thin_label_column_narrows_spans_over_it():
    from samocr.table_heads import thin_label_column
    grid = [["", "", "2009"], ["Total", "", ""], ["A", "", "1"], ["B", "", "2"], ["C", "", "3"], ["D", "", "4"]]
    out, spans = thin_label_column(grid, {(1, 0): (1, 3)}, 1)
    assert out[2] == ["A", "1"] and spans == {(1, 0): (1, 2)}


def test_after_a_row_of_totals_a_small_extra_gap_is_enough_to_cut(monkeypatch):
    head, body = ["Year", "Units", "Cost"], [["1", "10", "5"], ["2", "11", "6"], ["3", "12", "7"]]
    closed = [*body, ["Total", "33", "18"]]
    rows = table([head, *closed], [100, 300, 420]) + table([head, *closed], [100, 300, 420], y=255)
    assert [len(part) for part in layout.split_repeats(rows)] == [5, 5]
    monkeypatch.setattr(layout, "TOTAL_GAP", 2.0)
    assert [len(part) for part in layout.split_repeats(rows)] == [10]


def test_nothing_here_marks_of_tables_are_known():
    for text in ("—", "—%", "— %", "$ —", "#%", "(—)", "-"):
        assert layout.NIL.match(text), text
    for text in ("Total", "12", "$", "%", "- 5"):
        assert not layout.NIL.match(text), text


def test_spaced_thousands_keep_their_fives():
    """A statement that writes 5 934.82 for five thousand keeps it, and a 5 inside a number is never a dollar sign."""
    assert layout.with_dollars([["Rent", "5 934.82", "37 111.43"], ["Fees", "", "110 189.39"]]) == [["Rent", "5 934.82", "37 111.43"], ["Fees", "", "110 189.39"]]
    assert layout.with_dollars([["Fuel", "75 368.06"]]) == [["Fuel", "75 368.06"]]
    assert layout.with_dollars([["Fuel", "5 368.06"]]) == [["Fuel", "$ 368.06"]]


def test_text_on_streaky_paper_is_no_picture():
    """Lines of text on grey paper with streaks down the whole page are text; a dark block on it is still a picture."""
    rng = np.random.default_rng(0)
    gray = (200 + 25 * np.sin(np.linspace(0, 20, 800)))[None].repeat(1000, 0) + rng.normal(0, 4, (1000, 800))
    lines = []
    for k in range(6):
        y = 200 + 40 * k
        gray[y + 4:y + 20, 120:400] = 40
        lines.append(Line(text="Grocery Mart 1,250.00", box=(115, y, 405, y + 24), confidence=1.0, words=[]))
    box = (100, 180, 700, 460)
    assert layout.only_text(gray.astype(np.uint8), box, lines)
    gray[300:420, 450:650] = 30
    assert not layout.only_text(gray.astype(np.uint8), box, lines)


def test_a_line_down_the_page_is_no_streak_in_the_paper():
    """A thinly drawn chart whose side goes on as a table's edge below stays a picture: a drawn line, soft at its edge, is no streak."""
    gray = np.full((1000, 800), 255, np.uint8)
    gray[100:800, 130:132], gray[100:800, 132] = 0, 180
    for y, x in ((150, 700), (260, 300), (340, 500), (430, 700)):
        gray[y:y + 2, 130:x] = 0
    lines = [Line(text="Watts peak", box=(300, y, 420, y + 20), confidence=1.0, words=[]) for y in (170, 290, 370)]
    assert not layout.only_text(gray, (100, 120, 720, 460), lines)


def test_amounts_cut_by_a_column_go_back_together():
    """A currency word, DR or CR, or the first group of 7 866.83 that stands a word space from its amount goes back into its cell."""
    cells = [["Date", "Amount", "", "Balance", ""], ["01", "Rs.", "1,805.35", "304,229.30", "DR"], ["02", "7", "866.83", "12.00", "CR"]]
    near = {(r, k): (k * 100.0, 0.0, k * 100 + 90.0, 20.0) for r in range(3) for k in range(5)}
    assert layout.joined_signs(cells, {}, dict(near), 1)[0] == [["Date", "Amount", "Balance"], ["01", "Rs. 1,805.35", "304,229.30 DR"], ["02", "7 866.83", "12.00 CR"]]
    far = {(r, k): (k * 300.0, 0.0, k * 300 + 90.0, 20.0) for r in range(3) for k in range(5)}
    assert layout.joined_signs(cells, {}, far, 1)[0] == cells


def test_a_drawn_table_without_its_outer_line_keeps_that_column():
    """Text beside the rows of a drawn table, inside the page finder's table, is one more column; a stray note is not."""
    drawn = grid.Grid((300, 100, 700, 400), [100, 160, 400], [300, 500, 700], [], [])
    lines = [Line(text, (x, 170 + 40 * k, x + 60, 195 + 40 * k), 1.0) for k in range(5) for x, text in ((320, "4.50"), (520, "160"))]
    names = [Line("Plant manager", (90, 170 + 40 * k, 260, 195 + 40 * k), 1.0) for k in range(5)]
    last = [Line("7.18", (720, 170 + 40 * k, 790, 195 + 40 * k), 1.0) for k in range(4)]
    page = [(80, 95, 800, 405)]
    left = layout.with_open_side(drawn, lines + names, page, 25.0)
    assert len(left.xs) == 4 and left.xs[0] < 90 and left.xs[1:] == drawn.xs and left.box[0] == left.xs[0]
    both = layout.with_open_side(drawn, lines + names + last, page, 25.0)
    assert len(both.xs) == 5 and both.xs[-1] > 790
    assert layout.with_open_side(drawn, lines + last[:2], page, 25.0) == drawn
    assert layout.with_open_side(drawn, lines + last, [(300, 95, 705, 405)], 5.0) == drawn
    assert layout.with_open_side(drawn, lines + last, [], 25.0) == drawn


def test_a_body_label_does_not_span_the_total_row_below_it():
    from samocr.table_heads import body_unspan
    grid = [["", "2016", "2015"], ["Cumulative", "(79.2)", "(39.4)"], ["Pension", "(284.2)", "(275.2)"], ["", "$(363.2)", "$(313.4)"]]
    assert body_unspan(grid, {(2, 0): (2, 1)}, 1) == {}
    assert body_unspan(grid, {(2, 0): (2, 1)}, 1, last_only=True) == {}
    assert body_unspan(grid, {(1, 0): (2, 1)}, 1, last_only=True) == {(1, 0): (2, 1)}
    assert body_unspan(grid, {(0, 0): (2, 1)}, 1) == {(0, 0): (2, 1)}


def test_a_label_over_rows_with_their_own_sub_labels_keeps_its_span():
    from samocr.table_heads import body_unspan
    grid = [["", "n", "%"], ["Age", "<50", "12 (34%)"], ["", "50 or more", "23 (66%)"]]
    assert body_unspan(grid, {(1, 0): (2, 1)}, 1) == {(1, 0): (2, 1)}


def test_plain_figure_tables_keep_their_spanning_labels_in_money_mode():
    from samocr.table_heads import body_unspan
    grid = [["Region", "Volume", "x"], ["Precentral", "352", "-35"], ["", "120", "10"]]
    assert body_unspan(grid, {(1, 0): (2, 1)}, 1, money=True) == {(1, 0): (2, 1)}
    grid = [["", "2016", "2015"], ["Pension", "(284.2)", "(275.2)"], ["", "$(363.2)", "$(313.4)"]]
    assert body_unspan(grid, {(1, 0): (2, 1)}, 1, money=True) == {}


def test_a_spanning_heading_takes_in_the_empty_cell_beside_it():
    from samocr.table_heads import heading_gaps
    grid = [["", "", "Year Ended December 31", ""], ["", "2011", "2010", "2009"], ["Sales", "5", "4", "3"]]
    got, spans = heading_gaps(grid, {(0, 0): (2, 1), (0, 2): (1, 2)}, 2)
    assert got[0][1] == "Year Ended December 31" and spans == {(0, 0): (2, 1), (0, 1): (1, 3)}
    grid = [["", "Actual", "", "Required", ""], ["", "Amount", "Ratio", "Amount", "Ratio"]]
    got, spans = heading_gaps(grid, {(0, 1): (1, 1), (0, 3): (1, 2)}, 2)
    assert spans[0, 1] == (1, 1)


def test_a_label_alone_in_its_row_spans_the_row():
    from samocr.table_heads import label_rows
    grid = [["", "2016", "2015"], ["Long-term debt", "", ""], ["Notes", "5", "4"]]
    assert label_rows(grid, {}, 1) == {(1, 0): (1, 3)}
    assert label_rows([["", "2016"], ["Debt", ""]], {}, 1) == {}


def test_body_shapes_the_keys_never_have_are_tidied():
    from samocr.table_heads import tidy_body
    grid = [["", "2016", "2015", "2014"], ["Notes", "5", "4", "3"], ["", "", "", ""], ["Debt", "", "", ""], ["Loans", "7", "6", ""]]
    got, spans = tidy_body(grid, {(1, 3): (2, 1), (3, 0): (1, 2)}, 1)
    assert spans == {(2, 0): (1, 4)} and len(got) == 4 and got[3][0] == "Loans"


def test_two_amounts_in_one_cell_are_split():
    """Two amounts with cents read as one line go into the empty cell to the right, or into a new last column; a DR read at the
    start of the next amount goes back to its own; a heading cell and figures without cents stay."""
    cells = [["Date", "Amount", "Balance", ""], ["01", "Rs. 7,556.02", "DR 21,820.94", ""], ["02", "4,057.66 20,593.12", "", ""],
             ["03", "1 234 567", "", ""]]
    got, _ = layout.split_amounts(cells, {}, {}, 1)
    assert got == [["Date", "Amount", "Balance", ""], ["01", "Rs. 7,556.02 DR", "21,820.94", ""], ["02", "4,057.66", "20,593.12", ""],
                   ["03", "1 234 567", "", ""]]
    last = [["Date", "Balance"], ["01", "2 165.10 CR 45 572.01 CR"], ["02", "1 818.35 DR 43 753.66"], ["03", "43 753.66"]]
    got, _ = layout.split_amounts(last, {}, {}, 1)
    assert got == [["Date", "Balance", ""], ["01", "2 165.10 CR", "45 572.01 CR"], ["02", "1 818.35 DR", "43 753.66"], ["03", "43 753.66", ""]]
    once = [["Date", "Balance"], ["01", "2 165.10 45 572.01"], ["02", "43 753.66"]]
    assert layout.split_amounts(once, {}, {}, 1)[0] == once
    spans = {(1, 1): (1, 2)}
    got, _ = layout.split_amounts([["Date", "Amount", "Balance"], ["01", "8,783.84 29,376.96", ""]], spans, {}, 1)
    assert got[1] == ["01", "8,783.84", "29,376.96"] and spans == {}
