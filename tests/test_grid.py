import numpy as np
from PIL import Image, ImageDraw

from samocr.grid import Grid, cells, filled, grids, mended, pale, rules, with_bands
from samocr.html import document, layout, through_edges
from samocr.pipeline import Line, Word


def word(text, cx, cy):
    box = (cx - 8 * len(text), cy - 12, cx + 8 * len(text), cy + 12)
    return Line(text, box, 0.99, words=[Word(text, box, 0.99)])


def drawn():
    image = Image.new("L", (900, 500), 255)
    pen = ImageDraw.Draw(image)
    ys, xs = [50, 110, 170, 230], [50, 300, 550, 800]
    for y in ys:
        pen.line([(xs[0], y), (xs[-1], y)], fill=0, width=2)
    for x in xs:
        pen.line([(x, ys[1] if x == 550 else ys[0]), (x, ys[-1])], fill=0, width=2)
    texts = [("Name", 175, 80), ("Scores", 550, 80), ("Ann", 175, 140), ("12", 425, 140), ("15", 675, 140),
             ("Bo", 175, 200), ("9", 425, 200), ("11", 675, 200)]
    return np.asarray(image), [word(t, x, y) for t, x, y in texts]


def test_a_drawn_grid_gives_its_cells_and_merged_header():
    gray, lines = drawn()
    found = grids(gray, 30)
    assert len(found) == 1
    text, spans = cells(found[0], lines, 30)
    assert text == [["Name", "Scores", ""], ["Ann", "12", "15"], ["Bo", "9", "11"]] and spans == {(0, 1): (1, 2)}


def test_a_page_with_a_drawn_table_writes_it_with_colspan():
    gray, lines = drawn()
    blocks = layout(gray, lines)
    tables = [b for b in blocks if b.kind == "table"]
    assert len(tables) == 1 and tables[0].spans == {(0, 1): (1, 2)}
    assert 'colspan="2">Scores<' in document([(1, blocks)], "t")


def test_lines_of_text_alone_make_no_grid():
    image = Image.new("L", (900, 500), 255)
    pen = ImageDraw.Draw(image)
    for y in range(60, 400, 40):
        pen.text((60, y), "Plain words on a line of text " * 3, fill=0)
    assert grids(np.asarray(image), 30) == []


def test_an_underline_inside_a_cell_is_no_rule():
    gray, lines = drawn()
    image = Image.fromarray(gray.copy())
    ImageDraw.Draw(image).line([(556, 212), (700, 212)], fill=0, width=2)
    found = grids(np.asarray(image), 30)
    assert len(found) == 1 and len(found[0].ys) == 4



def test_an_underlined_link_filling_its_cell_is_no_rule():
    gray, lines = drawn()
    image = Image.fromarray(gray.copy())
    ImageDraw.Draw(image).line([(560, 214), (790, 214)], fill=0, width=2)
    lines.append(Line("a long underlined link", (562, 190, 788, 212), 0.99))
    found = grids(np.asarray(image), 30, [line.box for line in lines])
    assert len(found) == 1 and len(found[0].ys) == 4


def test_a_table_that_rules_only_its_columns_gets_a_row_per_line():
    image = Image.new("L", (900, 500), 255)
    pen = ImageDraw.Draw(image)
    for y in (50, 110, 400):
        pen.line([(50, y), (800, y)], fill=0, width=2)
    for x in (50, 300, 550, 800):
        pen.line([(x, 50), (x, 400)], fill=0, width=2)
    lines = [word(t, x, 80) for t, x in (("A", 175), ("B", 425), ("C", 675))]
    lines += [word(f"{t}{y}", x, y) for y in (150, 200, 250, 300) for t, x in (("a", 175), ("b", 425), ("c", 675))]
    text, spans = cells(grids(np.asarray(image), 30)[0], lines, 30)
    assert len(text) == 5 and text[2] == ["a200", "b200", "c200"] and spans == {}


def test_a_shaded_header_band_keeps_the_lines_around_it():
    gray, lines = drawn()
    image = Image.fromarray(gray.copy())
    pen = ImageDraw.Draw(image)
    pen.rectangle([(51, 52), (799, 108)], fill=185)
    pen.line([(50, 50), (800, 50)], fill=0, width=2)
    pen.line([(50, 110), (800, 110)], fill=0, width=2)
    pen.line([(50, 50), (50, 230)], fill=0, width=2)
    pen.line([(800, 50), (800, 230)], fill=0, width=2)
    pen.line([(300, 50), (300, 230)], fill=0, width=2)
    text, spans = cells(grids(np.asarray(image), 30)[0], lines, 30)
    assert text[0][:2] == ["Name", "Scores"] and spans == {(0, 1): (1, 2)}


def test_filled_counts_a_merged_cell_once():
    assert filled([["Name", "Scores", ""], ["Ann", "", "15"]], {(0, 1): (1, 2)}) == 0.8


def scanned(seed=0):
    """A table with a dark header band, shaded rows and white lines down, as on a scan."""
    image = Image.new("L", (1000, 700), 244)
    pen = ImageDraw.Draw(image)
    xs, ys = [80, 360, 640, 920], [100, 160, 220, 280, 340]
    for r, (a, b) in enumerate(zip(ys, ys[1:])):
        pen.rectangle([(xs[0], a), (xs[-1], b - 1)], fill=90 if r == 0 else 214 if r % 2 else 244)
    for x in xs[1:-1]:
        pen.rectangle([(x - 2, ys[0]), (x + 2, ys[-1])], fill=250)
    pen.line([(xs[0], ys[-1]), (xs[-1], ys[-1])], fill=205, width=2)
    pen.line([(xs[0], ys[0]), (xs[0], ys[-1])], fill=205, width=2)
    pen.line([(xs[-1], ys[0]), (xs[-1], ys[-1])], fill=205, width=2)
    noise = np.random.default_rng(seed).normal(0, 3, (700, 1000))
    return np.clip(np.asarray(image) + noise, 0, 255).astype(np.uint8), xs, ys


def test_shaded_rows_and_pale_lines_make_a_faint_grid():
    gray, xs, ys = scanned()
    found = [g for g in grids(gray, 24) if g.faint]
    assert len(found) == 1
    assert np.allclose(found[0].xs, xs, atol=8) and np.allclose(found[0].ys, ys, atol=8)


def test_grain_and_a_shaded_box_make_no_grid():
    noise = np.random.default_rng(1).normal(0, 6, (700, 1000))
    assert grids(np.clip(240 + noise, 0, 255).astype(np.uint8), 24) == []
    image = Image.new("L", (1000, 700), 244)
    ImageDraw.Draw(image).rectangle([(100, 100), (900, 400)], fill=205)
    assert grids(np.clip(np.asarray(image) + noise / 2, 0, 255).astype(np.uint8), 24) == []


def test_a_drawn_grid_is_not_faint():
    gray, _ = drawn()
    assert [g.faint for g in grids(gray, 30)] == [False]


def banded():
    image = Image.new("L", (900, 420), 255)
    pen = ImageDraw.Draw(image)
    ys, xs = [100, 160, 220, 280], [50, 300, 550, 800]
    pen.rectangle([50, 50, 800, 100], fill=40)
    for x in range(330, 520, 18):
        pen.rectangle([x, 63, x + 11, 87], fill=250)
    for y in ys[1:]:
        pen.line([(xs[0], y), (xs[-1], y)], fill=0, width=2)
    for x in xs:
        pen.line([(x, 100), (x, ys[-1])], fill=0, width=2)
    texts = [("Fees", 425, 75)] + [(f"{r}{c}", x, y) for r, y in enumerate((130, 190, 250)) for c, x in enumerate((175, 425, 675))]
    return np.asarray(image), [word(t, x, y) for t, x, y in texts]


def test_the_strips_between_light_letters_on_a_band_are_no_lines():
    gray, _ = banded()
    assert sorted(round(x) for x, _, _ in rules(gray, 30)[1]) == [50, 300, 550, 800]


def test_a_title_on_a_band_is_a_row_of_the_table_below_it():
    grid = Grid((50, 50, 800, 280), [100, 160, 220, 280], [50, 300, 550, 800], [(y, 50, 800) for y in (160, 220, 280)],
                [(x, 100, 280) for x in (50, 300, 550, 800)])
    _, lines = banded()
    text, spans = cells(with_bands(grid, lines, 30), lines, 30)
    assert text == [["Fees", "", ""], ["00", "01", "02"], ["10", "11", "12"], ["20", "21", "22"]] and spans == {(0, 0): (1, 3)}
    assert with_bands(grid, lines[1:], 30) is grid


def test_a_line_that_runs_over_a_column_edge_joins_its_cells():
    parts = [Word("Company", (200, 90, 296, 114), 0.99), Word("details", (304, 90, 400, 114), 0.99)]
    line = Line("Company details", (200, 90, 400, 114), 0.99, words=parts)
    assert through_edges([line], [50, 300, 550], [80, 120, 160], 30) == {(0, 0)}
    apart = [parts[0], Word("details", (330, 90, 426, 114), 0.99)]
    assert through_edges([Line("Company details", (200, 90, 426, 114), 0.99, words=apart)], [50, 300, 550], [80, 120, 160], 30) == set()


def test_figures_in_two_rows_stay_apart_where_the_line_between_them_is_missed():
    rows = [(y, x0, x1) for y in (50, 110, 170, 230) for x0, x1 in ((50, 300), (300, 550)) if (y, x0) != (170, 50)]
    grid = Grid((50, 50, 550, 230), [50, 110, 170, 230], [50, 300, 550], rows, [(x, 50, 230) for x in (50, 300, 550)])
    texts = [("Degrees", "Weight", 80), ("12", "1.235E-06", 140), ("13", "1.201E-06", 200)]
    lines = [Line(t, (x, y - 12, x + 90, y + 12), 0.99) for a, b, y in texts for t, x in ((a, 80), (b, 330))]
    assert cells(grid, lines, 30) == ([["Degrees", "Weight"], ["12", "1.235E-06"], ["13", "1.201E-06"]], {})
    lines[2] = Line("Twelve", lines[2].box, 0.99)
    assert cells(grid, lines, 30)[1] == {(1, 0): (2, 1)}


def test_a_pale_line_is_seen_along_text_that_stands_close_to_it():
    page = np.clip(245 + np.random.default_rng(3).normal(0, 2, (500, 900)), 0, 255).astype(np.uint8)
    for y in (50, 130, 210, 290):
        page[y - 1:y + 2, 50:801] = 205
    for x in range(52, 170, 10):
        page[185:205, x:x + 4] = 20
    assert [(round(y), x0, x1) for y, x0, x1 in pale(page, 30, [], 4.0)] == [(y, 50, 801) for y in (50, 130, 210, 290)]


def test_a_pale_line_ends_where_it_is_no_longer_drawn():
    image = Image.new("L", (900, 200), 245)
    ImageDraw.Draw(image).line([(200, 100), (700, 100)], fill=205, width=2)
    (_, x0, x1), = pale(np.asarray(image), 30, [], 4.0)
    assert abs(x0 - 200) <= 3 and abs(x1 - 700) <= 3


def test_pieces_of_a_broken_line_are_one_line():
    lines = mended([(100.0, 50, 300), (100.5, 306, 700), (160.0, 50, 300), (100.0, 760, 900)], 9)
    assert [(round(y), x0, x1) for y, x0, x1 in lines] == [(100, 50, 700), (160, 50, 300), (100, 760, 900)]


def _strokes_reference(mask, length, thick, gap=3):
    """strokes as it was before the groups kept their order themselves: sorted again after every run."""
    from samocr.grid import runs
    groups = []
    for row, start, end in sorted(runs(mask, length)):
        joined = False
        for g in reversed(groups):
            if row - g[4] > gap:
                break
            if start < g[3] and end > g[2]:
                g[0] += row
                g[1] += 1
                g[2], g[3], g[4] = min(g[2], start), max(g[3], end), row
                joined = True
                break
        if not joined:
            groups.append([row, 1, start, end, row, row])
        groups.sort(key=lambda g: g[4])
    return [(g[0] / g[1], g[2], g[3]) for g in groups if g[4] - g[5] + 1 <= thick]


def test_strokes_same_as_before_on_random_pictures():
    from samocr.grid import strokes
    rng = np.random.default_rng(1)
    for i in range(400):
        h, w = int(rng.integers(5, 80)), int(rng.integers(20, 200))
        mask = rng.random((h, w)) < rng.choice([0.3, 0.6, 0.9])
        mask[rng.integers(0, h, 4)] = True
        length, thick, gap = int(rng.integers(1, 25)), float(rng.integers(1, 8)), int(rng.integers(1, 4))
        assert strokes(mask, length, thick, gap) == _strokes_reference(mask, length, thick, gap)


def test_upper_quarter_is_numpys_75th_percentile_to_the_bit():
    from samocr.grid import upper_quarter
    rng = np.random.default_rng(0)
    for i in range(3000):
        n = int(rng.integers(1, 1500))
        a = (rng.random(n) * rng.choice([1, 255, 1e-3])).astype(np.float32)
        if i % 3 == 0:
            a = np.round(a)
        want, got = np.percentile(a, 75), upper_quarter(a)
        assert want == got and type(want) is type(got)
