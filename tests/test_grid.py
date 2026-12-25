import numpy as np
from PIL import Image, ImageDraw

from samocr.grid import cells, filled, grids
from samocr.html import document, layout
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
