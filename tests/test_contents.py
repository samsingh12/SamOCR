import numpy as np

from samocr.html import Block, beside, contents, notes_last, page_number, to_html
from samocr.pipeline import Line, Word


def rows(*texts):
    return [[Line(t, (100.0 * k, 30.0 * r, 100.0 * k + 90, 30.0 * r + 20), 0.99) for k, t in enumerate(row)] for r, row in enumerate(texts)]


def test_page_numbers_come_in_order():
    assert page_number("ix") == (0, 9) and page_number("xiv") == (0, 14) and page_number("12") == (1, 12)
    assert page_number("ix") < page_number("1")
    assert page_number("Total") is None and page_number("") is None


def test_entries_of_a_contents_page():
    run = rows(("Foreword", "vii"), ("1.", "Front Matter", "1"), ("Part I: Beginnings",), ("2.", "A long title that goes on and",), ("ends here", "13"), ("3.", "Sources", "38"), ("4.", "Notes", "55"))
    out = contents(run, True)
    assert [" ".join(line.text for line in row) for row in out] == ["Foreword vii", "1. Front Matter 1", "Part I: Beginnings", "2. A long title that goes on and ends here 13", "3. Sources 38", "4. Notes 55"]


def test_other_tables_are_no_contents():
    assert contents(rows(*[(f"Item {k}", str(40 - 3 * k)) for k in range(9)]), True) is None
    assert contents(rows(*[(str(k), str(3 * k)) for k in range(9)]), True) is None
    assert contents(rows(*[(f"Item {k}", "Yes", "No", str(3 * k)) for k in range(9)]), True) is None
    assert contents(rows(*[(f"Item {k}", str(3 * k)) for k in range(5)]), False) is None


def test_contents_under_a_page_heading_stay_a_table():
    entries = [(f"Note {k} Segment information", str(200 + 3 * k)) for k in range(9)]
    head = [Line("Page", (100.0, -30.0, 190.0, -10.0), 0.99)]
    assert contents([head] + rows(*entries), True) is None
    elsewhere = [Line("Page", (0.0, -30.0, 60.0, -10.0), 0.99)]
    assert contents([elsewhere] + rows(*entries), True) is not None
    assert contents(rows(*entries), True) is not None


def with_words(y, *words):
    held, x = [], 100.0
    for text in words:
        held.append(Word(text, (x, y, x + 10.0 * len(text), y + 20), 0.99))
        x += 10.0 * len(text) + 10
    return Line(" ".join(words), (100.0, y, x - 10, y + 20), 0.99, words=held)


def test_lines_with_dots_and_a_page_number_are_entries_of_a_list():
    lines = [with_words(100, "Table", "of", "Contents")]
    for k, (title, number) in enumerate((("Measurement of length", "3"), ("Method", "6"), ("How molecules move", "12"), ("Cells", "15"), ("Diffusion", "21"))):
        lines.append(with_words(160.0 + 26 * k, *title.split(), "..........", number) if k % 2 else with_words(160.0 + 26 * k, *title.split(), ".........." + number))
    out = to_html([(np.full((1100, 850), 255, np.uint8), lines)])
    for entry in ("Measurement of length 3", "Method 6", "How molecules move 12", "Cells 15", "Diffusion 21"):
        assert f"<li>{entry}</li>" in out


def test_a_caption_beside_a_picture_goes_with_it():
    picture, far = Block("figure", box=(50, 50, 400, 500)), Block("figure", box=(50, 700, 400, 900))
    caption = Block("caption", box=(420, 400, 700, 490), text="Figure 3 A mill")
    assert beside(caption, [far, picture], 40) is picture
    assert beside(caption, [far], 40) is None and beside(caption, [picture], 10) is None


class Told:
    def __init__(self, notes):
        self.notes = {id(b.lines[0]) for b in notes}

    def chance(self, lines, name):
        return float(id(lines[0]) in self.notes)


def test_footnotes_come_after_the_last_column():
    block = lambda text, x, y: Block("p", [Line(text, (x, y, x + 300, y + 20), 0.99)], (x, y, x + 300, y + 200), text)
    left, note, right, under = block("left", 50, 100), block("1 note", 50, 800), block("right", 400, 100), block("2 note", 400, 800)
    foot = Block("foot", [Line("12", (400, 1050, 420, 1070), 0.99)], (400, 1050, 420, 1070), "12")
    told = Told([note, under])
    assert [b.text for b in notes_last([left, note, right, under, foot], told)] == ["left", "right", "1 note", "2 note", "12"]
    inside, below = block("1 note", 50, 300), block("below", 50, 600)
    assert [b.text for b in notes_last([left, inside, below, right], Told([inside]))] == ["left", "1 note", "below", "right"]
