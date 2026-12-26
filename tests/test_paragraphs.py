import numpy as np

from samocr.formats import markdown, para
from samocr.html import Block, Page, in_sequence, kept_breaks, only_text, to_html, unbroken
from samocr.pipeline import Line, Word


def line(text: str, x0: float, y0: float, x1: float, h: float = 20, row: int = 0) -> Line:
    return Line(text, (float(x0), float(y0), float(x1), float(y0 + h)), 0.99, row)


def spread(parts: list[tuple[str, float, float]], y: float, row: int) -> list[Line]:
    return [Line(text, (x0, y, x1, y + 20), 0.99, row, words=[Word(text, (x0, y, x1, y + 20), 0.99)]) for text, x0, x1 in parts]


def test_a_justified_line_read_in_pieces_is_one_line_again():
    above = line("strepsirrhine primate, from Madagascar that contains a single", 100, 100, 700, row=0)
    pieces = spread([("species,", 100, 180), ("Babakotia", 222, 330), ("radofilai.", 374, 470), ("Together", 512, 610), ("with", 652, 700)], 126, 1)
    below = line("other sloth lemurs it forms the family of the giant lemurs", 100, 152, 700, row=2)
    rows = unbroken([above, *pieces, below])
    assert [r.text for r in rows] == [above.text, "species, Babakotia radofilai. Together with", below.text]
    assert len(rows[1].words) == 5


def test_the_cells_of_a_table_row_stay_apart():
    above = line("The table below shows the sales of the last three years", 100, 100, 700, row=0)
    cells = spread([("Year", 100, 140), ("Sales", 300, 350), ("Profit", 640, 700)], 126, 1)
    assert len(unbroken([above, *cells])) == 4


def test_an_address_keeps_its_lines_and_prose_does_not():
    address = [line("Clinical Laboratory Science Program", 100, 100, 420), line("1350 Walton Way", 100, 124, 250),
               line("Augusta, GA 30901", 100, 148, 270), line("Phone: 706 481 7487", 100, 172, 290)]
    block = Block("p", address, (100, 100, 420, 192), " ".join(a.text for a in address))
    assert kept_breaks(block, [block], None).count("\n") == 3
    prose = [line("The committee met in the hall of the National Association of", 100, 100, 640), line("Athletics in Nashville, where the guests from Grand", 100, 124, 560),
             line("Canyon University had been waiting for them.", 100, 148, 500)]
    block = Block("p", prose, (100, 100, 640, 168), " ".join(a.text for a in prose))
    assert "\n" not in kept_breaks(block, [block], None)


def test_kept_lines_are_written_in_every_format():
    b = Block("p", [], (0, 0, 10, 10), "1350 Walton Way\nAugusta, GA 30901")
    assert "1350 Walton Way  \nAugusta, GA 30901" in markdown([Page(1, [b], [], 100, 100, 200)], "x")
    assert para(b.text).count("<w:br/>") == 1
    lines = [line("Clinical Laboratory Science Program", 100, 300, 420, row=0), line("1350 Walton Way", 100, 324, 250, row=1),
             line("Augusta, GA 30901", 100, 348, 270, row=2), line("Phone: 706 481 7487", 100, 372, 290, row=3)]
    assert "1350 Walton Way<br>\nAugusta, GA 30901<br>" in to_html([(np.full((1100, 850), 255, np.uint8), lines)])


def test_lettered_lines_are_items_of_their_own():
    a, b, c = line("a) Name", 120, 100, 200, row=0), line("b) Address", 120, 124, 220, row=1), line("c) Phone", 120, 148, 210, row=2)
    assert in_sequence([a, b, c], 20) == {id(a), id(b), id(c)}
    assert not in_sequence([line("a) Name", 120, 100, 200), line("b) Address", 400, 124, 500)], 20)
    assert not in_sequence([line("2) Name", 120, 100, 200), line("5) Address", 120, 124, 220)], 20)


def test_text_on_a_coloured_box_is_no_picture():
    page = np.full((400, 600), 250, np.uint8)
    page[50:300, 50:500] = 120
    lines = [line("Forest House Surgery", 150, 90, 400), line("Complaints and Comments", 130, 150, 420)]
    for one in lines:
        x0, y0, x1, y1 = (int(v) for v in one.box)
        page[y0 + 4:y1 - 4:3, x0:x1] = 0
    assert only_text(page, (50, 50, 500, 300), lines)
    page[230:290, 80:480:9] = 0
    assert not only_text(page, (50, 50, 500, 300), lines)
