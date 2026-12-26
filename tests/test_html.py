import numpy as np
from PIL import Image

from samocr.html import Block, column_groups, dotted, export, known_heading, named_table, numbered_heads, row_labels, to_html, without_edges
from samocr.pipeline import Line


def line(text: str, x0: float, y0: float, x1: float, h: float = 20, row: int = 0) -> Line:
    return Line(text, (float(x0), float(y0), float(x1), float(y0 + h)), 0.99, row)


def page(width: int = 850, height: int = 1100) -> np.ndarray:
    return np.full((height, width), 255, np.uint8)


class FakeRecognizer:
    lexicon = None


class FakeOCR:
    recognizer = FakeRecognizer()

    def read(self, image, dpi=None):
        return [line("Hello from a picture file that SamOCR has read.", 50, 50, 600)]

    def read_files(self, paths, dpi=None, pages=None, cores=None):
        return [[self.read(None)]]


def test_title_paragraphs_and_a_word_split_at_a_line_end():
    lines = [line("Annual Report", 100, 80, 500, h=44, row=0),
             line("This is the first line of a long para-", 100, 160, 700, row=1),
             line("graph that goes on to the end of the page.", 100, 186, 720, row=2),
             line("A second paragraph starts after a gap and runs on", 100, 240, 700, row=3),
             line("for one more line here.", 100, 266, 400, row=4)]
    out = to_html([(page(), lines)], words={"paragraph": 1})
    assert "<title>Annual Report</title>" in out and "<h1>Annual Report</h1>" in out
    assert "<p>This is the first line of a long paragraph that goes on to the end of the page.</p>" in out
    assert "<p>A second paragraph starts after a gap and runs on for one more line here.</p>" in out


def test_heading_levels_start_at_h1_and_never_skip():
    lines = [line("1 Introduction", 100, 80, 400, h=32, row=0),
             line("Some text that explains what the report covers in brief.", 100, 140, 700, row=1),
             line("1.1 Scope", 100, 200, 300, h=26, row=2),
             line("Text under the scope heading, long enough to count as body.", 100, 250, 700, row=3),
             line("2 Methods", 100, 310, 400, h=32, row=4),
             line("More body text that sits under the second main heading here.", 100, 370, 700, row=5)]
    out = to_html([(page(), lines)])
    assert "<h1>1 Introduction</h1>" in out and "<h2>1.1 Scope</h2>" in out and "<h1>2 Methods</h1>" in out


def test_a_bold_short_line_is_a_heading():
    image = page()

    def bars(y: int, x0: int, x1: int, width: int) -> None:
        for x in range(x0, x1, 12):
            image[y + 3:y + 17, x:x + width] = 0

    lines = []
    for r, text in enumerate(["Body text line number one for the stroke test.", "Body text line number two for the stroke test.",
                              "Body text line number three for the stroke."]):
        bars(100 + 26 * r, 100, 700, 2)
        lines.append(line(text, 100, 100 + 26 * r, 700, row=r))
    bars(200, 100, 300, 5)
    lines.append(line("Results", 100, 200, 300, row=3))
    bars(240, 100, 700, 2)
    lines.append(line("More body text after the bold heading line here.", 100, 240, 700, row=4))
    assert "<h1>Results</h1>" in to_html([(image, lines)])


def test_bullets_and_numbers_become_lists():
    lines = [line("• First thing to bring along", 100, 100, 500, row=0),
             line("• Second thing to bring along", 100, 130, 500, row=1),
             line("1. Open the box", 100, 190, 400, row=2),
             line("2. Take out the parts", 100, 220, 400, row=3)]
    out = to_html([(page(), lines)])
    assert '<ul class="marks"><li>• First thing to bring along</li><li>• Second thing to bring along</li></ul>' in out
    assert '<ol class="marks"><li>1. Open the box</li><li>2. Take out the parts</li></ol>' in out


def test_aligned_rows_become_a_table_with_a_header():
    lines = []
    for r, cells in enumerate([("Item", "Qty", "Price"), ("Paper", "12", "$3.50"), ("Pens", "4", "$1.20"), ("Ink", "2", "$9.00")]):
        for x, text in zip((100, 400, 600), cells):
            lines.append(line(text, x, 100 + 30 * r, x + 80, row=r))
    out = to_html([(page(), lines)])
    assert '<table><thead><tr><th scope="col">Item</th><th scope="col">Qty</th><th scope="col">Price</th></tr></thead>' in out
    assert '<tbody><tr><th scope="row">Paper</th><td>12</td><td>$3.50</td></tr>' in out
    assert '<tr><th scope="row">Pens</th><td>4</td><td>$1.20</td></tr>' in out


def test_labelled_fields_stay_a_row_not_a_table():
    lines = [line("Name:", 100, 100, 160, row=0), line("Ann Lee", 300, 100, 400, row=0),
             line("Paid by:", 100, 140, 180, row=1), line("☑ Check", 300, 140, 400, row=1), line("☐ Cash", 500, 140, 580, row=1),
             line("Date:", 100, 180, 150, row=2), line("3 May", 300, 180, 380, row=2)]
    out = to_html([(page(), lines)])
    assert "<table>" not in out
    assert '<p class="row"><span>Paid by:</span> <span>☑ Check</span> <span>☐ Cash</span></p>' in out


def test_ink_without_text_becomes_a_picture_with_its_caption():
    image = page()
    image[300:600, 200:600] = 90
    lines = [line("Some words above the picture, long enough to be body text.", 100, 200, 700, row=0),
             line("Figure 1. A grey box", 200, 620, 450, row=1)]
    out = to_html([(image, lines)])
    assert '<figure><img src="data:image/jpeg;base64,' in out
    assert "<figcaption>Figure 1. A grey box</figcaption></figure>" in out


def test_page_number_goes_in_the_footer():
    lines = [line("A line of ordinary body text that is long enough.", 100, 100, 700, row=0), line("7", 420, 1050, 432, row=1)]
    assert '<footer class="running"><p>7</p></footer>' in to_html([(page(), lines)])


def test_text_is_escaped():
    assert "<p>a &lt; b &amp; c &gt; d</p>" in to_html([(page(), [line("a < b & c > d", 100, 100, 400)])])


def test_export_reads_a_picture_file(tmp_path):
    path = tmp_path / "scan.png"
    Image.fromarray(page()).save(path)
    out = export(FakeOCR(), path)
    assert "<title>scan</title>" in out and "<p>Hello from a picture file that SamOCR has read.</p>" in out
    assert out.startswith("<!DOCTYPE html>") and '<html lang="en">' in out


def test_command_line_writes_a_page(tmp_path, monkeypatch):
    import samocr.cli as cli

    path = tmp_path / "scan.png"
    Image.fromarray(page()).save(path)
    monkeypatch.setattr(cli, "OCR", lambda *args, **kwargs: FakeOCR())
    assert cli.main([str(path), "--html", "--out", str(tmp_path / "out"), "--lang", "es"]) == 0
    text = (tmp_path / "out" / "scan.html").read_text(encoding="utf-8")
    assert '<html lang="es">' in text and "Hello from a picture file" in text


def test_a_cell_that_runs_over_two_lines_stays_one_cell():
    from samocr.html import layout

    def row(r, y, *cells):
        return [line(t, x, y, x + 150, row=r) for t, x in zip(cells, (100, 300, 550)) if t]

    lines = (row(0, 200, "Name", "Use", "Note") + row(1, 240, "Apples", "Baked in pies and", "Keep cool")
             + row(2, 264, "", "tarts in autumn", "and dry") + row(3, 304, "Pears", "Eaten fresh", "Ripen indoors")
             + row(4, 344, "Plums", "Dried as prunes", "Pick when soft"))
    tables = [b for b in layout(page(), lines) if b.kind == "table"]
    assert len(tables) == 1
    assert tables[0].cells[1] == ["Apples", "Baked in pies and tarts in autumn", "Keep cool and dry"]
    assert len(tables[0].cells) == 4


def test_a_line_a_little_larger_and_bolder_is_a_heading():
    from samocr.html import Block, heading
    b = Block("p", [None], (0, 0, 10, 10), "Price and the placebo effect")
    b.size, b.weight = 1.09, 1.25
    assert heading(b)
    b.size, b.weight = 1.0, 1.25
    assert not heading(b)


def test_a_bold_label_line_ending_in_a_colon_is_a_heading():
    from samocr.html import Block, heading
    b = Block("p", [None], (0, 0, 10, 10), "Reference frameworks:")
    b.size, b.weight = 1.03, 1.33
    assert heading(b)
    b.text = "Please send the form back to the office by Friday:"
    assert not heading(b)


def test_a_cover_title_repeated_small_as_a_running_head_stays_a_title():
    from samocr.html import Block, arrange
    cover = Block("h", [None], (0, 0, 10, 2), "ACCESS PLAN 2018", size=1.7, band="head")
    later = [Block("p", [None], (0, 0, 10, 1), "Access Plan 2018", size=0.8, band="head") for _ in range(2)]
    body = [Block("p", [None], (0, 3, 10, 9), "Some running text on the page.") for _ in range(3)]
    arrange([(1, [cover, body[0]]), (2, [later[0], body[1]]), (3, [later[1], body[2]])], "x")
    assert cover.kind == "title" and [b.kind for b in later] == ["head", "head"]


def test_a_larger_heading_at_the_top_of_a_page_is_no_running_head():
    from samocr.html import Block, furniture
    top = Block("p", [None], (50, 20, 400, 60), "Contents and reception", size=1.24)
    assert furniture(top, 1000) is None
    top.size = 0.9
    assert furniture(top, 1000) == "head"


def test_a_quote_attribution_starting_with_a_dash_is_no_heading():
    from samocr.html import Block, role_heading
    b = Block("p", [None], (0, 0, 10, 10), "\u2014Nick Petro, Jr", size=1.3, weight=1.3)
    assert not role_heading(b, None, 100, 100)


def test_empty_share_leaves_out_merged_cells():
    from samocr.html import empty_share
    assert empty_share([["a", ""], ["b", "c"]]) == 0.25
    assert empty_share([["head", ""], ["b", "c"]], {(0, 0): (1, 2)}) == 0.0


def test_a_wide_header_cell_does_not_merge_the_columns_under_it(monkeypatch):
    from samocr import html
    row = lambda y, *cells: [Line(t, (x0, y, x1, y + 10), 1.0, y) for t, x0, x1 in cells]
    rows = [row(0, ("Party", 0, 40), ("Provisional result", 60, 160))] + [row(20 * k, ("A", 0, 30), ("12", 70, 90), ("34", 130, 150)) for k in range(1, 7)]
    assert len(html.columns(rows)) == 3
    monkeypatch.setattr(html, "COLUMN_COVER", 0.0)
    assert len(html.columns(rows)) == 2


def test_a_table_area_keeps_its_rows_when_its_columns_were_read_one_by_one():
    from samocr import html
    from samocr.roles import NAMES
    cells = [("No.", 100), ("Party", 200), ("Votes", 300)]
    lines = [Line("Results of the vote", (100, 40, 400, 55), 1.0, 0)]
    lines += [Line(f"{t} {r}", (x, 100 + 20 * r, x + 60, 112 + 20 * r), 1.0, 1 + 4 * c + r) for c, (t, x) in enumerate(cells) for r in range(4)]
    chances = np.zeros((len(NAMES), 50, 50), np.float32)
    chances[NAMES.index("table"), 9:19, 8:38] = 0.9
    areas = html.table_areas(lines, chances, 500, 500)
    assert [[line.text for line in row] for row in areas[0]] == [[f"{t} {r}" for t, _ in cells] for r in range(4)]
    rows = html.with_areas(html.rows_of(lines), areas)
    assert [len(row) for row in rows] == [1, 3, 3, 3, 3]
    area = {id(line): 0 for row in areas[0] for line in row}
    assert list(html.area_tables(rows, area, {})) == [1]


def test_a_header_over_two_columns_spans_them():
    from samocr.html import cells
    row = lambda y, *c: [Line(t, (x0, y, x1, y + 10), 1.0, y) for t, x0, x1 in c]
    run = [row(0, ("Result", 60, 160)), row(40, ("Party", 0, 40), ("Votes", 65, 95), ("Seats", 125, 155)), row(80, ("A", 0, 10), ("12", 70, 90), ("3", 130, 150))]
    spans = {}
    grid = cells(run, [[0, 40], [60, 100], [120, 160]], 10, spans)
    assert grid == [["", "Result", ""], ["Party", "Votes", "Seats"], ["A", "12", "3"]] and spans == {(0, 1): (1, 2)}


def test_a_lone_header_between_two_columns_makes_no_column(monkeypatch):
    from samocr import html
    row = lambda y, *c: [Line(t, (x0, y, x1, y + 10), 1.0, y) for t, x0, x1 in c]
    rows = [row(0, ("Port", 0, 30), ("Calls", 100, 118))] + [row(20 * k, ("A", 0, 30), ("12", 70, 90), ("34", 130, 150)) for k in range(1, 7)]
    monkeypatch.setattr(html, "COLUMN_COVER", 0.2)
    assert len(html.columns(rows)) == 3


def test_numbered_paragraphs_are_no_table():
    from samocr.html import numbered
    rows = [[Line(f"{k}.1", (0, 20 * k, 20, 20 * k + 10), 1.0, k), Line("Please read these notes", (40, 20 * k, 200, 20 * k + 10), 1.0, k)] for k in range(4)]
    assert numbered(rows, [[0, 20], [40, 200]]) and not numbered([[Line("2016", r[0].box, 1.0, 0), r[1]] for r in rows], [[0, 20], [40, 200]])


def test_formulas_names_under_quotes_and_letters_of_a_logo_are_no_headings():
    class Sure:
        seen = None

        def __init__(self, pictured):
            self.pictured = pictured

        def heading(self, block):
            return 0.95

        def chance(self, lines, *names, told=None):
            return self.pictured

    def is_heading(text, pictured=0.0):
        return known_heading(Block("p", [line(text, 100, 100, 500)], (100, 100, 500, 130), text), Sure(pictured))

    assert is_heading("Results") and is_heading("Methods – Part 2") and is_heading("IV")
    assert not is_heading("NaOH + H+ → Na+ + H2O")
    assert not is_heading("Target pH of 5.5 =")
    assert not is_heading("—Robert Christgau")
    assert not is_heading("Ni", pictured=0.5)
    assert not is_heading("• Ethical Standards")


def test_a_number_on_a_line_of_its_own_joins_the_heading_below():
    block = lambda text, y, kind="h": Block(kind, [line(text, 100, y, 400)], (100, y, 400, y + 20), text)
    assert [b.text for b in numbered_heads([block("4.2", 100), block("Results", 125)], None)] == ["4.2 Results"]
    assert [b.text for b in numbered_heads([block("4.2", 100), block("5 Results", 125)], None)] == ["4.2", "5 Results"]
    assert [b.text for b in numbered_heads([block("4.2", 100), block("Results", 300)], None)] == ["4.2", "Results"]


def test_two_rules_hold_a_table_only_with_its_caption():
    rows = [[line(a, 100, y, 200), line(b, 300, y, 380)] for y, a, b in ((140, "Year", "Sales"), (170, "2021", "14"), (200, "2022", "19"))]
    caption, text = [line("Table 2. Sales by year", 100, 90, 400)], [line("Sales went up in the second year of the plan again", 100, 90, 700)]
    assert named_table([caption, *rows], 1, 3, 130, 230, 600, 20)
    assert not named_table([text, *rows], 1, 3, 130, 230, 600, 20)


def test_a_bullet_the_reader_left_out_is_seen_beside_specks():
    paper = np.full((200, 600), 235, np.uint8)
    text = line("Keep a copy of this form", 100, 80, 420, 30)
    ys, xs = np.mgrid[:200, :600]
    assert dotted(paper, text, [text.box]) == ""
    dot = paper.copy()
    dot[(ys - 95) ** 2 + (xs - 60) ** 2 <= 16] = 30
    dot[88:90, 40:42] = dot[104, 75] = 30
    assert dotted(dot, text, [text.box]) == "•"
    ring = paper.copy()
    apart = np.hypot(ys - 95, xs - 60)
    ring[(apart <= 6.5) & (apart >= 4.5)] = 30
    assert dotted(ring, text, [text.box]) == "◦"
    assert dotted(dot, text, [text.box, (20, 82, 70, 108)]) == ""
    two = dot.copy()
    two[(ys - 95) ** 2 + (xs - 80) ** 2 <= 16] = 30
    assert dotted(two, text, [text.box]) == ""


def test_a_picture_stops_where_the_caption_begins():
    assert without_edges((100, 100, 500, 400), [(150, 390, 450, 420)]) == (100, 100, 500, 390)
    assert without_edges((100, 100, 500, 400), [(150, 80, 450, 110)]) == (100, 110, 500, 400)
    assert without_edges((100, 100, 500, 400), [(150, 200, 450, 230), (600, 390, 800, 420)]) == (100, 100, 500, 400)


def test_the_first_column_names_the_rows_only_when_it_holds_short_different_texts():
    table = lambda first: Block("table", cells=[["", "2009", "2010"]] + [[t, "1", "2"] for t in first], header=1)
    assert row_labels(table(["Sales", "Costs", "Profit"]))
    assert not row_labels(table(["1.5", "2.5", "3.5"]))
    assert not row_labels(table(["Yes", "Yes", "Yes"]))
    assert not row_labels(Block("table", cells=table(["Sales", "Costs"]).cells))


def test_spanning_headings_part_the_columns_into_groups():
    cells = [["", "Asset", "", "Liability", ""], ["", "2009", "2008", "2009", "2008"], ["Swaps", "1", "2", "3", "4"]]
    assert column_groups(Block("table", cells=cells, header=2, spans={(0, 1): (1, 2), (0, 3): (1, 2)})) == [1, 2, 2]
    assert column_groups(Block("table", cells=cells, header=2, spans={(0, 1): (1, 4), (1, 1): (1, 2)})) == []
    assert column_groups(Block("table", cells=cells, header=2)) == []


def test_a_dollar_sign_read_after_its_amount_goes_to_the_next_amount_or_before_its_own():
    from samocr.html import moved_dollars
    assert moved_dollars([["Gain", "$ (125,262) $", "53,791"]]) == [["Gain", "$ (125,262)", "$ 53,791"]]
    assert moved_dollars([["Total", "1,246,120 $", "187"]]) == [["Total", "1,246,120", "$ 187"]]
    assert moved_dollars([["", "165 $", "$ 8"]]) == [["", "$ 165", "$ 8"]]
    assert moved_dollars([["Notes $", "12", ""], ["a", "12 $", "", "5"]]) == [["Notes $", "12", ""], ["a", "12 $", "", "5"]]
