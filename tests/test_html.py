import numpy as np
from PIL import Image

import samocr.html as layout_module
from samocr.html import Block, column_groups, dotted, equation_order, export, known_heading, last_row, layout, named_table, next_picture, numbered_heads, only_text, over_labels, pictures, row_labels, seen_pictures, pictures_in_order, side_captions, to_html, without_edges, told_pictures, with_frame
from samocr.pipeline import Line
from samocr.roles import NAMES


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

        def chance(self, lines, *names, told=None):
            return self.pictured

    def is_heading(text, pictured=0.0, chance=0.95):
        known = Sure(pictured)
        known.heading = lambda block: chance
        return known_heading(Block("p", [line(text, 100, 100, 500)], (100, 100, 500, 130), text), known)

    assert is_heading("Results") and is_heading("Methods – Part 2") and is_heading("IV")
    assert not is_heading("NaOH + H+ → Na+ + H2O")
    assert not is_heading("Target pH of 5.5 =")
    assert not is_heading("—Robert Christgau")
    assert not is_heading("Ni", pictured=0.5)
    assert not is_heading("• Ethical Standards")
    long = "Our reserves are estimates and " + "may change with prices and costs " * 6
    assert is_heading("W") and is_heading(long) and not is_heading("8", chance=0.7) and not is_heading(long, chance=0.7) and is_heading("Costs", chance=0.7) and not is_heading("Costs", chance=0.5)


def test_a_number_on_a_line_of_its_own_joins_the_heading_below():
    block = lambda text, y, kind="h": Block(kind, [line(text, 100, y, 400)], (100, y, 400, y + 20), text)
    assert [b.text for b in numbered_heads([block("4.2", 100), block("Results", 125)], None)] == ["4.2 Results"]
    assert [b.text for b in numbered_heads([block("4.2", 100), block("5 Results", 125)], None)] == ["4.2", "5 Results"]
    assert [b.text for b in numbered_heads([block("4.2", 100), block("Results", 300)], None)] == ["4.2", "Results"]


def test_labels_of_pictures_and_tables():
    for text in ("Figure 3. Sales", "FIG. 3A", "Fig. 2c", "FIG 9-1-15 U.S. Terminal", "Table (3) \u2013 PROOF OF RESIDENCY", "Table 2", "Exhibit A", "FIG. 7a- image"):
        assert layout_module.CAPTION.match(text), text
    for text in ("FIGS. 2, 3 and 4 illustrate", "Figures are rounded", "Table of Contents", "Fig leaves", "Map of the area", "Photography 3"):
        assert not layout_module.CAPTION.match(text), text
    assert layout_module.SPEAKS.match("Fig. 3a shows") and layout_module.SPEAKS.match("Table 2 gives") and not layout_module.SPEAKS.match("Table 2 Costs")
    assert layout_module.TAGGED.fullmatch("[Chemical Formula 14]") and layout_module.TAGGED.fullmatch("[FIG. 2]") and not layout_module.TAGGED.fullmatch("[0045]")


def test_a_number_apart_on_the_line_of_its_heading_joins_it():
    piece = lambda text, x0, x1: Block("h", [line(text, x0, 100, x1)], (x0, 100, x1, 120), text)
    beside = lambda x, text: [b.text for b in numbered_heads([piece(text, 0, 40), piece("ABSTRACT", x, x + 90)], None)]
    assert beside(120, "(57)") == ["(57) ABSTRACT"] and beside(120, "[57]") == ["[57] ABSTRACT"] and beside(90, "3.") == ["3. ABSTRACT"]
    assert beside(400, "(57)") == ["(57)", "ABSTRACT"] and beside(120, "SCHEDULE") == ["SCHEDULE", "ABSTRACT"]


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


def test_the_last_table_of_a_page_keeps_its_title_above_the_page_number():
    gray = page(1000, 1400)
    for y in (1100, 1150, 1200, 1250):
        gray[y:y + 3, 100:900] = 40
    for x in (100, 500, 897):
        gray[1100:1253, x:x + 3] = 40
    cells = [line(f"{name} {k}", x, 1112 + 50 * k, x + 120, row=10 + k) for k in range(3) for name, x in (("Region", 120), ("Sales", 520))]
    text = [line("The plan of the second year was met in all regions but one.", 100, 200, 700, row=0), line("Table 2. Sales by region", 100, 1060, 330, row=5)]
    out = to_html([(gray, [*text, *cells, line("17", 480, 1340, 510, row=20)])], words={"region": 1})
    assert "<caption>Table 2. Sales by region</caption>" in out and "17</p>" in out.partition("</table>")[2]
    speck, chart = line("8", 40, 1085, 52, h=12, row=6), line("Figure 2. Sales by region", 100, 1060, 330, row=5)
    out = to_html([(gray, [text[0], chart, speck, *cells])], words={"region": 1})  # a speck in the margin; the drawn table is called a figure
    assert "<caption>Figure 2. Sales by region</caption>" in out


def test_a_small_picture_is_kept_where_the_finder_is_sure_and_no_text_lies_in_it():
    chances, own = np.zeros((len(NAMES), 200, 160), np.float32), np.zeros((4, 200, 160), np.float32)
    x0, y0, x1, y1 = 20, 60, 28, 67  # cells: 0.18% of the page
    chances[NAMES.index("picture"), y0:y1, x0:x1] = 0.9
    ys, xs = np.mgrid[0:200, 0:160]
    own[:] = np.stack([(xs + 0.5 - x0) / 160, (ys + 0.5 - y0) / 200, (x1 - xs - 0.5) / 160, (y1 - ys - 0.5) / 200]).clip(0)
    box = told_pictures(chances, own, 2000, 1600)[0]
    assert np.allclose(box, (200, 600, 280, 670), atol=1)
    assert told_pictures(chances, own, 2000, 1600, [line("Note", 195, 610, 285, h=50)]) == []
    chances[NAMES.index("picture"), y0:y1, x0:x1] = 0.6
    assert told_pictures(chances, own, 2000, 1600) == []


def test_a_picture_is_cut_out_with_the_frame_just_outside_its_box():
    gray = np.full((1000, 1000), 250, np.uint8)
    gray[100:103, 100:400] = gray[397:400, 100:400] = 0
    gray[100:400, 100:103] = gray[100:400, 397:400] = 0
    found = (107, 106, 392, 393)  # what the page finder says, some points inside the drawn frame
    assert with_frame(gray, found, []) == (97, 96, 402, 403)
    assert with_frame(gray, found, [(392, 200, 480, 220)]) == (97, 96, 392, 403)  # text begins at the right edge
    assert with_frame(gray, found, [(150, 402, 300, 420)]) == (97, 96, 402, 402)  # and here under the frame
    assert with_frame(gray, (150, 150, 350, 350), []) == (146, 146, 354, 354)  # nothing is drawn near these edges
    gray[146, 200] = 0  # a speck
    assert with_frame(gray, (150, 150, 350, 350), []) == (146, 146, 354, 354)
    pale = np.random.default_rng(3).normal(235, 8, (1000, 1000)).clip(0, 255).astype(np.uint8)  # a grey line round a chart on a grainy scan
    pale[100:103, 100:400] -= 40
    assert with_frame(pale, (107, 108, 392, 393), []) == (103, 98, 396, 397)


def test_labels_just_outside_a_chart_are_a_part_of_it_and_no_other_text_is():
    class Network:  # the chance of being part of a picture
        def chance(self, lines, name):
            return {"Sales in 2020 rose": 0.1, "Hall & Co, Printers": 0.7}.get(lines[0].text, 0.95)

    class Finder:  # how surely it sees a picture under a line, and the box that the points of the line tell
        gray, chances = np.zeros((1100, 850)), np.full((len(NAMES), 64, 48), 0.9)

        def of(self, lines):
            seen = np.zeros((len(lines), len(NAMES)))
            seen[:, NAMES.index("picture")] = [0.1 if line.text == "Page 3 of 9" else 0.9 for line in lines]
            return seen, None, np.array([(*boxes.get(line.text, line.box), 1.0) for line in lines])

    def grown(*lines, box=(100, 100, 500, 400), others=(), labels=4, sure=0.9):
        Finder.chances[:] = sure
        chart, lines = Block("figure", box=box), [line(t, box[0] + 10, box[1] + 10 * k, box[0] + 30, h=8) for k, t in enumerate("abcd"[:labels])] + list(lines)
        chart.lines = [one for one in lines if layout_module.inside(one, box)]
        over_labels([chart], list(lines), Network(), Finder(), list(others), 20.0)
        return chart.box, [one.text for one in chart.lines][labels:]

    chart, beside = (60, 100, 520, 440), (620, 100, 1000, 400)
    boxes = {"0.5": chart, "Year": chart, "West": chart, "2019": chart, "7.5": beside, "Hall & Co, Printers": (80, 40, 420, 100)}
    axis, year, inner, neighbour = line("0.5", 64, 240, 92), line("Year", 280, 410, 330), line("West", 200, 200, 240), line("7.5", 560, 240, 600)
    assert grown(axis, inner, year, neighbour) == ((64, 100, 500, 430), ["0.5", "West", "Year"])  # the chart beside it was not found, its label stays
    text = line("Sales in 2020 rose", 100, 410, 480)
    assert grown(axis, text, line("2019", 280, 440, 330)) == ((64, 100, 500, 400), ["0.5"])  # nothing is taken from beyond a paragraph
    assert grown(axis, others=[(60, 200, 98, 300)]) == ((100, 100, 500, 400), [])  # nor out of a table
    assert grown(line("Hall & Co, Printers", 170, 60, 420), box=(80, 40, 160, 100)) == ((80, 40, 160, 100), [])  # a name beside a logo stays text
    assert grown(axis, labels=3) == grown(axis, sure=0.8) == ((100, 100, 500, 400), [])  # nor does a photograph, a signature or an unsure picture take in what stands beside it
    assert grown(axis, line("Page 3 of 9", 280, 410, 380)) == ((64, 100, 500, 400), ["0.5"])  # the page finder sees text there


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


def grey_page(shade: int = 206) -> tuple[np.ndarray, list[Line]]:
    """A scan on grey paper with its grain: five lines of text at the top, the rest empty."""
    gray = np.clip(np.random.default_rng(3).normal(shade, 5, (1100, 850)), 0, 255).astype(np.uint8)
    lines = [line("Words enough to make a line of the text on this page of grey paper.", 80, 80 + 30 * r, 700, row=r) for r in range(5)]
    for text in lines:
        gray[int(text.box[1]) + 4:int(text.box[3]) - 4, 80:700:3] = 60
    return gray, lines


def test_empty_grey_paper_is_no_picture_and_a_drawing_on_it_is_one():
    gray, lines = grey_page()
    assert pictures(gray, lines, 20.0) == []
    gray[500:503, 200:600] = gray[797:800, 200:600] = 70
    gray[500:800, 200:203] = gray[500:800, 597:600] = 70
    gray[560:740, 260:400] = 110
    box, = pictures(gray, lines, 20.0)
    assert np.abs(np.array(box) - (200, 500, 600, 800)).max() < 25


def test_dirt_on_a_scan_is_no_picture():
    gray, lines = grey_page()
    for y, x in np.random.default_rng(4).integers(0, 840, (900, 2)):
        gray[y + 250:y + 252, x:x + 2] = 40
    assert pictures(gray, lines, 20.0) == []


def test_tinted_rows_of_a_table_are_no_picture():
    gray, lines = grey_page()
    for r in range(4):
        gray[500 + 60 * r:530 + 60 * r, 200:600] -= 24
    gray[500:740, 215:218] = 60
    assert only_text(gray, (200.0, 500.0, 600.0, 740.0), [])
    gray[520:700, 300:420] = 90
    assert not only_text(gray, (200.0, 500.0, 600.0, 740.0), [])


def test_a_bar_at_the_edge_of_the_page_leaves_the_numbers_beside_it_alone():
    gray, lines = page(), [line(f"{r}2.5", 640, 300 + 30 * r, 690, row=r) for r in range(6)]
    gray[200:900, 710:850] = 150
    box, = pictures(gray, lines, 20.0)
    assert box[0] > 695


def test_pictures_come_from_the_page_finders_map_and_from_ink_it_does_not_explain():
    gray, chances = page(850, 1100), np.zeros((len(NAMES), 110, 85), np.float32)
    seen, table = chances[NAMES.index("picture")], chances[NAMES.index("table")]
    seen[20:40, 10:50], seen[22:38, 12:48] = 0.85, 0.97  # sure at its heart
    seen[50:60, 10:50] = 0.9  # never sure
    seen[90:105, 10:50] = 0.99  # full of text
    table[70:80, 10:50] = 1
    text = [line("A page of words that the finder takes for a picture of words", 100, 900 + 30 * r, 500, h=28, row=r) for r in range(5)]
    gray[620:680, 600:800] = 60
    gray[640:660, 640:700] = 200
    plain, drawn, ruled, again = (600.0, 200.0, 800.0, 300.0), (590.0, 610.0, 810.0, 690.0), (100.0, 700.0, 500.0, 800.0), (110.0, 210.0, 480.0, 380.0)
    gray[200:300, 600:800] = 90
    assert seen_pictures(gray, chances, text, [plain, drawn, ruled, again]) == [(100.0, 200.0, 500.0, 400.0), drawn]


def test_pieces_right_under_a_table_that_line_up_with_its_columns_are_its_last_row():
    lines = [line("Life", 100, 200, 160), line("Pays when the holder dies", 400, 200, 700)]
    table = Block("table", lines, (100.0, 200.0, 700.0, 220.0), cells=[["Life", "Pays when the holder dies"]], columns=[(100.0, 160.0), (400.0, 700.0)])
    row = lambda y, *parts: Block("row", [line(t, x, y, x + 10 * len(t)) for t, x in parts], (parts[0][1], y, parts[-1][1] + 10 * len(parts[-1][0]), y + 20.0))
    assert last_row(row(250, ("Credit Insurance", 101), ("Pays a loan", 398)), table, 20.0)
    assert not last_row(row(250, ("(1)", 100), ("Without the riders", 400)), table, 20.0)  # a footnote
    assert not last_row(row(250, ("Credit Insurance", 100), ("Pays a loan", 340)), table, 20.0)  # no column there
    assert not last_row(row(290, ("Credit Insurance", 100), ("Pays a loan", 400)), table, 20.0)  # too far down


def test_captions_of_two_pictures_side_by_side_go_to_their_own_picture():
    row = lambda y, *parts: Block("row", [line(t, x, y, x + 9 * len(t)) for t, x in parts], (100.0, y, 700.0, y + 20.0))
    text = Block("p", [line("The next paragraph of the page runs over its whole width", 100, 420, 700)], (100.0, 420.0, 700.0, 440.0), text="The next paragraph")
    left, right = Block("figure", box=(100.0, 100.0, 350.0, 300.0)), Block("figure", box=(450.0, 100.0, 700.0, 300.0))
    pair = row(320, ("Figure 1. The left", 100), ("Figure 2. The right", 450))
    blocks = side_captions([pair, row(344, ("one of two", 100), ("one of two", 450)), text], [left, right], None, 20.0)
    assert [[x.text for x in b.lines] for b in blocks[:2]] == [["Figure 1. The left", "one of two"], ["Figure 2. The right", "one of two"]] and blocks[2] is text
    plain = row(320, ("Name", 100), ("Date", 450))
    assert [b.lines[0].text for b in side_captions([plain], [left, right], None, 20.0)] == ["Name", "Date"]  # each under its own picture
    assert side_captions([plain], [left], None, 20.0) == [plain] and side_captions([pair], [], None, 20.0) == [pair]
    label = side_captions([row(320, ("Figure 1.", 100), ("The left one", 210), ("Figure 2.", 450), ("The right one", 560))], [left, right], None, 20.0)
    assert [[x.text for x in b.lines] for b in label] == [["Figure 1.", "The left one"], ["Figure 2.", "The right one"]]
    page_ = [left, right, *blocks]
    assert next_picture(blocks[0], page_, 120.0) is left and next_picture(blocks[1], page_, 120.0) is right
    assert next_picture(blocks[1], page_, 10.0) is None and next_picture(text, page_, 400.0) is None  # too far; captions stand between


def test_an_equation_is_read_from_left_to_right_a_fraction_from_top_to_bottom():
    told = lambda lines: [x.text for x in equation_order(lines)]
    # by rows: the top of the fraction dy/dt, the line in the middle, the bottom of the fraction
    first = [line("dy", 100, 100, 130), line("= 3y + 2", 140, 112, 260), line("dt", 100, 124, 130)]
    assert told(first) == ["dy", "dt", "= 3y + 2"]
    second = [line("dx", 200, 190, 230), line("f(x) =", 100, 202, 190), line("g(x)", 240, 202, 290), line("(4)", 600, 202, 630), line("dt", 200, 214, 230)]
    assert told(second) == ["f(x) =", "dx", "dt", "g(x)", "(4)"]
    assert told([*first, *second]) == ["dy", "dt", "= 3y + 2", "f(x) =", "dx", "dt", "g(x)", "(4)"]  # one equation after the other
    plain = [line("a = b + c", 100, 100, 220), line("(1)", 600, 100, 630), line("d = e", 100, 130, 180), line("(2)", 600, 130, 630)]
    assert told(plain) == [x.text for x in plain] and equation_order([]) == [] and equation_order(plain[:1]) == plain[:1]


def test_pictures_beside_each_other_are_read_from_left_to_right_each_with_its_name():
    image = page()
    for x, y in ((100, 304), (400, 302), (700, 300)):  # the right one begins a little higher
        image[y:y + 200, x:x + 200] = 90
    lines = [line("The three parts of the pump as they are delivered to the buyer", 100, 200, 800), *(line(t, x + 40, 530, x + 160, row=1) for t, x in (("The valve", 100), ("The motor", 400), ("The pipe", 700)))]
    parts = [("figure", 100), ("p", "The valve"), ("figure", 400), ("p", "The motor"), ("figure", 700), ("p", "The pipe")]
    told = lambda lines: [(b.kind, round(b.box[0], -2) if b.kind == "figure" else b.text) for b in layout(image, lines, {})][1:]
    assert told(lines) == parts
    title = line("Figure 2. The parts of the pump, seen from the side of the motor", 100, 580, 800, row=2)
    assert told([*lines, title]) == [*parts, ("p", title.text)]  # the last name is no label inside the picture
    three = [Block("figure", box=box) for box in ((700.0, 300.0, 900.0, 500.0), (400.0, 302.0, 600.0, 502.0), (100.0, 304.0, 300.0, 504.0), (100.0, 600.0, 300.0, 700.0))]
    assert pictures_in_order(three) == [three[2], three[1], three[0], three[3]]


def test_a_list_of_figures_keeps_its_rows():
    entries = [("Figure 1", "The first picture", "12"), ("Figure 2", "Another picture", "15"), ("Table 1", "What they show", "18")]
    lines = [line(t, x, 300 + 110 * r, x + 11 * len(t), row=r) for r, entry in enumerate(entries) for t, x in zip(entry, (100, 300, 760))]
    assert [(b.kind, b.text) for b in layout(page(), lines, {})] == [("row", " ".join(entry)) for entry in entries]


def test_a_sentence_about_a_figure_is_no_caption():
    image = page()
    image[300:600, 200:600] = 90
    lines = [line("Figure 2 shows the two parts of the pump as they are delivered.", 100, 262, 760, row=0), line("Figure 2. The pump", 200, 620, 450, row=1)]
    out = to_html([(image, lines)])
    assert "<figcaption>Figure 2. The pump</figcaption>" in out and "<p>Figure 2 shows the two parts" in out


def test_numbered_headings_with_lines_between_are_no_table():
    from samocr.html import numbered
    rows = []
    for k in range(4):
        rows.append([Line(str(k + 5), (0, 40 * k, 20, 40 * k + 10), 1.0, k), Line("Governance interface", (40, 40 * k, 200, 40 * k + 10), 1.0, k)])
        rows.append([Line("TBD", (0, 40 * k + 20, 30, 40 * k + 30), 1.0, k)])
    assert numbered(rows, [[0, 20], [40, 200]])
