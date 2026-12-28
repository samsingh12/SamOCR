import pickle
from dataclasses import replace

import numpy as np

from samocr.html import Block, Breaks, as_one_table, document
from samocr.page_breaks import mended, repeats, united
from samocr.pipeline import Line
from samocr.seams import goes_on, look_over, nearest, next_page, one_kind, Side, sideways, without_running, worth_a_look
from samocr.table_net import visual_lines

TALL, WIDE = 1100, 850


def line(text, x, y, h=20):
    return Line(text, (float(x), float(y), float(x + 9 * len(text)), float(y + h)), 1.0)


def rows(cells, y, dx=0, step=30):
    return [line(text, 100 + dx + 250 * c, y + step * r) for r, row in enumerate(cells) for c, text in enumerate(row) if text]


def lay(gray, lines, one_table=None):
    """A layout that takes rows of two or more lines for tables, three columns wide, and every other line for a paragraph."""
    out, table = [], []
    box = lambda lines: tuple(f(x.box[k] for x in lines) for k, f in enumerate((min, min, max, max)))

    def close():
        if table:
            left = min(x.box[0] for row in table for x in row)
            cells = [[next((x.text for x in row if round((x.box[0] - left) / 250) == c), "") for c in range(3)] for row in table]
            mine = [x for row in table for x in row]
            out.append(Block("table", mine, box(mine), cells=cells, columns=[(left + 250 * c, left + 250 * c + 200) for c in range(3)]))
            table.clear()

    for row in visual_lines(lines):
        if len(row) > 1:
            table.append(row)
        else:
            close()
            out.append(Block("p", row, row[0].box, row[0].text))
    close()
    return out


def side(lines):
    gray = np.full((TALL, WIDE), 255, np.uint8)
    for x in lines:
        x0, y0, x1, y1 = map(int, x.box)
        gray[y0 + 4:y1 - 4, x0:x1:3] = 0
    return Side(gray, lines, lay(gray, lines))


HEAD = [["Item", "2025", "2024"]]
FIRST = [["Paper", "12", "11"], ["Ink", "30", "28"], ["Pens", "7", "6"]]
SECOND = [["Desks", "410", "395"], ["Lamps", "52", "47"]]


def pages(first, second):
    return side(first), side(second)


def whole(gray, lines, one_table=None):
    """A layout that takes everything on the page for one table."""
    return [Block("table", lines, (100.0, 0.0, 800.0, float(TALL)), cells=[[x.text] for x in lines])]


def test_a_table_goes_on_without_its_repeated_heading():
    upper, lower = pages([line("Costs of the office by year.", 100, 700)] + rows(HEAD + FIRST, 760), rows(HEAD + SECOND, 60) + [line("All prices in dollars.", 100, 300)])
    look = look_over(upper, lower, lay)
    assert look.table.cells == HEAD + FIRST + SECOND and look.again == ["Item 2025 2024"] and look.headed
    whole, on = mended([upper.blocks, lower.blocks], {}, [None, look])
    assert [b.kind for b in whole[0]] == ["p", "table"] and [b.text for b in whole[1]] == ["All prices in dollars."] and on == {1}
    assert len(whole[0][1].lines) == 18 and max(x.box[3] for x in whole[0][1].lines) < 900


def test_a_table_with_a_title_of_its_own_is_another_table():
    upper, lower = pages(rows(HEAD + FIRST, 800), [line("Costs of the workshop", 100, 60)] + rows(HEAD + SECOND, 90))
    look = look_over(upper, lower, lay)
    assert look.table is None and not look.headed
    whole, on = mended([upper.blocks, lower.blocks], {}, [None, look])
    assert [len(b.cells) for blocks in whole for b in blocks if b.kind == "table"] == [4, 3] and not on


def test_continued_over_the_heading_is_no_title():
    upper, lower = pages([line("Costs of the office", 100, 770)] + rows(HEAD + FIRST, 800), [line("Costs of the office (Continued)", 100, 60)] + rows(HEAD + SECOND, 90))
    look = look_over(upper, lower, lay)
    assert look.table.cells == HEAD + FIRST + SECOND and look.again == ["Costs of the office (Continued)", "Item 2025 2024"]
    whole, _ = mended([upper.blocks, lower.blocks], {}, [None, look])
    assert whole[1] == []


def test_the_same_headings_with_another_name_or_other_years_begin_another_table():
    seen = lambda one, two: look_over(*pages(rows([one] + FIRST, 800), rows([two] + SECOND, 60)), lay)
    for one, two in ((["By office", "2025", "2024"], ["By project", "2025", "2024"]), (["Quarter", "March 2025", "June 2025"], ["Quarter", "March 2024", "June 2024"])):
        assert seen(one, two).table is None and not seen(one, two).headed
    assert seen(["Dollars in thousands", "2025", "2024"], ["In thousands", "2025", "2024"]).table is not None


def test_a_numbered_title_begins_another_table():
    meaning = [["Value", "Meaning"], ["Request", "asks for an action"], ["Response", "answers a request"]]
    below = rows([["Format", "a whole number"], ["Usage", "in all messages"]], 100)
    assert look_over(*pages(rows(meaning, 800), below), lay).table is not None
    assert look_over(*pages(rows(meaning, 800), [line("4.2", 100, 60), line("Connection", 160, 60)] + below), lay).table is None
    numbered = [["15", "Letters of the office", "kept"], ["16", "Notes of a meeting", "kept"]]
    assert look_over(*pages(rows(numbered, 800), [line("17.", 100, 60), line("Plans of a building", 160, 60)] + below), lay).table is not None
    papers = [["4.1", "Loan agreement", "filed"], ["4.2", "Lease of an office", "filed"], ["4.3", "Bond of the office", "filed"], ["4.4", "Note to a bank", "filed"]]
    assert look_over(*pages(rows(papers[:2], 800), rows(papers[2:], 60)), lay).table.cells == papers


def test_a_glossary_after_a_list_of_contents_is_another_table():
    contents = rows([["Costs", "", "3"], ["Offices", "", "7"], ["Tables", "", "12"]], 800)
    words = rows([["APO", "a property officer"], ["CPU", "a computer's processor"], ["ID", "a name or number"]], 60)
    assert look_over(*pages(contents, words), lay).table is None
    whole = lambda lines: Block("table", contents + lines)
    assert not one_kind(whole([line("Glossary", 100, 1000)]), 950, 20)
    assert one_kind(whole(rows([["Notes", "", "15"]], 1000)), 950, 20)


def test_two_tables_that_meet_at_the_page_break_are_one_list_unless_the_lower_has_headings():
    def two_tables(gray, lines, one_table=None):
        y = next((x.box[1] for x in lines if x.text == "Desks"), TALL)
        return lay(gray, [x for x in lines if x.box[1] < y]) + lay(gray, [x for x in lines if x.box[1] >= y])

    upper, lower = pages(rows(FIRST, 800), rows(SECOND, 60))
    look = look_over(upper, lower, two_tables)
    assert look.table is None and look.touching
    tables = lambda blocks: [len(b.cells) for page in mended([upper.blocks, blocks], {}, [None, look])[0] for b in page]
    assert tables(lower.blocks) == [5]
    assert tables([replace(lower.blocks[0], header=1)]) == [3, 2]


def test_running_text_beside_the_page_break_is_no_row_of_a_table():
    lower = side(rows(FIRST, 60))
    for left, table in ((lambda n: 350, False), (lambda n: 350 if n % 2 else 300, True)):
        text = [line(f"The office has made some progress in {n}", left(n), 700 + 30 * n) for n in range(6)]
        upper = replace(side(text), blocks=[Block("p", text, (300.0, 700.0, 750.0, 870.0), "The office")])
        assert (look_over(upper, lower, whole).table is not None) == table


def test_a_line_of_text_that_comes_again_is_no_heading():
    lines = [line("Kept for good", 100, 770)] + rows(FIRST, 800)
    upper = replace(side(lines), blocks=[Block("table", lines, (100.0, 770.0, 700.0, 880.0), cells=[["Kept for good", "", ""]] + FIRST)])
    lower = side([line("Then send them to the archive.", 100, 60), line("Kept for good", 100, 90)] + rows(SECOND, 120))
    look = look_over(upper, lower, whole)
    assert look.table is not None and not look.headed


def test_pages_that_the_reader_could_not_read_join_nothing():
    upper, lower = side(rows(FIRST, 800)), side(rows(SECOND, 60))
    for sure, short, joins in ((0.95, True, True), (0.7, False, True), (0.7, True, False)):
        lines = [replace(x, text=x.text[:2] if short else x.text + " and more", confidence=sure) for x in lower.lines]
        look = look_over(upper, replace(lower, lines=lines, blocks=[replace(b, lines=lines) for b in lower.blocks]), whole)
        assert (look.table is not None) == joins and not look.touching


def test_a_title_and_a_sentence_over_columns_begin_new_exercises():
    below = lambda *texts: side([line(text, 100, 60 + 30 * n) for n, text in enumerate(texts)] + rows(SECOND, 60 + 30 * len(texts)))
    upper = side(rows(FIRST, 800))
    assert look_over(upper, below("Round Whole Numbers", "In the following exercises, round to the nearest ten."), whole).table is None
    assert look_over(upper, below("Net cash", "provided by the operating activities of the year"), whole).table is not None


def test_a_running_head_with_the_page_number_is_left_out():
    head = lambda n: [line("Review of the engine", 100, 30), line(f"{n} of 56", 600, 30)]
    upper, lower = side(head(55) + rows(FIRST, 800)), side(head(56) + rows(SECOND, 60))
    look = look_over(replace(upper, blocks=upper.blocks[-1:]), lower, lay)
    assert look.table is not None and "56 of 56" not in " ".join(x.text for x in look.table.lines)
    assert next_page("Page 9 of 20", "Page 10 of 20") and not next_page("Page 9 of 20", "Page 11 of 20") and not next_page("Bond 1 due 2020", "Bond 2 due 2020")


def test_a_box_at_the_top_of_every_page_is_no_table_that_goes_on():
    box = lambda n: rows([["Engineering Center", "Document", "Version"], ["Report", "RP-05", "1.0"], ["Title", "Page", f"{n} of 56"]], 30)
    assert look_over(side(box(15)), side(box(16) + rows(SECOND, 150)), lay).table is None


def test_a_title_that_says_it_goes_on_does_so_with_other_years():
    title, heads = "Statements of Cash Flows", lambda year: [["", "Parent", "Total"], [f"For the year ended December 31, {year}", "", ""]]
    upper = side([line(title, 300, 700)] + rows(heads(2012) + FIRST, 730))
    upper.blocks = [Block("h", upper.lines[:1], upper.lines[0].box, title), Block("table", upper.lines[1:], (100.0, 730.0, 700.0, 870.0), cells=heads(2012) + FIRST)]
    for text, joins in ((title + " (Continued)", True), (title, False)):
        assert (look_over(upper, side([line(text, 300, 60)] + rows(heads(2010) + SECOND, 90)), whole).table is not None) == joins


def test_a_section_name_at_the_right_edge_is_no_title():
    heads = [["Member", "Student", "Topic or area"]]
    upper = side(rows(heads + FIRST, 780))
    for x, joins in ((560, True), (100, False)):
        assert (look_over(upper, side([line("EDUCATION AND OUTREACH", x, 30)] + rows(heads + SECOND, 60)), whole).table is not None) == joins


def test_a_page_moved_sideways_is_moved_back():
    first, second = rows(HEAD + FIRST, 800), rows(SECOND + FIRST, 60, dx=37)
    assert abs(sideways([(visual_lines(first), visual_lines(second))], 20.0, WIDE) + 37) <= 1
    look = look_over(*pages(first, second), lay)
    assert look.table.cells == HEAD + FIRST + SECOND + FIRST


def test_a_long_table_is_put_together_from_both_pages():
    many = [[f"Office {n}", str(100 + n), str(200 + n)] for n in range(64)]
    upper, lower = pages(rows(HEAD + many[:32], 80), rows(HEAD + many[32:], 60))
    look = look_over(upper, lower, lay)
    assert look.upper.cut and len(look.table.cells) < 40
    whole, _ = mended([upper.blocks, lower.blocks], {}, [None, look])
    assert whole[0][0].cells == HEAD + many and whole[1] == []


def test_where_the_look_saw_other_columns_the_pages_own_rows_stand():
    upper, lower = pages(rows(HEAD + FIRST, 800), rows(HEAD + SECOND, 60))
    look = look_over(upper, lower, lay)
    look.table = replace(look.table, cells=[[f"{a} {b}", c] for a, b, c in look.table.cells])
    whole, _ = mended([upper.blocks, lower.blocks], {}, [None, look])
    assert whole[0][0].cells == HEAD + FIRST + SECOND and whole[1] == []


def test_pages_stored_and_loaded_again_join_as_before():
    upper, lower = pages([line("Costs of the office by year.", 100, 700)] + rows(HEAD + FIRST, 760), rows(HEAD + SECOND, 60))
    stored = [upper.blocks, lower.blocks], [None, look_over(upper, lower, lay)]
    shape = lambda whole: [[(b.kind, b.cells) for b in blocks] for blocks in whole[0]]
    joined = shape(mended(stored[0], {}, stored[1]))
    assert joined[1] == [] and joined[0][1][1] == HEAD + FIRST + SECOND
    together, one_by_one = pickle.loads(pickle.dumps(stored)), [pickle.loads(pickle.dumps(part)) for part in stored]
    assert shape(mended(together[0], {}, together[1])) == joined
    assert shape(mended(one_by_one[0], {}, one_by_one[1])) == shape(mended(one_by_one[0], {}))


def test_where_the_look_reads_other_rows_the_pages_own_tables_stand():
    upper, lower = side(rows(FIRST, 800)), side([line("For plans sent in this year", 400, 30)] + rows(SECOND, 60))
    look = look_over(upper, lower, whole)
    look.table, look.others, look.lower.cut = replace(look.table, cells=[["Something", "else"], ["was", "read"]]), True, True
    out, _ = mended([upper.blocks, lower.blocks], {}, [None, look])
    assert out[0][-1].cells == FIRST + SECOND and [b.text for b in out[1]] == ["For plans sent in this year"]


def test_a_table_goes_on_over_three_pages():
    many = [[f"Office {n}", str(100 + n), str(200 + n)] for n in range(90)]
    parts = [side(rows(HEAD + many[30 * k:30 * k + 30], 80)) for k in range(3)]
    looks = [None] + [look_over(a, b, lay) for a, b in zip(parts, parts[1:])]
    whole, on = mended([p.blocks for p in parts], {}, looks)
    assert whole[0][0].cells == HEAD + many and whole[1:] == [[], []] and on == {1, 2}


def test_lines_that_say_the_page_goes_on_are_left_out():
    own = rows(FIRST, 800)
    kept = without_running(own + [line("(Continued on next page)", 300, 900)], own, rows(SECOND, 60), [])
    assert kept == own
    assert goes_on("Table 4, cont'd") and goes_on("continued") and not goes_on("Income from continuing operations")
    hint = "See accompanying notes to the statements."
    other = rows(SECOND, 60)
    for note in (hint, "* Filed with this report"):
        assert without_running(own + [line(note, 100, 900)], own, other + [line(note, 100, 200)], other) == own
    assert len(without_running(own + [line("Total of the office", 100, 900)], own, other + [line(hint, 100, 200)], other)) == len(own) + 1


def test_a_look_is_taken_only_where_a_table_stands_near_the_page_break():
    text = [line(f"A line of text number {n} of the page.", 100, 60 + 40 * n) for n in range(20)]
    assert look_over(*pages(text, text), lay) is None
    table = side(rows(HEAD + FIRST, 60) + text[8:])
    assert nearest(table.blocks, False)[0] == 0 and nearest(table.blocks, True)[0] == 12
    assert worth_a_look(side(text).blocks, table.blocks) and not worth_a_look(table.blocks, side(text).blocks)


def test_a_stamp_as_high_as_the_page_is_no_side_of_a_page_break():
    stamp = Line("THIS PUBLICATION IS FREE", (20.0, 20.0, 40.0, 1080.0), 1.0)
    lower = side(rows(SECOND, 60))
    upper = Side(np.full((TALL, WIDE), 255, np.uint8), [stamp], [Block("p", [stamp], stamp.box, stamp.text)])
    assert look_over(upper, lower, whole).table is None


def test_two_readings_of_a_table_become_one():
    block = lambda cells: Block("table", cells=cells, columns=[(0, 10), (20, 30), (40, 50)][:len(cells[0])])
    one, two = block(HEAD + FIRST), block([["Ink", "30", "28"], ["Pens", "7", "6"], ["Item", "2025", "2024"], *SECOND])
    assert united(one, two, ["Item 2025 2024"]).cells == HEAD + FIRST + SECOND
    assert united(one, block(SECOND), []) is None
    assert repeats(block(HEAD + SECOND), ["Item 2025 2024"]) == 1 and repeats(block(SECOND), ["Item 2025 2024"]) == 0


def test_breaks_looks_at_pages_that_follow_each_other(monkeypatch):
    monkeypatch.setattr("samocr.html.level_layout", lambda cut_out, gray, lines, words, roles, nets, line_nets, one_table=None: lay(gray, lines, one_table))
    upper, lower = pages(rows(HEAD + FIRST, 800), rows(HEAD + SECOND, 60))
    breaks = Breaks(nets=[1])
    assert breaks.next(1, upper.gray, upper.lines, upper.blocks) is None
    look = breaks.next(2, lower.gray, lower.lines, lower.blocks)
    assert look.table.cells == HEAD + FIRST + SECOND
    assert breaks.next(4, lower.gray, lower.lines, lower.blocks) is None
    assert Breaks().next(1, upper.gray, upper.lines, upper.blocks) is None
    assert document([(1, upper.blocks), (2, lower.blocks)], "Costs", looks=[None, look]).count("<table") == 1


def test_lines_known_to_make_one_table_do():
    first, second = visual_lines(rows(FIRST, 100)), visual_lines(rows(SECOND, 190))
    lines = [x for row in first + second for x in row]
    areas = as_one_table([first, second], lines, [x.box for x in lines])
    assert len(areas) == 1 and len(areas[0]) == 5
    assert [len(area) for area in as_one_table([first, second], lines, [x.box for row in second for x in row])] == [3, 2]


def test_a_heading_repeated_from_the_middle_of_the_table_above_goes_on():
    first = [["", "Assets 2017", "Total 2017"]] + FIRST + [["", "Assets 2016", "Total 2016"]] + FIRST
    over = look_over(*pages(rows(first, 600), rows([["", "Assets 2016", "Total 2016"]] + SECOND, 60)), lay)
    assert over.table is not None and over.headed and len(over.again) == 1
    assert look_over(*pages(rows(first, 600), rows([["", "Assets 2015", "Total 2015"]] + SECOND, 60)), lay).table is None


def test_a_row_of_words_that_stands_twice_is_no_repeated_heading():
    words = [["Discussion and analysis", "Part I", "Item 7"]]
    lower = rows(words + SECOND, 60)
    over = look_over(*pages(rows(FIRST * 2 + words + FIRST * 4, 300), lower), whole)
    assert over.table is not None and over.again == [] and lower[0] in over.table.lines


def test_a_year_under_the_repeated_heading_rows_is_a_section():
    part = lambda year: [["", "High", "Low"], [f"Year ended December 31, {year}", "", ""]]
    over = look_over(*pages(rows(part(2006) + FIRST, 700), rows(part(2005) + SECOND, 60)), whole)
    assert over.table is not None and over.again == ["High Low"]
    assert any("2005" in line.text for line in over.table.lines)
