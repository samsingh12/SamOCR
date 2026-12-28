from samocr.html import Block, document
from samocr.page_breaks import letterheads, longer, mended
from samocr.pipeline import Line


def table(cells, y0, y1, columns=None, header=False, spans=None):
    n = len(cells[0])
    columns = columns or [(100 + 200 * k, 280 + 200 * k) for k in range(n)]
    return Block("table", box=(100, y0, 900, y1), cells=cells, columns=columns, header=header, spans=spans or {})


def text(words, y0, kind="p", size=1.0, tall=30):
    box = (100, y0, 900, y0 + tall)
    return Block(kind, [Line(words, box, 1.0)], box, words, size=size)


def test_a_table_goes_on_after_the_page_break():
    first = table([["Item", "Cost"], ["Paper", "12"], ["Ink", "30"]], 900, 1500, header=True)
    second = table([["Item", "Cost"], ["Pens", "8"]], 100, 200, header=True)
    pages, on = mended([[text("Costs of the office.", 700), first], [second, text("All prices in dollars.", 300)]])
    assert [b.kind for b in pages[0]] == ["p", "table"] and [b.kind for b in pages[1]] == ["p"]
    assert pages[0][1].cells == [["Item", "Cost"], ["Paper", "12"], ["Ink", "30"], ["Pens", "8"]]
    assert on == {1}


def test_a_row_cut_by_the_page_break_is_one_row():
    first = table([["Outcome", "Action"], ["Partners agree", "Set up a task group"], ["Members", "Review the list"]], 900, 1500)
    second = table([["are fit for the work", "to make sure all are there"], ["Reports", "Sent each month"]], 100, 200)
    whole = longer(first, first, second)[-1]
    assert whole.cells[2:] == [["Members are fit for the work", "Review the list to make sure all are there"], ["Reports", "Sent each month"]]


def test_a_missing_column_is_kept_empty_and_merged_cells_move_along():
    first = table([["A", "B", "C"], ["1", "2", "3"], ["4", "5", "6"]], 900, 1500)
    second = table([["7", "9"], ["all", ""]], 100, 200, columns=[(100, 280), (500, 680)], spans={(1, 0): (1, 2)})
    whole = longer(first, first, second)[-1]
    assert whole.cells[3:] == [["7", "", "9"], ["all", "", ""]] and whole.spans == {(4, 0): (1, 3)}


def test_other_tables_stay_apart():
    first = table([["Your details", ""], ["Name", ""], ["Date", ""]], 900, 1500, spans={(0, 0): (1, 2)})
    other = table([["Loan", ""], ["Amount", ""], ["Bank", ""]], 100, 200, spans={(0, 0): (1, 2)})
    assert longer(first, first, other) is None
    moved = table([["1", "2"], ["3", "4"]], 100, 200, columns=[(150, 420), (430, 900)])
    assert longer(table([["1", "2", "3"]] * 3, 900, 1500, columns=[(100, 200), (440, 640), (650, 900)]), first, moved) is None
    named = table([["1", "2"], ["3", "4"]], 100, 200)
    named.caption = "Table 7. Prices"
    assert longer(table([["1", "2"]] * 3, 900, 1500), first, named) is None
    high = table([["1", "2"]] * 3, 100, 300)
    pages, _ = mended([[high], [table([["3", "4"]], 100, 200), text("More text.", 1400)]])
    assert len(pages[0][0].cells) == 3


def test_a_table_goes_on_in_the_next_column_of_the_page():
    first = table([["Show", "Year", "Played"], ["Opening", "1984", "3"], ["Encore", "1985", "9"]], 900, 1500, columns=[(900, 1100), (1140, 1200), (1240, 1500)], header=1)
    rest = lambda *columns, header=0: table([["River", "2016", "8"], ["Total", "", "20"]], 100, 200, columns=list(columns), header=header)
    left = [(100, 290), (342, 400), (445, 690)]
    assert longer(first, first, rest(*left))[-1].cells[3:] == [["River", "2016", "8"], ["Total", "", "20"]]
    assert longer(first, first, rest(*left, header=1)) is None
    assert longer(first, first, rest((100, 190), (342, 500), (545, 690))) is None


def test_a_row_of_figures_on_top_of_the_next_page_is_no_new_heading():
    first = table([["Player", "Role", "Games"], ["Overton", "DF", "33"], ["Moore", "DF", "41"]], 900, 1500, header=1)
    assert len(longer(first, first, table([["Price", "FW", "48"], ["Young", "DF", "3"]], 100, 200, header=1))[-1].cells) == 5
    assert longer(first, first, table([["Season", "Club", "2009"], ["Young", "DF", "3"]], 100, 200, header=1)) is None


def test_a_heading_row_repeated_on_the_next_page_starts_a_table():
    joined = table([["Form 3", "", ""], ["Rating", "", "Score"], ["Good", "", "8"], ["Category", "Work", "Points"], ["Books", "Two", "4"]], 100, 1500,
                   spans={(0, 0): (1, 3), (1, 0): (1, 2), (2, 0): (1, 2)})
    made = longer(joined, joined, table([["Category", "Work", "Points"], ["Papers", "One", "1"]], 100, 300))
    assert [t.cells for t in made] == [[["Form 3", ""], ["Rating", "Score"], ["Good", "8"]],
                                       [["Category", "Work", "Points"], ["Books", "Two", "4"], ["Papers", "One", "1"]]]
    assert made[0].spans == {(0, 0): (1, 2)}


def test_a_paragraph_cut_by_the_page_break_is_one():
    pages, on = mended([[text("The members of the com-", 1400)], [text("mittee met twice.", 100), text("They agreed.", 200)]], {"committee": 1})
    assert pages[0][0].text == "The members of the committee met twice." and [b.text for b in pages[1]] == ["They agreed."]
    apart, _ = mended([[text("The members met.", 1400)], [text("they agreed.", 100)]])
    assert [len(b) for b in apart] == [1, 1]


def test_the_same_words_on_top_of_each_page_are_a_running_head():
    pages = [[text("Merton Safeguarding", 100, "h"), text("Adults Board", 150)], [text("Merton I Safeguarding Adults Board", 100, "h", tall=80)],
             [text("Merton Safeguarding Adults Board", 100, tall=80)]]
    for blocks in pages:
        blocks.append(text("Text of the page.", 1400))
    letterheads(pages)
    assert all(b.kind == "head" for blocks in pages for b in blocks[:-1]) and all(blocks[-1].kind == "p" for blocks in pages)


def test_numbered_titles_are_not_running_heads():
    pages = [[text(f"LETTER {n}.", 100, "h"), text("Berlin.", 150), text("Text of the page.", 1400)] for n in ("LXVII", "LXVIII", "LXIX")]
    letterheads(pages)
    assert [blocks[0].kind for blocks in pages] == ["h"] * 3


def test_the_web_page_has_one_table():
    first = table([["Item", "Cost"], ["Paper", "12"], ["Ink", "30"]], 900, 1500)
    page = document([(1, [first]), (2, [table([["Pens", "8"]], 100, 200)])], "Costs")
    assert page.count("<table>") == 1 and page.count('<section class="page"') == 2


def test_label_rows_at_a_page_break_stay_in_their_table():
    first = table([["Assets", "", ""], ["Cash", "12", "10"], ["Stock", "30", "28"]], 900, 1460)
    second = table([["Notes", "5", "4"], ["Bonds", "7", "6"]], 140, 260)
    pages, on = mended([[first, text("Current liabilities:", 1470)], [text("Due within a year:", 100), second, text("See the notes.", 400)]])
    assert [b.kind for b in pages[0]] == ["table"] and [b.text for b in pages[1]] == ["See the notes."] and on == {1}
    assert pages[0][0].cells[3:] == [["Current liabilities:", "", ""], ["Due within a year:", "", ""], ["Notes", "5", "4"], ["Bonds", "7", "6"]]


def test_a_row_label_cut_by_the_page_break_joins_its_row():
    first = table([["Item", "2019", "2018"], ["Cash", "12", "10"], ["Stock", "30", "28"]], 900, 1460)
    second = table([["securities, net of tax", "5", "4"], ["Total", "47", "42"]], 100, 220)
    pages, _ = mended([[first, text("Unrealized gains (losses) on", 1470)], [second]])
    assert pages[0][0].cells[3:] == [["Unrealized gains (losses) on securities, net of tax", "5", "4"], ["Total", "47", "42"]]


def test_a_heading_between_two_tables_keeps_them_apart():
    first = table([["Item", "2019", "2018"], ["Cash", "12", "10"], ["Stock", "30", "28"]], 900, 1460)
    second = table([["Notes", "5", "4"], ["Bonds", "7", "6"]], 140, 260)
    for words in ("Note 7. Long-term debt", "The company repaid its loans in full."):
        pages, _ = mended([[first, text(words, 1470)], [second]])
        assert [len(b) for b in pages] == [2, 1]
    pages, _ = mended([[first, text("Current liabilities:", 1600)], [second]])
    assert [len(b) for b in pages] == [2, 1]


def test_rows_left_out_on_top_of_the_next_page_go_by_their_columns():
    first = table([["Item", "2019", "2018"], ["Cash", "12", "10"], ["Stock", "30", "28"]], 900, 1460)
    pieces = [Line("Fees", (100, 100, 200, 130), 1.0), Line("(6.4)", (330, 100, 400, 130), 1.0), Line("1.5", (560, 100, 600, 130), 1.0)]
    loose = Block("row", pieces, (100, 100, 600, 130), "Fees (6.4) 1.5")
    pages, _ = mended([[first], [loose, table([["Rent", "7", "6"], ["Total", "55", "44"]], 140, 260)]])
    assert pages[0][0].cells[3:] == [["Fees", "(6.4)", "1.5"], ["Rent", "7", "6"], ["Total", "55", "44"]] and not pages[1]


def test_a_statement_goes_on_under_its_bank_and_account_line():
    """Page 2 of a bank statement repeats the bank and the account number over the table: the table still goes on (the line goes with it)."""
    first = table([["Date", "Details", "Balance"], ["01/03", "Rent", "1,250.00"], ["02/03", "Fees", "1,240.00"]], 900, 1500, header=True)
    second = table([["Date", "Details", "Balance"], ["05/03", "Salary", "3,240.00"]], 160, 260, header=True)
    upper = [text("Harbor Savings Bank", 100), text("Account statement Account no. 4485120036", 150), first]
    lower = [text("Harbor Savings Bank Account no. 4485120036", 60), second]
    pages, on = mended([upper, lower])
    assert pages[1] == [] and pages[0][-1].cells[-1] == ["05/03", "Salary", "3,240.00"]
    other = [text("Harbor Savings Bank Fund report for the year", 60), second]
    assert [b.kind for b in mended([upper, other])[0][1]] == ["p", "table"]


def test_dated_rows_go_on_in_the_first_pages_columns():
    """Page 2 of a statement read with other columns (words of one cell split apart) and its heading read again still goes on."""
    rows = [["Date", "Details", "Amount"], ["01/03", "Rent", "1,250.00"], ["02/03", "Fees", "12.00"], ["03/03", "Shop", "40.10"]]
    first = table(rows, 900, 1500, columns=[(100, 200), (300, 500), (700, 900)], header=True)
    second = table([["Date", "Detail", "s", "Amount"], ["05/03", "Salary", "paid", "3,240.00"], ["06/03", "Fees", "", "2.00"],
                    ["07/03", "Shop", "", "9.50"]], 100, 200, columns=[(100, 200), (300, 380), (400, 500), (700, 900)], header=True)
    pages, on = mended([[first], [second]])
    assert [b.kind for b in pages[1]] == [] and on == {1}
    assert pages[0][0].cells[4:] == [["05/03", "Salary paid", "3,240.00"], ["06/03", "Fees", "2.00"], ["07/03", "Shop", "9.50"]]
    words = table([["Item", "Detail", "s", "Amount"], ["Salary", "paid", "", "3,240.00"], ["Fees", "", "", "2.00"], ["Shop", "", "", "9.50"]],
                  100, 200, columns=[(100, 200), (300, 380), (400, 500), (700, 900)], header=True)
    assert [b.kind for b in mended([[first], [words]])[0][1]] == ["table"]


def test_a_reading_across_the_break_that_glues_rows_together_is_left():
    from samocr.page_breaks import mixed
    upper = table([["Aggregator", "Score", ""], ["", "GameCube", "Wii"]], 900, 1500, header=True)
    lower = table([["GameRankings", "81.03%", "68.19%"], ["Metacritic", "80/100", "65/100"]], 100, 200)
    glued = table([["Aggregator GameRankings", "Score", ""], ["", "GameCube 81.03%", "Wii 68.19%"], ["Metacritic", "80/100", "65/100"]], 900, 1500)
    whole = table([["Aggregator", "Score", ""], ["", "GameCube", "Wii"], ["GameRankings", "81.03%", "68.19%"]], 900, 1500)
    assert mixed(glued, upper, lower) and not mixed(whole, upper, lower)
