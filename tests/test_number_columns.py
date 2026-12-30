from samocr.number_columns import figures, split_figures


def test_joined_figures_split_into_their_columns():
    cells = [["", "2007 2006 2005"], ["Risk-free rate", "4.87% 4.50% 3.71%"], ["Expected life", "6.5 6.5 6.5"], ["Volatility", "20.0% 20.0% 20.0%"]]
    got, spans, _ = split_figures(cells, {}, {}, 1)
    assert got[1] == ["Risk-free rate", "4.87%", "4.50%", "3.71%"] and got[0] == ["", "2007", "2006", "2005"] and spans == {}


def test_a_footnote_mark_gets_its_own_column_and_a_lone_figure_its_side():
    boxes = {(0, 1): (100, 0, 160, 10), (1, 1): (100, 20, 200, 30), (2, 1): (100, 40, 200, 50)}
    cells = [["Other", "$ 86,117"], ["Interest", "13,377 (1)"], ["Loss", "(26,194) (2)"]]
    got, _, _ = split_figures(cells, {}, boxes, 0)
    assert got[0] == ["Other", "$86,117", ""] and got[1] == ["Interest", "13,377", "(1)"]


def test_ranges_words_and_single_figures_stay_whole():
    assert figures("10 - 30") is None and figures("June 30, 2006") is None and figures("$ 1,234") == ["$1,234"]
    cells = [["Life", "10 - 30"], ["Other", "5 7"], ["More", "3 4"]]
    assert split_figures(cells, {}, {}, 0)[0] == cells
    cells = [["A", "1,000"], ["B", "2,000"]]
    assert split_figures(cells, {}, {}, 0)[0] == cells


def test_a_heading_over_the_column_spans_the_new_columns():
    cells = [["", "% Change"], ["Sales", "$23.3 7%"], ["Cost", "$15.7 5%"]]
    got, spans, _ = split_figures(cells, {}, {}, 1)
    assert got[0] == ["", "% Change", ""] and spans[0, 1] == (1, 2) and got[2] == ["Cost", "$15.7", "5%"]


def test_a_column_holding_one_stray_mark_is_taken_out():
    from samocr.number_columns import stray_columns
    cells = [["", "", "Payments due", "", ""], ["", "", "Total", "Less", "More"], ["Lease", "", "418", "53", "95"], ["Ship", "2", "1,428", "725", "—"]]
    spans = {(0, 0): (2, 1), (0, 1): (2, 1), (0, 2): (1, 3)}
    got, sp, _ = stray_columns(cells, spans, {})
    assert got[3] == ["Ship 2", "1,428", "725", "—"] and sp == {(0, 0): (2, 1), (0, 1): (1, 3)}


def test_columns_with_real_text_stay():
    from samocr.number_columns import stray_columns
    cells = [["", "2018", "2017"], ["Cost", "5", "4"], ["Sales", "", "17"]]
    assert stray_columns(cells, {}, {})[0] == cells


def test_figures_are_written_tight():
    from samocr.number_columns import tight_figures
    assert tight_figures([["$ 5,087", "30.5 %", "( 1,234 )", "$ (79.2)", "— %", "Sales and marketing"]]) == [["$5,087", "30.5%", "(1,234)", "$(79.2)", "—%", "Sales and marketing"]]


def test_thousands_dots_dates_and_trailing_dots_are_mended():
    from samocr.number_columns import figure_marks
    assert figure_marks("$1.389") == "$1,389" and figure_marks("(20.037)") == "(20,037)" and figure_marks("$1.911.6") == "$1,911.6"
    assert figure_marks("December 31.") == "December 31," and figure_marks("$(524).") == "$(524)"
    assert figure_marks("0.123") == "0.123" and figure_marks("8.450%") == "8.450%" and figure_marks("12.5") == "12.5" and figure_marks("Inc.") == "Inc."


def test_european_tables_keep_their_marks():
    from samocr.number_columns import tight_figures
    assert tight_figures([["Umsatz", "1.389,5", "12,5 %"], ["Kosten", "1.218", "3,1 %"]]) == [["Umsatz", "1.389,5", "12,5 %"], ["Kosten", "1.218", "3,1 %"]]
    assert tight_figures([["Sales", "1,234", "1.389"]]) == [["Sales", "1,234", "1,389"]]
    assert tight_figures([["Ratio", "1.389"]]) == [["Ratio", "1.389"]]
