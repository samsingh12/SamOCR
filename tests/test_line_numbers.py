"""Numbers beside the lines of a draft, a bill or a court paper (made-up pages)."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from samocr import at_once as A
from samocr import html as H
from samocr.formats import page_text
from samocr.html import Block, Page, layout, to_html
from samocr.line_numbers import counted, of_document, without_ink
from samocr.pipeline import Line, Word

TEXT = ["The parties met three times to agree on a date for", "the exchange of documents, and could not agree on any", "that would suit both of them. The first of them asked",
        "for thirty days, the other one for ninety, as its", "records are kept in many places.", "The court finds that sixty days are enough for both,",
        "and that nobody has shown that a shorter or a longer", "time would be fair. Either side may ask the court to", "change this order if there is a good reason for it."]
FORM = ["Name of the block and of the account it belongs to", "Date on which the block was bought or was inherited", "Amount paid for the land and for the timber on it",
        "Number of acres at the end of the year, with those", "Other amounts that belong here, such as legal costs", "Total of the lines above, which goes to page two"]
LIST = ["Introduction", "Schedule of the exchange", "Costs", "Orders", "Signatures", "Annex A", "Annex B", "Annex C", "Index"]


def line(text, x, y, size=20, askew=0.0):
    words, at = [], x
    for word in text.split():
        top = y + askew * (at - x)
        words.append(Word(word, (at, top, at + 0.45 * size * len(word), top + size), 0.99))
        at += 0.45 * size * (len(word) + 1)
    end = at - 0.45 * size
    points = [(x, y), (end, y + askew * (end - x)), (end, y + askew * (end - x) + size), (x, y + size)]
    return Line(text, (x, min(y, points[1][1]), end, max(points[2][1], y + size)), 0.99, polygon=points, words=words)


def together(number, text):
    """The number and the text as one line, as they are often found."""
    a, b = number.polygon, text.polygon
    box = tuple(f(p, q) for f, p, q in zip((min, min, max, max), number.box, text.box))
    return Line(f"{number.text} {text.text}", box, 0.99, polygon=[a[0], b[1], b[2], a[3]], words=number.words + text.words)


def page(texts, numbers, joined=False, right=False, askew=0.0):
    """The lines of a page with a number beside each of them ("" for none)."""
    lines = []
    for k, (text, beside) in enumerate(zip(texts, numbers)):
        y = 200 + 28 * k
        row = [line(text, 150 - askew * y, y, askew=askew)] if text else []
        if beside:
            mark = line(beside, 660 if right else 80 - 9 * len(beside) - askew * y, y)
            row = [*row, mark] if right else [mark, *row]
        lines += [together(*row)] if joined and len(row) > 1 else row
    return lines


def count(first, texts, every=1):
    return [str(k) if k % every == 0 else "" for k, _ in enumerate(texts, first)]


def said(lines):
    return [x.text for x in lines]


@pytest.mark.parametrize("joined", [False, True])
@pytest.mark.parametrize("askew", [0.0, 0.012])
@pytest.mark.parametrize("first", [1, 96])
def test_the_numbers_leave_the_lines(joined, askew, first):
    lines, numbers = counted(page(TEXT, count(first, TEXT), joined, askew=askew), 850)
    assert said(lines) == TEXT and said(numbers.lines) == count(first, TEXT) and (numbers.first, numbers.last, numbers.step) == (first, first + 8, 1)


def test_a_numbered_page_has_paragraphs_again(monkeypatch):
    given = [(np.full((1100, 850), 255, np.uint8), page(TEXT, count(96, TEXT), joined=True))]
    shown = to_html(given)
    assert shown.count("<p") == 2 and "both, and that nobody" in shown and "96" not in shown and "<table" not in shown
    monkeypatch.setattr(H, "LINE_NUMBERS", 0)
    assert "96" in to_html(given)


def test_they_stay_in_a_searchable_pdf():
    lines, numbers = counted(page(TEXT, count(96, TEXT)), 850)
    one = Page(1, [], lines, 850, 1100, 100.0, count=numbers)
    assert page_text(one, 0.72, 792).count(b" Tj") == sum(len(t.split()) for t in TEXT) + 9


def drawn(lines, ruled, right=False):
    """The picture of such a page: a bar for each word, and a double line between the numbers and the text."""
    page = np.full((1100, 850), 250, np.uint8)
    for word in (w for x in lines for w in x.words):
        x0, y0, x1, y1 = map(round, word.box)
        page[y0 + 4:y1 - 4, x0:x1:3] = 20
    if ruled:
        at = 640 if right else 105
        page[60:1050, at:at + 4] = page[60:1050, at + 12:at + 16] = 20
    return Image.fromarray(page)


@pytest.mark.parametrize("right", [False, True])
def test_the_line_drawn_beside_them_is_no_picture(right):
    lines = page(TEXT * 3, count(1, TEXT * 3), right=right)
    text, numbers = counted(lines, 850)
    image = drawn(lines, True, right)
    clean = without_ink(image, text, numbers)
    assert (np.asarray(clean)[200:900] == np.asarray(drawn(text, False))[200:900]).all(), "and nothing else has changed"
    figures = [[b.box for b in layout(x, text) if b.kind == "figure"] for x in (image, clean)]
    assert figures[0] and not figures[1]
    assert without_ink(image, text, None) is image
    other = without_ink(image.convert("RGB").convert("P", palette=Image.ADAPTIVE), text, numbers)
    assert np.abs(np.asarray(other.convert("L")).astype(int) - np.asarray(clean)).max() < 8, "a picture with a palette keeps its colours"


@pytest.mark.parametrize("box", [(120, 206, 128, 214), (105, 150, 145, 700)])
def test_a_bullet_or_a_picture_between_a_number_and_its_text_stays(box):
    lines, (x0, y0, x1, y1) = page(TEXT, count(1, TEXT)), box
    text, numbers = counted(lines, 850)
    seen = np.array(drawn(lines, False))
    seen[y0:y1, x0:x1] = 20
    assert (np.asarray(without_ink(Image.fromarray(seen), text, numbers))[y0:y1, x0:x1] == 20).all()


def test_letters_of_a_text_that_runs_up_the_margin():
    """They stand beyond the numbers, in a line of their own or in the number's."""
    apart = [line("in", 20, 200 + 28 * k) for k in range(9)]
    assert said(counted(apart + page(TEXT, count(96, TEXT)), 850)[1].lines) == count(96, TEXT)
    for letter in "T2":
        lines = page(TEXT, count(96, TEXT))
        lines[6] = together(line(letter, 20, 200 + 28 * 3), lines[6])
        lines, numbers = counted(lines, 850)
        assert said(numbers.lines) == ["96", "97", "98", f"{letter} 99", "100", "101", "102", "103", "104"] and said(lines) == TEXT


def test_every_fifth_line():
    lines, numbers = counted(page(TEXT + TEXT, count(1, TEXT + TEXT, 5)), 850)
    assert said(numbers.lines) == ["5", "10", "15"] and numbers.step == 5 and said(lines) == TEXT + TEXT


def test_on_the_right():
    lines, numbers = counted(page(TEXT, count(1, TEXT), right=True), 850)
    assert said(numbers.lines) == count(1, TEXT) and numbers.side == -1 and said(lines) == TEXT


def test_one_that_was_read_wrong():
    marks = count(96, TEXT)
    marks[3], marks[6] = "9S", "l02"
    lines, numbers = counted(page(TEXT, marks), 850)
    assert said(numbers.lines) == marks and said(lines) == TEXT


@pytest.mark.parametrize("starts", [(1, 10, 19, 28), (1, 1, 1, 1)])
@pytest.mark.parametrize("order", [(0, 1, 2, 3), (3, 1, 0, 2)])
def test_a_page_of_something_else_between_the_others(starts, order):
    """A table of contents does not show it by itself."""
    four = [(k + 1, page(texts, count(first, texts)), 850) for k, (texts, first) in enumerate(zip((TEXT, LIST, TEXT, LIST), starts))]
    assert counted(four[1][1], 850) == (four[1][1], None), "alone it could be a list"
    done = of_document([four[k] for k in order])
    assert [said(lines) for lines, _ in done] == [(TEXT, LIST, TEXT, LIST)[k] for k in order]
    assert [numbers.lines[0].text for _, numbers in done] == [str(starts[k]) for k in order]


def test_one_number_between_the_others():
    alone, other = page([*LIST[:4], "And 607 more"], ["", "", "10", "", ""]), page(LIST[:4], ["", "", "55", ""])
    for middle, found in ((alone, True), (other, False)):
        done = of_document([(1, page(TEXT, count(1, TEXT)), 850), (2, middle, 850), (3, page(TEXT, count(11, TEXT)), 850)])
        assert [numbers is not None for _, numbers in done] == [True, found, True]


def test_a_number_that_cannot_be_the_next_one():
    """A year at the edge of a later page is none of them, also where no page with line numbers follows."""
    first, second, later = page(TEXT, count(1, TEXT)), page(TEXT, count(10, TEXT)), page(["The river rose", "And fell again"], ["1995", ""])
    assert [n is not None for _, n in of_document([(1, first, 850), (2, second, 850), (3, later, 850)])] == [True, True, False]
    assert [n is not None for _, n in of_document([(1, later, 850), (2, first, 850)])] == [False, True]


def test_what_does_not_count_lines():
    wrapped = [text for pair in zip(FORM, ["and the name of its owner, if that is another one"] * 6) for text in pair]
    given = {
        "a form": (FORM, count(1, FORM)), "a form with second lines": (wrapped, [str(k // 2 + 1) if k % 2 == 0 else "" for k in range(12)]),
        "a list": (["apples", "pears", "plums and cherries", "oranges", "lemons", "figs"], count(1, FORM)),
        "years": (TEXT, [str(2008 + 2 * k) if k != 4 else "" for k in range(9)]), "few": (TEXT[:4], count(1, TEXT[:4])),
        "amounts": (TEXT, ["12", "7", "104", "8", "9", "33", "2", "61", "5"]),
    }
    for name, (texts, marks) in given.items():
        lines = page(texts, marks)
        assert counted(lines, 850) == (lines, None), name


def test_a_tables_years_beside_another_columns_text():
    lines = page(TEXT, [str(k) for k in range(2008, 2017)])
    for k in range(9):  # the table's second column stands between them
        lines.insert(3 * k + 1, line(str(40 + 3 * k), 100, 200 + 28 * k))
    assert counted(lines, 850) == (lines, None)


def test_a_tables_first_column_of_numbers_right_of_a_columns_text():
    lines = page(TEXT, count(1, TEXT), right=True)
    for k in range(len(TEXT)):  # the table's amounts stand right of them
        lines.append(line(f"{99.5 - k:.1f}", 780, 200 + 28 * k))
    assert counted(lines, 850) == (lines, None)


def test_a_long_line_that_leans_away_from_its_number():
    lines = page(TEXT, count(1, TEXT), joined=True)
    lines[-1] = together(line("9", 71, 424), line(TEXT[-1], 150, 424, askew=0.09))
    assert said(counted(lines, 850)[0]) == TEXT
    lines[0] = together(line("1", 71, 200), line(TEXT[0], 150, 200, askew=-0.09))
    counted(lines, 850)


def draft():
    """Four pages as they come out one at a time: the numbers of the second and the fourth are not known yet."""
    done = []
    for k, (texts, first) in enumerate(zip((TEXT, LIST, TEXT, LIST), (1, 10, 19, 28)), 1):
        lines, numbers = counted(page(texts, count(first, texts)), 850)
        done.append(Page(k, [Block("p", text="first")], lines, 850, 1100, 100.0, count=numbers, over=f"look before {k}"))
    return done


def test_pages_known_by_the_others_are_laid_out_again(monkeypatch):
    """One page at a time: pages 2 and 4, and then the page breaks beside them."""
    monkeypatch.setattr(A, "laid_again", lambda kit, path, dpi, page: [Block("p", text=" ".join(said(page.lines)))])
    monkeypatch.setattr(A, "looked_over", lambda kit, path, dpi, upper, lower: (upper.blocks[0].text[:5], lower.blocks[0].text[:5]))
    monkeypatch.setattr(A, "broken", lambda upper, lower: lower.number != 3)
    done = draft()
    A.settle(None, "x", None, done)
    assert [p.blocks[0].text for p in done] == ["first", " ".join(LIST), "first", " ".join(LIST)]
    assert [p.over for p in done] == ["look before 1", ("first", "Intro"), None, ("first", "Intro")]
    plain = [Page(1, [Block("p", text="first")], page(TEXT, [""] * 9), 850, 1100, 100.0, over="kept")]
    A.settle(None, "x", None, plain)
    assert plain[0].over == "kept" and plain[0].blocks[0].text == "first"


def test_pages_known_by_the_others_are_laid_out_again_in_processes(monkeypatch):
    begun, given = [], draft()

    def look(job):
        begun.append(("look", job[2].number, job[3].number))
        return A.sent((job[2].blocks[0].text[:5], job[3].blocks[0].text[:5]), [])

    def again(job):
        begun.append(("again", job[2].number))
        return [Block("p", text=" ".join(said(job[2].lines)))]

    for name, stand_in in (("ProcessPoolExecutor", lambda n, *_: ThreadPoolExecutor(n)), ("page_job", lambda job: given[job[1] - 1]), ("look_job", look),
                           ("again_job", again), ("broken", lambda upper, lower: lower.number != 3)):
        monkeypatch.setattr(A, name, stand_in)
    done, = A.documents_at_once(SimpleNamespace(options={}), ["a"], None, [[1, 2, 3, 4]], 2)
    assert [p.blocks[0].text for p in done] == ["first", " ".join(LIST), "first", " ".join(LIST)] and all(p.count for p in done)
    assert [p.over for p in done][1:] == [("first", "Intro"), None, ("first", "Intro")]
    assert sorted(begun[:2]) == [("look", 1, 2), ("look", 3, 4)] and sorted(begun[2:4]) == [("again", 2), ("again", 4)] and len(begun) == 6
