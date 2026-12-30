import numpy as np

from samocr.html import pieces as cut
from samocr.pipeline import Line, Word
from samocr.table_net import pieces
from samocr.typewriter import BLANK, one_blank, typed

STEP, INK = 20.0, 4.0  # a typewriter's letter and the part of its place that stays white

ROWS = ["Semi-major Axis        km", "Argument of Perigee    deg", "Time of Perigee Passage  sec", "Launch Year            none"]


def typewritten(texts: list[str]) -> list[Line]:
    out = []
    for k, text in enumerate(texts):
        words, at = [], 0
        for part in text.split(" "):
            if part:
                words.append(Word(part, (100 + STEP * at + INK / 2, 100 + 40 * k, 100 + STEP * (at + len(part)) - INK / 2, 130 + 40 * k), 1.0))
            at += len(part) + 1
        out.append(Line(" ".join(w.text for w in words), (words[0].box[0], 100 + 40 * k, words[-1].box[2], 130 + 40 * k), 1.0, k, words=words))
    return out


def printed(texts: list[str]) -> list[Line]:
    """The same words, each letter as wide as it is in print."""
    wide = lambda text: sum(6 if ch in "iljft.," else 24 if ch in "mwMW" else 14 for ch in text)
    lines = typewritten(texts)
    for line in lines:
        x = 100.0
        for k, w in enumerate(line.words):
            line.words[k] = Word(w.text, (x, w.box[1], x + wide(w.text), w.box[3]), 1.0)
            x += wide(w.text) + 9
    return lines


def test_one_blank_of_a_typewriter_is_told_from_two():
    gap = one_blank(typewritten(ROWS))
    assert STEP + INK < gap < 2 * STEP + INK


def test_printed_pages_and_few_words_say_nothing():
    assert one_blank(printed(ROWS)) == 0.0
    assert one_blank(typewritten(ROWS[:1])) == 0.0
    assert one_blank([]) == 0.0


def test_words_one_blank_apart_stay_in_one_cell():
    """A typewriter's blank is wider than the gap that parts two columns in print; two blanks still part them."""
    lines = typewritten(ROWS)
    apart = [len(cut(line, 0.6)) for line in lines]
    with typed(lines):
        assert [" ".join(w.text for w in p) for p in pieces(lines, [], 30.0)[0]] == [
            "Semi-major Axis", "km", "Argument of Perigee", "deg", "Time of Perigee Passage", "sec", "Launch Year", "none"]
        assert [len(cut(line, 0.6)) for line in lines] == [2, 2, 2, 2]
    assert BLANK.get() == 0.0 and apart == [3, 4, 5, 3]
    assert np.isclose(one_blank(lines), 1.5 * STEP + INK)


def test_reading_lines_one_blank_apart_are_one_cell_but_not_two_figures():
    lines = typewritten(ROWS + ["25.4 (6.6)", "1981 1982", "(BTU/HR) (BTU)"])
    parts = [Line(w.text, w.box, 1.0, line.row, words=[w]) for line in lines[-3:] for w in line.words]
    said = lambda: [" ".join(w.text for w in p) for p in pieces(parts, [], 30.0)[0]]
    assert said() == ["25.4", "(6.6)", "1981", "1982", "(BTU/HR)", "(BTU)"]
    with typed(lines):
        assert said() == ["25.4 (6.6)", "1981", "1982", "(BTU/HR)", "(BTU)"]
