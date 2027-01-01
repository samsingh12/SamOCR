import numpy as np
import torch

import samocr.html as layout
from samocr.line_net import LOOKS, OWN, PAIRS, REACH, LineNet, inputs, load, tell
from samocr.pipeline import Line
from samocr.roles import NAMES


def line(text: str, x0: float, y0: float, h: float = 20, row: int = 0) -> Line:
    return Line(text, (float(x0), float(y0), float(x0 + 10 * len(text)), float(y0 + h)), 0.95, row)


def page_lines() -> list[Line]:
    texts = ["1 Introduction", "This is the first line of a paragraph that", "goes on here and ends now.", "Next steps", "12"]
    return [line(text, 80, 100 + 32 * k, row=k) for k, text in enumerate(texts)]


def seen(n: int) -> tuple[np.ndarray, np.ndarray]:
    return np.full((n, len(NAMES)), 1 / len(NAMES), np.float32), np.tile(np.array([[3.0, 11.0]], np.float32), (n, 1))


def test_features_have_the_sizes_the_network_expects():
    lines = page_lines()
    looks, ids, pair = inputs(lines, *seen(5), 1100, 850)
    assert looks.shape == (5, LOOKS) and ids.shape == (5, 3) and pair.shape == (5, 5, PAIRS)
    assert np.isfinite(looks).all() and np.isfinite(pair).all()
    alone = inputs(lines[:1], *seen(1), 1100, 850)
    assert np.isfinite(alone[0]).all()


def test_a_saved_network_tells_the_same(tmp_path):
    torch.manual_seed(0)
    net = LineNet(d=32, layers=2, heads=2, text=8).eval()
    torch.save({"config": net.config, "state": net.state_dict()}, tmp_path / "lines.pt")
    lines = page_lines()
    roles, follows = tell([net], lines, *seen(5), 1100, 850)
    again, _ = tell(load(tmp_path / "lines.pt"), lines, *seen(5), 1100, 850)
    assert roles.shape == (5, len(NAMES)) and follows.shape == (5, REACH)
    assert np.allclose(roles.sum(1), 1, atol=1e-5) and np.allclose(roles, again, atol=1e-6)


def test_the_networks_are_found_beside_the_models(tmp_path):
    net = LineNet(d=32, layers=1, heads=2, text=8)
    torch.save({"nets": [{"config": net.config, "state": net.state_dict()}] * 2}, tmp_path / "lines.pt")

    class Models:
        options = {"models": str(tmp_path)}

    assert len(layout.page_lines(Models())) == 2 and layout.page_tables(Models()) is None


def test_the_network_decides_headings_and_paragraphs(monkeypatch):
    def told(nets, lines, shares, measured, height, width, *more):
        roles, follows = np.zeros((len(lines), len(NAMES))), np.zeros((len(lines), REACH))
        for k, own in enumerate(lines):
            roles[k, NAMES.index("heading" if own.text in ("1 Introduction", "Next steps") else "footer" if own.text == "12" else "text")] = 1
        follows[1, 0] = 0.9
        return roles, follows

    monkeypatch.setattr(layout, "tell", told)

    class Finder:
        def look(self, gray, boxes):
            return np.full((len(NAMES), 64, 48), 1 / len(NAMES), np.float32), None

    blocks = layout.layout(np.full((1100, 850), 255, np.uint8), page_lines(), None, Finder(), None, ["net"])
    assert [(b.kind, b.text) for b in blocks] == [
        ("h", "1 Introduction"), ("p", "This is the first line of a paragraph that goes on here and ends now."), ("h", "Next steps"), ("foot", "12")]


def test_a_network_that_is_told_each_lines_block(tmp_path):
    lines = page_lines()
    told = np.array([[70, 90, 420, 130, 0.9]] + [[70, 125, 640, 190, 0.8]] * 2 + [[70, 190, 300, 220, 0.7]] * 2)
    looks, _, pair = inputs(lines, *seen(5), 1100, 850, told)
    assert looks.shape == (5, LOOKS + OWN[0]) and pair.shape == (5, 5, PAIRS + OWN[1])
    assert pair[1, 2, PAIRS] == 1 and pair[0, 1, PAIRS] < 0.2 and pair[1, 2, PAIRS + 1] == 1 and pair[1, 0, PAIRS + 1] < 0.5
    net = LineNet(d=32, layers=1, heads=2, text=8, own=1).eval()
    torch.save({"config": net.config, "state": net.state_dict()}, tmp_path / "lines.pt")
    roles, follows = tell(load(tmp_path / "lines.pt"), lines, *seen(5), 1100, 850, told)
    assert roles.shape == (5, len(NAMES)) and follows.shape == (5, REACH)
    plain = LineNet(d=32, layers=1, heads=2, text=8).eval()
    assert np.allclose(tell([plain], lines, *seen(5), 1100, 850, told)[0], tell([plain], lines, *seen(5), 1100, 850)[0]), "an older network does not look at it"


def shown(monkeypatch, lines, role, joined_to_next, seen=None, gray=None):
    """The blocks of a page where the line network gives each line this role, and these lines the one after them; `seen`: what the page finder says."""
    def told(nets, lines, shares, measured, height, width, *more):
        roles, follows = np.zeros((len(lines), len(NAMES))), np.zeros((len(lines), REACH))
        for k, own in enumerate(lines):
            roles[k, NAMES.index(role)] = 1
            follows[k, 0] = 0.9 if own.text in joined_to_next else 0.1
        return roles, follows

    class Finder:
        def look(self, gray, boxes):
            return seen or (np.full((len(NAMES), 64, 48), 1 / len(NAMES), np.float32), None)

    monkeypatch.setattr(layout, "tell", told)
    return layout.layout(np.full((1100, 850), 255, np.uint8) if gray is None else gray, lines, None, Finder(), None, ["net"])


def test_entries_without_a_bullet_are_a_list(monkeypatch):
    texts = ["Abel, N. On a class of functions. Berlin, 1826.", "Bolyai, J. Appendix on the science of space, which", "is absolutely true. 1832.", "Cantor, G. On a property of all numbers. 1874."]
    lines = [line(t, 80, 100 + 32 * k, row=k) for k, t in enumerate(texts)]
    blocks = shown(monkeypatch, lines, "list", texts[1:2])
    assert [(b.kind, b.text) for b in blocks] == [("li", texts[0]), ("li", " ".join(texts[1:3])), ("li", texts[3])]
    assert {b.kind for b in shown(monkeypatch, lines, "text", texts[1:2])} == {"p"}


def test_a_lone_number_that_ends_the_page_is_its_number(monkeypatch):
    body = [line(f"Some running text of the letter, line {k}.", 80, 100 + 32 * k, row=k) for k in range(4)]
    end = lambda number, *more: [b.kind for b in shown(monkeypatch, [*body, line(number, 400, 1040, row=5), *more], "text", ())][4:]
    assert end("4198") == end("- 3 -") == end("F-53") == ["foot"]
    assert end("10-K") == end("Yours") == ["p"]
    assert end("4198", line("And one more line below it.", 80, 1070, row=6)) == ["p", "p"]


def test_a_running_title_with_the_page_number_at_its_far_end(monkeypatch):
    body = [line(f"Some running text of the report, line {k}.", 80, 200 + 32 * k, row=k + 2) for k in range(4)]
    kinds = lambda *top: [b.kind for b in shown(monkeypatch, [*top, *body], "text", ())]
    assert kinds(line("LEAST DRAG OF A WING", 80, 60, row=0), line("573", 700, 60, row=0))[0] == "head"
    assert kinds(line("REPORT OF THE COMMITTEE", 80, 60, row=0), line("ON THE DRAG OF WINGS", 420, 60, row=0), line("573", 760, 60, row=0))[0] == "head"
    assert kinds(line("LEAST DRAG OF A WING", 80, 60, row=0), line("ninety", 700, 60, row=0))[0] == "row"
    assert kinds(line("Wings", 80, 60, row=0), line("573", 700, 60, row=0), line("Tails", 80, 92, row=1), line("581", 700, 92, row=1))[0] == "row"


def test_entries_like_the_list_items_around_them(monkeypatch):
    def told(nets, lines, shares, measured, height, width, *more):
        roles, follows = np.zeros((len(lines), len(NAMES))), np.zeros((len(lines), REACH))
        for k, own in enumerate(lines):
            roles[k, NAMES.index("list" if own.text.startswith(("Abel", "Bolyai", "sum", "of")) else "text")] = 1
            follows[k, 0] = 0.9 if own.box[0] < 100 and k + 1 < len(lines) and lines[k + 1].box[0] > 100 else 0.1
        return roles, follows

    class Finder:
        def look(self, gray, boxes):
            return np.full((len(NAMES), 64, 48), 1 / len(NAMES), np.float32), None

    monkeypatch.setattr(layout, "tell", told)
    kinds = lambda lines: [b.kind for b in layout.layout(np.full((1100, 850), 255, np.uint8), lines, None, Finder(), None, ["net"])]
    entries = [("Abel, N. On a class of functions, which has a", 80), ("sum. Berlin, 1826.", 120), ("Bolyai, J. Appendix on the science", 80), ("of space. 1832.", 120),
               ("Cantor, G. On a property of", 80), ("all algebraic numbers. 1874.", 120)]
    page = [line(t, x, 100 + 32 * k, row=k) for k, (t, x) in enumerate(entries)]
    assert kinds(page) == ["li", "li", "li"]
    marks = ["Orbiter:", "-Two wide cameras", "-One radar", "-15 degrees"]
    assert kinds([line(t, 80, 100 + 32 * k, row=k) for k, t in enumerate(marks)]) == ["p", "li", "li", "p"]


def test_names_and_addresses_below_each_other_stay_rows(monkeypatch):
    names = [("Ann Lee", "Bonn"), ("Bob Ray", "University of Oslo"), ("Carl Moe", "Rome")]
    width = lambda t: line(t, 0, 0).box[2]
    page = [line(t, x, 100 + 32 * k, row=k) for k, (a, b) in enumerate(names) for t, x in ((a, 80), (b, 700 - width(b)))]
    monkeypatch.setattr(layout, "tables", lambda *more: {})
    assert [(b.kind, b.text) for b in shown(monkeypatch, page, "text", [t for pair in names for t in pair])] == [("row", " ".join(pair)) for pair in names]


def test_a_line_read_in_two_pieces_is_one_line_of_its_paragraph(monkeypatch):
    texts = ["The mean of all the values that were measured on that", "day is", "times as large as the one before it, and", "nobody knows why."]
    lines = [line(texts[0], 80, 100, row=0), line(texts[1], 80, 132, row=1), line(texts[2], 210, 132, row=1), line(texts[3], 80, 164, row=2)]
    assert [(b.kind, b.text) for b in shown(monkeypatch, lines, "text", texts)] == [("p", " ".join(texts))]
    apart = shown(monkeypatch, lines, "text", [texts[0], texts[2]])
    assert [b.kind for b in apart] == ["p", "row", "p"]


def test_the_pieces_of_a_formula_are_one_block(monkeypatch):
    rows = [["x + y", "a - b"], ["z =", "+", "(7)"], ["2", "c"]]
    lines = [line(t, 100 + 160 * c, 100 + 26 * r, row=r) for r, row in enumerate(rows) for c, t in enumerate(row)]
    blocks = shown(monkeypatch, lines, "formula", [t for row in rows for t in row])
    assert [(b.kind, b.text) for b in blocks] == [("p", "x + y a - b z = + (7) 2 c")]
    two = shown(monkeypatch, lines, "formula", ["x + y", "z =", "+", "2"])
    assert [b.text for b in two] == ["x + y a - b", "z = + (7)", "2 c"]


def test_labels_under_a_map_go_into_it(monkeypatch):
    y, x = ((v + 0.5) / n for v, n in zip(np.mgrid[:64, :48], (64, 48)))
    chances, edges = np.zeros((len(NAMES), 64, 48), np.float32), np.zeros((8, 64, 48), np.float32)
    for x0, y0, x1, y1 in ((0.2, 0.2, 0.8, 0.55), (0.2, 0.2, 0.8, 0.5), (0.3, 0.6, 0.7, 0.9)):  # the points below the map tell it and themselves, the last ones another
        on = (x > x0) & (x < x1) & (y > y0) & (y < y1)
        edges[4:, on] = np.stack([x - x0, y - y0, x1 - x, y1 - y])[:, on]
    chances[NAMES.index("picture")] = 0.4 * ((x > 0.2) & (x < 0.8) & (y > 0.2) & (y < 0.9)) + 0.6 * ((x > 0.2) & (x < 0.8) & (y > 0.2) & (y < 0.5))
    gray = np.full((1100, 850), 250, np.uint8)
    gray[225:545, 175:675] = 170 + 40 * np.sin(np.arange(500) / 35) + 20 * np.cos(np.arange(320)[:, None] / 25)
    names = [line(t, x, y, row=k) for k, (t, x, y) in enumerate((("Rhine", 230, 250), ("Elbe", 420, 310), ("Weser", 300, 390), ("Danube", 520, 480)))]
    lines = names + [line("Basel", 300, 562, row=4), line("Vienna", 500, 562, row=4), line("Rome", 400, 700, row=5)]
    figure, rest = shown(monkeypatch, lines, "picture", [], (chances, edges), gray)
    assert (figure.kind, figure.text, rest.text) == ("figure", "Rhine Elbe Weser Danube Basel Vienna", "Rome") and figure.box[3] == 582


def test_a_numbered_caption_comes_before_a_charts_own_title(monkeypatch):
    y, x = ((v + 0.5) / n for v, n in zip(np.mgrid[:64, :48], (64, 48)))
    on, chances, edges = (x > 0.2) & (x < 0.8) & (y > 0.2) & (y < 0.5), np.zeros((len(NAMES), 64, 48), np.float32), np.zeros((8, 64, 48), np.float32)
    chances[NAMES.index("picture")], edges[4:] = 0.9 * on, np.stack([x - 0.2, y - 0.2, 0.8 - x, 0.5 - y]) * on
    gray, rng = np.full((1100, 850), 250, np.uint8), np.random.default_rng(0)
    gray[225:545, 175:675] = np.kron(rng.integers(20, 200, (64, 100)), np.ones((5, 5)))
    lines = [line("LHC (ECM = 10 TeV)", 340, 190, row=0), line("FIG. 12: The weak corrections to the decay.", 200, 562, row=1)]
    figure, = [b for b in shown(monkeypatch, lines, "caption", [], (chances, edges), gray) if b.kind == "figure"]
    assert figure.caption == lines[1].text and not figure.above
    alone, = [b for b in shown(monkeypatch, lines[:1], "caption", [], (chances, edges), gray) if b.kind == "figure"]
    assert alone.caption == lines[0].text and alone.above
