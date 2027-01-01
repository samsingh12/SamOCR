import numpy as np
import torch

from samocr.html import layout
from samocr.pipeline import Line
from samocr.roles import NAMES, RoleNet, Roles, joined, own_blocks, own_boxes, share


def saved(tmp_path, bias: str | None = None):
    torch.manual_seed(0)
    net = RoleNet((8, 16, 16, 24, 24))
    if bias:
        with torch.no_grad():
            net.out.weight.zero_()
            net.out.bias.fill_(-10.0)
            net.out.bias[NAMES.index(bias)] = 10.0
    path = tmp_path / "roles.pt"
    torch.save({"state": net.state_dict(), "widths": (8, 16, 16, 24, 24)}, path)
    return Roles(path)


def test_chances_add_up(tmp_path):
    roles = saved(tmp_path)
    gray = np.full((1100, 850), 255, np.uint8)
    gray[100:130, 100:600] = 0
    chances = roles.page(gray, [(100, 100, 600, 130)])
    assert chances.shape == (len(NAMES), 128, 96)
    assert np.allclose(chances.sum(0), 1, atol=1e-4)
    total = sum(share(chances, (100, 100, 600, 130), 1100, 850, n) for n in NAMES)
    assert abs(total - 1) < 1e-4
    assert share(None, (0, 0, 10, 10), 100, 100, "table") == 0.0


def line(text: str, x0: float, y0: float, x1: float, h: float = 20, row: int = 0) -> Line:
    return Line(text, (float(x0), float(y0), float(x1), float(y0 + h)), 0.99, row)


def test_a_finder_that_sees_only_text_keeps_a_bold_line_as_text(tmp_path):
    lines = [line("Results", 100, 80, 260, row=0),
             line("The first line of a paragraph that goes on and on to the end.", 100, 120, 700, row=1),
             line("It ends on this line here.", 100, 146, 400, row=2)]
    gray = np.full((1100, 850), 255, np.uint8)
    plain = [b.kind for b in layout(gray, lines)]
    text = [b.kind for b in layout(gray, lines, roles=saved(tmp_path, "text"))]
    heads = [b.kind for b in layout(gray, lines, roles=saved(tmp_path, "heading"))]
    assert "h" not in text
    assert heads.count("h") >= 1
    assert len(plain) >= 1


def test_a_finder_that_sees_a_table_makes_one_from_aligned_rows(tmp_path):
    rows = [("Name", "Count", "Price"), ("Apples", "12", "3.50"), ("Pears", "7", "2.25"), ("Plums", "30", "9.00")]
    lines = [line(t, 100 + 250 * k, 200 + 40 * r, 200 + 250 * k, row=r) for r, row in enumerate(rows) for k, t in enumerate(row)]
    gray = np.full((1100, 850), 255, np.uint8)
    kinds = [b.kind for b in layout(gray, lines, roles=saved(tmp_path, "table"))]
    assert kinds == ["table"]
    none = [b.kind for b in layout(gray, lines, roles=saved(tmp_path, "text"))]
    assert "table" not in none


def test_cells_with_only_a_dash_or_a_sign_stay_in_the_table(tmp_path):
    rows = [("Name", "Count", "Price"), ("Apples", "—", "3.50"), ("Pears", "7", "—"), ("Plums", "30", "9.00")]
    lines = [line(t, 100 + 250 * k, 200 + 40 * r, 200 + 250 * k, row=r) for r, row in enumerate(rows) for k, t in enumerate(row)]
    table, = layout(np.full((1100, 850), 255, np.uint8), lines, roles=saved(tmp_path, "table"))
    assert table.cells == [["Name", "Count", "Price"], ["Apples", "—", "3.50"], ["Pears", "7", "—"], ["Plums", "30", "9.00"]]


def test_export_finds_the_finder_beside_the_models(tmp_path):
    from samocr.html import page_roles

    saved(tmp_path, "text")

    class Models:
        options = {"models": str(tmp_path)}

    class Bare:
        options = {"models": str(tmp_path / "none")}

    assert isinstance(page_roles(Models()), Roles)
    assert page_roles(Bare()) is None


def test_a_section_number_apart_from_its_title_makes_one_heading(tmp_path):
    lines = [line("3.", 100, 80, 130, row=0), line("Results", 180, 80, 330, row=0),
             line("The first line of a paragraph that goes on and on to the end.", 100, 120, 700, row=1)]
    gray = np.full((1100, 850), 255, np.uint8)
    heads = [b.text for b in layout(gray, lines, roles=saved(tmp_path, "heading")) if b.kind == "h"]
    assert "3. Results" in heads


def test_a_finder_with_attention_is_kept_when_joined(tmp_path):
    torch.manual_seed(0)
    net = RoleNet((8, 16, 16, 24, 24), attend=1)
    torch.nn.init.normal_(net.place)
    torch.save({"state": net.state_dict(), "widths": (8, 16, 16, 24, 24), "attend": 1}, tmp_path / "a.pt")
    joined([tmp_path / "a.pt"], tmp_path / "one.pt")
    gray = np.full((1100, 850), 255, np.uint8)
    a, one = (Roles(tmp_path / n).page(gray, [(100, 100, 600, 130)]) for n in ("a.pt", "one.pt"))
    assert np.allclose(a, one) and np.allclose(a.sum(0), 1, atol=1e-4)


def test_a_joined_finder_averages_answers_of_both_sizes(tmp_path):
    torch.manual_seed(0)
    half, full = RoleNet((8, 16, 16, 24, 24)), RoleNet((8, 16, 16, 24, 24), stride=1)
    torch.save({"state": half.state_dict(), "widths": (8, 16, 16, 24, 24)}, tmp_path / "a.pt")
    torch.save({"state": full.state_dict(), "widths": (8, 16, 16, 24, 24), "stride": 1}, tmp_path / "b.pt")
    joined([tmp_path / "a.pt", tmp_path / "b.pt"], tmp_path / "ab.pt")
    gray = np.full((1100, 850), 255, np.uint8)
    boxes = [(100, 100, 600, 130)]
    a, b, ab = (Roles(tmp_path / n).page(gray, boxes) for n in ("a.pt", "b.pt", "ab.pt"))
    assert a.shape == (len(NAMES), 128, 96) and b.shape == ab.shape == (len(NAMES), 256, 192)
    assert np.allclose(ab, (a.repeat(2, 1).repeat(2, 2) + b) / 2, atol=1e-5)


def told_by(boxes, size=(64, 48)):
    """What a finder says of a page with these pictures (in shares of the page): their points, and how far the edges of its own box are from each."""
    chances, edges = np.zeros((len(NAMES), *size), np.float32), np.zeros((8, *size), np.float32)
    y, x = ((v + 0.5) / n for v, n in zip(np.mgrid[:size[0], :size[1]], size))
    chances[NAMES.index("text")] = 1
    for x0, y0, x1, y1 in boxes:
        on = (x > x0) & (x < x1) & (y > y0) & (y < y1)
        chances[:, on] = 0
        chances[NAMES.index("picture"), on] = 0.9
        edges[4:, on] = np.stack([x - x0, y - y0, x1 - x, y1 - y])[:, on]
    return chances, edges


SIDES = [(0.1, 0.2, 0.5, 0.5), (0.5, 0.2, 0.9, 0.45)]


def test_two_pictures_that_touch_are_two():
    chances, edges = told_by(SIDES)
    got = sorted(own_blocks(chances[NAMES.index("picture")], edges[4:], 0.25))
    assert np.allclose([box for box, _, _ in got], SIDES, atol=1e-5)
    assert all(abs(sure - 0.9) < 1e-5 and 0.8 < full < 1.0 for _, sure, full in got)
    assert own_blocks(np.zeros((64, 48)), edges[4:], 0.25) == []


def test_a_line_is_told_the_box_of_its_block():
    _, edges = told_by(SIDES)
    told = own_boxes(edges[4:], np.array([[100, 300, 400, 320], [450, 250, 700, 270], [440, 300, 470, 320]]), 1100, 850)
    assert np.allclose(told[0], [85, 220, 425, 550, 1], atol=0.01) and np.allclose(told[1], [425, 220, 765, 495, 1], atol=0.01)
    assert np.allclose(told[2], [425, 220, 765, 495, 1], atol=0.01)


def test_pictures_stand_where_the_finder_tells_their_boxes():
    class Finder:
        def look(self, gray, boxes):
            return told_by(SIDES + [(0.1, 0.8, 0.13, 0.82)])

    gray, rng = np.full((1100, 850), 250, np.uint8), np.random.default_rng(0)
    for y0, y1, x0, x1 in ((225, 545, 90, 420), (225, 490, 430, 760)):  # two photographs
        gray[y0:y1, x0:x1] = np.kron(rng.integers(20, 200, ((y1 - y0) // 5, (x1 - x0) // 5)), np.ones((5, 5)))
    lines = [line("The first line of a paragraph that goes on and on to the end.", 100, 700, 700)]
    figures = [b.box for b in layout(gray, lines, roles=Finder()) if b.kind == "figure"]
    assert np.allclose(sorted(figures), [(85, 220, 425, 550), (425, 220, 765, 495)], atol=0.01), "and the speck is none"


def test_a_finder_tells_tables_and_blocks_apart(tmp_path):
    torch.manual_seed(1)
    net = RoleNet((8, 16, 16, 24, 24), len(NAMES) + 8)
    torch.save({"state": net.state_dict(), "widths": (8, 16, 16, 24, 24), "edges": 2, "size": (128, 96)}, tmp_path / "roles.pt")
    chances, edges = Roles(tmp_path / "roles.pt").look(np.full((1100, 850), 255, np.uint8), [(100, 100, 600, 130)])
    assert chances.shape[0] == len(NAMES) and edges.shape[0] == 8 and (edges >= 0).all()


def test_a_title_alone_on_top_of_a_table_is_its_caption(tmp_path):
    rows = [("TABLE 2-continued",), ("Name", "Count", "Price"), ("Apples", "12", "3.50"), ("Pears", "7", "2.25"), ("Plums", "30", "9.00")]
    lines = [line(t, 100 + 250 * k + 200 * (len(row) == 1), 200 + 40 * r, 200 + 250 * k + 260 * (len(row) == 1), row=r) for r, row in enumerate(rows) for k, t in enumerate(row)]
    table, = layout(np.full((1100, 850), 255, np.uint8), lines, roles=saved(tmp_path, "table"))
    assert (table.kind, table.caption, table.above) == ("table", "TABLE 2-continued", True) and table.cells == [list(row) for row in rows[1:]]
