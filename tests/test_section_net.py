import torch

from samocr import html
from samocr.html import Block, page_html, section_marks, section_rows
from samocr.page_breaks import longer
from samocr.pipeline import Line, Word
from samocr.section_net import SectionNet
from samocr.table_net import FEATURES, PITCH_FEATURES, ROOM_FEATURES, TEXT_FEATURES, TableNet, load, section_chances


def table_lines(rows: list[list[str]]) -> list[Line]:
    lines = []
    for r, row in enumerate(rows):
        y = 100 + 30 * r
        for c, text in enumerate(row):
            if text:
                x = 20 + 200 * c
                word = Word(text, (x, y, x + 12 * len(text), y + 20), 0.9)
                lines.append(Line(text, word.box, 0.9, words=[word]))
    return lines


def test_the_section_network_reads_any_number_of_pieces_and_comes_back_from_a_tables_file(tmp_path):
    torch.manual_seed(0)
    net = SectionNet(widths=(8, 12, 16), text=4, attn=1).eval()
    seen = FEATURES + TEXT_FEATURES + PITCH_FEATURES + ROOM_FEATURES
    assert net.config["seen"] == seen
    for n in (1, 5, 13):
        out = net(torch.randn(1, n, seen), torch.arange(n)[None] // 2, torch.ones(1, n, dtype=torch.bool), torch.randint(0, 50, (1, n, 2)))
        assert out.shape == (1, n, 4)
    table = TableNet(d=16, layers=1, heads=2)
    path = tmp_path / "tables.pt"
    torch.save({"nets": [{"config": table.config, "state": table.state_dict()}], "sections": {"config": net.config, "state": net.state_dict()}}, path)
    nets = load(str(path))
    assert len(nets) == 1 and isinstance(nets.sections, SectionNet)
    x = (torch.randn(1, 7, seen), torch.arange(7)[None], torch.ones(1, 7, dtype=torch.bool), torch.randint(0, 50, (1, 7, 2)))
    assert torch.allclose(nets.sections(*x), net(*x), atol=1e-5)
    torch.save({"nets": [{"config": table.config, "state": table.state_dict()}]}, path)
    assert load(str(path)).sections is None


def test_every_piece_of_a_table_gets_a_section_chance_in_reading_order():
    net = SectionNet(widths=(8, 12), text=4).eval()
    lines = table_lines([["", "2009", "2008"], ["Year one", "", ""], ["Sales", "12", "10"], ["Costs", "8", "7"]])
    found = section_chances(net, lines, [], [], 20.0)
    assert [text for text, _ in found] == ["2009", "2008", "Year one", "Sales", "12", "10", "Costs", "8", "7"]
    assert all(0.0 <= chance <= 1.0 for _, chance in found)


def test_rows_that_title_a_section_are_found_by_their_text_below_the_header(monkeypatch):
    cells = [["", "2009", "2008"], ["Fiscal year", "", ""], ["Sales", "12", "10"], ["Fiscal year", "", ""], ["Sales", "9", "8"], ["Notes", "", ""]]
    b = Block("table", table_lines(cells), cells=cells, header=1)
    chances = {"Fiscal year": [0.99, 0.97], "Notes": [0.3]}
    seen = {k: list(v) for k, v in chances.items()}
    monkeypatch.setattr(html, "section_chances", lambda net, lines, across, down, body: [
        (line.text, seen[line.text].pop(0) if line.text in seen else 0.01) for line in lines])
    b.marks = section_marks(object(), b, ([], []), 20.0)
    assert b.marks == [("fiscalyear", 0.99), ("fiscalyear", 0.97), ("notes", 0.3)]
    assert section_rows(b) == {1: 0.99, 3: 0.97}
    assert section_rows(b, 0.0) == {1: 0.99, 3: 0.97, 5: 0.3}
    b.cells = [["Fiscal year", "", ""]] + cells
    b.header = 2
    assert section_rows(b) == {2: 0.99, 4: 0.97}


def test_a_row_that_titles_a_section_starts_its_own_row_group():
    cells = [["Item", "2009", "2008"], ["Stores", "", ""], ["Sales", "12", "10"], ["Online", "", ""], ["Sales", "9", "8"]]
    b = Block("table", cells=cells, header=1, marks=[("stores", 0.99), ("online", 0.98)])
    out = page_html([(1, [b])], "Scan")
    assert '</thead><tbody><tr><th scope="rowgroup">Stores</th><td></td><td></td></tr>' in out
    assert '</tbody><tbody><tr><th scope="rowgroup">Online</th><td></td><td></td></tr>' in out and out.count("<tbody>") == 2
    b.marks = [("stores", 0.5), ("online", 0.98)]
    out = page_html([(1, [b])], "Scan")
    assert 'scope="rowgroup">Stores' not in out and out.count("<tbody>") == 2


def test_section_marks_stay_with_a_table_that_goes_on_after_the_page_break():
    columns = [(100, 280), (300, 480)]
    first = Block("table", box=(100, 900, 900, 1500), cells=[["Item", "Cost"], ["Stores", ""], ["Paper", "12"]], columns=columns, header=1,
                  marks=[("stores", 0.99)])
    second = Block("table", box=(100, 100, 900, 200), cells=[["Online", ""], ["Pens", "8"]], columns=columns, marks=[("online", 0.97)])
    whole = longer(first, first, second)[-1]
    assert whole.cells == [["Item", "Cost"], ["Stores", ""], ["Paper", "12"], ["Online", ""], ["Pens", "8"]]
    assert section_rows(whole) == {1: 0.99, 3: 0.97}
