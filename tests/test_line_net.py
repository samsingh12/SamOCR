import numpy as np
import torch

import samocr.html as layout
from samocr.line_net import LOOKS, PAIRS, REACH, LineNet, inputs, load, tell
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
    def told(nets, lines, shares, measured, height, width):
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
