import json

import numpy as np
import pytest
import torch
from PIL import Image

from samocr import OCR
from samocr import models as M
from samocr.cli import parse_pages
from samocr.detector import LineDetector
from samocr.recognizer import LineRecognizer


@pytest.fixture
def model_folder(tmp_path):
    torch.manual_seed(0)
    detector = LineDetector(width=16, depth=1)
    torch.save({"config": detector.config, "state_dict": detector.state_dict()}, tmp_path / "detector.pt")
    recognizer = LineRecognizer(num_classes=3, dim=32, depth=1, heads=2, dropout=0.0)
    torch.save({"config": recognizer.config, "state_dict": recognizer.state_dict(), "alphabet": "abc"}, tmp_path / "recognizer.pt")
    return tmp_path


def test_ocr_reads_an_image_file(model_folder, tmp_path):
    page = np.full((200, 300), 255, np.uint8)
    page[50:70, 20:280] = 0
    Image.fromarray(page).save(tmp_path / "page.png", dpi=(144, 144))
    pages = OCR(model_folder).read_file(tmp_path / "page.png")
    assert len(pages) == 1
    for line in pages[0]:
        assert set(line.to_dict()) == {"text", "box", "confidence", "row"}


def test_parse_pages():
    assert parse_pages("1,3-5") == [1, 3, 4, 5]
    assert parse_pages(None) is None


def test_model_files_are_checked_after_download(tmp_path, monkeypatch):
    source = tmp_path / "release"
    source.mkdir()
    for name in M.FILES:
        (source / name).write_bytes(name.encode())
    sums = {name: M.sha256(source / name) for name in M.FILES}
    monkeypatch.setenv("SAMOCR_MODEL_URL", source.as_uri())
    monkeypatch.setenv("SAMOCR_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("SAMOCR_MODELS", raising=False)
    monkeypatch.setattr(M, "manifest", lambda: sums)
    monkeypatch.setattr(M, "__file__", str(tmp_path / "pkg" / "models.py"))
    folder = M.model_dir()
    assert all((folder / n).read_bytes() == n.encode() for n in M.FILES)
    (source / "words.npz").write_bytes(b"changed")
    (folder / "words.npz").unlink()
    with pytest.raises(RuntimeError):
        M.model_dir()
    json.dumps(sums)
