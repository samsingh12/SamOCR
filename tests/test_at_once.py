"""Pages read and laid out in processes of their own come out as one at a time."""
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from samocr import OCR
from samocr import at_once as A
from samocr.detector import LineDetector
from samocr.formats import convert, convert_files
from samocr.html import Page, asked_pages, read_pages
from samocr.page_breaks import mended, of_these
from samocr.recognizer import LineRecognizer
from samocr.seams import look_over
from test_seams import FIRST, SECOND, pages, rows, whole


def as_seen(done):
    return [(p.number, p.width, p.height, p.dpi, p.picture, [(b.kind, b.box, b.text, b.cells) for b in p.blocks], [(line.text, line.box) for line in p.lines]) for p in done]


def small(folder):
    """An OCR with tiny models that never learned anything, and a file of three pages."""
    torch.manual_seed(0)
    detector, recognizer = LineDetector(width=16, depth=1), LineRecognizer(num_classes=3, dim=32, depth=1, heads=2, dropout=0.0)
    torch.save({"config": detector.config, "state_dict": detector.state_dict()}, folder / "detector.pt")
    torch.save({"config": recognizer.config, "state_dict": recognizer.state_dict(), "alphabet": "abc"}, folder / "recognizer.pt")
    frames = []
    for k in range(3):
        page = np.full((200, 300), 255, np.uint8)
        page[40:60, 20 + 10 * k:260] = 0
        frames.append(Image.fromarray(page))
    frames[0].save(folder / "three.tif", save_all=True, append_images=frames[1:], dpi=(144, 144))
    frames[1].save(folder / "one.png", dpi=(144, 144))
    return OCR(folder)


def test_pages_laid_out_at_the_same_time_match_one_at_a_time(tmp_path):
    ocr = small(tmp_path)
    one = read_pages(ocr, tmp_path / "three.tif", keep=np.asarray)
    assert [p.number for p in one] == [1, 2, 3] and one[0].picture is not None
    one, many = ([replace(p, picture=p.picture.shape) for p in read_pages(ocr, tmp_path / "three.tif", cores=c, keep=np.asarray)] for c in (None, 2))
    assert as_seen(many) == as_seen(one)
    assert as_seen(read_pages(ocr, tmp_path / "three.tif", cores=2, keep=lambda image: image.size))[0][4] == (300, 200)  # no process can be given that


def test_files_converted_together_match_one_at_a_time(tmp_path):
    ocr, files = small(tmp_path), [tmp_path / "one.png", tmp_path / "three.tif", tmp_path / "missing.png"]
    together = convert_files(ocr, files, ("html", "txt"), cores=2)
    assert [next(together), next(together)] == [convert(ocr, f, ("html", "txt")) for f in files[:2]]
    with pytest.raises(FileNotFoundError):  # after what stands before it
        next(together)
    with pytest.raises(ValueError):
        next(convert_files(ocr, files, ("html", "odt"), cores=2))


def test_a_document_is_ready_soon_after_its_last_page(monkeypatch):
    begun = []

    def read(job):
        path, number, _ = job
        begun.append((path, number))
        time.sleep(0.01)
        if (path, number) == ("c", 2):
            raise ValueError("a damaged page")
        return Page(number, [], [], 100, 100, 72.0)

    def look(job):
        path, _, upper, lower = job
        begun.append((path, upper.number, lower.number))
        return A.sent(None, [])

    for name, stand_in in (("ProcessPoolExecutor", lambda n, *_: ThreadPoolExecutor(n)), ("page_job", read), ("look_job", look),
                           ("broken", lambda upper, lower: upper.number != 2)):
        monkeypatch.setattr(A, name, stand_in)
    ready = A.documents_at_once(SimpleNamespace(options={}), ["a", "b", "c", "d"], None, [[1, 2, 3, 4], [*range(1, 31)], [1, 2], []], 2)
    assert [p.number for p in next(ready)] == [1, 2, 3, 4] and {("a", 1, 2), ("a", 3, 4)} <= set(begun) and ("b", 20) not in begun
    assert [p.number for p in next(ready)] == [*range(1, 31)] and sum(len(job) == 3 for job in begun if job[0] == "b") == 28
    with pytest.raises(ValueError):  # after the documents before it
        next(ready)


PROGRAM = """
import multiprocessing, sys, time
from concurrent.futures import ProcessPoolExecutor
from samocr.pipeline import with_parent

def beat(path):
    for n in range(600):
        with open(path, "a") as marks:
            marks.write("x")
        time.sleep(0.05)

if __name__ == "__main__":
    with ProcessPoolExecutor(1, multiprocessing.get_context("spawn"), with_parent, (1,)) as pool:
        pool.submit(beat, sys.argv[1]).result()
"""


def test_processes_end_with_the_program_that_started_them(tmp_path):
    (tmp_path / "program.py").write_text(PROGRAM)
    marks = tmp_path / "marks"
    program = subprocess.Popen([sys.executable, str(tmp_path / "program.py"), str(marks)])
    try:
        for _ in range(600):
            if marks.exists() or program.poll() is not None:
                break
            time.sleep(0.1)
        assert marks.exists() and program.poll() is None
    finally:
        program.kill()
        program.wait()
    time.sleep(1)
    seen = marks.stat().st_size
    time.sleep(0.5)
    assert marks.stat().st_size == seen


def test_a_look_made_in_another_process_holds_the_pages_own_blocks():
    upper, lower = pages(rows(FIRST, 700), rows(SECOND, 60))
    over = look_over(upper, lower, whole)
    a, b = (Page(n, side.blocks, side.lines, 800, 1000, 100.0) for n, side in ((1, upper), (2, lower)))
    back = A.taken_back(A.sent(over, A.parts_of(a, b)), A.parts_of(a, b))
    assert back is not over and back.table is not over.table and back.table.cells == over.table.cells
    assert of_these(back, a.blocks, b.blocks) and all(any(line is x for x in a.lines + b.lines) for line in back.table.lines)
    joined = mended([a.blocks, b.blocks], None, [None, back])[0]
    assert [t.cells for t in joined[0] if t.kind == "table"] == [t.cells for t in mended([a.blocks, b.blocks], None, [None, over])[0][0] if t.kind == "table"] and joined[1] == []
    assert A.taken_back(A.sent(None, []), []) is None


def test_only_a_function_with_a_name_goes_to_another_process():
    assert A.portable(None) and A.portable(np.asarray) and not A.portable(lambda image: image)


def test_pages_come_in_the_order_asked_for(tmp_path):
    Image.new("L", (60, 80), 255).save(tmp_path / "a.pdf", save_all=True, append_images=[Image.new("L", (60, 80), 255)] * 2)
    assert asked_pages(tmp_path / "a.pdf", None) == [1, 2, 3] and asked_pages(tmp_path / "a.pdf", [3, 1, 9]) == [3, 1]
