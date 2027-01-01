import os
import subprocess
import sys
from pathlib import Path

import samocr


def test_the_help_can_be_written_to_a_file_on_windows():
    """There a file or pipe gets the system's old character set, which has no tick box."""
    env = {**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONPATH": str(Path(samocr.__file__).parents[1])}
    done = subprocess.run([sys.executable, "-m", "samocr", "--help"], capture_output=True, env=env)
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")[-300:]
    assert "\u2611" in done.stdout.decode("utf-8")


def test_each_format_has_its_own_flag(tmp_path, monkeypatch):
    from samocr import cli, formats

    asked = []
    monkeypatch.setattr(cli, "OCR", lambda *a, **k: None)
    monkeypatch.setattr(formats, "convert_files", lambda ocr, files, to, *a: (asked.append(list(to)) or [{kind: "x" for kind in to}]))
    assert cli.main(["scan.png", "--pdf", "--md", "--txt", "--docx", "--xlsx", "--json", "--to", "html", "--out", str(tmp_path)]) == 0
    assert asked == [["html", "pdf", "docx", "xlsx", "md", "json", "txt"]]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["scan.docx", "scan.html", "scan.json", "scan.md", "scan.pdf", "scan.txt", "scan.xlsx"]


def test_lines_json_prints_the_lines(monkeypatch, capsys):
    import json

    from samocr import cli
    from samocr.pipeline import Line

    class Reader:
        def read_file(self, name, dpi, pages):
            return [[Line("Hello", (1, 2, 30, 12), 0.9)]]

    monkeypatch.setattr(cli, "OCR", lambda *a, **k: Reader())
    assert cli.main(["page.png", "--lines-json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out[0]["file"] == "page.png" and out[0]["pages"][0][0]["text"] == "Hello"
