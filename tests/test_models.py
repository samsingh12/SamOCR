import pytest

from samocr import models


def test_a_failed_download_leaves_nothing_behind(tmp_path, monkeypatch):
    monkeypatch.setenv("SAMOCR_MODEL_URL", (tmp_path / "missing").as_uri())
    with pytest.raises(OSError):
        models.download("roles.pt", tmp_path / "cache" / "roles.pt", None)
    assert list((tmp_path / "cache").iterdir()) == []


def test_a_download_is_checked_against_its_checksum(tmp_path, monkeypatch):
    source = tmp_path / "release"
    source.mkdir()
    (source / "roles.pt").write_bytes(b"weights")
    monkeypatch.setenv("SAMOCR_MODEL_URL", source.as_uri())
    with pytest.raises(RuntimeError):
        models.download("roles.pt", tmp_path / "cache" / "roles.pt", "0" * 64)
    assert list((tmp_path / "cache").iterdir()) == []
    models.download("roles.pt", tmp_path / "cache" / "roles.pt", models.sha256(source / "roles.pt"))
    assert (tmp_path / "cache" / "roles.pt").read_bytes() == b"weights"
