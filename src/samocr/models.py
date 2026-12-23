from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

MODEL_VERSION = "models-v3"
REPOSITORY = "samsingh12/SamOCR"
FILES = ("detector.pt", "recognizer.pt", "char_counts.npz", "words.npz")


def manifest() -> dict[str, str]:
    path = Path(__file__).with_name("models.json")
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def cache_dir() -> Path:
    base = os.environ.get("SAMOCR_CACHE") or os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "samocr" / MODEL_VERSION


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(name: str, target: Path, expected: str | None) -> None:
    url = os.environ.get("SAMOCR_MODEL_URL", f"https://github.com/{REPOSITORY}/releases/download/{MODEL_VERSION}").rstrip("/")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        with urllib.request.urlopen(f"{url}/{name}") as response:
            shutil.copyfileobj(response, tmp)
    got = sha256(Path(tmp.name))
    if expected and got != expected:
        os.unlink(tmp.name)
        raise RuntimeError(f"{name}: checksum mismatch (expected {expected}, got {got})")
    os.replace(tmp.name, target)


def reuse(name: str, target: Path, expected: str | None) -> bool:
    if not expected:
        return False
    stem = name.split("_")[0].split(".")[0]
    for other in sorted(target.parent.parent.glob(f"*/{stem}*")):
        if other.parent != target.parent and sha256(other) == expected:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(other, target)
            return True
    return False


def fetch(name: str) -> Path:
    """The cached copy of a model file that only some uses need, downloaded the first time it is asked for."""
    path, expected = cache_dir() / name, manifest().get(name)
    if not path.exists() or (expected and sha256(path) != expected):
        reuse(name, path, expected) or download(name, path, expected)
    return path


def model_dir() -> Path:
    """Return a folder holding the model files, downloading any that are missing."""
    local = os.environ.get("SAMOCR_MODELS")
    if local:
        return Path(local)
    bundled = Path(__file__).with_name("models")
    if all((bundled / f).exists() for f in FILES):
        return bundled
    folder, sums = cache_dir(), manifest()
    for name in FILES:
        path = folder / name
        if not path.exists() or (sums.get(name) and sha256(path) != sums[name]):
            reuse(name, path, sums.get(name)) or download(name, path, sums.get(name))
    return folder
