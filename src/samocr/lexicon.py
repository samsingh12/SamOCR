from __future__ import annotations

import math
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

FREQ_WEIGHT = 0.6
UNSEEN = 0.02
MAX_CANDIDATES = 400
CACHE_SIZE = 50_000
PUNCTUATION = ".,;:!?\"'()"
COMMON_LEAST = 12
COMMON_STEPS = 20
LANGUAGE_LEAD = 1.5
WORD = re.compile(r"[^\W\d_]+")


def fold(c: str) -> int:
    s = c.lower()
    return ord(s) if len(s) == 1 else ord(c)


def unpack(words: np.ndarray) -> list[str]:
    return (words.tobytes().decode("utf-8") if words.dtype == np.uint8 else str(words)).split("\n")


def load_lexicon(path: str | Path) -> Lexicon:
    """The word lists of a file: the same object for all recognizers of a process."""
    return _loaded(str(path), Path(path).stat().st_mtime_ns)


@lru_cache(maxsize=2)
def _loaded(path: str, _changed: int) -> Lexicon:
    return Lexicon(path)


class Lexicon:
    def __init__(self, path: str | Path, language: str = "en"):
        self.path, self.others = Path(path), {}
        data, tail = np.load(path), "" if language == "en" else f"_{language}"
        words, freqs = unpack(data[f"words{tail}"]), data[f"uses{tail}"]
        self.languages = str(data["languages"]).split() if "languages" in data else []
        if self.languages and language == "en":
            self.common = {word: i for i, word in enumerate(unpack(data["common"]))}
            self.common_uses = data["common_uses"].astype(np.float32) / COMMON_STEPS
        self.freq = dict(zip(words, freqs.tolist()))
        lengths = np.array([len(w) for w in words])
        self.by_length = {}
        for n in range(2, 24):
            idx = np.flatnonzero(lengths == n)
            if not len(idx):
                continue
            same = [words[j] for j in idx]
            codes = np.frombuffer("".join(same).encode("utf-32-le", "surrogatepass"), "<i4").astype(np.int32).reshape(len(idx), n)
            letters, place = np.unique(codes, return_inverse=True)
            folded = np.array([fold(chr(c)) for c in letters], np.int32)[place].reshape(codes.shape)
            slots = np.arange(len(idx))[:, None] * 32 + folded % 32
            hist = np.bincount(slots.ravel(), minlength=32 * len(idx)).reshape(-1, 32).astype(np.int8)
            self.by_length[n] = (same, codes, folded, hist, np.log(freqs[idx]))
        self.cache: dict[tuple[str, int], list[tuple[str, float, float]]] = {}

    def language(self, texts: list[str]) -> str:
        if not self.languages:
            return "en"
        rows = [self.common[w] for w in WORD.findall(" ".join(texts).lower()) if w in self.common]
        if len(rows) < COMMON_LEAST:
            return "en"
        score = self.common_uses[rows].mean(0)
        best = int(score.argmax())
        return self.languages[best] if score[best] > score[0] + LANGUAGE_LEAD else "en"

    def of(self, language: str) -> Lexicon:
        if language == "en":
            return self
        if language not in self.others:
            self.others[language] = Lexicon(self.path, language)
        return self.others[language]

    def near(self, word: str, max_edits: int) -> list[tuple[str, float, float]]:
        key = (word, max_edits)
        found = self.cache.get(key)
        if found is None:
            found = sorted(self.candidates(word, max_edits), key=lambda c: 4 * c[2] - c[1])[:MAX_CANDIDATES]
            if len(self.cache) >= CACHE_SIZE:
                self.cache.clear()
            self.cache[key] = found
        return found

    def candidates(self, word: str, max_edits: int) -> list[tuple[str, float, float]]:
        codes = [ord(c) for c in word]
        folded = np.array([fold(c) for c in word])
        hist = np.bincount(folded % 32, minlength=32).astype(np.int8)
        found = []
        for n in range(max(2, len(word) - max_edits), len(word) + max_edits + 1):
            if n not in self.by_length:
                continue
            words, all_codes, all_folded, all_hist, log_freq = self.by_length[n]
            diff = all_hist - hist
            idx = np.flatnonzero(np.maximum(np.maximum(diff, 0).sum(1), np.maximum(-diff, 0).sum(1)) <= max_edits)
            if not len(idx):
                continue
            cand_codes, cand_folded = all_codes[idx], all_folded[idx]
            prev = [np.full(len(idx), j, np.float32) for j in range(n + 1)]
            for r in range(len(codes)):
                cur = [prev[0] + 1]
                for j in range(n):
                    sub = np.where(cand_codes[:, j] == codes[r], 0, np.where(cand_folded[:, j] == folded[r], 0.5, 1))
                    cur.append(np.minimum(np.minimum(prev[j + 1], cur[j]) + 1, prev[j] + sub))
                prev = cur
            found += [(words[idx[j]], float(log_freq[idx[j]]), float(prev[-1][j])) for j in np.flatnonzero(prev[-1] <= max_edits)]
        return found

    def correct(self, text: str, logp: torch.Tensor, alphabet: str, positions: np.ndarray | None = None) -> str:
        local = positions is not None and len(positions) == len(text)
        best_steps = logp.argmax(-1).numpy() if local else None
        tokens, out, current, start = text.split(" "), text.split(" "), None, 0
        for i, token in enumerate(tokens):
            offset, start = start, start + len(token) + 1
            word = token.strip(PUNCTUATION)
            if len(word) < 3 or not all(c.isalpha() or c in "'-" for c in word):
                continue
            offset += token.find(word)
            near = [c for c in self.near(word, 1 if len(word) < 5 else 2 if len(word) < 8 else 3) if c[0] != word]
            if not near:
                continue
            if local:
                lo, hi = word_steps(positions, best_steps, text, offset, len(word), len(logp), alphabet)
                scores = ctc_scores(logp[lo:hi], [word] + [c for c, _, _ in near], alphabet)
                base = scores.get(word, -math.inf)
                options = {c: (c, f) for c, f, _ in near}
            else:
                options = {" ".join([*tokens[:i], token.replace(word, c, 1), *tokens[i + 1:]]): (c, f) for c, f, _ in near}
                if current is None:
                    current = ctc_scores(logp, [text], alphabet).get(text, -math.inf)
                scores, base = ctc_scores(logp, list(options), alphabet), current
            best = max(((s - base + FREQ_WEIGHT * options[t][1], options[t][0]) for t, s in scores.items() if t in options), default=(-math.inf, ""))
            if best[0] > FREQ_WEIGHT * math.log(self.freq.get(word, 0) + UNSEEN):
                out[i] = token.replace(word, best[1], 1)
        return " ".join(out)


def word_steps(positions: np.ndarray, best: np.ndarray, text: str, offset: int, length: int, steps: int, alphabet: str) -> tuple[int, int]:
    lo = 0
    if offset:
        lo, previous = int(positions[offset - 1]) + 1, alphabet.index(text[offset - 1]) + 1
        while lo < positions[offset] and best[lo] == previous:
            lo += 1
    end = offset + length
    return lo, int(positions[end]) if end < len(text) else steps


def ctc_scores(logp: torch.Tensor, texts: list[str], alphabet: str) -> dict[str, float]:
    index = {c: i + 1 for i, c in enumerate(alphabet)}
    valid = [t for t in texts if t and all(c in index for c in t)]
    if not valid:
        return {}
    steps = len(logp)
    loss = F.ctc_loss(
        logp[:, None].expand(steps, len(valid), logp.shape[1]),
        torch.tensor([index[c] for t in valid for c in t]),
        torch.full((len(valid),), steps),
        torch.tensor([len(t) for t in valid]),
        blank=0,
        reduction="none",
    )
    return {t: -float(v) for t, v in zip(valid, loss)}
