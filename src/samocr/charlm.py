from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np

MASK = (1 << 64) - 1
PRIME = 1099511628211
LM_WEIGHT = 0.3
CHAR_BONUS = 1.0
BEAM_WIDTH = 8
PRIOR = 6.0
NEG_INF = -math.inf
COUNT_STEPS = 14


def fnv_hash(s: str) -> int:
    h = 0
    for c in s:
        h = (h * PRIME + ord(c) + 1) & MASK
    return h


def load_counts(path: str | Path) -> CharNgram:
    """The letter counts of a file: the same object for all recognizers of a process."""
    return _loaded(str(path), Path(path).stat().st_mtime_ns)


@lru_cache(maxsize=2)
def _loaded(path: str, _changed: int) -> CharNgram:
    return CharNgram(path)


class CharNgram:
    def __init__(self, path: str | Path):
        data = np.load(path)
        self.total = int(data["n"])
        self.tables = {k: (data[f"h{k}"], data[f"c{k}"]) for k in range(1, 12) if f"h{k}" in data}
        self.order = max(self.tables)
        self.log_prob = lru_cache(400_000)(self._log_prob)
        self.count = lru_cache(1_000_000)(self._count)

    def _count(self, s: str) -> int:
        hashes, counts = self.tables[len(s)]
        h = hashes.dtype.type(fnv_hash(s) & np.iinfo(hashes.dtype).max)
        i = int(np.searchsorted(hashes, h))
        if i == len(hashes) or hashes[i] != h:
            return 0
        return round(math.exp(counts[i] / COUNT_STEPS)) if counts.dtype == np.uint8 else int(counts[i])

    def _log_prob(self, context: str, char: str) -> float:
        p = (self.count(char) + 0.5) / (self.total + 5000)
        for k in range(1, self.order):
            seen = self.count(context[-k:]) if len(context) >= k else 0
            if not seen:
                break
            p = (self.count(context[-k:] + char) + PRIOR * p) / (seen + PRIOR)
        return math.log(p)


def logaddexp(a: float, b: float) -> float:
    if a < b:
        a, b = b, a
    return a if b == NEG_INF else a + math.log1p(math.exp(b - a))


def beam_search(ids: np.ndarray, logps: np.ndarray, alphabet: str, lm: CharNgram) -> str:
    beams: dict[str, tuple[float, float, float]] = {"": (0.0, NEG_INF, 0.0)}
    for step_ids, step_logps in zip(ids.tolist(), logps.tolist()):
        if step_ids[0] == 0 and step_logps[0] > -0.0005:
            beams = {t: (logaddexp(pb, pnb) + step_logps[0], NEG_INF, s) for t, (pb, pnb, s) in beams.items()}
            continue
        nxt: dict[str, tuple[float, float, float]] = {}
        options = [(i, p, alphabet[i - 1] if i else "") for i, p in zip(step_ids, step_logps) if i == 0 or p >= -7]
        for prefix, (pb, pnb, score) in beams.items():
            total = logaddexp(pb, pnb)
            for i, p, char in options:
                if i == 0:
                    old = nxt.get(prefix, (NEG_INF, NEG_INF, score))
                    nxt[prefix] = (logaddexp(old[0], total + p), old[1], score)
                    continue
                extend = total + p
                if prefix and prefix[-1] == char:
                    old = nxt.get(prefix, (NEG_INF, NEG_INF, score))
                    nxt[prefix] = (old[0], logaddexp(old[1], pnb + p), score)
                    extend = pb + p
                if extend > NEG_INF:
                    longer = prefix + char
                    old = nxt.get(longer)
                    if old is None:
                        context = (" " + prefix)[1 - lm.order:]
                        old = (NEG_INF, NEG_INF, score + LM_WEIGHT * lm.log_prob(context, char) + CHAR_BONUS)
                    nxt[longer] = (old[0], logaddexp(old[1], extend), old[2])
        ranked = sorted(nxt.items(), key=lambda item: -(logaddexp(item[1][0], item[1][1]) + item[1][2]))
        beams = dict(ranked[:BEAM_WIDTH])
    return max(beams.items(), key=lambda item: logaddexp(item[1][0], item[1][1]) + item[1][2])[0]


def align(text: str, logp: np.ndarray, alphabet: str) -> np.ndarray:
    steps = len(logp)
    labels = [0]
    for c in text:
        labels += [alphabet.index(c) + 1, 0]
    m = len(labels)
    best = np.full(m, -np.inf)
    best[0] = logp[0, 0]
    if m > 1:
        best[1] = logp[0, labels[1]]
    back = np.zeros((steps, m), np.int8)
    skip = np.zeros(m, bool)
    skip[3::2] = [labels[j] != labels[j - 2] for j in range(3, m, 2)]
    rows = logp[:, labels]
    for t in range(1, steps):
        shift1 = np.concatenate([[-np.inf], best[:-1]])
        shift2 = np.where(skip, np.concatenate([[-np.inf, -np.inf], best[:-2]])[:m], -np.inf)
        options = np.stack([best, shift1, shift2])
        back[t] = options.argmax(0)
        best = options.max(0) + rows[t]
    j = m - 1 if m == 1 or best[m - 1] >= best[m - 2] else m - 2
    first: dict[int, int] = {}
    for t in range(steps - 1, -1, -1):
        if j % 2:
            first[j // 2] = t
        j -= int(back[t, j])
    return np.array([first.get(k, 0) for k in range(len(text))], int)
