from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

FREQ_WEIGHT = 0.6
UNSEEN = 0.02
MAX_CANDIDATES = 400
PUNCTUATION = ".,;:!?\"'()"


def fold(c: str) -> int:
    s = c.lower()
    return ord(s) if len(s) == 1 else ord(c)


class Lexicon:
    """A word list with frequencies, searched by edit distance (a change of case costs half an edit)."""

    def __init__(self, path: str | Path):
        data = np.load(path)
        words, freqs = str(data["words"]).split("\n"), data["uses"]
        self.freq = dict(zip(words, freqs.tolist()))
        lengths = np.array([len(w) for w in words])
        self.by_length = {}
        for n in range(2, 24):
            idx = np.flatnonzero(lengths == n)
            if not len(idx):
                continue
            codes = np.array([[ord(c) for c in words[j]] for j in idx], np.int32)
            folded = np.array([[fold(c) for c in words[j]] for j in idx], np.int32)
            hist = np.stack([(folded % 32 == v).sum(1) for v in range(32)], 1).astype(np.int8)
            self.by_length[n] = ([words[j] for j in idx], codes, folded, hist, np.log(freqs[idx]))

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

    def correct(self, text: str, logp: torch.Tensor, alphabet: str) -> str:
        """Replace uncertain words of three letters or more by likelier dictionary words."""
        tokens, out, current = text.split(" "), text.split(" "), None
        for i, token in enumerate(tokens):
            word = token.strip(PUNCTUATION)
            if len(word) < 3 or not all(c.isalpha() or c in "'-" for c in word):
                continue
            max_edits = 1 if len(word) < 5 else 2 if len(word) < 8 else 3
            near = sorted(self.candidates(word, max_edits), key=lambda c: 4 * c[2] - c[1])[:MAX_CANDIDATES]
            options = {" ".join([*tokens[:i], token.replace(word, c, 1), *tokens[i + 1:]]): (c, f) for c, f, _ in near if c != word}
            if not options:
                continue
            if current is None:
                current = ctc_scores(logp, [text], alphabet).get(text, -math.inf)
            scores = ctc_scores(logp, list(options), alphabet)
            best = max(((s - current + FREQ_WEIGHT * options[t][1], options[t][0]) for t, s in scores.items()), default=(-math.inf, ""))
            if best[0] > FREQ_WEIGHT * math.log(self.freq.get(word, 0) + UNSEEN):
                out[i] = token.replace(word, best[1], 1)
        return " ".join(out)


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
