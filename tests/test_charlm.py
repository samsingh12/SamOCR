import math

import numpy as np

from samocr.charlm import COUNT_STEPS, CharNgram, align, beam_search, fnv_hash, logaddexp


def make_counts(path, text, order=3):
    tables = {}
    for k in range(1, order + 1):
        grams = {}
        for i in range(len(text) - k + 1):
            g = text[i:i + k]
            grams[fnv_hash(g)] = grams.get(fnv_hash(g), 0) + 1
        keys = np.array(sorted(grams), np.uint64)
        tables[f"h{k}"] = keys
        tables[f"c{k}"] = np.array([grams[int(h)] for h in keys], np.int64)
    np.savez(path, n=len(text), **tables)


def test_counts_and_probabilities(tmp_path):
    make_counts(tmp_path / "c.npz", "the cat the hat the mat " * 20)
    lm = CharNgram(tmp_path / "c.npz")
    assert lm.count("the") == 60
    assert lm.count("xyz") == 0
    assert lm.log_prob("th", "e") > lm.log_prob("th", "q")


def test_short_hashes_with_counts_on_a_log_scale(tmp_path):
    make_counts(tmp_path / "c.npz", "the cat the hat the mat " * 20)
    data, tables = np.load(tmp_path / "c.npz"), {}
    for k in (1, 2, 3):
        order = np.argsort((data[f"h{k}"] & np.uint64(0xFFFFFFFF)).astype(np.uint32))
        tables[f"h{k}"] = (data[f"h{k}"] & np.uint64(0xFFFFFFFF)).astype(np.uint32)[order]
        tables[f"c{k}"] = np.round(np.log(data[f"c{k}"][order]) * COUNT_STEPS).astype(np.uint8)
    np.savez(tmp_path / "short.npz", n=int(data["n"]), **tables)
    lm = CharNgram(tmp_path / "short.npz")
    assert abs(lm.count("the") - 60) <= 2 and lm.count("xyz") == 0
    assert lm.log_prob("th", "e") > lm.log_prob("th", "q")


def test_logaddexp():
    assert abs(logaddexp(math.log(0.25), math.log(0.25)) - math.log(0.5)) < 1e-12
    assert logaddexp(-math.inf, -1.0) == -1.0


def test_beam_search_prefers_common_spellings(tmp_path):
    make_counts(tmp_path / "c.npz", "the cat the hat the mat " * 20)
    lm = CharNgram(tmp_path / "c.npz")
    alphabet = "aehtcq "
    a = {c: i + 1 for i, c in enumerate(alphabet)}
    ids = np.array([[a["t"], a["c"], 0], [a["h"], 0, a["q"]], [a["q"], a["e"], 0]])
    logps = np.log(np.array([[0.9, 0.05, 0.05], [0.9, 0.05, 0.05], [0.5, 0.45, 0.05]]))
    assert beam_search(ids, logps, alphabet, lm) == "the"


def test_align_finds_the_first_step_of_each_character():
    alphabet = "ab"
    logp = np.log(np.array([
        [0.1, 0.8, 0.1],
        [0.1, 0.8, 0.1],
        [0.8, 0.1, 0.1],
        [0.1, 0.1, 0.8],
    ]))
    assert list(align("ab", logp, alphabet)) == [0, 3]


def test_align_keeps_a_blank_between_doubled_letters():
    alphabet = "ab"
    logp = np.log(np.array([
        [0.1, 0.8, 0.1],
        [0.8, 0.1, 0.1],
        [0.1, 0.8, 0.1],
        [0.1, 0.1, 0.8],
        [0.1, 0.1, 0.8],
    ]))
    assert list(align("aab", logp, alphabet)) == [0, 2, 3]
