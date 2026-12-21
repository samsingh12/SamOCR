import numpy as np
import torch

from samocr.lexicon import Lexicon, ctc_scores


def make_lexicon(path, words):
    np.savez(path, words="\n".join(w for w, _ in words), uses=np.array([u for _, u in words], np.float64))


def test_candidates_within_edit_distance(tmp_path):
    make_lexicon(tmp_path / "w.npz", [("house", 500), ("mouse", 50), ("horse", 80), ("table", 300)])
    lex = Lexicon(tmp_path / "w.npz")
    found = {w for w, _, d in lex.candidates("hause", 1)}
    assert found == {"house"}
    case = {w: d for w, _, d in lex.candidates("House", 1)}
    assert case["house"] == 0.5


def test_ctc_scores_rank_the_text_the_steps_show():
    alphabet = "ab"
    logp = torch.log(torch.tensor([[0.1, 0.8, 0.1], [0.8, 0.1, 0.1], [0.1, 0.1, 0.8]]))
    s = ctc_scores(logp, ["ab", "ba", "xy"], alphabet)
    assert set(s) == {"ab", "ba"} and s["ab"] > s["ba"]


def test_correct_replaces_a_doubtful_word(tmp_path):
    alphabet = "abcdefghijklmnopqrstuvwxyz "
    make_lexicon(tmp_path / "w.npz", [("house", 5000), ("table", 300)])
    lex = Lexicon(tmp_path / "w.npz")
    index = {c: i + 1 for i, c in enumerate(alphabet)}
    steps = []
    for c in "hause":
        row = torch.full((len(alphabet) + 1,), 1e-4)
        row[index[c]] = 0.6
        if c == "a":
            row[index["o"]] = 0.39
        steps.append(row / row.sum())
        blank = torch.full((len(alphabet) + 1,), 1e-4)
        blank[0] = 1.0
        steps.append(blank / blank.sum())
    logp = torch.log(torch.stack(steps))
    assert lex.correct("hause", logp, alphabet) == "house"
