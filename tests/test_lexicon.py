import numpy as np
import torch

from samocr.lexicon import Lexicon, ctc_scores, load_lexicon, word_steps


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


def line_steps(text, alphabet, doubt=None):
    index = {c: i + 1 for i, c in enumerate(alphabet)}
    steps, positions = [], []
    for c in text:
        row = torch.full((len(alphabet) + 1,), 1e-4)
        row[index[c]] = 0.6
        if doubt and c in doubt:
            row[index[doubt[c]]] = 0.39
        positions.append(len(steps))
        steps.append(row / row.sum())
        blank = torch.full((len(alphabet) + 1,), 1e-4)
        blank[0] = 1.0
        steps.append(blank / blank.sum())
    return torch.log(torch.stack(steps)), np.array(positions)


def test_word_steps_lie_between_the_neighbouring_characters():
    alphabet = "abcdefghijklmnopqrstuvwxyz "
    logp, positions = line_steps("my hause is", alphabet)
    best = logp.argmax(-1).numpy()
    assert word_steps(positions, best, "my hause is", 3, 5, len(logp), alphabet) == (5, 16)
    assert word_steps(positions, best, "my hause is", 0, 2, len(logp), alphabet) == (0, 4)
    assert word_steps(positions, best, "my hause is", 9, 2, len(logp), alphabet) == (17, 22)


def test_correct_on_each_word_steps_matches_the_whole_line(tmp_path):
    alphabet = "abcdefghijklmnopqrstuvwxyz "
    make_lexicon(tmp_path / "w.npz", [("house", 5000), ("table", 300), ("the", 9000), ("big", 800)])
    lex = Lexicon(tmp_path / "w.npz")
    text = "the big hause"
    logp, positions = line_steps(text, alphabet, {"a": "o"})
    assert lex.correct(text, logp, alphabet) == "the big house"
    assert lex.correct(text, logp, alphabet, positions) == "the big house"


def make_languages(path):
    def packed(words):
        return np.frombuffer("\n".join(words).encode(), np.uint8)

    common = ["and", "der", "house", "the", "und", "zug"]
    uses = np.array([[200, 40], [30, 190], [90, 10], [220, 50], [10, 200], [0, 80]], np.uint8)
    np.savez(path, words="house\nthe", uses=np.array([5000, 90000]), words_de=packed(["Züge", "Haus"]), uses_de=np.array([700, 4000]),
             languages="en de", common=packed(common), common_uses=uses)


def test_the_language_is_told_from_the_common_words(tmp_path):
    make_languages(tmp_path / "w.npz")
    lex = Lexicon(tmp_path / "w.npz")
    assert lex.language(["Der Zug und der Wagen und der Mann", "und der Tag und der Zug und der"]) == "de"
    assert lex.language(["the house and the garden and the road", "and the house and the river"]) == "en"
    assert lex.language(["Der Zug"]) == "en"
    assert lex.of("en") is lex and lex.of("de") is lex.of("de")
    assert set(lex.of("de").freq) == {"Züge", "Haus"} and [w for w, _, _ in lex.of("de").candidates("Zuge", 1)] == ["Züge"]


def test_a_plain_word_list_knows_one_language(tmp_path):
    make_lexicon(tmp_path / "w.npz", [("house", 5000), ("und", 300)])
    assert Lexicon(tmp_path / "w.npz").language(["und der und der und der und der und der und der und der"]) == "en"


def test_the_letters_of_each_word_are_kept_and_folded(tmp_path):
    make_lexicon(tmp_path / "w.npz", [("Haus", 9), ("İzmi", 4), ("maße", 3), ("zu", 80)])
    words, codes, folded, hist, _ = Lexicon(tmp_path / "w.npz").by_length[4]
    assert words == ["Haus", "İzmi", "maße"] and codes.tolist() == [[ord(c) for c in w] for w in words]
    assert folded.tolist() == [[ord(c) for c in w] for w in ("haus", "İzmi", "maße")]  # a small letter only where it is a single one
    assert all(hist[k].tolist() == [sum(v % 32 == n for v in folded[k]) for n in range(32)] for k in range(3))


def test_the_recognizers_of_a_process_share_the_word_lists(tmp_path):
    make_lexicon(tmp_path / "w.npz", [("house", 500)])
    assert load_lexicon(tmp_path / "w.npz") is load_lexicon(str(tmp_path / "w.npz"))
