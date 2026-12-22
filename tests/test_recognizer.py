import numpy as np
import torch

from samocr.recognizer import MARGIN, LineRecognizer, Recognizer, greedy_decode, to_batch, width_batches


def test_greedy_decode_merges_repeats_and_drops_blanks():
    best = np.array([0, 1, 1, 0, 1, 2, 2, 0])
    prob = np.linspace(0.5, 1.0, len(best))
    text, conf, positions = greedy_decode(best, prob, "ab")
    assert text == "aab"
    assert list(positions) == [1, 4, 5]
    assert abs(conf - prob[[1, 4, 5]].mean()) < 1e-9


def test_to_batch_scales_to_the_model_height_and_inverts_dark_lines():
    light = np.full((20, 100), 255, np.uint8)
    light[8:12, 10:90] = 0
    dark = 255 - light
    x, widths = to_batch([light, dark])
    assert x.shape[2] == 40 and x.shape[3] % 16 == 0
    assert torch.allclose(x[0], x[1], atol=1e-6)
    assert widths.tolist() == [200, 200]


def test_recognizer_reads_with_a_saved_model(tmp_path):
    torch.manual_seed(0)
    model = LineRecognizer(num_classes=3, dim=32, depth=1, heads=2, dropout=0.0)
    path = tmp_path / "recognizer.pt"
    torch.save({"config": model.config, "state_dict": model.state_dict(), "alphabet": "abc"}, path)
    reader = Recognizer(path)
    lines = [np.full((30, 120), 255, np.uint8), np.full((30, 60), 255, np.uint8)]
    out = reader.recognize(lines)
    assert len(out) == 2
    assert all(isinstance(t, str) and 0.0 <= c <= 1.0 for t, c in out)
    assert all(set(t) <= set("abc") for t, _ in out)


def test_width_batches_keep_similar_widths_together():
    batches = width_batches([400, 100, 110, 130, 390, 105, 102], 3)
    assert batches == [[1, 6, 5], [2, 3], [4, 0]]


def test_the_longest_line_is_followed_by_white():
    batch, widths = to_batch([np.zeros((40, 100), np.uint8) + np.arange(100, dtype=np.uint8), np.full((40, 64), 200, np.uint8)])
    assert batch.shape[3] >= int(widths.max()) + MARGIN
    assert float(batch[..., int(widths.max()):].abs().max()) == 0
