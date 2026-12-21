import numpy as np
import torch

from samocr.detector import LineDetector, components, detect, lines_from_maps


def test_components_join_diagonal_neighbours():
    mask = np.zeros((6, 8), bool)
    mask[1, 1:3] = True
    mask[2, 3] = True
    mask[4, 5:8] = True
    found = sorted(components(mask))
    assert found == [(1, 1, 3, 2, 3), (5, 4, 7, 4, 3)]


def test_lines_from_maps_gives_one_box_per_band():
    scores = np.zeros((20, 40), np.float32)
    scores[4:6, 5:30] = 1.0
    scores[12:14, 5:20] = 1.0
    heights = np.full_like(scores, np.log(5.0))
    boxes = lines_from_maps(scores, heights)
    assert len(boxes) == 2
    assert boxes[0][1] < boxes[1][1]
    assert abs((boxes[0][3] - boxes[0][1]) - 20.0) < 1e-4


def test_detector_output_is_a_quarter_of_the_input():
    model = LineDetector(width=16, depth=1).eval()
    with torch.no_grad():
        out = model(torch.zeros(1, 1, 64, 96))
    assert out.shape == (1, 2, 16, 24)


def test_detect_returns_boxes_inside_the_page(tmp_path):
    torch.manual_seed(0)
    model = LineDetector(width=16, depth=1).eval()
    page = np.full((120, 200), 255, np.uint8)
    page[40:52, 20:180] = 0
    for x0, y0, x1, y1 in detect(model, page, 2.0):
        assert 0 <= x0 <= x1 <= 200 and 0 <= y0 <= y1


def test_checkpoint_round_trip_in_half_precision(tmp_path):
    model = LineDetector(width=16, depth=1).eval()
    path = tmp_path / "detector.pt"
    state = {k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}
    torch.save({"config": model.config, "state_dict": state}, path)
    loaded = LineDetector.from_file(path)
    x = torch.rand(1, 1, 64, 64)
    with torch.no_grad():
        assert torch.allclose(model(x), loaded(x), atol=0.05)
