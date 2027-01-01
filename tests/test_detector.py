import numpy as np
import torch

from samocr.detector import LineDetector, components, detect, lines_from_maps, score_maps, tilt_from_maps


def test_components_join_diagonal_neighbours():
    mask = np.zeros((6, 8), bool)
    mask[1, 1:3] = True
    mask[2, 3] = True
    mask[4, 5:8] = True
    found = sorted(c[:5] for c in components(mask))
    assert found == [(1, 1, 3, 2, 3), (5, 4, 7, 4, 3)]


def test_lines_from_maps_gives_one_box_per_band():
    scores = np.zeros((20, 40), np.float32)
    scores[4:6, 5:30] = 1.0
    scores[12:14, 5:20] = 1.0
    heights = np.full_like(scores, np.log(5.0))
    lines = lines_from_maps(scores, heights)
    boxes = [box for box, _ in lines]
    assert all(slope == 0 for _, slope in lines)
    assert len(boxes) == 2
    assert boxes[0][1] < boxes[1][1]
    assert abs((boxes[0][3] - boxes[0][1]) - 20.0) < 1e-4


def test_small_regions_need_a_sure_score():
    scores = np.zeros((10, 30), np.float32)
    scores[2, 3:5] = 0.95
    scores[2, 10:12] = 0.55
    scores[6, 20] = 1.0
    heights = np.full_like(scores, np.log(5.0))
    boxes = [box for box, _ in lines_from_maps(scores, heights)]
    assert len(boxes) == 1
    assert boxes[0][0] < 4 * 3 < boxes[0][2]


def test_small_regions_level_with_a_line_are_kept():
    scores = np.zeros((40, 90), np.float32)
    for y in (10, 14, 18):
        scores[y, 30] = 0.95
        scores[y, 40:52] = 1.0
    scores[25, 30] = 0.95
    heights = np.full_like(scores, np.log(4.0))
    boxes = [box for box, _ in lines_from_maps(scores, heights)]
    assert sum(box[0] < 125 for box in boxes) == 3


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
    for (x0, y0, x1, y1), _ in detect(model, page, 2.0):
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


def test_a_sloping_band_gives_one_line_with_its_slope():
    scores, heights = np.zeros((60, 100), np.float32), np.full((60, 100), np.log(5.0), np.float32)
    for x in range(10, 90):
        y = round(40 - 0.25 * (x - 10))
        scores[y:y + 2, x] = 1
    ((x0, y0, x1, y1), slope), = lines_from_maps(scores, heights)
    assert abs(slope + 0.25) < 0.02
    assert abs(y1 - y0 - 20) < 0.1
    assert abs((y0 + y1) / 2 - 4 * (41 - 0.25 * 39.5)) < 3
    assert x0 < 41 and x1 > 359


def test_boxes_keep_their_place_when_the_page_is_not_resized():
    model = LineDetector()
    page = np.full((640, 480), 255, np.uint8)
    for scale in (2.0, 2.03):
        assert score_maps(model, page, scale)[2] == 1.0


def test_tilt_needs_enough_line_evidence():
    scores = np.zeros((200, 400), np.float32)

    def band(x0: int, x1: int, y: int) -> None:
        for x in range(x0, x1):
            top = round(y + 0.1 * (x - x0))
            scores[top:top + 2, x] = 1

    band(20, 120, 30)
    assert tilt_from_maps(scores) == 0.0
    for y in (60, 90, 120):
        band(20, 380, y)
    assert abs(tilt_from_maps(scores) - np.degrees(np.arctan(0.1))) < 0.5


def test_small_regions_among_other_patches_are_dropped():
    scores = np.zeros((40, 30), np.float32)
    scores[5, 3:5] = 0.95
    for y in (10, 13, 16, 19):
        scores[y, 20:22] = 0.95
    heights = np.full_like(scores, np.log(5.0))
    boxes = [box for box, _ in lines_from_maps(scores, heights)]
    assert len(boxes) == 1
    assert boxes[0][0] < 4 * 3 < boxes[0][2]


def test_text_height_ignores_a_textured_picture_patch():
    """A patch as tall as it is wide (a pile of round crackers) must not set the page's text height (12-30 fault)."""
    from samocr import detector as D
    scores = np.zeros((120, 120), np.float32)
    heights = np.zeros_like(scores)
    scores[100:102, 10:110] = 1.0
    heights[100:102, 10:110] = np.log(15.0)
    scores[5:85, 5:85] = 1.0
    heights[5:85, 5:85] = np.log(300.0)
    assert abs(D.text_height(scores, heights, shaped=True) - 15.0 * D.STRIDE) < 1e-3
    assert D.text_height(scores, heights) > 100 * D.STRIDE
