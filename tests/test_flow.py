from samocr.flow import frames, page_order

HIGH = 20


def column(x0, x1, tops, words="some words of running text"):
    return [((x0, y, x1, y + HIGH), words) for y in tops]


def read(parts, units=(), width=1000):
    boxes, texts = zip(*parts)
    return [i for row in page_order(list(boxes), list(texts), list(units), width) for i in row]


def test_two_columns_under_a_title():
    parts = [((100, 0, 900, HIGH), "a title over both")] + column(100, 480, range(60, 300, 30)) + column(500, 880, range(75, 315, 30))
    assert read(parts) == list(range(len(parts)))


def test_narrow_columns_side_by_side():
    parts = column(50, 200, range(0, 120, 30)) + column(300, 450, range(0, 120, 30)) + column(550, 700, range(0, 120, 30))
    assert read(parts) == list(range(12))


def test_labels_and_values_stay_in_rows():
    parts = [((50, y, 120, y + HIGH), "Name") for y in range(0, 120, 30)] + [((300, y, 340, y + HIGH), "12") for y in range(0, 120, 30)]
    assert read(parts) == [0, 4, 1, 5, 2, 6, 3, 7]


def test_a_frame_beside_text_is_read_in_one_piece():
    text = column(50, 600, range(0, 300, 30)) + [((50, 300, 640, 320), "last words of this text")]
    box = column(650, 800, range(10, 250, 27), "in a box")
    parts = text + box
    assert read(parts, [(620, 0, 830, 270)]) == list(range(len(parts)))


def test_frame_needs_four_sides():
    across, down = [(0, 0, 200), (100, 0, 200)], [(0, 0, 100), (200, 0, 100)]
    assert frames(across, down, 10, 1e6) == [(0, 0, 200, 100)]
    assert frames(across[:1], down, 10, 1e6) == []
    assert frames(across, down + [(100, 0, 100)], 10, 1e6) == []
