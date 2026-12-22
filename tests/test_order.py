from samocr.order import overlap, reading_order, rows


def test_overlap_is_a_share_of_the_shorter_box():
    assert overlap((0, 0, 10, 10), (20, 5, 30, 25)) == 0.5
    assert overlap((0, 0, 10, 10), (20, 12, 30, 20)) < 0


def test_cells_of_a_table_row_stay_together():
    boxes = [(546, 208, 591, 225), (466, 211, 498, 229), (92, 211, 198, 229), (359, 213, 398, 231), (219, 213, 341, 231),
             (49, 214, 68, 233), (549, 231, 591, 249), (205, 239, 268, 258), (45, 240, 72, 260), (92, 241, 138, 259)]
    assert rows(boxes) == [[5, 2, 4, 3, 1, 0], [8, 9, 7, 6]]


def test_stacked_lines_in_one_column_are_separate_rows():
    boxes = [(10, 30, 200, 48), (10, 10, 200, 32)]
    assert rows(boxes) == [[1], [0]]


def test_a_gently_sloping_line_is_one_row():
    boxes = [(400, 243, 440, 267), (300, 258, 340, 282), (200, 270, 240, 294), (450, 239, 490, 261)]
    assert rows(boxes) == [[2, 1, 0, 3]]


def test_no_boxes():
    assert rows([]) == []


def test_two_columns_of_long_lines_are_read_one_after_the_other():
    boxes = [b for y in range(0, 200, 25) for b in [(10, y, 290, y + 18), (330, y + 3, 610, y + 21)]]
    order = [i for row in reading_order(boxes, 620) for i in row]
    assert order == list(range(0, 16, 2)) + list(range(1, 16, 2))


def test_a_table_is_still_read_row_by_row():
    row = [(49, 0, 68, 19), (92, 0, 198, 18), (219, 0, 341, 18), (466, 0, 498, 18), (546, 0, 591, 17)]
    boxes = [(x0, y0 + 30 * r, x1, y1 + 30 * r) for r in range(6) for x0, y0, x1, y1 in row]
    assert reading_order(boxes, 646) == [list(range(5 * r, 5 * r + 5)) for r in range(6)]


def test_slanted_notes_join_the_rows_they_begin_beside():
    slope = -0.25
    printed = [(50, 100 + 20 * k, 180, 114 + 20 * k) for k in range(5)]
    starts = [(190, 147), (190, 167)]
    notes = [(x, y + slope * 150 - 9, x + 300, y + slope * 150 + 9) for x, y in starts]
    order = reading_order(printed + notes, 600, [0.0] * 5 + [slope] * 2)
    assert order == [[0], [1], [2, 5], [3, 6], [4]]


def test_slanted_lines_under_each_other_keep_their_order():
    slope = -0.2
    lines = []
    for k, x in enumerate((100, 300, 100)):
        y = 200 + 30 * k + slope * (x - 100)
        lines.append((x, y + slope * 150 - 10, x + 300, y + slope * 150 + 10))
    assert reading_order(lines, 700, [slope] * 3) == [[0], [1], [2]]


def test_form_answers_are_read_after_their_own_labels():
    labels = [(100, 100, 220, 116), (600, 100, 740, 116)]
    answers = [(110, 120, 300, 146), (610, 120, 760, 146)]
    texts = ["Full Name", "Date of Birth", "Elena Patel", "05/12/1983"]
    assert reading_order(labels + answers, 900, None, texts) == [[0], [2], [1], [3]]


def test_a_table_header_keeps_its_rows():
    header = [(100, 100, 160, 120), (400, 100, 480, 120)]
    rows = [(100, 130 + 30 * r, 200, 160 + 30 * r) for r in range(3)] + [(400, 130 + 30 * r, 460, 160 + 30 * r) for r in range(3)]
    texts = ["Item", "Amount", "Chair", "Desk", "Lamp", "12", "80", "9"]
    assert reading_order(header + rows, 600, None, texts) == [[0, 1], [2, 5], [3, 6], [4, 7]]
