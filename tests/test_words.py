import numpy as np
import pytest

from samocr import pipeline as P
from samocr.words import Glyphs, ink_columns, letter_map, spans


def glyphs() -> Glyphs:
    ink = np.zeros(80, bool)
    ink[5:26] = True
    ink[45:66] = True
    return Glyphs("ab cd", np.array([10.0, 20, 30, 50, 60]), np.array([0.9, 0.7, 0.99, 0.8, 0.6]), ink, 2.0)


def test_each_word_reaches_from_its_first_to_its_last_ink():
    assert spans(glyphs(), "ab cd") == [(0, 2, 10.0, 52.0, pytest.approx(0.8)), (3, 5, 90.0, 132.0, pytest.approx(0.7))]


def test_a_letter_read_late_does_not_pull_its_word_into_the_next():
    late = glyphs()
    late.centers = np.array([10.0, 47, 30, 50, 60])
    assert [s[2:4] for s in spans(late, "ab cd")] == [(10.0, 52.0), (90.0, 132.0)]


def test_a_sign_whose_ink_touches_the_next_word_stays_before_it():
    ink = np.zeros(80, bool)
    ink[5:66] = True
    sign, number = spans(Glyphs("$ (43", np.array([10.0, 20, 30, 45, 60]), np.full(5, 0.9), ink), "$ (43")
    assert sign[2:4] == (5.0, 20.0) and number[2:4] == (20.0, 66.0)


def test_a_tick_sign_added_after_reading_has_no_place_of_its_own():
    out = spans(glyphs(), "\u2610 ab cd")
    assert out[0] == (0, 1, None, None, None)
    assert out[1][:4] == (2, 4, 10.0, 52.0)
    assert letter_map("ab", "\u2610 ab") == [None, None, 0, 1]


def test_ink_is_looked_for_between_the_lines_above_and_below():
    image = np.zeros((40, 30), np.float32)
    image[15:25, 10:20] = 1.0
    image[0:5, 0:30] = 1.0
    columns = ink_columns(image)
    assert columns[10:20].all() and not columns[:10].any() and not columns[20:].any()


def test_points_of_a_sloping_line_image_land_on_its_corners():
    box, slope = (100.0, 100.0, 300.0, 120.0), 0.1
    margin = P.MARGIN * 20
    corners = P.corners(box, slope)
    assert P.along(box, slope, margin, 0) == pytest.approx(corners[0], abs=0.01)
    assert P.along(box, slope, margin + 200 * np.hypot(1, slope), 1) == pytest.approx(corners[2], abs=0.01)
    assert P.along(box, 0.0, 10, 0.5) == (105, 110.0)


def _extents_reference(glyphs, groups, step):
    """extents as it was up to 0.1.12 (one pass over every word for each ink run): the faster search must give the same boxes."""
    from samocr.words import REACH, ink_runs
    centers = [glyphs.centers[g] for g in groups]
    lo, hi = [float(c.min()) for c in centers], [float(c.max()) for c in centers]
    got = [[np.inf, -np.inf] for _ in groups]

    def take(j, a, b):
        got[j][0], got[j][1] = min(got[j][0], a), max(got[j][1], b)

    for s, e in ink_runs(glyphs.ink):
        inside = {j: int(((c >= s) & (c < e)).sum()) for j, c in enumerate(centers)}
        inside = {j: n for j, n in inside.items() if n}
        if sum(n >= 2 for n in inside.values()) >= 2:
            js = sorted(inside)
            cuts = [s] + [(hi[a] + lo[b]) / 2 for a, b in zip(js, js[1:])] + [e]
            for j, a, b in zip(js, cuts, cuts[1:]):
                take(j, a, b)
        elif inside:
            mid = (s + e) / 2
            take(max(inside, key=lambda j: (inside[j], -float(np.abs(centers[j] - mid).min()))), s, e)
        elif groups:
            gap = [max(lo[j] - e, s - hi[j], 0.0) for j in range(len(groups))]
            j = int(np.argmin(gap))
            if gap[j] <= REACH * step:
                take(j, s, e)
    out = [(a, b) if a < b else (max(0.0, lo[j] - step / 2), hi[j] + step / 2) for j, (a, b) in enumerate(got)]
    for j in range(len(out) - 1):
        (a, b), (c, d) = out[j], out[j + 1]
        if b > c:
            cut = (hi[j] + lo[j + 1]) / 2
            out[j], out[j + 1] = (c if c <= lo[j] else a, cut), (cut, b if b >= hi[j + 1] else d)
    return out


def test_extents_same_as_before_on_random_lines():
    from samocr.words import Glyphs, extents
    rng = np.random.default_rng(7)
    for _ in range(400):
        n = int(rng.integers(1, 40))
        text = "".join(rng.choice(list("ab c"), n))
        centers = np.sort(rng.uniform(0, 600, n)).round(int(rng.integers(0, 2)))
        ink = rng.random(640) < rng.uniform(0.05, 0.9)
        g = Glyphs(text, centers, rng.random(n), ink)
        letters = [k for k, ch in enumerate(text) if not ch.isspace()]
        cut = sorted(rng.choice(len(letters) + 1, int(rng.integers(0, max(1, len(letters)))), replace=False).tolist()) if letters else []
        groups = [letters[a:b] for a, b in zip([0] + cut, cut + [len(letters)]) if letters[a:b]]
        step = float(rng.uniform(5, 20))
        assert extents(g, groups, step) == _extents_reference(g, groups, step)
