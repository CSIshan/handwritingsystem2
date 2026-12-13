"""
Tests for word_finder.py, turning_points.py, fit_row_baseline and
ink_baselines.py  (SYNTHETIC data only -- real validation is the overlay script).

Run from the project root:   python -m pytest test_ink_route.py -v
"""
import cv2
import numpy as np
import pytest

from p1_scan_pipeline.baseline_estimator import fit_row_baseline, word_extent
from p1_scan_pipeline.word_finder import find_words, group_words_into_rows
from p1_scan_pipeline.turning_points import outline_extrema
from p1_scan_pipeline.ink_baselines import estimate_baselines_from_ink


# ── helpers ──────────────────────────────────────────────────────────────────

def blank(h=400, w=800):
    return np.zeros((h, w), dtype=np.uint8)


def block(page, x, y, w, h):
    page[y:y + h, x:x + w] = 255


def draw_word(page, x0, base_y, n_letters=4, tail_on=(), slope=0.0, thickness=3):
    """
    A word of V-shaped letters (like u/n joined up) whose bottoms touch the
    baseline  y = base_y + slope * (x - x0). Letters in tail_on also get a
    straight tail hanging 30 px below the baseline.
    """
    def base(x):
        return base_y + slope * (x - x0)

    pts = []
    for i in range(n_letters):
        xi = x0 + i * 30
        pts += [(xi, base(xi) - 25), (xi + 12, base(xi + 12)), (xi + 24, base(xi + 24) - 25)]
    cv2.polylines(page, [np.array(pts, dtype=np.int32).reshape(-1, 1, 2)], False, 255, thickness)
    for i in tail_on:
        xt = x0 + i * 30 + 12
        cv2.line(page, (xt, int(base(xt))), (xt, int(base(xt)) + 30), 255, thickness)


# ── find_words ───────────────────────────────────────────────────────────────

def test_find_words_splits_on_wide_gap_and_joins_on_narrow_gap():
    page = blank()
    block(page, 50, 100, 40, 30)
    block(page, 130, 100, 40, 30)          # 40 px gap  -> separate words
    block(page, 175, 100, 40, 30)          # 5 px gap   -> same word as previous
    words, dropped = find_words(page, smear_w_px=20, smear_h_px=10)
    assert len(words) == 2 and dropped == 0


def test_find_words_joins_a_dot_to_its_stem_with_vertical_smear():
    page = blank()
    block(page, 100, 100, 6, 40)           # stem
    block(page, 100, 85, 6, 5)             # dot, 10 px above
    assert len(find_words(page, 10, 25)[0]) == 1
    assert len(find_words(page, 10, 3)[0]) == 2


def test_find_words_keeps_rows_separate():
    page = blank()
    block(page, 50, 50, 100, 20)
    block(page, 50, 200, 100, 20)
    assert len(find_words(page, 30, 20)[0]) == 2


def test_find_words_extent_is_tight_to_the_ink_not_the_smear():
    page = blank()
    block(page, 100, 100, 40, 30)          # rows 100..129
    words, _ = find_words(page, smear_w_px=20, smear_h_px=20)
    e = word_extent(words[0])
    assert (e.top, e.bottom) == (100, 129)


def test_find_words_counts_dropped_specks():
    page = blank()
    block(page, 50, 50, 40, 30)
    block(page, 300, 300, 2, 2)            # 4 ink pixels
    words, dropped = find_words(page, 10, 10, min_ink_px=15)
    assert len(words) == 1 and dropped == 1


def test_find_words_drops_scan_edge_border_shadow():
    page = blank(400, 800)
    block(page, 50, 50, 40, 30)            # real word well inside page
    block(page, 0, 398, 800, 2)            # 2px dark scanner border on bottom edge
    words, dropped = find_words(page, 10, 10, min_ink_px=15)
    assert len(words) == 1 and dropped == 1


def test_find_words_drops_a_paper_thin_strip():
    page = blank()
    block(page, 50, 50, 40, 30)            # a real word
    block(page, 100, 390, 600, 6)          # wide but only 6 px tall (scan border)
    words, dropped = find_words(page, 10, 10, min_ink_px=15, min_height_px=12)
    assert len(words) == 1 and dropped == 1


def test_find_words_rejects_bad_input():
    with pytest.raises(ValueError):
        find_words(np.zeros((10, 10, 3), np.uint8), 5, 5)
    with pytest.raises(ValueError):
        find_words(np.zeros((10, 10), np.float32), 5, 5)


# ── group_words_into_rows ────────────────────────────────────────────────────

def test_group_words_into_rows_splits_by_gap_and_sorts_left_to_right():
    page = blank(600, 800)
    block(page, 400, 100, 40, 30)          # row A, right word first on purpose
    block(page, 50, 105, 40, 30)           # row A, left word (mid a bit lower)
    block(page, 50, 300, 40, 30)           # row B
    words, _ = find_words(page, 10, 10)
    rows = group_words_into_rows(words, min_row_gap_px=60)
    assert [len(r) for r in rows] == [2, 1]
    lefts = [min(c.origin_offset[0] for c in w.components) for w in rows[0]]
    assert lefts == sorted(lefts)


def test_group_words_into_rows_empty():
    assert group_words_into_rows([], 50) == []


# ── outline_extrema ──────────────────────────────────────────────────────────

def one_word(page):
    words, _ = find_words(page, smear_w_px=20, smear_h_px=10)
    assert len(words) == 1
    return words[0]


def test_extrema_bottoms_and_tops_of_bumpy_stroke():
    page = blank()
    draw_word(page, 50, 200, n_letters=4)              # 4 V-letters
    bottoms = [e for e in outline_extrema(one_word(page)) if e.kind == "bottom"]
    tops = [e for e in outline_extrema(one_word(page)) if e.kind == "top"]
    assert len(bottoms) == 4                           # one per letter
    assert all(abs(e.y - 201) <= 3 for e in bottoms)   # on the baseline (ink bottom)
    assert len(tops) >= 4                              # letter tops (incl. the word's ends)
    assert all(abs(e.y - 175) <= 4 for e in tops)


def test_extrema_ignore_one_pixel_wobble():
    rng = np.random.default_rng(1)
    xs = np.arange(50, 300)
    ys = 200 + rng.integers(-1, 2, size=len(xs))       # flat line, +-1 px wobble
    page = blank()
    pts = np.stack([xs, ys], axis=1).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(page, [pts], False, 255, 3)
    extrema = outline_extrema(one_word(page), smooth_px=5, min_prominence_px=3)
    assert extrema == []


def test_extrema_tail_gives_a_lower_bottom():
    page = blank()
    draw_word(page, 50, 200, n_letters=4, tail_on=(1,))
    bottoms = sorted(e.y for e in outline_extrema(one_word(page)) if e.kind == "bottom")
    assert bottoms[-1] > 225                           # the tail end is far below the line
    assert sum(1 for y in bottoms if abs(y - 201) <= 3) >= 3


def test_extrema_word_end_that_falls_to_a_bottom_is_found():
    page = blank()
    cv2.line(page, (50, 100), (100, 200), 255, 3)      # steep: runs down to the right
    extrema = outline_extrema(one_word(page))
    assert any(e.kind == "bottom" and e.x > 90 for e in extrema)
    assert any(e.kind == "top" and e.x < 60 for e in extrema)


def test_extrema_skeleton_source_agrees_with_mask_source():
    pytest.importorskip("skimage")
    pytest.importorskip("scipy")
    page = blank()
    draw_word(page, 50, 200, n_letters=4)
    word = one_word(page)
    m = sorted(e.y for e in outline_extrema(word, "mask") if e.kind == "bottom")
    s = sorted(e.y for e in outline_extrema(word, "skeleton") if e.kind == "bottom")
    assert len(m) == len(s) == 4
    assert abs(np.median(m) - np.median(s)) <= 3       # differ by about half a pen width


def test_extrema_rejects_bad_source():
    page = blank()
    block(page, 50, 50, 40, 30)
    with pytest.raises(ValueError):
        outline_extrema(one_word(page), source="nonsense")


# ── fit_row_baseline ─────────────────────────────────────────────────────────

def baseline_population(n=40, slope=-0.02, y0=500.0, noise=1.0, seed=0):
    rng = np.random.default_rng(seed)
    xs = np.linspace(100, 1500, n)
    ys = y0 + slope * (xs - 800) + rng.uniform(-noise, noise, n)
    return list(zip(xs.tolist(), ys.tolist()))


def test_fit_row_baseline_finds_tilt_and_separates_tails():
    base = baseline_population()
    tails = [(x, y + 40) for x, y in baseline_population(8, seed=5)]   # 40 px lower
    r = fit_row_baseline(base + tails, [], row_index=0, n_words=9, min_x_span_px=300)
    assert r.fit_method == "sloped"
    assert r.slope == pytest.approx(-0.02, abs=0.003)
    assert r.y_at(800) == pytest.approx(500, abs=2)
    assert r.n_points == 40 and len(r.lower_points) == 8
    assert not r.low_confidence


def test_fit_row_baseline_survives_many_tails():
    base = baseline_population(30)
    tails = [(x, y + 40) for x, y in baseline_population(14, seed=7)]  # ~30% tails
    r = fit_row_baseline(base + tails, [], 0, 9, min_x_span_px=300)
    assert r.slope == pytest.approx(-0.02, abs=0.004)
    assert r.y_at(800) == pytest.approx(500, abs=2)


def test_fit_row_baseline_keeps_tops_for_the_overlay():
    r = fit_row_baseline(baseline_population(), [(10.0, 20.0)], 0, 5)
    assert r.top_points == [(10.0, 20.0)]


def test_fit_row_baseline_no_bottoms():
    r = fit_row_baseline([], [], 2, 3)
    assert r.baseline_y is None and r.low_confidence and r.y_at(10) is None


def test_fit_row_baseline_few_points_is_flat_and_low_confidence():
    r = fit_row_baseline([(0, 100.0), (500, 130.0)], [], 0, 1)
    assert r.slope == 0.0 and r.low_confidence and r.fit_method.startswith("flat")


def test_fit_row_baseline_absurd_slope_is_refused():
    pts = [(x, 100 + 0.5 * x) for x in range(0, 600, 30)]
    r = fit_row_baseline(pts, [], 0, 1, max_slope=0.05)
    assert r.slope == 0.0 and r.low_confidence and "steep" in r.fit_method


# ── whole route on a synthetic tilted page ───────────────────────────────────

def make_page(slope=-0.02, source_rows=(150, 450, 750)):
    page = blank(900, 1500)
    for r, base_y in enumerate(source_rows):
        for k in range(6):
            x0 = 60 + k * 230
            tails = (1,) if (k + r) % 2 == 0 else ()
            draw_word(page, x0, base_y + slope * (x0 - 60), n_letters=5,
                      tail_on=tails, slope=slope)
    return page


@pytest.mark.parametrize("source", ["mask", "skeleton"])
def test_whole_route_recovers_tilted_rows(source):
    if source == "skeleton":
        pytest.importorskip("skimage")
        pytest.importorskip("scipy")
    page = make_page()
    rows, words, dropped = estimate_baselines_from_ink(
        page, px_per_mm=10.0, source=source, min_x_span_mm=60.0,
    )
    assert len(rows) == 3 and len(words) == 18 and dropped == 0
    for r, base_y in zip(rows, (150, 450, 750)):
        assert not r.low_confidence
        assert r.slope == pytest.approx(-0.02, abs=0.004)
        # true baseline (+1 px for half the pen width) at a few places along the row
        for x in (100, 700, 1300):
            true_y = base_y + (-0.02) * (x - 60) + 1
            assert r.y_at(x) == pytest.approx(true_y, abs=4)
        assert len(r.lower_points) >= 1                # the tails were found as a lower group
