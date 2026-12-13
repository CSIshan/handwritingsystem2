"""
Tests for baseline_estimator.py (active ink-only route, synthetic data).

Run from handwriting_work/code/:   uv run pytest test_baseline_estimator.py -v
"""
import numpy as np
import pytest

from p1_scan_pipeline.component_extractor import Component
from p1_scan_pipeline.baseline_estimator import (
    Word,
    draw_baseline_overlay,
    fit_row_baseline,
    word_extent,
)


def make_component(mask, x, y):
    h, w = mask.shape
    return Component(mask=mask, bbox=(0, 0, w, h), origin_offset=(x, y),
                     area=int(np.sum(mask > 0)))


# ── word_extent ──────────────────────────────────────────────────────────────

def test_word_extent_single_component():
    w = Word([make_component(np.full((10, 5), 255, np.uint8), 40, 100)])
    e = word_extent(w)
    assert (e.top, e.bottom) == (100, 109)
    assert e.middle == 104.5


def test_word_extent_spans_all_components():
    w = Word([
        make_component(np.full((10, 5), 255, np.uint8), 0, 100),
        make_component(np.full((4, 5), 255, np.uint8), 10, 90),
        make_component(np.full((6, 5), 255, np.uint8), 20, 120),
    ])
    e = word_extent(w)
    assert (e.top, e.bottom) == (90, 125)


def test_word_extent_empty_word_raises():
    with pytest.raises(ValueError):
        word_extent(Word([]))


# ── fit_row_baseline ─────────────────────────────────────────────────────────

def test_fit_row_baseline_recovers_slope_and_separates_tails():
    # 12 baseline bottoms on y = 300 - 0.02*(x - 400), plus 3 deep tail bottoms
    pts = [(x, 300.0 - 0.02 * (x - 400.0)) for x in range(100, 700, 50)]
    tails = [(200.0, 340.0), (400.0, 338.0), (600.0, 336.0)]
    r = fit_row_baseline(pts + tails, [], row_index=0, n_words=5, min_x_span_px=100.0)
    assert r.fit_method == "sloped"
    assert not r.low_confidence
    assert r.slope == pytest.approx(-0.02, abs=1e-3)
    assert r.y_at(400.0) == pytest.approx(300.0, abs=1.0)
    assert len(r.lower_points) == 3


def test_fit_row_baseline_empty_returns_none():
    r = fit_row_baseline([], [], row_index=2, n_words=0)
    assert r.baseline_y is None and r.low_confidence and r.y_at(100) is None


def test_fit_row_baseline_rejects_absurd_slope():
    pts = [(float(x), 100.0 + 0.5 * x) for x in range(0, 400, 40)]
    r = fit_row_baseline(pts, [], row_index=0, n_words=3, max_slope=0.05)
    assert r.slope == 0.0 and r.low_confidence and "steep" in r.fit_method


# ── draw_baseline_overlay ────────────────────────────────────────────────────

def test_overlay_draws_on_a_copy():
    page = np.full((600, 800), 255, dtype=np.uint8)
    pts = [(float(x), 300.0) for x in range(50, 750, 60)]
    r = fit_row_baseline(pts, [], row_index=0, n_words=4)
    before = page.copy()
    out = draw_baseline_overlay(page, [r])
    assert np.array_equal(page, before)
    assert out.shape == (600, 800, 3)
    assert tuple(out[300, 700]) == (0, 200, 0)


def test_overlay_low_confidence_is_orange():
    page = np.full((600, 800), 255, dtype=np.uint8)
    r = fit_row_baseline([(50.0, 300.0), (100.0, 300.0)], [], row_index=0, n_words=1, min_points=8)
    assert r.low_confidence
    out = draw_baseline_overlay(page, [r])
    assert tuple(out[300, 700]) == (0, 140, 255)


def test_overlay_draws_a_tilted_line():
    page = np.full((600, 800), 255, dtype=np.uint8)
    pts = [(float(x), 300.0 + 0.04 * (x - 400.0)) for x in range(100, 750, 60)]
    r = fit_row_baseline(pts, [], row_index=0, n_words=5)
    assert r.fit_method == "sloped"
    out = draw_baseline_overlay(page, [r])
    green = np.all(out == (0, 200, 0), axis=2)
    assert green[288:293, 150].any()       # line height at x=150 is 290
    assert green[308:313, 650].any()       # line height at x=650 is 310
    assert not green[288:293, 650].any()
