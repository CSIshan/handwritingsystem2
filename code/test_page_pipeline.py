"""
Tests for baseline_frame.py, page_scale.py and page_pipeline.py
(SYNTHETIC data only -- real validation is run_page.py on your scans).

Run from the project root:   python -m pytest test_page_pipeline.py -v
"""
import json

import cv2
import numpy as np
import pytest

from p1_scan_pipeline.baseline_frame import BaselineFrame, FittedCurveMM, measure_word
from p1_scan_pipeline.baseline_estimator import fit_row_baseline
from p1_scan_pipeline.curve_fitter import Curve
from p1_scan_pipeline.ink_baselines import analyse_ink
from p1_scan_pipeline.page_scale import (provisional_scale, row_pitch_px,
                                         scale_from_row_pitch, with_implied_pitch)
from p1_scan_pipeline.page_pipeline import (PagePipeline, WordRecord, assign_labels,
                                            draw_curves_overlay, load_word_list)
from p1_scan_pipeline.word_finder import find_words

from test_ink_route import blank, draw_word, make_page


# ── BaselineFrame ────────────────────────────────────────────────────────────

def test_frame_heights_follow_the_tilted_line():
    f = BaselineFrame(baseline_y=500.0, slope=0.02, x_ref=100.0, px_per_mm=10.0)
    assert f.line_y(100) == pytest.approx(500.0)
    assert f.line_y(600) == pytest.approx(510.0)
    assert f.height_mm(600, 510) == pytest.approx(0.0)     # exactly on the line
    assert f.height_mm(600, 480) == pytest.approx(3.0)     # 30 px above = 3 mm
    assert f.height_mm(600, 540) == pytest.approx(-3.0)    # 30 px below = -3 mm


def test_frame_same_height_on_tilted_and_level_rows():
    level = BaselineFrame(500.0, 0.0, 0.0, 10.0)
    tilted = BaselineFrame(500.0, 0.05, 0.0, 10.0)
    # a point 20 px above each row's own line reads the same height
    assert level.height_mm(400, level.line_y(400) - 20) == pytest.approx(2.0)
    assert tilted.height_mm(400, tilted.line_y(400) - 20) == pytest.approx(2.0)


def test_frame_to_local_mm():
    f = BaselineFrame(500.0, 0.0, 0.0, 10.0)
    x_mm, h_mm = f.to_local_mm(150, 470, x_origin_px=100)
    assert x_mm == pytest.approx(5.0) and h_mm == pytest.approx(3.0)


def test_frame_from_row_rejects_empty_row():
    empty = fit_row_baseline([], [], 0, 0)
    with pytest.raises(ValueError):
        BaselineFrame.from_row(empty, 10.0)


def test_frame_rejects_bad_scale():
    row = fit_row_baseline([(x, 100.0) for x in range(0, 500, 50)], [], 0, 3)
    with pytest.raises(ValueError):
        BaselineFrame.from_row(row, 0.0)


# ── measure_word ─────────────────────────────────────────────────────────────

def test_measure_word_on_a_tilted_row_with_and_without_tail():
    page = blank(500, 1500)
    slope = -0.02
    draw_word(page, 100, 300, n_letters=4, slope=slope)                    # no tail
    draw_word(page, 400, 300 + slope * 300, n_letters=4, tail_on=(1,), slope=slope)
    for k in range(2, 6):                                                   # more words so the row fits
        draw_word(page, 400 + k * 200, 300 + slope * (300 + k * 200), n_letters=4, slope=slope)
    analysis = analyse_ink(page, px_per_mm=10.0, min_x_span_mm=20.0)
    assert len(analysis.rows) == 1
    row = analysis.rows[0]
    frame = BaselineFrame.from_row(row, 10.0)
    plain, tailed = analysis.rows_of_words[0][0], analysis.rows_of_words[0][1]
    mp, mt = measure_word(plain, frame), measure_word(tailed, frame)

    assert mp.width_mm == pytest.approx(11.8, abs=0.3)         # 114 px of letters + the pen's thickness
    assert mp.ascent_mm == pytest.approx(2.6, abs=0.4)         # V is 25 px tall (+ pen)
    assert mp.descent_mm < 0.4                                  # nothing hangs below the line
    assert mt.descent_mm == pytest.approx(3.1, abs=0.5)        # 30 px tail (+ pen)


def test_measure_word_without_ink_raises():
    page = blank()
    page[100:130, 100:140] = 255
    word = find_words(page, 10, 10)[0][0]
    word.components[0].mask[:] = 0
    with pytest.raises(ValueError):
        measure_word(word, BaselineFrame(110.0, 0.0, 0.0, 10.0))


# ── page_scale ───────────────────────────────────────────────────────────────

def test_provisional_scale_from_width_and_from_dpi():
    s = provisional_scale(2100)                     # 2100 px across 210 mm
    assert s.px_per_mm == pytest.approx(10.0) and s.source.startswith("image width")
    d = provisional_scale(2100, dpi=254.0)
    assert d.px_per_mm == pytest.approx(10.0) and d.source == "given dpi"
    with pytest.raises(ValueError):
        provisional_scale(2100, dpi=-1)


def synthetic_rows():
    return analyse_ink(make_page(), px_per_mm=10.0, min_x_span_mm=20.0).rows


def test_row_pitch_is_measured_at_a_fixed_column():
    rows = synthetic_rows()
    assert len(rows) == 3
    assert row_pitch_px(rows, 700) == pytest.approx(300.0, abs=3)


def test_scale_from_row_pitch_and_implied_pitch():
    rows = synthetic_rows()
    s = scale_from_row_pitch(rows, row_pitch_mm=30.0, x_probe=700)
    assert s.source == "row pitch" and s.px_per_mm == pytest.approx(10.0, abs=0.1)
    # a deliberately wrong scale shows up as a wrong implied pitch
    wrong = with_implied_pitch(provisional_scale(2300), rows, 700)    # 10.95 px/mm
    assert wrong.row_pitch_mm == pytest.approx(300 / (2300 / 210), abs=0.5)


def test_scale_from_row_pitch_needs_two_rows():
    one = analyse_ink(make_page(source_rows=(150,)), 10.0, min_x_span_mm=20.0).rows
    assert scale_from_row_pitch(one, 30.0, 700) is None
    with pytest.raises(ValueError):
        scale_from_row_pitch(one, -5.0, 700)


# ── labels ───────────────────────────────────────────────────────────────────

def fake_records(n):
    return [WordRecord(0, i, None, None) for i in range(n)]


def test_labels_assigned_in_order_when_counts_match():
    recs = fake_records(3)
    assign_labels(recs, ["a", "b", "c"])
    assert [r.label for r in recs] == ["a", "b", "c"] and not any(r.flagged for r in recs)


def test_labels_all_or_nothing_on_mismatch():
    recs = fake_records(3)
    assign_labels(recs, ["a", "b"])
    assert all(r.label is None and r.flagged for r in recs)
    assert "mismatch" in recs[0].flag_reasons[0]


def test_labels_missing_word_list_flags_everything():
    recs = fake_records(2)
    assign_labels(recs, None)
    assert all(r.flagged and r.flag_reasons == ["no label provided"] for r in recs)


def test_load_word_list_skips_blanks_and_comments(tmp_path):
    p = tmp_path / "w.txt"
    p.write_text("# page 1\nhello\n\n  world  \n# done\n", encoding="utf-8")
    assert load_word_list(str(p)) == ["hello", "world"]
    with pytest.raises(FileNotFoundError):
        load_word_list(str(tmp_path / "missing.txt"))


# ── whole pipeline on a synthetic page image ─────────────────────────────────

@pytest.fixture
def page_png(tmp_path):
    ink = make_page()                                     # 3 rows x 6 words, tilted
    path = tmp_path / "page_syn.png"
    cv2.imwrite(str(path), 255 - ink)                     # dark ink on white paper
    return path


def test_pipeline_end_to_end_with_labels_and_json(page_png, tmp_path):
    words = [f"w{i}" for i in range(18)]
    result = PagePipeline().process(str(page_png), word_list=words, dpi=254.0)   # 10 px/mm
    assert len(result.rows) == 3 and len(result.records) == 18
    assert result.scale.source == "given dpi" and result.scale.px_per_mm == pytest.approx(10.0)
    assert result.scale.row_pitch_mm == pytest.approx(30.0, abs=0.5)
    assert [r.label for r in result.records] == words
    assert not any(r.flagged for r in result.records)

    # reading order: rows top to bottom, words left to right inside a row
    assert [r.row_index for r in result.records] == [0] * 6 + [1] * 6 + [2] * 6
    for row in range(3):
        xs = [r.measure.x_start_px for r in result.records if r.row_index == row]
        assert xs == sorted(xs)

    path = result.save_json(str(tmp_path / "out"))
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["clean_words"] == 18 and data["flagged_words"] == 0
    assert data["rows"][0]["tilt_deg"] == pytest.approx(-1.15, abs=0.25)   # slope -0.02
    assert data["words"][0]["label"] == "w0" and data["words"][0]["ascent_mm"] > 2


def test_pipeline_flags_all_words_on_label_mismatch(page_png):
    result = PagePipeline().process(str(page_png), word_list=["only", "two"], dpi=254.0)
    assert all(r.flagged and r.label is None for r in result.records)


def test_pipeline_calibrates_scale_from_row_pitch(page_png):
    # rows really are 300 px apart; claim they are 25 mm apart on the paper
    result = PagePipeline().process(str(page_png), row_pitch_mm=25.0)
    assert result.scale.source == "row pitch"
    assert result.scale.px_per_mm == pytest.approx(12.0, abs=0.2)
    assert result.scale.row_pitch_mm == pytest.approx(25.0, abs=0.01)


def test_pipeline_dpi_wins_over_row_pitch(page_png):
    result = PagePipeline().process(str(page_png), dpi=254.0, row_pitch_mm=25.0)
    assert result.scale.source == "given dpi"


def test_pipeline_missing_image_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        PagePipeline().process(str(tmp_path / "nope.png"))


def test_pipeline_wordlist_autodiscovery(page_png):
    page_png.with_suffix(".txt").write_text("\n".join(f"w{i}" for i in range(18)), encoding="utf-8")
    result = PagePipeline().process_with_wordlist(str(page_png), dpi=254.0)
    assert result.records[17].label == "w17"
    page_png.with_suffix(".txt").unlink()
    result = PagePipeline().process_with_wordlist(str(page_png), dpi=254.0)
    assert all(r.flag_reasons == ["no label provided"] for r in result.records)


# ── wired curves + baseline-relative mm ──────────────────────────────────────

def test_frame_curve_to_local_mm_removes_tilt():
    frame = BaselineFrame(baseline_y=500.0, slope=0.02, x_ref=100.0, px_per_mm=10.0)
    # Curve local (y, x) with origin_offset=(ox=200, oy=480):
    #   pt0 -> page (x=200, y=502): line_y(200)=502 -> height=0.0 mm
    #   pt1 -> page (x=250, y=483): line_y(250)=503 -> height=2.0 mm above baseline
    #   pt2 -> page (x=300, y=524): line_y(300)=504 -> height=-2.0 mm below baseline
    curve = Curve(
        dense_points=np.array([[22.0, 0.0], [3.0, 50.0], [44.0, 100.0]]),
        spline_params=None,
        origin_offset=(200, 480),
        degenerate=False,
    )
    pts_mm = frame.curve_to_local_mm(curve, x_origin_px=200.0)
    assert pts_mm.shape == (3, 2)
    np.testing.assert_allclose(pts_mm[:, 0], [0.0, 5.0, 10.0], atol=1e-6)
    np.testing.assert_allclose(pts_mm[:, 1], [0.0, 2.0, -2.0], atol=1e-6)


def test_pipeline_fit_curves_end_to_end(page_png, tmp_path):
    words = [f"w{i}" for i in range(18)]
    result = PagePipeline(fit_curves=True).process(str(page_png), word_list=words, dpi=254.0)
    assert len(result.records) == 18
    for rec in result.records:
        assert len(rec.curves) >= 1
        assert len(rec.curves_mm) == len(rec.curves)
        assert all(isinstance(c, FittedCurveMM) for c in rec.curves_mm)
        # All curve points stay near the word's [0, width_mm] x [-descent, +ascent] box
        all_pts = np.vstack([c.points_mm for c in rec.curves_mm])
        assert all_pts[:, 0].min() >= -0.5
        assert all_pts[:, 0].max() <= rec.measure.width_mm + 0.5
        assert all_pts[:, 1].max() <= rec.measure.ascent_mm + 0.5
        assert all_pts[:, 1].min() >= -(rec.measure.descent_mm + 0.5)

    json_path = result.save_json(str(tmp_path / "out"))
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["words"][0]["n_curves"] == len(result.records[0].curves)
    assert len(data["words"][0]["curves_mm"]) == len(result.records[0].curves_mm)

    grey = cv2.imread(str(page_png), cv2.IMREAD_GRAYSCALE)
    before = grey.copy()
    overlay = draw_curves_overlay(grey, result)
    assert np.array_equal(grey, before)
    assert overlay.shape == (grey.shape[0], grey.shape[1], 3)
