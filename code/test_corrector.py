"""
Tests for corrector.py (SYNTHETIC data only).

Run from the project root:   python -m pytest test_corrector.py -v
"""
import json

import cv2
import numpy as np
import pytest

from p1_scan_pipeline.corrector import (
    BaselineCorrection, BaselineSet, CorrectionError, baselines_path_for, detect_markers,
    erase_into_page, load_baselines_for_image, load_clean_grayscale, marked_path_for,
    original_copy_path, suspect_rows, undo_last_erase, validate_item)
from p1_scan_pipeline.ink_baselines import analyse_ink
from p1_scan_pipeline.page_pipeline import PagePipeline

from test_ink_route import blank, draw_word, make_page

SLOPE = -0.02


def failing_page():
    """3 rows; in the MIDDLE row every letter has a tail, so tails dominate the bottoms."""
    page = blank(900, 1500)
    for r, base_y in enumerate((150, 450, 750)):
        for k in range(6):
            x0 = 60 + k * 230
            tails = tuple(range(5)) if r == 1 else ()
            draw_word(page, x0, base_y + SLOPE * (x0 - 60), n_letters=5, tail_on=tails, slope=SLOPE)
    return page


def true_line_middle_row():
    """Two points on the true baseline of the middle row (y = 450 + slope * (x - 60))."""
    return (100.0, 450 + SLOPE * 40), (1400.0, 450 + SLOPE * 1340)


def save_page(tmp_path, ink, name="page6.png"):
    path = tmp_path / name
    cv2.imwrite(str(path), 255 - ink)              # dark ink on white paper
    return path


# ── validation / file ────────────────────────────────────────────────────────

def test_validate_rejects_bad_baselines():
    size = (1500, 900)
    for p1, p2 in [((500, 100), (100, 100)),        # wrong way round
                   ((100, 100), (200, 100)),        # too short
                   ((100, 100), (1400, 600)),       # far too steep
                   ((-5, 100), (1400, 100)),        # outside the image
                   ((100, float("nan")), (1400, 100))]:
        with pytest.raises(CorrectionError):
            validate_item(BaselineCorrection(p1, p2), size)
    validate_item(BaselineCorrection((100, 100), (1400, 90)), size)        # fine


def test_baseline_file_roundtrip_and_empty_set_deletes_the_file(tmp_path):
    path = tmp_path / "baselines" / "page6.json"
    s = BaselineSet(image_size=(1500, 900))
    s.add(BaselineCorrection((100.0, 450.0), (1400.0, 424.0), "tails"))
    assert s.save(path) == path
    loaded = BaselineSet.load(path)
    assert loaded.items == s.items and loaded.image_size == (1500, 900)
    s.undo()
    assert s.save(path) is None and not path.exists()        # no baselines -> no file


def test_bad_baseline_files_are_errors_not_silence(tmp_path):
    p = tmp_path / "b.json"
    p.write_text("{not json", encoding="utf-8")
    with pytest.raises(CorrectionError):
        BaselineSet.load(p)
    p.write_text(json.dumps({"version": 99, "baselines": []}), encoding="utf-8")
    with pytest.raises(CorrectionError):
        BaselineSet.load(p)
    p.write_text(json.dumps({"version": 1, "image_size_px": [1500, 900],
                             "baselines": [{"p1": [100, 100]}]}), encoding="utf-8")
    with pytest.raises(CorrectionError):
        BaselineSet.load(p)


def test_image_size_mismatch_is_refused():
    s = BaselineSet([BaselineCorrection((100.0, 100.0), (1400.0, 100.0))], image_size=(1500, 900))
    s.check_image_size(1500, 900)
    with pytest.raises(CorrectionError):
        s.check_image_size(1600, 900)


# ── matching a hand-drawn line to its row ────────────────────────────────────

def analysis_of_failing_page():
    return analyse_ink(failing_page(), px_per_mm=10.0, min_x_span_mm=20.0)


def test_failing_row_is_detected_as_suspect():
    a = analysis_of_failing_page()
    assert len(a.rows) == 3
    # the middle row's automatic baseline sits on the tail ends, ~3 mm too low
    true_y = 450 + SLOPE * (a.rows[1].x_ref - 60)
    assert a.rows[1].baseline_y - true_y == pytest.approx(31, abs=3)
    suspects = suspect_rows(a.rows, 10.0, 750.0)
    assert list(suspects) == [1] and "straight line" in suspects[1][0]


def test_hand_drawn_line_replaces_the_bad_row_only():
    a = analysis_of_failing_page()
    p1, p2 = true_line_middle_row()
    s = BaselineSet(image_size=(1500, 900))
    s.add(BaselineCorrection(p1, p2))
    rows, report = s.apply_baselines(a.rows, a.rows_of_words, 10.0)

    assert report[0]["status"] == "applied" and "row 1" in report[0]["detail"]
    assert rows[1].fit_method == "manual" and rows[1].slope == pytest.approx(SLOPE, abs=1e-4)
    assert rows[1].y_at(700) == pytest.approx(450 + SLOPE * 640, abs=0.5)
    assert rows[0] is a.rows[0] and rows[2] is a.rows[2]                 # others untouched
    assert suspect_rows(rows, 10.0, 750.0) == {}                         # now trusted


def test_later_line_for_the_same_row_supersedes_the_earlier_one():
    a = analysis_of_failing_page()
    (x1, y1), (x2, y2) = true_line_middle_row()
    s = BaselineSet(image_size=(1500, 900))
    s.add(BaselineCorrection((x1, y1 + 30), (x2, y2 + 30)))             # a first, sloppy try
    s.add(BaselineCorrection((x1, y1), (x2, y2)))
    rows, report = s.apply_baselines(a.rows, a.rows_of_words, 10.0)
    assert [r["status"] for r in report] == ["superseded", "applied"]
    assert rows[1].y_at(700) == pytest.approx(450 + SLOPE * 640, abs=0.5)


def test_line_far_from_every_row_is_reported_unmatched():
    a = analysis_of_failing_page()
    s = BaselineSet(image_size=(1500, 900))
    s.add(BaselineCorrection((100.0, 300.0), (1400.0, 300.0)))          # halfway between rows 0 and 1
    rows, report = s.apply_baselines(a.rows, a.rows_of_words, 10.0)
    assert report[0]["status"] == "unmatched" and "no row within" in report[0]["detail"]
    assert all(r.fit_method != "manual" for r in rows)


# ── whole pipeline: baselines folder is checked first ────────────────────────

def test_pipeline_without_baselines_flags_the_bad_row(tmp_path):
    page = save_page(tmp_path, failing_page())
    res = PagePipeline().process_with_wordlist(str(page), dpi=254.0)
    assert list(res.suspects) == [1]
    assert all(any("suspect" in why for why in r.flag_reasons)
               for r in res.records if r.row_index == 1)
    assert not any(any("suspect" in why for why in r.flag_reasons)
                   for r in res.records if r.row_index != 1)


def test_pipeline_uses_the_baselines_file_when_it_exists(tmp_path):
    page = save_page(tmp_path, failing_page())
    p1, p2 = true_line_middle_row()
    s = BaselineSet(image_size=(1500, 900))
    s.add(BaselineCorrection(p1, p2))
    s.save(baselines_path_for(page))
    assert load_baselines_for_image(page) is not None

    before = cv2.imread(str(page), cv2.IMREAD_GRAYSCALE).copy()
    res = PagePipeline().process_with_wordlist(str(page), dpi=254.0)
    assert np.array_equal(before, cv2.imread(str(page), cv2.IMREAD_GRAYSCALE))   # page untouched

    assert res.rows[1].fit_method == "manual" and res.suspects == {}
    assert res.corrections[0]["status"] == "applied"
    middle = [r for r in res.records if r.row_index == 1]
    assert not any("suspect" in why for r in middle for why in r.flag_reasons)
    assert all(r.measure.descent_mm == pytest.approx(3.1, abs=0.5) for r in middle)   # 30 px tails

    # ...and with use_baselines=False the algorithm runs on its own again
    auto = PagePipeline().process_with_wordlist(str(page), dpi=254.0, use_baselines=False)
    assert auto.rows[1].fit_method != "manual" and list(auto.suspects) == [1]


def test_pipeline_refuses_baselines_made_for_another_image_size(tmp_path):
    page = save_page(tmp_path, failing_page())
    s = BaselineSet(image_size=(1600, 900))
    s.add(BaselineCorrection((100.0, 450.0), (1400.0, 424.0)))
    with pytest.raises(CorrectionError):
        PagePipeline().process(str(page), dpi=254.0, baselines=s)


def test_marked_path_lives_in_the_baselines_folder(tmp_path):
    page = tmp_path / "page6.png"
    assert marked_path_for(page).parent == baselines_path_for(page).parent
    assert marked_path_for(page).name == "page6.marked.png"


# ── painting out a word ──────────────────────────────────────────────────────

STRAY = (240, 110, 22, 30)            # x, y, w, h: in the empty gap between word 0 and word 1 of row 0
BOX = (230, 100, 42, 50)              # a box around it


def page_with_stray_and_printed_line(tmp_path):
    ink = make_page()
    x, y, w, h = STRAY
    ink[y:y + h, x:x + w] = 255                                # a stray mark
    img = 255 - ink
    img[120:122, :][img[120:122, :] == 255] = 235             # a light-grey printed line through it
    path = tmp_path / "page6.png"
    cv2.imwrite(str(path), img)
    return path


def test_erase_paints_out_ink_keeps_printed_line_and_keeps_the_original(tmp_path):
    path = page_with_stray_and_printed_line(tmp_path)
    before = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    report = erase_into_page(path, [BOX])

    after = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    x, y, w, h = STRAY
    assert report[0]["status"] == "applied"
    assert before[y + 15, x + 10] == 0 and after[y:y + h, x:x + w].min() >= 230       # painted out
    changed = np.argwhere(before != after)
    assert changed[:, 0].min() >= 100 and changed[:, 0].max() < 150                    # only inside the box
    assert changed[:, 1].min() >= 230 and changed[:, 1].max() < 272
    assert np.array_equal(before[120:122, 231:238], after[120:122, 231:238])           # printed line intact
    assert after[120, 233] == 235
    assert np.array_equal(cv2.imread(str(original_copy_path(path)), cv2.IMREAD_GRAYSCALE), before)


def test_erase_never_overwrites_the_original_and_reports_no_effect_second_time(tmp_path):
    path = page_with_stray_and_printed_line(tmp_path)
    original = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    erase_into_page(path, [BOX])
    second = erase_into_page(path, [BOX])
    assert second[0]["status"] == "no effect"
    assert np.array_equal(cv2.imread(str(original_copy_path(path)), cv2.IMREAD_GRAYSCALE), original)


def test_undo_restores_the_page_exactly(tmp_path):
    path = page_with_stray_and_printed_line(tmp_path)
    original = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    erase_into_page(path, [BOX])
    erase_into_page(path, [(40, 120, 100, 60)])                # a second box, over real ink
    assert undo_last_erase(path) == [40, 120, 100, 60]
    mid = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    assert mid[110:140, 240:262].min() >= 230                  # the first box is still painted
    assert undo_last_erase(path) == list(BOX)
    assert np.array_equal(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), original)
    assert undo_last_erase(path) is None


def test_erase_removes_a_stray_word_from_what_the_pipeline_finds(tmp_path):
    path = page_with_stray_and_printed_line(tmp_path)
    assert len(PagePipeline().process(str(path), dpi=254.0).records) == 19
    erase_into_page(path, [BOX])
    assert len(PagePipeline().process(str(path), dpi=254.0).records) == 18


def test_erase_refuses_jpeg_and_bad_boxes(tmp_path):
    jpg = tmp_path / "p.jpg"
    cv2.imwrite(str(jpg), np.full((100, 100), 255, np.uint8))
    with pytest.raises(CorrectionError):
        erase_into_page(jpg, [(0, 0, 10, 10)])
    png = tmp_path / "p.png"
    cv2.imwrite(str(png), np.full((100, 100), 255, np.uint8))
    with pytest.raises(CorrectionError):
        erase_into_page(png, [(500, 500, 10, 10)])
    with pytest.raises(FileNotFoundError):
        erase_into_page(tmp_path / "missing.png", [(0, 0, 10, 10)])


def test_erase_works_on_a_colour_page(tmp_path):
    ink = make_page()
    x, y, w, h = STRAY
    ink[y:y + h, x:x + w] = 255
    bgr = cv2.cvtColor(255 - ink, cv2.COLOR_GRAY2BGR)
    path = tmp_path / "c.png"
    cv2.imwrite(str(path), bgr)
    erase_into_page(path, [BOX])
    after = cv2.imread(str(path), cv2.IMREAD_COLOR)
    assert after.shape == bgr.shape and after[y:y + h, x:x + w].min() >= 250


# ── digital markers (blue exclusion boxes, red/green dots) ──────────────────

def test_blue_exclusion_box_drops_mistake_word_in_pipeline(tmp_path):
    ink = make_page()
    x, y, w, h = STRAY
    ink[y:y + h, x:x + w] = 255                                # a mistake blob between words
    bgr = cv2.cvtColor(255 - ink, cv2.COLOR_GRAY2BGR)
    # Draw a hollow blue rectangle around the mistake + a red start dot + a green end dot
    cv2.rectangle(bgr, (x - 8, y - 8), (x + w + 8, y + h + 8), (246, 134, 79), thickness=2)
    cv2.circle(bgr, (50, 50), 3, (37, 64, 234), -1)            # red dot
    cv2.circle(bgr, (80, 50), 3, (40, 210, 40), -1)            # green dot
    path = tmp_path / "marked.png"
    cv2.imwrite(str(path), bgr)

    grey, markers = load_clean_grayscale(path)
    assert markers is not None
    assert markers.exclusion_mask[y + h // 2, x + w // 2]      # interior filled
    assert len(markers.start_points) == 1
    assert len(markers.end_points) == 1
    assert grey[y:y + h, x:x + w].min() == 255                 # mistake word blanked
    assert len(PagePipeline().process(str(path), dpi=254.0).records) == 18
