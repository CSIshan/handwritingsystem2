"""
Page Pipeline (ink-only route)
==============================
One call from a scanned page to measured, labelled, flagged words.

    page image
      -> scale            (page_scale)         pixels per mm
      -> ink mask         (steps.binarize)     your trusted ink detector
      -> rows + words + baselines (ink_baselines.analyse_ink)
      -> [hand-set baselines] (corrector)      only if baselines/<page>.json exists
      -> suspect rows     (corrector)          rows whose baseline looks wrong
      -> measure each word against its row's baseline (baseline_frame)
      -> label from the word list, flag anything doubtful

The page file is never edited here. (Painting a word out of a page is a separate,
deliberate action in corrector.erase_into_page; by the time this runs, the page
file already is the corrected page.)

Nothing is thrown away silently: every word found becomes a WordRecord, and a
word we are unsure about is flagged with the reason instead of removed.
"""
from __future__ import annotations

import dataclasses
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .baseline_estimator import RowBaseline, Word
from .baseline_frame import BaselineFrame, FittedCurveMM, WordMeasure, measure_word
from .component_extractor import ComponentExtractor
from .config import ScanConfig
from .corrector import BaselineSet, baselines_path_for, load_clean_grayscale, suspect_rows
from .curve_fitter import Curve, CurveFitter
from .ink_baselines import analyse_ink
from .page_scale import (ScaleInfo, provisional_scale, scale_from_row_pitch,
                         with_implied_pitch)
from .steps.binarize import binarize

log = logging.getLogger(__name__)


@dataclass(eq=False)
class WordRecord:
    row_index: int
    word_index: int                     # position in the row, left to right
    word: Word                          # the untouched ink (for the curve fitter)
    measure: WordMeasure | None         # None when the row has no baseline
    label: str | None = None
    flagged: bool = False
    flag_reasons: list[str] = field(default_factory=list)
    curves: list[Curve] = field(default_factory=list)            # page-anchored pixel curves
    curves_mm: list[FittedCurveMM] = field(default_factory=list) # baseline-relative (x_mm, y_mm)

    def flag(self, reason: str) -> None:
        self.flagged = True
        self.flag_reasons.append(reason)


@dataclass(eq=False)
class PageResult:
    source_file: str
    scale: ScaleInfo
    rows: list[RowBaseline]
    records: list[WordRecord]
    dropped: int                        # specks / paper-thin strips ignored by the word finder
    image_size: tuple[int, int] = (0, 0)   # (width, height) in pixels
    corrections: list[dict] = field(default_factory=list)         # what each hand-set baseline did
    suspects: dict[int, list[str]] = field(default_factory=dict)  # rows a human should check

    def to_dict(self) -> dict:
        def r(v, n=3):
            return None if v is None else round(float(v), n)

        return {
            "source_file": self.source_file,
            "image_size_px": list(self.image_size),
            "corrections": self.corrections,
            "suspect_rows": {str(k): v for k, v in self.suspects.items()},
            "scale": {
                "px_per_mm": r(self.scale.px_per_mm, 4),
                "dpi": r(self.scale.dpi, 1),
                "source": self.scale.source,
                "row_pitch_mm": r(self.scale.row_pitch_mm, 2),
            },
            "rows": [{
                "row_index": row.row_index,
                "n_words": row.n_words,
                "baseline_y_px": r(row.baseline_y, 1),
                "x_ref_px": r(row.x_ref, 1),
                "slope": r(row.slope, 5),
                "tilt_deg": r(row.angle_deg, 3),
                "n_points": row.n_points,
                "spread_px": r(row.spread_px, 2),
                "fit_method": row.fit_method,
                "low_confidence": row.low_confidence,
            } for row in self.rows],
            "words": [{
                "row_index": rec.row_index,
                "word_index": rec.word_index,
                "label": rec.label,
                "flagged": rec.flagged,
                "flag_reason": " | ".join(rec.flag_reasons) or None,
                "x_start_px": None if rec.measure is None else rec.measure.x_start_px,
                "x_end_px": None if rec.measure is None else rec.measure.x_end_px,
                "width_mm": None if rec.measure is None else r(rec.measure.width_mm, 2),
                "ascent_mm": None if rec.measure is None else r(rec.measure.ascent_mm, 2),
                "descent_mm": None if rec.measure is None else r(rec.measure.descent_mm, 2),
                "n_curves": len(rec.curves),
                **({"curves_mm": [{
                    "component_index": c.component_index,
                    "degenerate": c.degenerate,
                    "points": [[r(pt[0], 3), r(pt[1], 3)] for pt in c.points_mm],
                } for c in rec.curves_mm]} if rec.curves_mm else {}),
            } for rec in self.records],
            "words_dropped_as_specks": self.dropped,
            "clean_words": sum(1 for rec in self.records if not rec.flagged),
            "flagged_words": sum(1 for rec in self.records if rec.flagged),
        }

    def save_json(self, output_dir: str) -> Path:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{Path(self.source_file).stem}_geometry.json"
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return path


def load_word_list(path: str) -> list[str]:
    """One word per line. Blank lines and # comments are ignored."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Word list not found: {path}")
    return [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")]


def assign_labels(records: list[WordRecord], word_list: list[str] | None) -> None:
    """
    Label words in reading order (rows top to bottom, words left to right).

    All-or-nothing on purpose: if the number of words found differs from the
    word list, one merged or split word would shift EVERY later label onto the
    wrong word, and wrong labels in a training set are worse than missing ones.
    So on a mismatch nobody gets a label and every word is flagged.
    """
    if word_list is None:
        for rec in records:
            rec.flag("no label provided")
        return
    if len(word_list) != len(records):
        for rec in records:
            rec.flag(f"label count mismatch: {len(records)} words found, "
                     f"{len(word_list)} in word list")
        return
    for rec, label in zip(records, word_list):
        rec.label = label


def fit_word_curves(
    word: Word,
    frame: BaselineFrame | None,
    measure: WordMeasure | None,
    curve_fitter: CurveFitter,
    px_per_mm: float,
    min_component_area: int = 5,
) -> tuple[list[Curve], list[FittedCurveMM]]:
    """Split one word's ink into components, fit smooth curves, and convert to baseline mm."""
    extractor = ComponentExtractor(
        min_component_area=min_component_area,
        max_merge_height_px=max(1, int(round(5.0 * px_per_mm))),
    )
    components = []
    for wc in word.components:
        extracted = extractor.extract(wc.mask, wc.origin_offset)
        kept = extractor.filter(extracted)
        # Never silently lose all ink on a tiny valid word
        components.extend(kept if kept else extracted)

    curves: list[Curve] = []
    curves_mm: list[FittedCurveMM] = []
    for comp_idx, comp in enumerate(components):
        fitted = curve_fitter.fit(comp)
        curves.extend(fitted)
        if frame is not None and measure is not None:
            for c in fitted:
                pts_mm = frame.curve_to_local_mm(c, measure.x_start_px)
                curves_mm.append(FittedCurveMM(
                    points_mm=pts_mm,
                    degenerate=c.degenerate,
                    component_index=comp_idx,
                ))
    return curves, curves_mm


def draw_curves_overlay(image: np.ndarray, result: PageResult) -> np.ndarray:
    """Draw fitted curves + row baselines on a darkened copy of the scanned page."""
    if image.ndim == 2:
        canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        canvas = image.copy()
    canvas = (canvas.astype(np.float32) * 0.35).astype(np.uint8)

    width = canvas.shape[1]
    line_t = max(1, width // 1800)
    for row in result.rows:
        if row.baseline_y is None:
            continue
        col = (0, 215, 255) if row.fit_method == "manual" else ((0, 140, 255) if row.low_confidence else (0, 160, 0))
        cv2.line(
            canvas,
            (0, int(round(row.y_at(0)))),
            (width - 1, int(round(row.y_at(width - 1)))),
            col, line_t, cv2.LINE_AA,
        )

    palette = [
        (0, 255, 0), (255, 210, 0), (0, 180, 255),
        (255, 80, 255), (120, 255, 180), (80, 140, 255),
    ]
    curve_idx = 0
    for rec in result.records:
        for c in rec.curves:
            col = palette[curve_idx % len(palette)]
            curve_idx += 1
            ox, oy = c.origin_offset
            pts = np.asarray(c.dense_points, dtype=float)
            if len(pts) == 0:
                continue
            if c.degenerate or len(pts) < 2:
                px = int(round(pts[0, 1] + ox))
                py = int(round(pts[0, 0] + oy))
                cv2.circle(canvas, (px, py), max(2, line_t + 1), col, -1)
            else:
                xy = np.column_stack((pts[:, 1] + ox, pts[:, 0] + oy))
                xy_i = np.rint(xy).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(canvas, [xy_i], False, col, max(1, line_t), lineType=cv2.LINE_AA)
    return canvas


class PagePipeline:
    def __init__(
        self,
        config: ScanConfig | None = None,
        source: str = "mask",
        fit_curves: bool = False,
        curve_fitter: CurveFitter | None = None,
        min_component_area: int = 5,
    ):
        self.config = config or ScanConfig()
        self.source = source
        self.fit_curves = fit_curves
        self.curve_fitter = curve_fitter
        self.min_component_area = min_component_area

    def process(
        self,
        image_path: str,
        word_list: list[str] | None = None,
        dpi: float | None = None,
        row_pitch_mm: float | None = None,
        baselines: BaselineSet | None = None,
        fit_curves: bool | None = None,
    ) -> PageResult:
        """
        dpi:          force the scan resolution.
        row_pitch_mm: the REAL distance between neighbouring rows on the paper;
                      the scale is then calibrated from it (ignored if dpi is given).
        baselines:    hand-set baselines (see corrector.py); rows without one are
                      still found automatically.
        fit_curves:   if True, extract components, fit smooth curves with CurveFitter,
                      and convert every curve into baseline-relative millimetres.
        """
        grey, _ = load_clean_grayscale(image_path)
        height, width = grey.shape

        # Rows and words are found with a provisional scale. The settings are in
        # mm with plenty of margin, so a few percent of scale error does not matter.
        scale = provisional_scale(width, dpi)
        config = dataclasses.replace(self.config, dpi=scale.dpi)   # no shared-state mutation
        ink = binarize(grey, config)

        analysis = analyse_ink(ink, scale.px_per_mm, source=self.source)

        correction_report: list[dict] = []
        if baselines is not None and baselines.items:
            baselines.check_image_size(width, height)
            analysis.rows, correction_report = baselines.apply_baselines(
                analysis.rows, analysis.rows_of_words, scale.px_per_mm)

        if row_pitch_mm is not None and dpi is None:
            calibrated = scale_from_row_pitch(analysis.rows, row_pitch_mm, width / 2)
            if calibrated is not None:
                scale = calibrated
            else:
                log.warning("Could not calibrate from row pitch (need 2+ rows); "
                            "keeping the image-width scale")
        scale = with_implied_pitch(scale, analysis.rows, width / 2)
        suspects = suspect_rows(analysis.rows, scale.px_per_mm, width / 2)

        min_w = getattr(config, "min_word_width_mm", 3.0)
        max_w = getattr(config, "max_word_width_mm", 60.0)
        max_h = getattr(config, "max_word_height_mm", 18.0)

        do_curves = self.fit_curves if fit_curves is None else fit_curves
        fitter = (self.curve_fitter or CurveFitter()) if do_curves else None

        records: list[WordRecord] = []
        for i, row_words in enumerate(analysis.rows_of_words):
            row = analysis.rows[i]
            frame = (BaselineFrame.from_row(row, scale.px_per_mm)
                     if row.baseline_y is not None else None)
            for j, word in enumerate(row_words):
                measure = measure_word(word, frame) if frame else None
                curves, curves_mm = ([], [])
                if do_curves:
                    curves, curves_mm = fit_word_curves(
                        word, frame, measure, fitter, scale.px_per_mm,
                        min_component_area=self.min_component_area,
                    )
                rec = WordRecord(i, j, word, measure, curves=curves, curves_mm=curves_mm)
                if i in suspects:
                    rec.flag("row baseline suspect: " + "; ".join(suspects[i]))
                if frame is None:
                    rec.flag("row has no baseline")
                else:
                    if row.low_confidence:
                        rec.flag(f"row baseline low confidence "
                                 f"({row.n_points} points, {row.fit_method})")
                    m = rec.measure
                    if m.width_mm < min_w:
                        rec.flag(f"too narrow ({m.width_mm:.1f} mm)")
                    elif m.width_mm > max_w:
                        rec.flag(f"too wide ({m.width_mm:.1f} mm) - possible merged words")
                    if m.ascent_mm + m.descent_mm > max_h:
                        rec.flag(f"too tall ({m.ascent_mm + m.descent_mm:.1f} mm) - "
                                 f"possible touching rows")
                records.append(rec)

        assign_labels(records, word_list)
        return PageResult(
            str(image_path), scale, analysis.rows, records, analysis.dropped,
            image_size=(width, height), corrections=correction_report, suspects=suspects)

    def process_with_wordlist(
        self,
        image_path: str,
        wordlist_path: str | None = None,
        dpi: float | None = None,
        row_pitch_mm: float | None = None,
        baselines: BaselineSet | None = None,
        use_baselines: bool = True,
        fit_curves: bool | None = None,
    ) -> PageResult:
        """
        Like process(), reading the word list from a .txt file. With no path it
        looks for a .txt next to the image with the same name (page1.png ->
        page1.txt); if none exists every word is flagged "no label provided".

        Also checks the baselines folder: if baselines/<page>.json exists those
        rows use your lines; if not, the algorithm runs on its own. (Pass
        `baselines` to supply them yourself, or use_baselines=False to skip.)
        """
        image_path = Path(image_path)
        if wordlist_path is None:
            candidate = image_path.with_suffix(".txt")
            wordlist_path = str(candidate) if candidate.exists() else None
            if wordlist_path is None:
                log.warning(f"No word list found at {candidate}; words will be unlabelled")
        word_list = load_word_list(wordlist_path) if wordlist_path else None
        if baselines is None and use_baselines:
            bpath = baselines_path_for(image_path)
            baselines = BaselineSet.load(bpath) if bpath.exists() else None
        return self.process(str(image_path), word_list, dpi, row_pitch_mm, baselines,
                            fit_curves=fit_curves)
