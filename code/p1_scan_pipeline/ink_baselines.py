"""
Ink-only baselines
==================
The whole new route in one place. It needs ONLY the ink mask of the page and
the scan's pixels-per-millimetre. No printed-line detector, no strips.

    ink mask
      -> find_words            (smear + blobs)
      -> group_words_into_rows (by the middle of each word)
      -> outline_extrema       (bottoms and tops of every word)
      -> fit_row_baseline      (tilt removed, baseline group found, tilted line fitted)

All sizes are given in millimetres and converted with px_per_mm, so the same
settings work at any scan resolution (as long as px_per_mm is right).

analyse_ink() keeps the words of each row together (needed to measure and label
them). estimate_baselines_from_ink() is the older, flatter view of the same result.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .baseline_estimator import RowBaseline, Word, fit_row_baseline
from .turning_points import outline_extrema
from .word_finder import find_words, group_words_into_rows


@dataclass(eq=False)
class InkAnalysis:
    rows: list[RowBaseline]                 # one per row, top to bottom
    rows_of_words: list[list[Word]]         # rows_of_words[i] = words of rows[i], left to right
    dropped: int                            # specks / paper-thin strips that were ignored


def analyse_ink(
    ink: np.ndarray,
    px_per_mm: float,
    source: str = "mask",
    smear_w_mm: float = 1.2,
    smear_h_mm: float = 3.0,
    min_ink_px: int = 15,
    min_word_height_mm: float = 1.5,
    row_gap_mm: float = 8.0,
    smooth_mm: float = 0.5,
    min_prominence_mm: float = 0.3,
    end_window_mm: float = 1.0,
    bin_mm: float = 0.3,
    group_tol_mm: float = 0.6,
    min_points: int = 8,
    min_x_span_mm: float = 60.0,
    max_slope: float = 0.05,
) -> InkAnalysis:
    """
    source: "mask" or "skeleton" -- what the turning points are measured on.
    """
    def px(mm: float) -> float:
        return mm * px_per_mm

    words, dropped = find_words(ink, px(smear_w_mm), px(smear_h_mm), min_ink_px,
                                px(min_word_height_mm))
    rows_of_words = group_words_into_rows(words, px(row_gap_mm))

    rows: list[RowBaseline] = []
    for index, row_words in enumerate(rows_of_words):
        bottoms: list[tuple[float, float]] = []
        tops: list[tuple[float, float]] = []
        for word in row_words:
            for e in outline_extrema(
                word, source=source,
                smooth_px=max(1, int(round(px(smooth_mm)))),
                min_prominence_px=px(min_prominence_mm),
                end_window_px=max(1, int(round(px(end_window_mm)))),
            ):
                (bottoms if e.kind == "bottom" else tops).append((e.x, e.y))

        rows.append(fit_row_baseline(
            bottoms, tops, index, len(row_words),
            bin_px=max(1.0, px(bin_mm)),
            group_tol_px=px(group_tol_mm),
            min_points=min_points,
            min_x_span_px=px(min_x_span_mm),
            max_slope=max_slope,
        ))

    return InkAnalysis(rows=rows, rows_of_words=rows_of_words, dropped=dropped)


def estimate_baselines_from_ink(*args, **kwargs) -> tuple[list[RowBaseline], list[Word], int]:
    """
    Same arguments as analyse_ink. Returns (rows, all words in reading order,
    number of ignored specks).
    """
    a = analyse_ink(*args, **kwargs)
    return a.rows, [w for row in a.rows_of_words for w in row], a.dropped
