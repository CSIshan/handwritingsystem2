"""
Baseline Frame
==============
Once a row has a baseline, every ink pixel in that row can be described the way
a person describes handwriting: "this stroke is 3 mm above the line".

A BaselineFrame is that translation for ONE row:

    page pixel (x, y)  ->  height above the baseline in mm
                           (0 = on the line, + = above, - = below)

The row's tilt is already inside the line, so a tilted row and a level row give
the same heights. We only change the NUMBERS (coordinates), never the picture:
no rotating or resampling of the ink, so no blur or jagged edges are created.
Later stages (curve fitting) can work on the untouched mask and convert their
output points with this frame.

measure_word() uses a frame to describe a whole word: how wide it is, how far it
rises above the baseline (ascent) and hangs below it (descent).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .baseline_estimator import RowBaseline, Word


@dataclass(frozen=True)
class BaselineFrame:
    baseline_y: float      # page row of the baseline at x_ref
    slope: float           # y-pixels per x-pixel (image y grows downward)
    x_ref: float
    px_per_mm: float

    @classmethod
    def from_row(cls, row: RowBaseline, px_per_mm: float) -> "BaselineFrame":
        if row.baseline_y is None or row.x_ref is None:
            raise ValueError("this row has no baseline")
        if px_per_mm <= 0:
            raise ValueError("px_per_mm must be positive")
        return cls(float(row.baseline_y), float(row.slope), float(row.x_ref), float(px_per_mm))

    def line_y(self, x_px):
        """Page row of the baseline at page column x."""
        return self.baseline_y + self.slope * (np.asarray(x_px, dtype=float) - self.x_ref)

    def height_mm(self, x_px, y_px):
        """Height above the baseline in mm (negative = below it)."""
        return (self.line_y(x_px) - np.asarray(y_px, dtype=float)) / self.px_per_mm

    def to_local_mm(self, x_px, y_px, x_origin_px):
        """
        (x_mm, height_mm): x measured from x_origin_px (e.g. the word's left
        edge), height measured from the baseline, up = positive.
        """
        x_mm = (np.asarray(x_px, dtype=float) - x_origin_px) / self.px_per_mm
        return x_mm, self.height_mm(x_px, y_px)

    def curve_to_local_mm(self, curve, x_origin_px: float) -> np.ndarray:
        """Convert one pixel-space Curve into word-local baseline-relative mm.

        Curve.dense_points is (N, 2) local (y, x) pixels with page origin_offset=(ox, oy).
        Returns (N, 2) float64 array of (x_mm, y_mm):
          - x_mm = 0 at x_origin_px (word left edge), increasing rightward
          - y_mm = 0 on the row's tilted baseline, positive upward, negative below
        """
        pts = np.asarray(curve.dense_points, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) == 0:
            return np.empty((0, 2), dtype=float)
        ox, oy = curve.origin_offset
        page_x = pts[:, 1] + float(ox)
        page_y = pts[:, 0] + float(oy)
        x_mm, y_mm = self.to_local_mm(page_x, page_y, x_origin_px)
        return np.column_stack((x_mm, y_mm))


@dataclass(eq=False)
class FittedCurveMM:
    """One fitted curve in word-local, baseline-relative millimetres."""
    points_mm: np.ndarray     # (N, 2) float64: (x_mm, y_mm), up = positive, tilt removed
    degenerate: bool
    component_index: int


@dataclass(frozen=True)
class WordMeasure:
    x_start_px: int
    x_end_px: int
    width_mm: float
    ascent_mm: float       # highest ink above the baseline (0 if nothing is above it)
    descent_mm: float      # deepest ink below the baseline (0 if nothing is below it)


def measure_word(word: Word, frame: BaselineFrame) -> WordMeasure:
    """Width, ascent and descent of one word relative to its row's baseline."""
    xs_all, ys_all = [], []
    for c in word.components:
        ys, xs = np.nonzero(c.mask)
        xs_all.append(xs + c.origin_offset[0])
        ys_all.append(ys + c.origin_offset[1])
    xs = np.concatenate(xs_all) if xs_all else np.array([], dtype=int)
    ys = np.concatenate(ys_all) if ys_all else np.array([], dtype=int)
    if len(xs) == 0:
        raise ValueError("word has no ink")

    heights = frame.height_mm(xs, ys)
    return WordMeasure(
        x_start_px=int(xs.min()),
        x_end_px=int(xs.max()),
        width_mm=float((xs.max() - xs.min() + 1) / frame.px_per_mm),
        ascent_mm=float(max(0.0, heights.max())),
        descent_mm=float(max(0.0, -heights.min())),
    )
