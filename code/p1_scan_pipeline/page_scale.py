"""
Page Scale
==========
How many pixels is one millimetre on this scan? Everything measured in mm
(word widths, ascenders, the plotter's coordinates later) depends on it.

Three ways to get it, from simplest to most trustworthy:

  1. "given dpi"            you tell us (--dpi).
  2. "image width (A4)"     assume the picture is a full A4 sheet, 210 mm wide.
                            Fine when the whole sheet is in the frame.
  3. "row pitch"            you tell us the REAL distance between two
                            neighbouring rows in mm (measured on the paper with
                            a ruler), and we measure the same distance in pixels
                            from the baselines we found. This only trusts the
                            printed template, not the scan size.

Whatever is used, we also report the row pitch it implies, so a wrong scale
shows up as a row pitch that disagrees with the paper.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

from .baseline_estimator import RowBaseline

A4_WIDTH_MM = 210.0


@dataclass(frozen=True)
class ScaleInfo:
    px_per_mm: float
    dpi: float
    source: str                       # "given dpi" | "image width (A4 assumed)" | "row pitch"
    row_pitch_mm: float | None = None  # distance between neighbouring rows implied by this scale


def provisional_scale(image_width_px: int, dpi: float | None = None) -> ScaleInfo:
    """The scale used to find rows and words (before any row-pitch calibration)."""
    if dpi is not None:
        if dpi <= 0:
            raise ValueError("dpi must be positive")
        return ScaleInfo(px_per_mm=dpi / 25.4, dpi=float(dpi), source="given dpi")
    if image_width_px <= 0:
        raise ValueError("image width must be positive")
    px_per_mm = image_width_px / A4_WIDTH_MM
    return ScaleInfo(px_per_mm=px_per_mm, dpi=px_per_mm * 25.4,
                     source="image width (A4 assumed)")


def row_pitch_px(rows: list[RowBaseline], x_probe: float) -> float | None:
    """
    Median distance in pixels between neighbouring rows' baselines, measured at
    page column x_probe (so row tilt does not matter). A missing row in the
    middle is handled: the gap across it is divided by 2.
    """
    pts = [(r.row_index, r.y_at(x_probe)) for r in rows if r.baseline_y is not None]
    gaps = [(y2 - y1) / (i2 - i1) for (i1, y1), (i2, y2) in zip(pts, pts[1:]) if i2 > i1]
    return float(np.median(gaps)) if gaps else None


def scale_from_row_pitch(
    rows: list[RowBaseline], row_pitch_mm: float, x_probe: float,
) -> ScaleInfo | None:
    """Scale from a measured real row pitch. None if fewer than 2 rows have baselines."""
    if row_pitch_mm <= 0:
        raise ValueError("row_pitch_mm must be positive")
    pitch = row_pitch_px(rows, x_probe)
    if pitch is None or pitch <= 0:
        return None
    px_per_mm = pitch / row_pitch_mm
    return ScaleInfo(px_per_mm=px_per_mm, dpi=px_per_mm * 25.4, source="row pitch",
                     row_pitch_mm=float(row_pitch_mm))


def with_implied_pitch(scale: ScaleInfo, rows: list[RowBaseline], x_probe: float) -> ScaleInfo:
    """Fill in the row pitch (mm) that this scale implies, for sanity checking."""
    pitch = row_pitch_px(rows, x_probe)
    implied = None if pitch is None else pitch / scale.px_per_mm
    return dataclasses.replace(scale, row_pitch_mm=implied)
