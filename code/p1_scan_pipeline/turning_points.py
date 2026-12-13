"""
Turning Points
==============
Walk along a word's outline and note every place where the slope changes
direction:

  bottom = the outline reaches a lowest point and starts to climb again
           (the bottom of an n, u, o, the end of a g's tail ...)
  top    = the outline reaches a highest point and starts to fall again
           (the top of an l, t, the top of a small letter ...)

How, in plain words:
  1. For every column of the word, take the LOWEST pixel (that is the lower
     outline) and the HIGHEST pixel (the upper outline). Each outline is just
     one height per column, like a mountain skyline.
  2. Smooth it a little. Without this, every one-pixel wobble of the scan
     would count as a "slope change".
  3. A peak of the skyline counts only if it stands out by at least
     `min_prominence_px` from its surroundings (so tiny bumps are ignored).
  4. The two ends of the word are checked separately, because a skyline
     cannot "turn" at its very edge, yet a word often ends on a bottom.

`source` chooses what the outline is measured on:
  "mask"      the ink itself (simplest; its lower edge sits at the true bottom
              of the pen stroke)
  "skeleton"  the 1-pixel centre line of the ink, made by the curve fitter's
              Zhang-Suen thinning + spur pruning (sits about half a pen width
              inside the ink edge)
Both are offered so they can be compared on real handwriting.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks

from .baseline_estimator import Word


@dataclass(frozen=True)
class Extremum:
    x: float          # page pixel column
    y: float          # page pixel row (bigger = lower on the page)
    kind: str         # "bottom" or "top"


def _word_canvas(word: Word) -> tuple[np.ndarray, int, int]:
    """Paint all of a word's ink pieces into one small image. Returns (image, x0, y0)."""
    comps = word.components
    if not comps:
        raise ValueError("word has no components")
    x0 = min(c.origin_offset[0] for c in comps)
    y0 = min(c.origin_offset[1] for c in comps)
    x1 = max(c.origin_offset[0] + c.mask.shape[1] for c in comps)
    y1 = max(c.origin_offset[1] + c.mask.shape[0] for c in comps)
    canvas = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    for c in comps:
        oy, ox = c.origin_offset[1] - y0, c.origin_offset[0] - x0
        h, w = c.mask.shape
        region = canvas[oy:oy + h, ox:ox + w]
        np.maximum(region, c.mask, out=region)
    return canvas, x0, y0


def _envelope(image: np.ndarray, lowest: bool) -> tuple[np.ndarray, np.ndarray]:
    """
    One height per ink column: the lowest ink pixel (lowest=True) or the
    highest (lowest=False). Columns without ink are skipped.
    Returns (column_indices, heights).
    """
    ink = image > 0
    cols = np.flatnonzero(ink.any(axis=0))
    if len(cols) == 0:
        return cols, np.array([], dtype=float)
    height = ink.shape[0]
    if lowest:
        ys = height - 1 - np.argmax(ink[::-1, :][:, cols], axis=0)
    else:
        ys = np.argmax(ink[:, cols], axis=0)
    return cols, ys.astype(float)


def _smooth(values: np.ndarray, window: int) -> np.ndarray:
    """Moving average (odd window, edges repeated so the ends do not shrink)."""
    if window <= 1 or len(values) < 3:
        return values.astype(float)
    k = int(window) | 1
    padded = np.pad(values.astype(float), k // 2, mode="edge")
    return np.convolve(padded, np.ones(k) / k, mode="valid")


def _end_peak(values: np.ndarray, min_prominence: float, k: int, from_left: bool) -> int | None:
    """
    Is the word's left (or right) END a peak of `values`?

    A pen stroke has a rounded tip, so the highest point is often 1-3 columns
    IN from the very edge. So we look at the first k+1 values, find their
    highest point, and accept it when it is not at the far side of that window
    and the curve falls away from it by at least min_prominence.
    Returns the index, or None.
    """
    window = values[:k + 1] if from_left else values[::-1][:k + 1]
    i = int(np.argmax(window))                    # first maximum = closest to the edge
    if i >= k or window[i] - window[i:].min() < min_prominence:
        return None
    return i if from_left else len(values) - 1 - i


def _local_maxima(values: np.ndarray, min_prominence: float, end_window: int) -> list[int]:
    """
    Indices of peaks of `values` that stand out by >= min_prominence, plus the
    two word ends when they are peaks too (see _end_peak).
    """
    n = len(values)
    if n < 3:
        return []
    peaks, _ = find_peaks(values, prominence=min_prominence)
    found = {int(p) for p in peaks}

    k = max(1, min(int(end_window), n - 1))
    left = _end_peak(values, min_prominence, k, from_left=True)
    if left is not None and not any(p <= k for p in found):
        found.add(left)
    right = _end_peak(values, min_prominence, k, from_left=False)
    if right is not None and not any(p >= n - 1 - k for p in found):
        found.add(right)
    return sorted(found)


def outline_extrema(
    word: Word,
    source: str = "mask",
    smooth_px: int = 5,
    min_prominence_px: float = 3.0,
    end_window_px: int = 9,
) -> list[Extremum]:
    """
    All bottoms and tops of one word, in page coordinates.

    smooth_px:          smoothing window for the outline (~0.5 mm)
    min_prominence_px:  a turn must stand out this much (~0.3 mm)
    end_window_px:      how far in from the word's edge to look when deciding
                        whether the very end of the word is a bottom/top (~1 mm)
    """
    if source not in ("mask", "skeleton"):
        raise ValueError("source must be 'mask' or 'skeleton'")

    canvas, x0, y0 = _word_canvas(word)

    if source == "skeleton":
        # Imported here so the "mask" route works without scikit-image.
        from .curve_fitter import ZhangSuenExtractor, prune_spurs
        skeleton = ZhangSuenExtractor().extract((canvas > 0).astype(np.uint8) * 255)
        canvas = prune_spurs(skeleton)

    found: list[Extremum] = []
    for lowest, kind in ((True, "bottom"), (False, "top")):
        cols, raw = _envelope(canvas, lowest)
        if len(cols) < 3:
            continue
        smoothed = _smooth(raw, smooth_px)
        # A "bottom" is a peak of the height-down-the-page numbers; a "top" is a
        # peak of the negated numbers.
        series = smoothed if lowest else -smoothed
        for i in _local_maxima(series, min_prominence_px, end_window_px):
            lo, hi = max(0, i - 1), min(len(raw), i + 2)
            # The real (raw) lowest / highest pixel next to the smoothed peak.
            # NOT the median: a thin tail is only 1-2 columns wide and a median
            # of the neighbours would chop it off.
            y = float(raw[lo:hi].max() if lowest else raw[lo:hi].min())
            found.append(Extremum(x=float(cols[i] + x0), y=y + y0, kind=kind))
    return found
