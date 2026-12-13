"""
Baseline Estimator (ink-only route)
===================================
Finds where your letters really sit on each row of the page, using the ink
itself (no printed-line detector, no word strips):

  - Word / WordExtent / RowBaseline  data containers
  - word_extent                      top, bottom and middle of a word
  - fit_row_baseline                 pool turning points -> remove tilt -> pick
                                     baseline group -> fit tilted row baseline
  - draw_baseline_overlay            visual verification overlay on the page

All y values are PAGE pixel coordinates (y grows downward, like an image).
Words are built from Components, which carry their page position in
`origin_offset`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .component_extractor import Component


# ── Data containers ──────────────────────────────────────────────────────────

@dataclass(eq=False)
class Word:
    """One handwritten word = the ink pieces (Components) that belong to it."""
    components: list[Component]


@dataclass(frozen=True)
class WordExtent:
    """Highest and lowest ink row of a word (page pixels, inclusive)."""
    top: int
    bottom: int

    @property
    def middle(self) -> float:
        return (self.top + self.bottom) / 2.0


@dataclass(eq=False)
class RowBaseline:
    """Result for one row of writing."""
    row_index: int                      # 0 = first printed line
    line_y: int | None                  # printed line used as rough guide (None on the ink-only route)
    baseline_y: float | None            # height of the row's line at x_ref (None = nothing to estimate from)
    n_words: int                        # words that contributed
    n_words_skipped: int                # words in this row we could not measure
    spread_px: float | None             # how much the words disagree (median abs. deviation)
    low_confidence: bool                # True when there were too few words (or a bad fit)
    # (x_centre, baseline_y) of every contributing word, for the overlay
    word_points: list[tuple[float, float]] = field(default_factory=list)
    # The row's baseline is a straight line:   y = baseline_y + slope * (x - x_ref)
    slope: float = 0.0                  # y-pixels per x-pixel (0 = flat; negative = rises to the right)
    x_ref: float | None = None          # x where baseline_y was measured (middle of the words)
    fit_method: str = "none"            # "sloped", or why it stayed "flat (...)"
    # Ink-only route extras (empty on the older printed-line route):
    n_points: int = 0                   # turning points the baseline line was fitted through
    lower_points: list[tuple[float, float]] = field(default_factory=list)   # bottoms of tails etc.
    top_points: list[tuple[float, float]] = field(default_factory=list)     # tops of letters

    def y_at(self, x: float) -> float | None:
        """Height of the row's baseline at page column x."""
        if self.baseline_y is None or self.x_ref is None:
            return None
        return self.baseline_y + self.slope * (x - self.x_ref)

    @property
    def angle_deg(self) -> float:
        """Tilt in degrees (image y grows downward, so negative = rises to the right)."""
        return float(np.degrees(np.arctan(self.slope)))


# ── Step 1: word extent ──────────────────────────────────────────────────────

def word_extent(word: Word) -> WordExtent:
    """Highest and lowest ink row of the whole word, in page coordinates."""
    if not word.components:
        raise ValueError("word has no components")
    top = min(c.origin_offset[1] for c in word.components)
    bottom = max(c.origin_offset[1] + c.mask.shape[0] - 1 for c in word.components)
    return WordExtent(top=int(top), bottom=int(bottom))


def _densest_value(values: np.ndarray, bin_px: float) -> float:
    """
    The height where most values pile up: sort values into bins `bin_px` tall,
    take the busiest bin (counting its two neighbours too, so a pile that
    straddles a bin edge is not split in half), and return the median of the
    values inside. Ties go to the smaller value (higher on the page).
    """
    b = max(1e-9, float(bin_px))
    v_min = float(values.min())
    counts = np.bincount(np.floor((values - v_min) / b).astype(int))
    votes = np.convolve(counts, [1, 1, 1], mode="full")[1:-1]
    votes = np.where(counts > 0, votes, -1)          # the winner must hold real values
    peak = int(np.argmax(votes))
    lo = v_min + (peak - 1) * b
    hi = v_min + (peak + 2) * b
    return float(np.median(values[(values >= lo) & (values < hi)]))


def _theil_sen_slope(xs, ys, min_dx: float = 1.0) -> float:
    """
    A robust "line of best fit" slope.

    Ordinary linear regression (least squares) tries to stay close to EVERY
    point, so one badly measured word can tilt the whole line. Instead we take
    every PAIR of points, compute the slope of the straight line through that
    pair, and keep the MEDIAN of those slopes. One bad point only spoils the few
    pairs it belongs to, so the median barely moves.
    """
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    if len(xs) < 2:
        return 0.0
    i, j = np.triu_indices(len(xs), k=1)
    dx = xs[j] - xs[i]
    dy = ys[j] - ys[i]
    ok = np.abs(dx) >= min_dx
    return float(np.median(dy[ok] / dx[ok])) if ok.any() else 0.0


# ── Ink-only route: fit a row from its pooled turning points ─────────────────

def fit_row_baseline(
    bottoms: list[tuple[float, float]],
    tops: list[tuple[float, float]],
    row_index: int,
    n_words: int,
    bin_px: float = 3.0,
    group_tol_px: float = 5.0,
    min_points: int = 8,
    min_x_span_px: float = 0.0,
    max_slope: float = 0.05,
    iterations: int = 2,
) -> RowBaseline:
    """
    Turn ALL the bottoms (and tops) found in one row into the row's baseline.

    Bottoms come in groups by height: most letters end on the baseline, a few
    (tails of g, y, p ...) end lower. In plain steps:
      1. Guess the row's tilt from all bottoms (robust best fit).
      2. Remove that tilt, so the baseline bottoms line up at one height.
      3. Find the height where most bottoms pile up. Bottoms within
         `group_tol_px` of it are the BASELINE group; bottoms clearly below
         it are the LOWER group (tails).
      4. Refit the tilt using only the baseline group, and repeat once more.
    The final line is  y = baseline_y + slope * (x - x_ref).

    The row stays flat (and says why in fit_method) when there are too few
    points, they cover too little width, or the slope comes out steeper than
    max_slope.
    """
    if not bottoms:
        return RowBaseline(
            row_index=row_index, line_y=None, baseline_y=None, n_words=n_words,
            n_words_skipped=0, spread_px=None, low_confidence=True, word_points=[],
            slope=0.0, x_ref=None, fit_method="none", n_points=0,
            lower_points=[], top_points=list(tops),
        )

    xs = np.array([p[0] for p in bottoms], dtype=float)
    ys = np.array([p[1] for p in bottoms], dtype=float)
    x_mid = float(xs.mean())

    def fit_slope(px: np.ndarray, py: np.ndarray) -> tuple[float, str]:
        if len(px) < 3:
            return 0.0, "flat (too few points)"
        if float(px.max() - px.min()) < min_x_span_px:
            return 0.0, "flat (points too close together)"
        s = _theil_sen_slope(px, py)
        if abs(s) > max_slope:
            return 0.0, "flat (slope too steep)"
        return s, "sloped"

    slope, method = fit_slope(xs, ys)
    too_steep = method == "flat (slope too steep)"
    group = np.ones(len(xs), dtype=bool)
    for _ in range(max(1, iterations)):
        level = ys - slope * (xs - x_mid)             # tilt removed
        centre = _densest_value(level, bin_px)
        group = np.abs(level - centre) <= group_tol_px
        slope, method = fit_slope(xs[group], ys[group])
        too_steep = too_steep or method == "flat (slope too steep)"
    if too_steep and method != "sloped":
        method = "flat (slope too steep)"             # report the real reason

    gx, gy = xs[group], ys[group]
    x_ref = float(gx.mean())
    baseline_y = float(np.median(gy - slope * (gx - x_ref)))
    residuals = gy - (baseline_y + slope * (gx - x_ref))
    spread = float(np.median(np.abs(residuals)))

    below = (ys - slope * (xs - x_ref)) - baseline_y > group_tol_px
    lower = [(float(x), float(y)) for x, y in zip(xs[below], ys[below])]

    return RowBaseline(
        row_index=row_index, line_y=None, baseline_y=baseline_y, n_words=n_words,
        n_words_skipped=0, spread_px=spread,
        low_confidence=(len(gx) < min_points) or method == "flat (slope too steep)",
        word_points=[(float(x), float(y)) for x, y in zip(gx, gy)],
        slope=slope, x_ref=x_ref, fit_method=method, n_points=int(len(gx)),
        lower_points=lower, top_points=list(tops),
    )


# ── Visual overlay ───────────────────────────────────────────────────────────

def draw_baseline_overlay(
    image: np.ndarray,
    results: list[RowBaseline],
    thickness: int | None = None,
    words: list[Word] | None = None,
) -> np.ndarray:
    """
    Draw the estimated baselines on a COPY of the page.

      green line   = row baseline, drawn tilted when the words show a tilt
      yellow line  = baseline set by hand (corrector)
      orange line  = row baseline, low confidence (few words)
      red dots     = the evidence the line was fitted through (a word's
                     baseline, or the baseline-group bottoms on the ink route)
      blue dots    = lower bottoms (tails)      magenta dots = tops
      teal boxes   = the words found (only if `words` is given)
      small text   = row number, y, number of words, tilt, spread
    """
    if image.ndim == 2:
        canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        canvas = image.copy()

    height, width = canvas.shape[:2]
    if thickness is None:
        thickness = max(2, width // 1500)
    radius = thickness * 3
    font_scale = max(0.6, width / 3000.0)

    green, orange, red = (0, 200, 0), (0, 140, 255), (0, 0, 255)
    yellow = (0, 215, 255)
    blue, magenta, teal = (255, 0, 0), (255, 0, 255), (160, 160, 0)

    for word in words or []:
        ext = word_extent(word)
        left = min(c.origin_offset[0] for c in word.components)
        right = max(c.origin_offset[0] + c.mask.shape[1] for c in word.components)
        cv2.rectangle(canvas, (left, ext.top), (right, ext.bottom), teal, max(1, thickness // 2))

    small = max(2, thickness)
    for r in results:
        for x, y in r.top_points:
            cv2.circle(canvas, (int(round(x)), int(round(y))), small, magenta, -1)
        for x, y in r.lower_points:
            cv2.circle(canvas, (int(round(x)), int(round(y))), small, blue, -1)

    for r in results:
        if r.baseline_y is None:
            continue
        colour = yellow if r.fit_method == "manual" else (orange if r.low_confidence else green)
        y_left = int(round(r.y_at(0)))
        y_right = int(round(r.y_at(width - 1)))
        cv2.line(canvas, (0, y_left), (width - 1, y_right), colour, thickness)
        for x, wy in r.word_points:
            cv2.circle(canvas, (int(round(x)), int(round(wy))), radius, red, -1)
        label = (f"row {r.row_index}  y={r.baseline_y:.0f}  n={r.n_words}  "
                 f"tilt={r.angle_deg:.2f}deg  spread={r.spread_px:.1f}")
        cv2.putText(canvas, label, (10, max(15, y_left - 12)), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, colour, max(1, thickness // 2), cv2.LINE_AA)

    return canvas
