"""
build_sample: TabletWord -> OrderingSample (what the model trains on).

Chain:  augment (optional) -> smooth dense points -> draw thick ink ->
        extract pieces (same extractor as for scans) -> label with the tablet
        order -> move pieces into the baseline frame.

Baseline frame (same idea as BaselineFrame in P1):
        x = mm from the word's left edge, y = mm ABOVE the baseline.
The default baseline estimate below is a PLACEHOLDER (a percentile of the ink).
At scan time use the real ink-derived baseline; for training, plug the same
estimator in via `baseline_fn` so tablet and scan pieces are framed alike.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from p1_scan_pipeline.baseline_estimator import Word, _densest_value
from p1_scan_pipeline.component_extractor import Component
from p1_scan_pipeline.turning_points import outline_extrema

from .labeler import LabelConfig, LabelFlag, label_pieces
from .pieces import PieceExtractor, SkeletonPieceExtractor
from .render import RenderConfig, dense_resample, render_strokes
from .tablet.loader import TabletWord


@dataclass(frozen=True)
class AugmentConfig:
    slant_deg: float = 8.0                   # random shear around matched paper slant, +-
    scale: float = 0.08                      # random size change, +-
    x_stretch_jitter: float = 0.14           # random horizontal stretch variation around paper match, +-
    pen_width_mm: tuple = (0.22, 0.36)       # random pen width around 0.28mm (3-5px on scans)
    jitter_mm: float = 0.0                   # random point noise


@dataclass(eq=False)
class OrderingSample:
    word_id: str
    text: str
    variant: int
    pieces: list[np.ndarray]                 # (N_i, 2) baseline frame, ordered along each piece
    start_kind: list[str]
    end_kind: list[str]
    closed: list[bool]
    visits: list[tuple[int, int]]            # (piece index, direction +1/-1), in true order
    lift_before: list[bool]                  # real pen lift before each visit (from the tablet)
    flags: list[LabelFlag] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


@dataclass
class BuildFailure:
    word_id: str
    variant: int
    reason: str
    flags: list[LabelFlag] = field(default_factory=list)


def estimate_baseline_default(points_mm: np.ndarray) -> float:
    """Fallback baseline: y (image frame, y down) below which ~15% of the ink lies."""
    return float(np.percentile(points_mm[:, 1], 85))


def estimate_baseline_ink(
    mask: np.ndarray,
    origin_y_mm: float,
    px_per_mm: float,
    fallback_points_mm: np.ndarray,
) -> float:
    """Real ink-derived word baseline using the same turning-point logic as scans.

    Finds the lower-outline turning points (letter bottoms) of the rendered word
    and takes the densest vertical cluster, so hanging tails (g, y, p, f) don't
    drag y=0 downward like the 85th-percentile placeholder did.
    """
    h, w = mask.shape
    comp = Component(mask=mask, bbox=(0, 0, w, h), origin_offset=(0, 0),
                     area=int(np.count_nonzero(mask)))
    extrema = outline_extrema(
        Word([comp]),
        source="mask",
        smooth_px=max(1, int(round(0.5 * px_per_mm))),
        min_prominence_px=0.3 * px_per_mm,
        end_window_px=max(1, int(round(1.0 * px_per_mm))),
    )
    bottom_ys = np.array([e.y for e in extrema if e.kind == "bottom"], dtype=float)
    if len(bottom_ys) >= 2:
        by_px = _densest_value(bottom_ys, bin_px=max(1.0, 0.35 * px_per_mm))
        return float(origin_y_mm + by_px / px_per_mm)
    return estimate_baseline_default(fallback_points_mm)


def _align_to_scan_domain(strokes: list[np.ndarray], x_stretch: float, slant_deg: float,
                          baseline_y: float | None = None) -> list[np.ndarray]:
    """Deterministic domain alignment (tablet -> paper scan width & slant).

    Stretches x and applies forward cursive shear without changing y, so
    group baseline_y_mm stays exact.
    """
    if x_stretch == 1.0 and slant_deg == 0.0:
        return strokes
    allxy = np.vstack([s[:, :2] for s in strokes])
    cx = float(allxy[:, 0].mean())
    cy = float(baseline_y) if baseline_y is not None else float(allxy[:, 1].mean())
    shear = float(np.tan(np.radians(slant_deg)))
    out = []
    for s in strokes:
        s = s.copy()
        x = (s[:, 0] - cx) * x_stretch
        y = s[:, 1] - cy
        s[:, 0] = cx + x - shear * y
        out.append(s)
    return out


def _augment(strokes: list[np.ndarray], rng: np.random.Generator, aug: AugmentConfig,
             baseline_y: float | None = None):
    allxy = np.vstack([s[:, :2] for s in strokes])
    cx, cy = allxy.mean(axis=0)
    shear = np.tan(np.radians(rng.uniform(-aug.slant_deg, aug.slant_deg)))
    base_scale = 1.0 + rng.uniform(-aug.scale, aug.scale)
    sx = base_scale * (1.0 + rng.uniform(-aug.x_stretch_jitter, aug.x_stretch_jitter))
    sy = base_scale * (1.0 + rng.uniform(-0.10, 0.10))
    out = []
    for s in strokes:
        s = s.copy()
        x, y = s[:, 0] - cx, s[:, 1] - cy
        s[:, 0] = cx + sx * (x - shear * y)
        s[:, 1] = cy + sy * y
        if aug.jitter_mm > 0:
            s[:, :2] += rng.normal(0, aug.jitter_mm, (len(s), 2))
        out.append(s)
    aug_base = None if baseline_y is None else float(cy + sy * (baseline_y - cy))
    return out, aug_base


def build_sample(
    word: TabletWord,
    rcfg: RenderConfig = RenderConfig(),
    lcfg: LabelConfig = LabelConfig(),
    extractor: Optional[PieceExtractor] = None,
    baseline_fn: Optional[Callable[[np.ndarray], float]] = None,
    aug: Optional[AugmentConfig] = None,
    rng: Optional[np.random.Generator] = None,
    variant: int = 0,
    baseline_y_mm: Optional[float] = None,
) -> OrderingSample | BuildFailure:
    """variant 0 is always clean (domain-aligned to paper scans, no random aug)."""
    extractor = extractor or SkeletonPieceExtractor(rcfg.px_per_mm)
    strokes = [s.points for s in word.strokes]
    if not strokes:
        return BuildFailure(word.word_id, variant, "no strokes")

    # Match tablet proportions & slant to real scanned paper before rendering
    strokes = _align_to_scan_domain(strokes, rcfg.x_stretch, rcfg.slant_deg, baseline_y=baseline_y_mm)

    pen_width = rcfg.pen_width_mm
    group_base = baseline_y_mm
    if aug is not None and variant > 0:
        rng = rng or np.random.default_rng(variant)
        strokes, group_base = _augment(strokes, rng, aug, baseline_y=baseline_y_mm)
        pen_width = float(rng.uniform(*aug.pen_width_mm))
    rc = RenderConfig(rcfg.px_per_mm, pen_width, rcfg.pad_mm, rcfg.dense_step_mm,
                      rcfg.x_stretch, rcfg.slant_deg)

    dense = [dense_resample(s, rc.dense_step_mm) for s in strokes]
    rendered = render_strokes(dense, rc)
    px_pieces, report = extractor.extract(rendered.mask)
    pieces = [p.transformed(1.0 / rc.px_per_mm, rendered.origin_mm) for p in px_pieces]

    result = label_pieces(dense, pieces, lcfg)
    if not result.ok:
        return BuildFailure(word.word_id, variant, "label check failed", result.flags)

    allpts = np.vstack([p.points for p in pieces])
    if group_base is not None:
        baseline_y = float(group_base)
    elif baseline_fn is not None:
        baseline_y = baseline_fn(allpts)
    else:
        baseline_y = estimate_baseline_ink(rendered.mask, rendered.origin_mm[1], rc.px_per_mm, allpts)
    x_left = float(allpts[:, 0].min())

    def to_frame(pts):
        return np.column_stack([pts[:, 0] - x_left, baseline_y - pts[:, 1]])

    return OrderingSample(
        word_id=word.word_id, text=word.text, variant=variant,
        pieces=[to_frame(p.points) for p in pieces],
        start_kind=[p.start_kind for p in pieces],
        end_kind=[p.end_kind for p in pieces],
        closed=[p.closed for p in pieces],
        visits=[(v.piece, v.direction) for v in result.visits],
        lift_before=[v.lift_before for v in result.visits],
        flags=result.flags,
        stats={**result.stats, **report, "pen_width_mm": pen_width, "baseline_y_mm": baseline_y},
    )
