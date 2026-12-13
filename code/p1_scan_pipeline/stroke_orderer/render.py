"""
Tablet strokes -> dense smooth points -> thick binary ink mask.

The tablet gives ~60 points/second, so points can be 1-3 mm apart. Two steps:
  1. dense_resample(): fit a smooth curve through the points of each stroke
     and sample it every ~0.1 mm. Time is spread along the curve in a
     straight line, so every dense point still has a time.
  2. render_strokes(): draw the dense strokes with a pen width in mm at a
     chosen pixels-per-mm, producing a uint8 0/255 mask like a binarized scan.

px_per_mm must match the scans you will run the orderer on. The scan scale
is still unresolved (240 vs 248 vs 350 DPI), so it is a parameter, never a
hidden constant.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.interpolate import splev, splprep


@dataclass(frozen=True)
class RenderConfig:
    px_per_mm: float = 9.6         # matches real scans (~9.4-9.6 px/mm)
    pen_width_mm: float = 0.28     # yields 4px / 0.43mm ink width, matching real paper scans 1.00x
    pad_mm: float = 2.0
    dense_step_mm: float = 0.1
    x_stretch: float = 1.48        # aligns tablet width/letter (2.61mm) -> real paper (3.95mm)
    slant_deg: float = 13.5        # aligns tablet slant (16deg) -> real paper (~33deg)


@dataclass(eq=False)
class Rendered:
    mask: np.ndarray                         # uint8, 0/255
    origin_mm: tuple[float, float]           # mm position of pixel (0, 0)
    px_per_mm: float
    dense: list[np.ndarray]                  # per stroke, (M, 3) = x_mm, y_mm, t_ms


def dense_resample(points: np.ndarray, step_mm: float = 0.1, max_deviation_mm: float = 3.0) -> np.ndarray:
    """
    points: (N, >=3) with columns x_mm, y_mm, t_ms (extra columns ignored).
    Returns (M, 3). A stroke that never moves becomes a single point (a tap).
    """
    pts = np.asarray(points, dtype=float)
    xy, t = pts[:, :2], pts[:, 2]
    keep = np.r_[True, np.any(np.diff(xy, axis=0) != 0, axis=1)]
    xy, t = xy[keep], t[keep]
    if len(xy) == 1:
        return np.array([[xy[0, 0], xy[0, 1], t[0]]])

    seg = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
    u = np.r_[0.0, np.cumsum(seg)]
    length = float(u[-1])
    m = max(2, int(np.ceil(length / step_mm)) + 1)
    ud = np.linspace(0.0, length, m)

    x = y = None
    if len(xy) >= 4:
        try:
            tck, _ = splprep([xy[:, 0], xy[:, 1]], u=u / length, s=0, k=3)
            x, y = splev(ud / length, tck)
            # safety: an interpolating spline can overshoot when points are very unevenly
            # spaced. If it strays far from the straight-line path, use the straight path.
            lx, ly = np.interp(ud, u, xy[:, 0]), np.interp(ud, u, xy[:, 1])
            # a real curve between two recorded points bulges at most about half their distance
            local = seg[np.clip(np.searchsorted(u, ud, side="right") - 1, 0, len(seg) - 1)]
            allowed = np.minimum(0.5 * local + 0.2, max_deviation_mm)
            if (not np.all(np.isfinite(x)) or not np.all(np.isfinite(y))
                    or bool(np.any(np.hypot(x - lx, y - ly) > allowed))):
                x = y = None
        except Exception:
            x = y = None
    if x is None:
        x = np.interp(ud, u, xy[:, 0])
        y = np.interp(ud, u, xy[:, 1])
    td = np.interp(ud, u, t)
    return np.column_stack([x, y, td])


def render_strokes(dense: list[np.ndarray], cfg: RenderConfig = RenderConfig()) -> Rendered:
    if not dense:
        raise ValueError("no strokes to render")
    allxy = np.vstack([d[:, :2] for d in dense])
    x0 = float(allxy[:, 0].min()) - cfg.pad_mm
    y0 = float(allxy[:, 1].min()) - cfg.pad_mm
    x1 = float(allxy[:, 0].max()) + cfg.pad_mm
    y1 = float(allxy[:, 1].max()) + cfg.pad_mm
    w = int(np.ceil((x1 - x0) * cfg.px_per_mm)) + 2
    h = int(np.ceil((y1 - y0) * cfg.px_per_mm)) + 2

    mask = np.zeros((h, w), dtype=np.uint8)
    thickness = max(1, int(round(cfg.pen_width_mm * cfg.px_per_mm)))
    for d in dense:
        px = np.rint((d[:, :2] - np.array([x0, y0])) * cfg.px_per_mm).astype(np.int32)
        if len(px) == 1:
            cv2.circle(mask, (int(px[0, 0]), int(px[0, 1])), max(1, thickness // 2), 255, -1)
        else:
            cv2.polylines(mask, [px.reshape(-1, 1, 2)], False, 255,
                          thickness=thickness, lineType=cv2.LINE_8)
    return Rendered(mask=mask, origin_mm=(x0, y0), px_per_mm=cfg.px_per_mm, dense=dense)
