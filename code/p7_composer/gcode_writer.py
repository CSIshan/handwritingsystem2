"""
P12 Stroke Optimizer + P13 CoreXY GRBL G-code Emitter
======================================================
Converts a ComposedPage (mm polylines) into clean, safe GRBL G-code ready for
a CoreXY pen plotter.

Features:
  - Supports BOTH servo pen-lift (`pen_mode="servo"`, M3 S<down> / M3 S<up>)
    AND stepper Z-axis pen-lift (`pen_mode="z"`, G1 Z<down> / G0 Z<up>).
  - Configurable coordinate origin:
      "bottom-left" (standard CNC/GRBL: Y_plotter = page_height - page_y)
      "top-left"    (Y_plotter = page_y)
  - Light RDP simplification (`simplify_tol_mm=0.06`) to remove redundant
    collinear points for smoother GRBL motion planning.
  - Per-pen grouping (inserts M0 pause comment if multiple pens are used).
  - Strict bed-bounds clamping/validation so the plotter never hits endstops.
  - Reports exact draw distance, travel distance, pen lifts, and estimated time.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

from .composer import ComposedDocument, ComposedPage, PageStroke


@dataclass
class GCodeConfig:
    # Bed / paper limits (mm)
    bed_width_mm:     float = 210.0
    bed_height_mm:    float = 297.0
    origin:           str   = "bottom-left"   # "bottom-left" (standard GRBL) | "top-left"
    offset_x_mm:      float = 0.0             # paper shift on plotter bed
    offset_y_mm:      float = 0.0

    # Motion speeds (mm/min)
    draw_feed:        float = 1800.0
    travel_feed:      float = 4000.0

    # Pen lift mechanism: "servo" (M3 S...) or "z" (G0/G1 Z...)
    pen_mode:         str   = "servo"
    servo_up:         int   = 0               # M3 S0 (or M5)
    servo_down:       int   = 90              # M3 S90
    z_up_mm:          float = 4.0
    z_down_mm:        float = 0.0
    z_feed:           float = 600.0
    pen_dwell_s:      float = 0.08            # pause after pen up/down so servo settles

    # Geometry cleanup
    simplify_tol_mm:  float = 0.06            # light RDP tolerance (0 disables)
    home_on_start:    bool  = False           # emit $H before plotting
    return_home:      bool  = True            # return to (0, 0) at end


@dataclass
class GCodeStats:
    n_strokes:        int
    n_points:         int
    draw_mm:          float
    travel_mm:        float
    est_minutes:      float
    pens:             List[str]
    clipped_points:   int = 0


def _rdp_simplify(pts: List[Tuple[float, float]], tol: float) -> List[Tuple[float, float]]:
    """Ramer-Douglas-Peucker simplification preserving endpoints."""
    if tol <= 0.0 or len(pts) <= 2:
        return pts

    # Iterative stack-based RDP (no recursion-limit issues on long strokes)
    keep = [False] * len(pts)
    keep[0] = keep[-1] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a <= 1:
            continue
        ax, ay = pts[a]
        bx, by = pts[b]
        dx, dy = bx - ax, by - ay
        seg_len = math.hypot(dx, dy)
        max_d = -1.0
        max_i = -1
        for i in range(a + 1, b):
            px, py = pts[i]
            if seg_len <= 1e-9:
                d = math.hypot(px - ax, py - ay)
            else:
                d = abs(dy * px - dx * py + bx * ay - by * ax) / seg_len
            if d > max_d:
                max_d = d
                max_i = i
        if max_d > tol and max_i >= 0:
            keep[max_i] = True
            stack.append((a, max_i))
            stack.append((max_i, b))

    return [p for p, k in zip(pts, keep) if k]


def _to_plotter_xy(
    x_mm: float,
    y_mm: float,
    page_h_mm: float,
    cfg: GCodeConfig,
) -> Tuple[float, float, bool]:
    """Map top-down page mm -> plotter bed mm, clamping safely to [0, bed]."""
    px = x_mm + cfg.offset_x_mm
    py = (page_h_mm - y_mm if cfg.origin == "bottom-left" else y_mm) + cfg.offset_y_mm
    clipped = False
    if px < 0.0 or px > cfg.bed_width_mm or py < 0.0 or py > cfg.bed_height_mm:
        clipped = True
        px = max(0.0, min(cfg.bed_width_mm, px))
        py = max(0.0, min(cfg.bed_height_mm, py))
    return px, py, clipped


def _pen_up_lines(cfg: GCodeConfig) -> List[str]:
    if cfg.pen_mode == "z":
        lines = [f"G0 Z{cfg.z_up_mm:.2f}"]
    else:
        lines = [f"M3 S{cfg.servo_up}"]
    if cfg.pen_dwell_s > 0:
        lines.append(f"G4 P{cfg.pen_dwell_s:.2f}")
    return lines


def _pen_down_lines(cfg: GCodeConfig) -> List[str]:
    if cfg.pen_mode == "z":
        lines = [f"G1 Z{cfg.z_down_mm:.2f} F{cfg.z_feed:.0f}"]
    else:
        lines = [f"M3 S{cfg.servo_down}"]
    if cfg.pen_dwell_s > 0:
        lines.append(f"G4 P{cfg.pen_dwell_s:.2f}")
    return lines


def _optimize_pen_strokes(strokes: List[PageStroke]) -> List[PageStroke]:
    """
    Preserve natural top-to-bottom reading order while lightly orienting
    short disconnected marks (like i-dots/t-bars) to minimize wasted travel.
    """
    out: List[PageStroke] = []
    cur = (0.0, 0.0)
    for st in strokes:
        pts = st.points
        if len(pts) < 2:
            continue
        # Only consider reversing very short marks (< 3.5 mm total length, e.g. dots/dashes);
        # keep real letter strokes in their learned natural writing direction!
        length = sum(
            math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
            for i in range(len(pts) - 1)
        )
        if length < 3.5:
            d_fwd = math.hypot(pts[0][0] - cur[0], pts[0][1] - cur[1])
            d_rev = math.hypot(pts[-1][0] - cur[0], pts[-1][1] - cur[1])
            if d_rev + 0.5 < d_fwd:
                pts = list(reversed(pts))
        out.append(PageStroke(points=pts, pen=st.pen, word=st.word))
        cur = pts[-1]
    return out


def generate_page_gcode(
    page: ComposedPage,
    cfg:  GCodeConfig | None = None,
) -> Tuple[str, GCodeStats]:
    """Convert one ComposedPage into GRBL G-code text + motion statistics."""
    cfg = cfg or GCodeConfig(bed_width_mm=page.width_mm, bed_height_mm=page.height_mm)

    lines = [
        f"; Handwriting Plotter — Page {page.index + 1} ({page.word_count} words)",
        f"; Page: {page.width_mm:.1f} x {page.height_mm:.1f} mm | Origin: {cfg.origin} | Pen: {cfg.pen_mode}",
        "G21 ; millimetres",
        "G90 ; absolute positioning",
    ]
    if cfg.home_on_start:
        lines.append("$H ; home plotter")
    lines.extend(_pen_up_lines(cfg))

    by_pen: Dict[str, List[PageStroke]] = defaultdict(list)
    for st in page.strokes:
        if len(st.points) >= 2:
            by_pen[st.pen].append(st)

    cur_x, cur_y = 0.0, 0.0
    total_draw = 0.0
    total_travel = 0.0
    total_strokes = 0
    total_points = 0
    clipped_count = 0
    pens_order = list(by_pen.keys())

    for pen_idx, pen_name in enumerate(pens_order):
        if pen_idx > 0:
            lines.append(f"; --- PEN CHANGE: insert '{pen_name}' pen ---")
            lines.append(f"G0 X0.000 Y0.000 F{cfg.travel_feed:.0f}")
            lines.append("M0 ; pause for pen swap")
            cur_x, cur_y = 0.0, 0.0
        else:
            lines.append(f"; --- Pen layer: {pen_name} ---")

        ordered = _optimize_pen_strokes(by_pen[pen_name])
        for st in ordered:
            simp = _rdp_simplify(st.points, cfg.simplify_tol_mm)
            if len(simp) < 2:
                continue

            mapped: List[Tuple[float, float]] = []
            for x_mm, y_mm in simp:
                px, py, clip = _to_plotter_xy(x_mm, y_mm, page.height_mm, cfg)
                if clip:
                    clipped_count += 1
                mapped.append((px, py))

            # Pen-up travel to stroke start
            sx, sy = mapped[0]
            total_travel += math.hypot(sx - cur_x, sy - cur_y)
            lines.append(f"G0 X{sx:.3f} Y{sy:.3f} F{cfg.travel_feed:.0f}")
            lines.extend(_pen_down_lines(cfg))

            # Pen-down drawing moves
            px_prev, py_prev = sx, sy
            for k, (px, py) in enumerate(mapped[1:]):
                total_draw += math.hypot(px - px_prev, py - py_prev)
                if k == 0:
                    lines.append(f"G1 X{px:.3f} Y{py:.3f} F{cfg.draw_feed:.0f}")
                else:
                    lines.append(f"G1 X{px:.3f} Y{py:.3f}")
                px_prev, py_prev = px, py

            lines.extend(_pen_up_lines(cfg))
            cur_x, cur_y = px_prev, py_prev
            total_strokes += 1
            total_points += len(mapped)

    if cfg.return_home:
        total_travel += math.hypot(cur_x, cur_y)
        lines.append(f"G0 X0.000 Y0.000 F{cfg.travel_feed:.0f}")
    if cfg.pen_mode == "servo":
        lines.append("M5 ; servo off")
    lines.append("M2 ; end of program")

    # Estimate plot time: draw + travel + 2 dwells per stroke
    draw_min = total_draw / max(cfg.draw_feed, 1.0)
    travel_min = total_travel / max(cfg.travel_feed, 1.0)
    dwell_min = (total_strokes * 2.0 * cfg.pen_dwell_s) / 60.0
    est_min = draw_min + travel_min + dwell_min

    stats = GCodeStats(
        n_strokes=total_strokes,
        n_points=total_points,
        draw_mm=round(total_draw, 1),
        travel_mm=round(total_travel, 1),
        est_minutes=round(est_min, 2),
        pens=pens_order,
        clipped_points=clipped_count,
    )
    return "\n".join(lines) + "\n", stats


def write_page_gcode(
    page:        ComposedPage,
    output_path: str | Path,
    cfg:         GCodeConfig | None = None,
) -> Tuple[Path, GCodeStats]:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    gcode, stats = generate_page_gcode(page, cfg)
    out.write_text(gcode, encoding="utf-8")
    return out, stats


def write_document_gcodes(
    doc:        ComposedDocument,
    output_dir: str | Path,
    prefix:     str = "page",
    cfg:        GCodeConfig | None = None,
) -> List[Tuple[Path, GCodeStats]]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results: List[Tuple[Path, GCodeStats]] = []
    for page in doc.pages:
        p = out_dir / f"{prefix}_{page.index + 1:02d}.gcode"
        results.append(write_page_gcode(page, p, cfg))
    return results
