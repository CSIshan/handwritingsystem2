"""
P9 SVG Page Composer
=====================
Renders ComposedPage / ComposedDocument into true-scale millimeter A4 SVGs
(`width="210mm" height="297mm" viewBox="0 0 210 297"`), grouped by pen color.

Optional `ruled=True` draws faint light-blue notebook guide lines (visual only;
never exported to G-code).
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

from .composer import ComposedDocument, ComposedPage, PageStroke


PEN_COLORS: Dict[str, str] = {
    "black":  "#181a1f",
    "blue":   "#1640a8",
    "red":    "#b82020",
    "green":  "#1b6e38",
    "purple": "#5e2d8c",
}


def _polyline_to_path_d(pts: List[tuple[float, float]]) -> str:
    if not pts:
        return ""
    parts = [f"M {pts[0][0]:.2f} {pts[0][1]:.2f}"]
    for x, y in pts[1:]:
        parts.append(f"L {x:.2f} {y:.2f}")
    return " ".join(parts)


def render_page_svg(
    page:          ComposedPage,
    stroke_width:  float = 0.42,   # mm (standard 0.4-0.5mm ballpoint/gel pen)
    ruled:         bool  = False,
    margin_left:   float = 20.0,
    margin_right:  float = 20.0,
    margin_bottom: float = 20.0,
    line_pitch:    Optional[float] = None,
    paper_bg:      str   = "#fdfcf8",
) -> str:
    """Return a complete true-scale millimeter SVG string for one ComposedPage."""
    w, h = page.width_mm, page.height_mm
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{w:.1f}mm" height="{h:.1f}mm" viewBox="0 0 {w:.1f} {h:.1f}">',
        f'  <rect x="0" y="0" width="{w:.1f}" height="{h:.1f}" fill="{paper_bg}"/>',
    ]

    if ruled:
        lines.append('  <g id="ruled-guides" stroke="#cfe0f5" stroke-width="0.2">')
        if line_pitch is not None and line_pitch > 0 and page.baseline_ys:
            # Draw full uniform notebook grid aligned to the first baseline
            y_cur = page.baseline_ys[0]
            y_limit = h - margin_bottom + 0.5
            while y_cur <= y_limit:
                lines.append(f'    <line x1="0" y1="{y_cur:.2f}" x2="{w:.1f}" y2="{y_cur:.2f}"/>')
                y_cur += line_pitch
        else:
            for by in page.baseline_ys:
                lines.append(f'    <line x1="0" y1="{by:.2f}" x2="{w:.1f}" y2="{by:.2f}"/>')
        # Subtle vertical red margin line like notebook paper
        lines.append(
            f'    <line x1="{margin_left:.2f}" y1="0" x2="{margin_left:.2f}" '
            f'y2="{h:.1f}" stroke="#f0c8c8" stroke-width="0.25"/>'
        )
        lines.append('  </g>')

    by_pen: Dict[str, List[PageStroke]] = defaultdict(list)
    for st in page.strokes:
        if st.points:
            by_pen[st.pen].append(st)

    for pen_name, pen_strokes in by_pen.items():
        color = PEN_COLORS.get(pen_name.lower(), pen_name if pen_name.startswith("#") else "#181a1f")
        lines.append(
            f'  <g id="pen-{pen_name}" fill="none" stroke="{color}" '
            f'stroke-width="{stroke_width:.2f}" stroke-linecap="round" stroke-linejoin="round">'
        )
        # Combine strokes per pen into compact <path> chunks (or 1 path per stroke for clarity)
        for st in pen_strokes:
            d = _polyline_to_path_d(st.points)
            if d:
                lines.append(f'    <path d="{d}"/>')
        lines.append('  </g>')

    lines.append('</svg>')
    return "\n".join(lines) + "\n"


def write_page_svg(
    page:          ComposedPage,
    output_path:   str | Path,
    stroke_width:  float = 0.42,
    ruled:         bool  = False,
    margin_left:   float = 20.0,
    margin_right:  float = 20.0,
    margin_bottom: float = 20.0,
    line_pitch:    Optional[float] = None,
) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    svg = render_page_svg(
        page,
        stroke_width=stroke_width,
        ruled=ruled,
        margin_left=margin_left,
        margin_right=margin_right,
        margin_bottom=margin_bottom,
        line_pitch=line_pitch,
    )
    out.write_text(svg, encoding="utf-8")
    return out


def write_document_svgs(
    doc:          ComposedDocument,
    output_dir:   str | Path,
    prefix:       str   = "page",
    stroke_width: float = 0.42,
    ruled:        bool  = False,
) -> List[Path]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []
    for page in doc.pages:
        p = out_dir / f"{prefix}_{page.index + 1:02d}.svg"
        write_page_svg(
            page,
            p,
            stroke_width=stroke_width,
            ruled=ruled,
            margin_left=doc.config.margin_left,
            margin_right=doc.config.margin_right,
            margin_bottom=doc.config.margin_bottom,
            line_pitch=doc.config.line_pitch,
        )
        paths.append(p)
    return paths
