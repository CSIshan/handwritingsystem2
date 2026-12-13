"""
Compare Rendered Tablet Words vs Real Scanned Words (Side-by-Side & Stats)
==========================================================================
Measures every domain-gap dimension between your tablet training renders and
real scanned words from PagePipeline, and saves a 1:1 scale visual comparison
sheet so you can see whether they look like identical twins or different styles.

Usage (from handwriting_work/code/):
    uv run python compare_tablet_vs_scan.py ../dataset/scans/session1/page7.png
    uv run python compare_tablet_vs_scan.py ../dataset/scans/session1/page6.png --count 8
"""
from __future__ import annotations

import argparse
import math
import statistics
from pathlib import Path

import cv2
import numpy as np

from p1_scan_pipeline.curve_fitter import HybridExtractor, estimate_stroke_width
from p1_scan_pipeline.page_pipeline import PagePipeline
from p1_scan_pipeline.stroke_orderer.pieces import SkeletonPieceExtractor
from p1_scan_pipeline.stroke_orderer.render import RenderConfig, dense_resample, render_strokes
from p1_scan_pipeline.stroke_orderer.tablet.loader import load_all
from p1_scan_pipeline.stroke_orderer.tablet.validate import has_errors, validate_word

DEFAULT_RAW = "../dataset/tablet/raw"
DEFAULT_OUT = "../dataset/order_preview/tablet_vs_scan.png"


def _measure_mask_stats(mask: np.ndarray, text: str, px_per_mm: float,
                        extractor: SkeletonPieceExtractor, hyb: HybridExtractor) -> dict:
    """Measure stroke width, slant, pieces/letter, loops, and dimensions on one word mask."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return {}
    w_mm = (int(xs.max()) - int(xs.min()) + 1) / px_per_mm
    h_mm = (int(ys.max()) - int(ys.min()) + 1) / px_per_mm

    skel = hyb.extract(mask)
    hw_px = estimate_stroke_width(mask, skel) if np.any(skel) else 1.0
    stroke_w_mm = (2.0 * hw_px) / px_per_mm

    pieces, _ = extractor.extract(mask)
    n_chars = max(1, len(text.strip()))
    n_closed = sum(1 for p in pieces if p.closed)
    n_loops = 0
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is not None:
        for idx, h_row in enumerate(hierarchy[0]):
            if h_row[3] != -1 and cv2.contourArea(contours[idx]) >= 6:
                n_loops += 1

    # Estimate cursive slant angle from steep segments (|dy| > |dx|, length >= 1.5mm)
    slants = []
    for p in pieces:
        if len(p.points) < 3 or p.length < 1.5 * px_per_mm:
            continue
        dx = float(p.points[-1, 0] - p.points[0, 0])
        dy = float(p.points[-1, 1] - p.points[0, 1])  # y grows down
        if abs(dy) > abs(dx) and abs(dy) > 1e-3:
            # Make vector point UPWARD (dy < 0) so right-leaning cursive slant is POSITIVE deg
            if dy > 0:
                dx, dy = -dx, -dy
            angle_deg = math.degrees(math.atan2(dx, -dy))
            slants.append(angle_deg)

    return {
        "text": text,
        "n_chars": n_chars,
        "w_mm": w_mm,
        "w_per_char": w_mm / n_chars,
        "h_mm": h_mm,
        "stroke_w_px": 2.0 * hw_px,
        "stroke_w_mm": stroke_w_mm,
        "pieces": len(pieces),
        "pieces_per_char": len(pieces) / n_chars,
        "loops": n_loops,
        "closed_pieces": n_closed,
        "slant_deg": statistics.median(slants) if slants else None,
        "mask": mask,
        "skel": skel,
    }


def _render_tile(mask: np.ndarray, skel: np.ndarray, label: str, scale: int = 3,
                 tile_w: int = 560, tile_h: int = 165) -> np.ndarray:
    """Render ink mask (dark grey) + Hybrid skeleton (bright green) at fixed 1:1 scale."""
    canvas = np.full((tile_h, tile_w, 3), 20, dtype=np.uint8)
    h, w = mask.shape
    sh, sw = h * scale, w * scale

    vis = np.zeros((h, w, 3), dtype=np.uint8)
    vis[mask > 0] = (105, 105, 105)
    vis[skel > 0] = (0, 255, 120)
    up = cv2.resize(vis, (sw, sh), interpolation=cv2.INTER_NEAREST)

    # Fit inside tile without distorting aspect ratio (clip only if huge)
    oy = 28 + max(0, (tile_h - 32 - sh) // 2)
    ox = 12
    ch = min(sh, tile_h - oy - 4)
    cw = min(sw, tile_w - ox - 4)
    if ch > 0 and cw > 0:
        canvas[oy:oy + ch, ox:ox + cw] = up[:ch, :cw]
    cv2.putText(canvas, label, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (235, 235, 235), 1, cv2.LINE_AA)
    return canvas


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("page", help="real scanned page (e.g. ../dataset/scans/session1/page7.png)")
    ap.add_argument("--raw", default=DEFAULT_RAW)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--count", type=int, default=7, help="number of side-by-side rows to draw")
    ap.add_argument("--pen-width-mm", type=float, default=0.45, help="tablet render pen width to test")
    ap.add_argument("--x-stretch", type=float, default=1.0, help="test horizontal stretch on tablet words (e.g. 1.48)")
    ap.add_argument("--slant-deg", type=float, default=0.0, help="test right-leaning cursive shear in deg (e.g. 17)")
    args = ap.parse_args()

    # 1. Measure real scanned page
    page_res = PagePipeline().process_with_wordlist(args.page)
    px_per_mm = page_res.scale.px_per_mm
    extractor = SkeletonPieceExtractor(px_per_mm=px_per_mm)
    hyb = HybridExtractor()

    scan_stats = []
    for rec in page_res.records:
        if not rec.label:
            continue
        wc = rec.word.components[0]
        st = _measure_mask_stats(wc.mask, rec.label, px_per_mm, extractor, hyb)
        if st:
            scan_stats.append(st)

    # 2. Measure rendered tablet words at the EXACT SAME px_per_mm
    words, _ = load_all(args.raw)
    good = [w for w in words if not has_errors(validate_word(w))]
    rcfg = RenderConfig(px_per_mm=px_per_mm, pen_width_mm=args.pen_width_mm)

    tab_stats = []
    shear = math.tan(math.radians(args.slant_deg))
    for w in good:
        all_pts = np.vstack([s.points[:, :2] for s in w.strokes if len(s.points)])
        cx, cy = float(all_pts[:, 0].mean()), float(all_pts[:, 1].mean())
        strokes = []
        for s in w.strokes:
            pts = s.points.copy()
            x = (pts[:, 0] - cx) * args.x_stretch
            y = pts[:, 1] - cy
            # In y-down coords, y < 0 is above center; subtracting shear*y leans tops to the RIGHT
            pts[:, 0] = cx + x - shear * y
            strokes.append(pts)
        dense = [dense_resample(s, rcfg.dense_step_mm) for s in strokes]
        rendered = render_strokes(dense, rcfg)
        st = _measure_mask_stats(rendered.mask, w.text, px_per_mm, extractor, hyb)
        if st:
            tab_stats.append(st)

    # 3. Print comparison table
    def _med(items, key):
        vals = [it[key] for it in items if it.get(key) is not None]
        return statistics.median(vals) if vals else float("nan")

    print(f"Scale: {px_per_mm:.3f} px/mm | Tablet n={len(tab_stats)} (pen={args.pen_width_mm:.2f}mm, "
          f"x_stretch={args.x_stretch:.2f}, slant={args.slant_deg:+.1f}deg) "
          f"| Scan ({Path(args.page).name}) n={len(scan_stats)}\n")
    print(f"{'Metric':<22s} | {'Tablet (med)':>12s} | {'Scan (med)':>12s} | {'Scan / Tablet':>13s}")
    print("-" * 68)
    for label, key in [
        ("width_mm / letter",  "w_per_char"),
        ("total height_mm",    "h_mm"),
        ("stroke_width_mm",    "stroke_w_mm"),
        ("stroke_width_px",    "stroke_w_px"),
        ("pieces / letter",    "pieces_per_char"),
        ("enclosed loops",     "loops"),
        ("slant_deg (+right)", "slant_deg"),
    ]:
        tm = _med(tab_stats, key)
        sm = _med(scan_stats, key)
        ratio = f"{sm / tm:.2f}x" if (tm and not math.isnan(tm) and not math.isnan(sm) and key != "slant_deg") else f"{sm - tm:+.1f} deg"
        print(f"{label:<22s} | {tm:12.2f} | {sm:12.2f} | {ratio:>13s}")

    # 4. Build 1:1 visual side-by-side sheet (same letter length per row!)
    scan_by_len = {}
    for st in scan_stats:
        scan_by_len.setdefault(st["n_chars"], []).append(st)

    pairs = []
    used_scan = set()
    for st in tab_stats:
        cands = [s for s in scan_by_len.get(st["n_chars"], []) if id(s) not in used_scan]
        if cands and st["n_chars"] >= 5:
            pick = cands[0]
            used_scan.add(id(pick))
            pairs.append((st, pick))
            if len(pairs) >= args.count:
                break

    if pairs:
        scale = 3
        tile_w = max(560, int(max(max(a["mask"].shape[1], b["mask"].shape[1]) for a, b in pairs) * scale + 28))
        tile_h = max(150, int(max(max(a["mask"].shape[0], b["mask"].shape[0]) for a, b in pairs) * scale + 40))
        header = np.full((34, tile_w * 2 + 4, 3), 35, dtype=np.uint8)
        cv2.putText(header, f"TABLET RENDER (pen={args.pen_width_mm:.2f}mm, x={args.x_stretch:.2f}x, slant={args.slant_deg:+.0f}deg)",
                    (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (140, 230, 255), 1, cv2.LINE_AA)
        cv2.putText(header, f"REAL PAPER SCAN ({Path(args.page).name}) — 1:1 SAME SCALE",
                    (tile_w + 16, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (140, 255, 160), 1, cv2.LINE_AA)
        rows = [header]
        vsep = np.full((tile_h, 4, 3), 160, dtype=np.uint8)
        hsep = np.full((2, tile_w * 2 + 4, 3), 90, dtype=np.uint8)
        for t_st, s_st in pairs:
            tl = (f"TABLET '{t_st['text']}' ({t_st['n_chars']}ch)  w={t_st['w_mm']:.1f}mm  "
                  f"sw={t_st['stroke_w_mm']:.2f}mm  pcs={t_st['pieces']}  loops={t_st['loops']}")
            sl = (f"SCAN   '{s_st['text']}' ({s_st['n_chars']}ch)  w={s_st['w_mm']:.1f}mm  "
                  f"sw={s_st['stroke_w_mm']:.2f}mm  pcs={s_st['pieces']}  loops={s_st['loops']}")
            left = _render_tile(t_st["mask"], t_st["skel"], tl, scale=scale, tile_w=tile_w, tile_h=tile_h)
            right = _render_tile(s_st["mask"], s_st["skel"], sl, scale=scale, tile_w=tile_w, tile_h=tile_h)
            rows.append(np.hstack([left, vsep, right]))
            rows.append(hsep)

        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), np.vstack(rows[:-1]))
        print(f"\nSaved 1:1 visual comparison sheet ({len(pairs)} pairs) -> {out_path}")


if __name__ == "__main__":
    main()
