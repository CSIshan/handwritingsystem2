"""
Preview & Evaluate the Trained Stroke Orderer on REAL Scanned Pages
===================================================================
Runs your tablet-trained `orderer.pt` on real scanned pages from `PagePipeline`
(using the real tilted `BaselineFrame`) and judges performance 4 ways:

  1. Automatic sanity metrics: decode rate, per-step confidence, pen-lift count,
     and expected-lift comparison (1 + i/j/t/f/x heuristic).
  2. Blind red-dot / green-dot check on pages 7-35 (your hand-placed start/end
     dots are NEVER given to the model, only checked afterward!).
  3. Rainbow time-map PNGs (blue=start -> green -> yellow -> red=end, arrows,
     dashed pen-lift jumps) saved for visual inspection.
  4. Animated "watch it write" GIFs so you can watch the pen draw your scanned
     words stroke by stroke.

Usage (from handwriting_work/code/):
    uv run python preview_scan_order.py ../dataset/scans/session1/page6.png
    uv run python preview_scan_order.py ../dataset/scans/session1/page7.png --gifs 20
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import cv2
import numpy as np

from p1_scan_pipeline.baseline_frame import BaselineFrame
from p1_scan_pipeline.corrector import load_clean_grayscale
from p1_scan_pipeline.page_pipeline import PagePipeline, WordRecord
from p1_scan_pipeline.stroke_orderer.infer import (
    load_model,
    order_pieces,
    visits_to_strokes,
)
from p1_scan_pipeline.stroke_orderer.pieces import SkeletonPieceExtractor

DEFAULT_MODEL = "../dataset/tablet/orderer.pt"
DEFAULT_OUT = "../dataset/order_preview"


def _rainbow_bgr(t: float) -> tuple[int, int, int]:
    """Map progress t in [0, 1] -> bright BGR: blue -> cyan -> green -> yellow -> red."""
    t = max(0.0, min(1.0, float(t)))
    # OpenCV HSV: H in [0..179]; 120=blue -> 90=cyan -> 60=green -> 30=yellow -> 0=red
    hue = int(round((1.0 - t) * 120.0))
    hsv = np.uint8([[[hue, 255, 255]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def _expected_lifts(label: str | None) -> int | None:
    """Rough cursive lift count: 1 main stroke + dots (i, j) + crossbars (t, f, x)."""
    if not label:
        return None
    low = label.lower()
    return 1 + sum(low.count(ch) for ch in ("i", "j", "t", "f", "x"))


def _nearest_marker_to_word(
    points_yx: list[tuple[int, int]],
    word_bbox_xyxy: tuple[int, int, int, int],
    margin_px: float,
    side: str = "any",
    px_per_mm: float = 9.6,
) -> tuple[float, float] | None:
    """Return (page_x, page_y) of the marker closest to a word's start/end zone.

    Restricting red start dots to the left side of the word (and green end dots
    to the right side) prevents stealing the neighbouring word's dot when a word
    has no dot of its own.
    """
    if not points_yx:
        return None
    x0, y0, x1, y1 = word_bbox_xyxy
    w = max(1.0, float(x1 - x0))
    if side == "left":
        zx0 = x0
        zx1 = min(float(x1), x0 + max(0.45 * w, 5.0 * px_per_mm))
    elif side == "right":
        zx0 = max(float(x0), x1 - max(0.55 * w, 5.0 * px_per_mm))
        zx1 = x1
    else:
        zx0, zx1 = x0, x1
    best = None
    best_d = margin_px
    for py, px in points_yx:
        dx = max(zx0 - px, 0.0, px - zx1)
        dy = max(y0 - py, 0.0, py - y1)
        d = math.hypot(dx, dy)
        if d <= best_d:
            best_d = d
            best = (float(px), float(py))
    return best


def _extract_word_pieces_mm(
    rec: WordRecord,
    frame: BaselineFrame,
    extractor: SkeletonPieceExtractor,
):
    """Extract skeleton pieces from a WordRecord and frame them in tilted baseline mm."""
    wc = rec.word.components[0]
    ox, oy = wc.origin_offset
    raw_pieces, report = extractor.extract(wc.mask)
    pieces_mm: list[np.ndarray] = []
    pieces_px: list[np.ndarray] = []
    start_kinds: list[str] = []
    end_kinds: list[str] = []
    closed_flags: list[bool] = []
    x_origin = float(rec.measure.x_start_px)

    for p in raw_pieces:
        pts = np.asarray(p.points, dtype=float)  # (N, 2) mask-local (x, y)
        page_x = pts[:, 0] + float(ox)
        page_y = pts[:, 1] + float(oy)
        x_mm, y_mm = frame.to_local_mm(page_x, page_y, x_origin)
        pieces_mm.append(np.column_stack([x_mm, y_mm]))
        pieces_px.append(pts)
        start_kinds.append(p.start_kind)
        end_kinds.append(p.end_kind)
        closed_flags.append(bool(p.closed))

    return pieces_mm, pieces_px, start_kinds, end_kinds, closed_flags, report


def _render_rainbow_png(
    mask: np.ndarray,
    strokes_px: list[np.ndarray],
    title: str,
    subtitle: str,
    gt_start_local: tuple[float, float] | None = None,
    gt_end_local: tuple[float, float] | None = None,
    scale: int = 4,
    pad: int = 12,
) -> np.ndarray:
    """Render one word's predicted stroke order in rainbow time color with arrows and lift jumps."""
    h, w = mask.shape
    sh, sw = h * scale, w * scale
    header_h = 42
    canvas_w = max(sw + 2 * pad, 420)
    canvas_h = header_h + sh + 2 * pad
    canvas = np.full((canvas_h, canvas_w, 3), 18, dtype=np.uint8)

    ox = (canvas_w - sw) // 2
    oy = header_h + pad

    # Faint ink background
    ink_bgr = cv2.cvtColor((mask > 0).astype(np.uint8) * 75, cv2.COLOR_GRAY2BGR)
    ink_up = cv2.resize(ink_bgr, (sw, sh), interpolation=cv2.INTER_NEAREST)
    canvas[oy:oy + sh, ox:ox + sw] = np.maximum(canvas[oy:oy + sh, ox:ox + sw], ink_up)

    def to_cv(pt_xy: np.ndarray) -> tuple[int, int]:
        return (int(round(ox + pt_xy[0] * scale)), int(round(oy + pt_xy[1] * scale)))

    # Flatten total polyline steps so rainbow color tracks cumulative writing progress
    total_segs = sum(max(1, len(s) - 1) for s in strokes_px)
    step_i = 0
    prev_end = None
    thick = max(2, scale // 2)

    for s_idx, st in enumerate(strokes_px):
        if len(st) == 0:
            continue
        p0 = to_cv(st[0])
        if prev_end is not None:
            # Dashed magenta pen-lift jump line
            x1, y1 = prev_end
            x2, y2 = p0
            dist = max(1.0, math.hypot(x2 - x1, y2 - y1))
            n_dash = max(2, int(dist // 10))
            for k in range(0, n_dash, 2):
                a = k / n_dash
                b = min(1.0, (k + 1) / n_dash)
                q1 = (int(round(x1 + (x2 - x1) * a)), int(round(y1 + (y2 - y1) * a)))
                q2 = (int(round(x1 + (x2 - x1) * b)), int(round(y1 + (y2 - y1) * b)))
                cv2.line(canvas, q1, q2, (220, 70, 220), 1, cv2.LINE_AA)
            cv2.putText(canvas, str(s_idx + 1), (p0[0] + 3, p0[1] - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (240, 140, 240), 1, cv2.LINE_AA)

        if len(st) == 1:
            col = _rainbow_bgr(step_i / max(1, total_segs))
            cv2.circle(canvas, p0, max(3, scale), col, -1)
            step_i += 1
        else:
            arrow_every = max(8, len(st) // 3)
            for j in range(len(st) - 1):
                col = _rainbow_bgr(step_i / max(1, total_segs))
                a_pt = to_cv(st[j])
                b_pt = to_cv(st[j + 1])
                cv2.line(canvas, a_pt, b_pt, col, thick, cv2.LINE_AA)
                if j > 0 and j % arrow_every == 0:
                    prev_a = to_cv(st[max(0, j - 3)])
                    if math.hypot(b_pt[0] - prev_a[0], b_pt[1] - prev_a[1]) >= 4:
                        cv2.arrowedLine(canvas, prev_a, b_pt, col, max(1, thick - 1),
                                        cv2.LINE_AA, tipLength=0.45)
                step_i += 1
        prev_end = to_cv(st[-1])

    # Mark predicted start (green filled circle) and end (red X)
    if strokes_px and len(strokes_px[0]) > 0:
        sp = to_cv(strokes_px[0][0])
        cv2.circle(canvas, sp, max(4, scale + 1), (0, 255, 80), -1)
        cv2.circle(canvas, sp, max(5, scale + 2), (255, 255, 255), 1)
    if strokes_px and len(strokes_px[-1]) > 0:
        ep = to_cv(strokes_px[-1][-1])
        r = max(4, scale + 1)
        cv2.line(canvas, (ep[0] - r, ep[1] - r), (ep[0] + r, ep[1] + r), (60, 60, 255), 2, cv2.LINE_AA)
        cv2.line(canvas, (ep[0] - r, ep[1] + r), (ep[0] + r, ep[1] - r), (60, 60, 255), 2, cv2.LINE_AA)

    # Mark ground-truth red/green dots (hollow white/cyan rings) when available on pages 7-35
    if gt_start_local is not None:
        gp = to_cv(np.array(gt_start_local))
        cv2.circle(canvas, gp, max(6, scale + 3), (255, 255, 255), 2, cv2.LINE_AA)
    if gt_end_local is not None:
        ge = to_cv(np.array(gt_end_local))
        cv2.circle(canvas, ge, max(6, scale + 3), (255, 255, 0), 1, cv2.LINE_AA)

    cv2.putText(canvas, title, (10, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(canvas, subtitle, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 225, 170), 1, cv2.LINE_AA)
    return canvas


def _save_animated_gif(
    mask: np.ndarray,
    strokes_px: list[np.ndarray],
    title: str,
    out_path: Path,
    scale: int = 3,
    pad: int = 10,
    max_frames: int = 75,
) -> bool:
    """Save an animated 'watch it write' GIF of the predicted stroke order."""
    try:
        from PIL import Image
    except ImportError:
        return False

    h, w = mask.shape
    sh, sw = h * scale, w * scale
    header_h = 28
    canvas_w = max(sw + 2 * pad, 320)
    canvas_h = header_h + sh + 2 * pad
    ox = (canvas_w - sw) // 2
    oy = header_h + pad

    base = np.full((canvas_h, canvas_w, 3), 18, dtype=np.uint8)
    ink_bgr = cv2.cvtColor((mask > 0).astype(np.uint8) * 65, cv2.COLOR_GRAY2BGR)
    ink_up = cv2.resize(ink_bgr, (sw, sh), interpolation=cv2.INTER_NEAREST)
    base[oy:oy + sh, ox:ox + sw] = np.maximum(base[oy:oy + sh, ox:ox + sw], ink_up)
    cv2.putText(base, title, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv2.LINE_AA)

    # Build ordered drawing events: (pt_a, pt_b, is_jump)
    events: list[tuple[tuple[int, int], tuple[int, int], bool]] = []
    prev_pt = None
    for st in strokes_px:
        if len(st) == 0:
            continue
        p0 = (int(round(ox + st[0, 0] * scale)), int(round(oy + st[0, 1] * scale)))
        if prev_pt is not None:
            events.append((prev_pt, p0, True))
        if len(st) == 1:
            events.append((p0, p0, False))
            prev_pt = p0
        else:
            cur = p0
            for j in range(1, len(st)):
                nxt = (int(round(ox + st[j, 0] * scale)), int(round(oy + st[j, 1] * scale)))
                events.append((cur, nxt, False))
                cur = nxt
            prev_pt = cur

    if not events:
        return False

    stride = max(1, math.ceil(len(events) / max_frames))
    work = base.copy()
    thick = max(2, scale // 2)
    frames = []
    durations = []

    for idx, (a, b, is_jump) in enumerate(events):
        if is_jump:
            cv2.line(work, a, b, (140, 50, 140), 1, cv2.LINE_AA)
        else:
            col = _rainbow_bgr(idx / max(1, len(events) - 1))
            if a == b:
                cv2.circle(work, a, max(2, thick), col, -1)
            else:
                cv2.line(work, a, b, col, thick, cv2.LINE_AA)

        if idx % stride == 0 or idx == len(events) - 1:
            frame = work.copy()
            # Glowing pen tip
            cv2.circle(frame, b, max(3, scale + 1), (0, 255, 255), -1)
            cv2.circle(frame, b, max(4, scale + 2), (255, 255, 255), 1)
            frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            durations.append(55)

    # Hold the finished word cleanly without the pen cursor for ~1.2 s
    frames.append(Image.fromarray(cv2.cvtColor(work, cv2.COLOR_BGR2RGB)))
    durations.append(1200)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        str(out_path),
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=False,
    )
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("page", help="scanned page image (e.g. ../dataset/scans/session1/page6.png)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--beam", type=int, default=10)
    ap.add_argument("--decode-mode", choices=["standard", "bridge-guard", "bridge-split"], default="standard")
    ap.add_argument("--device", default="auto", help="auto (cuda if available else cpu), cuda, mps, or cpu")
    ap.add_argument("--dpi", type=float, default=None)
    ap.add_argument("--gifs", type=int, default=15, help="number of animated GIFs to save (mix of best/mid/worst conf)")
    ap.add_argument("--all-pngs", action="store_true", help="save rainbow PNG for every word (default: all words)")
    args = ap.parse_args()

    from p1_scan_pipeline.stroke_orderer.train import pick_device
    device = pick_device(args.device)

    page_path = Path(args.page)
    model_path = Path(args.model)
    if not model_path.exists():
        raise SystemExit(f"Trained model not found: {model_path}")

    print(f"Loading model: {model_path} (device={device}, mode={args.decode_mode})")
    model = load_model(str(model_path), device=device)

    # Detect any hand-placed red/green dots for blind evaluation (NEVER passed to the model)
    _, markers = load_clean_grayscale(page_path, strip_markers=True)
    gt_starts = markers.start_points if markers else []
    gt_ends = markers.end_points if markers else []

    print(f"Running PagePipeline on {page_path.name} ...")
    page_res = PagePipeline().process_with_wordlist(str(page_path), dpi=args.dpi)
    px_per_mm = page_res.scale.px_per_mm
    extractor = SkeletonPieceExtractor(px_per_mm=px_per_mm)
    frames_by_row = {
        row.row_index: BaselineFrame.from_row(row, px_per_mm)
        for row in page_res.rows if row.baseline_y is not None
    }

    out_dir = Path(args.out) / page_path.stem
    png_dir = out_dir / "rainbow"
    gif_dir = out_dir / "gifs"
    for d in (png_dir, gif_dir):
        if d.exists():
            for old in d.iterdir():
                if old.is_file():
                    old.unlink()
    png_dir.mkdir(parents=True, exist_ok=True)
    gif_dir.mkdir(parents=True, exist_ok=True)

    print(f"Scale: {px_per_mm:.3f} px/mm | words: {len(page_res.records)} | "
          f"blind red dots: {len(gt_starts)} | blind green dots: {len(gt_ends)}\n")
    print(f"{'#':>3} | {'word':<16} | {'pcs':>3} | {'steps':>5} | {'conf':>6} | {'lifts':>5} | {'exp':>3} | {'red_err':>7} | {'grn_err':>7}")
    print("-" * 82)

    records_summary = []
    render_items = []
    decode_ok = 0
    decode_fail = 0
    red_hits_2_5mm = 0
    red_total = 0
    green_hits_2_5mm = 0
    green_total = 0

    for idx, rec in enumerate(page_res.records, 1):
        label = rec.label or f"r{rec.row_index}_w{rec.word_index}"
        frame = frames_by_row.get(rec.row_index)
        if frame is None or rec.measure is None:
            decode_fail += 1
            print(f"{idx:3d} | {label:<16} | no baseline")
            continue

        pieces_mm, pieces_px, sk, ek, cl, rep = _extract_word_pieces_mm(rec, frame, extractor)
        if not pieces_mm:
            decode_fail += 1
            print(f"{idx:3d} | {label:<16} | 0 pieces")
            continue

        res = order_pieces(model, pieces_mm, sk, ek, cl, beam=args.beam, device=device,
                           text=rec.label or "", decode_mode=args.decode_mode)
        if res is None:
            decode_fail += 1
            print(f"{idx:3d} | {label:<16} | {len(pieces_mm):3d} | FAILED")
            continue

        decode_ok += 1
        avg_conf = math.exp(res.logp / (len(res.visits) + 1))
        strokes_mm = visits_to_strokes(pieces_mm, res.visits, tol_mm=1.0)
        strokes_px = visits_to_strokes(pieces_px, res.visits, tol_mm=1.0 * px_per_mm)
        n_lifts = len(strokes_mm)
        exp_l = _expected_lifts(rec.label)

        # Blind start/end dot check (pages 7-35)
        wc = rec.word.components[0]
        ox, oy = wc.origin_offset
        mh, mw = wc.mask.shape
        word_bbox = (ox, oy, ox + mw, oy + mh)
        gt_s = _nearest_marker_to_word(
            gt_starts, word_bbox, margin_px=2.5 * px_per_mm, side="left", px_per_mm=px_per_mm,
        )
        gt_e = _nearest_marker_to_word(
            gt_ends, word_bbox, margin_px=2.5 * px_per_mm, side="right", px_per_mm=px_per_mm,
        )

        red_err_mm = None
        gt_s_local = None
        if gt_s is not None and strokes_px:
            pred_start_page = (strokes_px[0][0, 0] + ox, strokes_px[0][0, 1] + oy)
            red_err_mm = math.hypot(pred_start_page[0] - gt_s[0], pred_start_page[1] - gt_s[1]) / px_per_mm
            red_total += 1
            if red_err_mm <= 2.5:
                red_hits_2_5mm += 1
            gt_s_local = (gt_s[0] - ox, gt_s[1] - oy)

        grn_err_mm = None
        gt_e_local = None
        if gt_e is not None and strokes_px:
            # Check min distance against both the very last stroke end AND the longest (main cursive body) stroke end
            longest = max(strokes_px, key=lambda s: len(s))
            cand_ends = [
                (strokes_px[-1][-1, 0] + ox, strokes_px[-1][-1, 1] + oy),
                (longest[-1, 0] + ox, longest[-1, 1] + oy),
            ]
            grn_err_mm = min(math.hypot(cx - gt_e[0], cy - gt_e[1]) for cx, cy in cand_ends) / px_per_mm
            green_total += 1
            if grn_err_mm <= 2.5:
                green_hits_2_5mm += 1
            gt_e_local = (gt_e[0] - ox, gt_e[1] - oy)

        red_str = "-" if red_err_mm is None else f"{red_err_mm:5.2f}mm"
        grn_str = "-" if grn_err_mm is None else f"{grn_err_mm:5.2f}mm"
        exp_str = "-" if exp_l is None else str(exp_l)
        print(f"{idx:3d} | {label:<16} | {len(pieces_mm):3d} | {len(res.visits):5d} | "
              f"{avg_conf:5.1%} | {n_lifts:5d} | {exp_str:>3} | {red_str:>7} | {grn_str:>7}")

        safe_label = "".join(ch if ch.isalnum() else "_" for ch in label)
        title = f"#{idx} {label}   conf={avg_conf:.1%}   strokes={n_lifts} (exp {exp_str})"
        sub = f"pieces={len(pieces_mm)}  visits={len(res.visits)}"
        if red_err_mm is not None:
            sub += f"  red_err={red_err_mm:.2f}mm"
        if grn_err_mm is not None:
            sub += f"  grn_err={grn_err_mm:.2f}mm"

        png = _render_rainbow_png(wc.mask, strokes_px, title, sub, gt_s_local, gt_e_local)
        cv2.imwrite(str(png_dir / f"{idx:02d}_{safe_label}_c{int(round(avg_conf * 100))}.png"), png)

        rec_info = {
            "index": idx, "label": label, "n_pieces": len(pieces_mm), "n_visits": len(res.visits),
            "avg_step_conf": round(avg_conf, 4), "n_strokes": n_lifts, "expected_strokes": exp_l,
            "red_start_err_mm": None if red_err_mm is None else round(red_err_mm, 3),
            "green_end_err_mm": None if grn_err_mm is None else round(grn_err_mm, 3),
        }
        records_summary.append(rec_info)
        render_items.append((avg_conf, idx, safe_label, label, wc.mask, strokes_px))

    # Save animated GIFs for a balanced sample: lowest-conf, median-conf, and highest-conf words
    n_gifs = min(args.gifs, len(render_items))
    gif_saved = 0
    if n_gifs > 0:
        ranked = sorted(render_items, key=lambda x: x[0])
        third = max(1, n_gifs // 3)
        chosen = ranked[:third] + ranked[len(ranked) // 2 - third // 2 : len(ranked) // 2 - third // 2 + third] + ranked[- (n_gifs - 2 * third):]
        # Deduplicate while preserving order
        seen_idx = set()
        for conf, idx, safe_label, label, mask, strokes_px in chosen:
            if idx in seen_idx:
                continue
            seen_idx.add(idx)
            tag = "low" if conf < 0.80 else ("mid" if conf < 0.90 else "hi")
            ok = _save_animated_gif(
                mask, strokes_px, f"#{idx} {label} ({conf:.0%}, {len(strokes_px)} strokes)",
                gif_dir / f"{tag}_{idx:02d}_{safe_label}.gif",
            )
            if ok:
                gif_saved += 1

    # Summary block
    confs = [r["avg_step_conf"] for r in records_summary]
    lifts = [r["n_strokes"] for r in records_summary]
    summary = {
        "page": page_path.name,
        "words_total": len(page_res.records),
        "decoded_ok": decode_ok,
        "decode_failed": decode_fail,
        "median_step_conf": round(statistics.median(confs), 4) if confs else None,
        "min_step_conf": round(min(confs), 4) if confs else None,
        "median_strokes_per_word": round(statistics.median(lifts), 2) if lifts else None,
        "red_start_within_2_5mm": f"{red_hits_2_5mm}/{red_total} ({red_hits_2_5mm / red_total:.1%})" if red_total else "no red dots on page",
        "green_end_within_2_5mm": f"{green_hits_2_5mm}/{green_total} ({green_hits_2_5mm / green_total:.1%})" if green_total else "no green dots on page",
        "words": records_summary,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n== Real-scan ordering summary ==")
    print(f"Decoded: {decode_ok}/{len(page_res.records)} (failed: {decode_fail})")
    if confs:
        print(f"Per-step confidence: median={statistics.median(confs):.1%}, min={min(confs):.1%}, max={max(confs):.1%}")
        print(f"Predicted strokes/word: median={statistics.median(lifts):.1f}, max={max(lifts)}")
    if red_total:
        print(f"Blind RED start-dot hit (<=2.5 mm):   {red_hits_2_5mm}/{red_total} ({red_hits_2_5mm / red_total:.1%})")
    if green_total:
        print(f"Blind GREEN end-dot hit (<=2.5 mm):   {green_hits_2_5mm}/{green_total} ({green_hits_2_5mm / green_total:.1%})")
    print(f"\nSaved {len(records_summary)} rainbow PNGs -> {png_dir}")
    print(f"Saved {gif_saved} animated GIFs        -> {gif_dir}")
    print(f"Saved JSON summary                     -> {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
