"""
Sequence Builder: P1 Scans + Paper-Aligned Tablet -> P3 Training Dataset
=========================================================================
Builds clean, uniform-step, baseline-relative (dx, dy, pen_up) stroke sequences
for P3 (`HandwritingModel`) from TWO complementary sources:

  1. Real scanned pages (PagePipeline + healed binarize + trained stroke orderer),
     strictly filtered by confidence & lift sanity so zero messy orders enter P3.
     Per-page ordered results are cached in `--page-cache` so re-filtering or
     re-running is instant.
  2. Paper-aligned Wacom tablet words (100% ground-truth stroke order, aligned
     to paper proportions via RenderConfig x_stretch=1.48, slant_deg=13.5, and
     multi-word group baselines).

Outputs (in `--out`, default `../dataset/training`):
  - train.json / val.json            (combined scan + tablet, word-level split)
  - train_scans.json / val_scans.json (scans-only split for optional fine-tuning)
  - vocab.json                       (character -> ID vocabulary)
  - stats.json                       (corpus percentile distributions)
  - build_summary.json               (counts, drop reasons, length percentiles)
  - preview_samples.svg              (visual sanity sheet: 10 scan + 10 tablet words
                                      reconstructed directly from saved deltas!)

Usage (from handwriting_work/code/):
    uv run python sequence_builder.py --model ../dataset/tablet/orderer_rnn_chunks.pt
    uv run python sequence_builder.py --model ../dataset/tablet/orderer_rnn_chunks.pt --scans-only
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np

from p1_scan_pipeline.baseline_frame import BaselineFrame
from p1_scan_pipeline.page_pipeline import PagePipeline, WordRecord
from p1_scan_pipeline.stroke_orderer.dataset import compute_group_baselines
from p1_scan_pipeline.stroke_orderer.infer import (
    load_model,
    order_pieces,
    visits_to_strokes,
)
from p1_scan_pipeline.stroke_orderer.pieces import SkeletonPieceExtractor
from p1_scan_pipeline.stroke_orderer.render import RenderConfig
from p1_scan_pipeline.stroke_orderer.sample import (
    _align_to_scan_domain,
    estimate_baseline_default,
)
from p1_scan_pipeline.stroke_orderer.tablet.loader import load_all
from p1_scan_pipeline.stroke_orderer.tablet.validate import has_errors, validate_word
from p1_scan_pipeline.stroke_orderer.train import pick_device
from p3_training.prep import (
    build_vocab,
    compute_corpus_stats,
    deduplicate,
    split_records_by_word,
)
from p4_inference.engine import StrokePoint
from p4_inference.preview import _strokes_to_path


# ── Geometry helpers: strokes (mm) -> clean resampled (dx, dy, pen_up) ────────

def _expected_lifts(label: str) -> int:
    low = label.lower()
    return 1 + sum(low.count(ch) for ch in ("i", "j", "t", "f", "x"))


def _resample_stroke(pts: np.ndarray, step_mm: float = 0.45) -> np.ndarray:
    """Uniformly resample one (M, 2) stroke polyline in mm by arc length."""
    pts = np.asarray(pts, dtype=float)
    if len(pts) == 0:
        return np.zeros((0, 2), dtype=float)
    if len(pts) == 1:
        # Turn a 1-point dot (e.g. i-dot) into a crisp 0.2mm micro-dab so SVG & plotter draw it
        p = pts[0]
        return np.array([[p[0] - 0.1, p[1]], [p[0] + 0.1, p[1]]], dtype=float)

    diffs = np.diff(pts, axis=0)
    seg = np.hypot(diffs[:, 0], diffs[:, 1])
    keep = np.r_[True, seg > 1e-6]
    pts = pts[keep]
    if len(pts) == 1:
        p = pts[0]
        return np.array([[p[0] - 0.1, p[1]], [p[0] + 0.1, p[1]]], dtype=float)

    seg = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    u = np.r_[0.0, np.cumsum(seg)]
    total = float(u[-1])
    if total < 0.2:
        # Short dot: keep endpoints as a clean 2-point micro-stroke
        return np.array([pts[0], pts[-1]], dtype=float)

    n_pts = max(2, int(round(total / step_mm)) + 1)
    t = np.linspace(0.0, total, n_pts)
    return np.column_stack([np.interp(t, u, pts[:, 0]), np.interp(t, u, pts[:, 1])])


def _smooth_stroke(pts: np.ndarray, passes: int = 1) -> np.ndarray:
    """Gentle [0.2, 0.6, 0.2] interior smoothing to remove 1-px skeleton staircase jitter."""
    if len(pts) <= 2 or passes <= 0:
        return pts
    out = pts.copy()
    for _ in range(passes):
        nxt = out.copy()
        nxt[1:-1] = 0.2 * out[:-2] + 0.6 * out[1:-1] + 0.2 * out[2:]
        out = nxt
    return out


def _stroke_arc_length(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 0.0
    d = np.diff(pts[:, :2], axis=0)
    return float(np.hypot(d[:, 0], d[:, 1]).sum())


def _inline_delayed_diacritics(
    strokes: list[np.ndarray],
) -> tuple[list[np.ndarray], int]:
    """
    Splice delayed backward diacritics (i/j dots, t/f/tt crossbars) right into
    the base stroke where the pen passes that letter.

    Why: Graves monotonic Gaussian attention moves strictly left->right and
    cannot look back 20-40mm to find an earlier 'i' or 't'. Splicing delayed
    marks at their closest stem point keeps every dot/crossbar inside a tiny
    local ~2-4mm hop while attention sits directly on that character, producing
    identical ink on paper with dramatically cleaner dot/crossbar placement.
    """
    out: list[np.ndarray] = []
    is_mark: list[bool] = []
    spliced_count = 0

    for st in strokes:
        if len(st) == 0:
            continue
        if not out:
            out.append(st)
            is_mark.append(False)
            continue

        s_len = _stroke_arc_length(st)
        x_min, x_max = float(st[:, 0].min()), float(st[:, 0].max())
        y_min, y_max = float(st[:, 1].min()), float(st[:, 1].max())
        s_w = x_max - x_min
        s_h = y_max - y_min
        s_x0 = float(st[0, 0])
        s_cx = 0.5 * (x_min + x_max)
        s_cy = 0.5 * (y_min + y_max)
        prev_end_x = float(out[-1][-1, 0])

        is_diacritic_sized = (s_len <= 24.0) and (s_w <= 22.0) and (s_h <= 5.5)
        jumps_back = (s_x0 < prev_end_x - 2.0) and (s_cx < prev_end_x - 1.5)

        if is_diacritic_sized and jumps_back:
            is_tiny_dot = (s_len <= 3.0) and (s_w <= 3.0)
            host_indices = [i for i, m in enumerate(is_mark) if not m]
            if not host_indices:
                host_indices = list(range(len(out)))

            best_score = float("inf")
            per_host: list[tuple[int, np.ndarray, np.ndarray]] = []
            for hi in host_indices:
                host = out[hi]
                d_mat = np.hypot(
                    host[:, None, 0] - st[None, :, 0],
                    host[:, None, 1] - st[None, :, 1],
                )
                raw_d = d_mat.min(axis=1)
                score = raw_d + (np.where(host[:, 1] >= s_cy, 1.2, 0.0) if is_tiny_dot else 0.0)
                local_min = float(score.min())
                if local_min < best_score:
                    best_score = local_min
                per_host.append((hi, raw_d, score))

            # Pick the latest point (hi, pj) within 0.5mm of best_score (ideal for double-tt crossbars)
            chosen = None
            for hi, raw_d, score in per_host:
                near = np.where((score <= best_score + 0.5) & (raw_d <= 9.0))[0]
                if len(near) > 0:
                    chosen = (hi, int(near[-1]))

            if chosen is not None:
                hi, pj = chosen
                is_already_at_end = (
                    hi == len(out) - 1
                    and _stroke_arc_length(out[hi][pj:]) <= 2.5
                )
                if not is_already_at_end:
                    host = out[hi]
                    if pj == 0:
                        out[hi:hi + 1] = [st, host]
                        is_mark[hi:hi + 1] = [True, False]
                    elif pj >= len(host) - 1:
                        out[hi:hi + 1] = [host, st]
                        is_mark[hi:hi + 1] = [False, True]
                    else:
                        out[hi:hi + 1] = [host[:pj + 1], st, host[pj:]]
                        is_mark[hi:hi + 1] = [False, True, False]
                    spliced_count += 1
                    continue

        out.append(st)
        is_mark.append(False)

    return out, spliced_count


def strokes_mm_to_record(
    word: str,
    strokes_mm: list[np.ndarray],
    source: str,
    meta: dict,
    step_mm: float = 0.45,
    smooth_passes: int = 1,
    max_seq_len: int = 500,
    inline_diacritics: bool = True,
) -> tuple[dict | None, str | None]:
    """
    Convert baseline-relative mm strokes (x left->right, y positive ABOVE baseline)
    into a P3 record with exact (dx, dy, pen_up) deltas.

    Convention (matches P4 InferenceEngine.generate() 1:1):
      - Point 0 is (x_0, y_0, pen_up_0): cumulative sum from (0, 0) lands at (x_0, y_0)
      - Point t > 0 is (x_t - x_{t-1}, y_t - y_{t-1}, pen_up_t)
      - pen_up = 1 at the last point of each stroke (including the final point)
    """
    clean_strokes: list[np.ndarray] = []
    for st in strokes_mm:
        arr = np.asarray(st, dtype=float)
        if len(arr) == 0:
            continue
        r = _resample_stroke(arr[:, :2], step_mm=step_mm)
        if smooth_passes > 0:
            r = _smooth_stroke(r, passes=smooth_passes)
        clean_strokes.append(r)

    if not clean_strokes:
        return None, "empty_strokes"

    diacritics_spliced = 0
    if inline_diacritics and len(clean_strokes) >= 2:
        clean_strokes, diacritics_spliced = _inline_delayed_diacritics(clean_strokes)

    all_pts = np.vstack(clean_strokes)
    x_min = float(all_pts[:, 0].min())
    x_max = float(all_pts[:, 0].max())
    y_min = float(all_pts[:, 1].min())
    y_max = float(all_pts[:, 1].max())
    width_mm = x_max - x_min
    ascent_mm = max(0.0, y_max)
    descent_mm = max(0.0, -y_min)

    min_w = 0.3 if len(word) == 1 else 0.8
    max_w = 11.5 if len(word) == 1 else 110.0
    if width_mm < min_w or width_mm > max_w:
        return None, "bad_width"
    if ascent_mm > 25.0 or descent_mm > 20.0:
        return None, "bad_height"

    # Shift x so word left edge sits at x = 0.0 (y stays baseline-relative)
    shifted = [np.column_stack([s[:, 0] - x_min, s[:, 1]]) for s in clean_strokes]

    # Build delta sequence
    seq: list[list[float | int]] = []
    px, py = 0.0, 0.0
    for st in shifted:
        last_j = len(st) - 1
        for j, (x, y) in enumerate(st):
            dx = float(x) - px
            dy = float(y) - py
            pu = 1 if j == last_j else 0
            seq.append([round(dx, 4), round(dy, 4), pu])
            px, py = float(x), float(y)

    if len(seq) < 4:
        return None, "too_short"
    if len(seq) > max_seq_len:
        return None, "too_long"

    rec = {
        "word": word,
        "verified": True,
        "source": source,
        "strokes": seq,
        "n_strokes": len(shifted),
        "diacritics_spliced": diacritics_spliced,
        "bbox_mm": {
            "width": round(width_mm, 3),
            "ascent": round(ascent_mm, 3),
            "descent": round(descent_mm, 3),
        },
        **meta,
    }
    return rec, None


# ── Source 1: Real scanned pages ──────────────────────────────────────────────

def _extract_word_pieces_mm(rec: WordRecord, frame: BaselineFrame, extractor: SkeletonPieceExtractor):
    wc = rec.word.components[0]
    ox, oy = wc.origin_offset
    raw_pieces, _ = extractor.extract(wc.mask)
    pieces_mm, start_kinds, end_kinds, closed_flags = [], [], [], []
    x_origin = float(rec.measure.x_start_px)
    for p in raw_pieces:
        pts = np.asarray(p.points, dtype=float)
        page_x = pts[:, 0] + float(ox)
        page_y = pts[:, 1] + float(oy)
        x_mm, y_mm = frame.to_local_mm(page_x, page_y, x_origin)
        pieces_mm.append(np.column_stack([x_mm, y_mm]))
        start_kinds.append(p.start_kind)
        end_kinds.append(p.end_kind)
        closed_flags.append(bool(p.closed))
    return pieces_mm, start_kinds, end_kinds, closed_flags


# Verified 10-row letter layout for the 5 single-character drill pages (page1-page5).
# Row 8 of page3 mixes 'n' and 'o', so it is set to None on count mismatch (zero mislabelling).
SINGLE_CHAR_ROW_MAP: dict[str, list[str | None]] = {
    "page1.png": ["a", "a", "b", "b", "c", "c", "d", "d", "e", "e"],
    "page2.png": ["f", "f", "g", "g", "h", "h", "i", "i", "j", "j"],
    "page3.png": ["k", "k", "l", "l", "m", "m", "n", "n", None, "o"],
    "page4.png": ["p", "p", "q", "q", "r", "r", "s", "s", "t", "t"],
    "page5.png": ["u", "u", "v", "v", "w", "w", "x", "x", "y", "z"],
}

# Pure-descender drill rows have NO normal baseline bottoms, so their ink-fitted
# green line sits 5-8mm too low (on the tips of tails). Extrapolate their true
# printed baseline from the clean non-descender rows on the same page!
_DESCENDER_ONLY_LETTERS = frozenset({"f", "g", "j", "p", "q", "y", "z"})


def _fix_single_char_descender_frames(
    frames_by_row: dict[int, BaselineFrame],
    row_map: list[str | None],
    px_per_mm: float,
) -> dict[int, BaselineFrame]:
    """Replace descender-only row baselines on page1-5 with the exact linear grid
    fitted through the clean non-descender rows on that same page."""
    anchors = [
        (idx, frames_by_row[idx])
        for idx, ch in enumerate(row_map)
        if idx in frames_by_row and ch is not None and ch not in _DESCENDER_ONLY_LETTERS
    ]
    if len(anchors) < 2:
        return frames_by_row

    x_mid = float(np.median([f.x_ref for _, f in anchors]))
    slope_med = float(np.median([f.slope for _, f in anchors]))
    xs = np.array([idx for idx, _ in anchors], dtype=float)
    ys = np.array([float(f.line_y(x_mid)) for _, f in anchors], dtype=float)
    pitch, intercept = np.polyfit(xs, ys, 1)

    fixed = dict(frames_by_row)
    for idx, ch in enumerate(row_map):
        if ch in _DESCENDER_ONLY_LETTERS:
            fixed[idx] = BaselineFrame(
                baseline_y=float(intercept + pitch * idx),
                slope=slope_med,
                x_ref=x_mid,
                px_per_mm=px_per_mm,
            )
    return fixed


def _only_narrow_flag(rec: WordRecord) -> bool:
    """True if a 1-character record's ONLY flag(s) are 'too narrow' (< 3 mm word threshold)."""
    if not rec.flagged:
        return True
    return all(r.startswith("too narrow") for r in rec.flag_reasons)


def _page_sort_key(path: Path) -> tuple[int, str]:
    digits = "".join(ch for ch in path.stem if ch.isdigit())
    return (int(digits) if digits else 10**9, path.name)


def build_scan_records(
    scans_dir: Path,
    model_path: Path,
    cache_dir: Path,
    device: str,
    beam: int,
    decode_mode: str,
    min_conf: float,
    max_extra_lifts: int,
    step_mm: float,
    max_seq_len: int,
    force_reorder: bool = False,
    inline_diacritics: bool = True,
) -> tuple[list[dict], dict]:
    pages = sorted(
        (p for p in scans_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}),
        key=_page_sort_key,
    )
    if not pages:
        raise FileNotFoundError(f"No scan images found in {scans_dir}")

    cache_dir.mkdir(parents=True, exist_ok=True)
    model_tag = f"{model_path.stem}_{decode_mode}_b{beam}_v3"
    model = None
    pipeline = PagePipeline()

    records: list[dict] = []
    drops = Counter()
    pages_clean = 0
    pages_skipped_mismatch = 0

    print(f"\n== Source 1: Real scanned pages ({len(pages)} pages in {scans_dir}) ==")
    t_all = time.time()

    for pi, page_path in enumerate(pages, 1):
        txt_path = page_path.with_suffix(".txt")
        txt_mtime = txt_path.stat().st_mtime if txt_path.exists() else 0.0
        cache_file = cache_dir / f"{page_path.stem}__{model_tag}.json"
        cached_items = None
        if cache_file.exists() and not force_reorder:
            try:
                loaded = json.loads(cache_file.read_text(encoding="utf-8"))
                # Invalidate automatically if the .txt wordlist was edited or page was previously skipped
                if (
                    loaded.get("status") == "ok"
                    and abs(float(loaded.get("txt_mtime", -1.0)) - txt_mtime) < 1e-3
                ):
                    cached_items = loaded
            except Exception:
                cached_items = None

        if cached_items is None:
            t0 = time.time()
            page_res = pipeline.process_with_wordlist(str(page_path))

            # Rescue single-character drill pages (page1-page5) by verified row-letter map
            row_map = SINGLE_CHAR_ROW_MAP.get(page_path.name)
            if row_map is not None and len(page_res.rows) == len(row_map):
                clean_recs = []
                for r in page_res.records:
                    if r.measure is None or r.row_index >= len(row_map):
                        continue
                    # If normal wordlist matched cleanly, keep exact label; else use pure row letter
                    lbl = r.label if (r.label and not any("mismatch" in fr for fr in r.flag_reasons)) else row_map[r.row_index]
                    if not lbl or lbl.upper() == "SKIP" or not lbl.isalpha():
                        continue
                    # Reject merged pairs or suspect baselines, but allow narrow 1-char letters
                    if r.measure.width_mm > 11.5:
                        continue
                    if any(fr.startswith("row has no baseline") for fr in r.flag_reasons):
                        continue
                    r.label = lbl
                    clean_recs.append(r)
            else:
                clean_recs = [
                    r for r in page_res.records
                    if r.label
                    and r.label.upper() != "SKIP"
                    and r.label.isalpha()
                    and r.measure is not None
                    and (not r.flagged or (len(r.label) == 1 and _only_narrow_flag(r)))
                ]
            if not clean_recs:
                pages_skipped_mismatch += 1
                print(f"  [{pi:2d}/{len(pages)}] {page_path.name:<11} skipped (label mismatch / flagged)")
                continue

            if model is None:
                print(f"  Loading stroke orderer {model_path.name} on {device} ...")
                model = load_model(str(model_path), device=device)

            px_per_mm = page_res.scale.px_per_mm
            extractor = SkeletonPieceExtractor(px_per_mm=px_per_mm)
            frames_by_row = {
                row.row_index: BaselineFrame.from_row(row, px_per_mm)
                for row in page_res.rows if row.baseline_y is not None
            }
            if row_map is not None:
                frames_by_row = _fix_single_char_descender_frames(frames_by_row, row_map, px_per_mm)

            page_words = []
            for rec in clean_recs:
                frame = frames_by_row.get(rec.row_index)
                if frame is None:
                    continue
                pieces_mm, sk, ek, cl = _extract_word_pieces_mm(rec, frame, extractor)
                if not pieces_mm:
                    continue
                res = order_pieces(
                    model, pieces_mm, sk, ek, cl,
                    beam=beam, device=device, text=rec.label, decode_mode=decode_mode,
                )
                if res is None:
                    page_words.append({"label": rec.label, "decoded": False})
                    continue
                avg_conf = math.exp(res.logp / (len(res.visits) + 1))
                strokes_mm = visits_to_strokes(pieces_mm, res.visits, tol_mm=1.0, drop_retraces=False)
                page_words.append({
                    "label": rec.label,
                    "decoded": True,
                    "avg_conf": round(avg_conf, 4),
                    "n_pieces": len(pieces_mm),
                    "n_visits": len(res.visits),
                    "strokes_mm": [
                        [[round(float(x), 3), round(float(y), 3)] for x, y in st]
                        for st in strokes_mm
                    ],
                })
            cached_items = {
                "status": "ok",
                "page": page_path.name,
                "txt_mtime": txt_mtime,
                "words": page_words,
            }
            cache_file.write_text(json.dumps(cached_items), encoding="utf-8")
            dt = time.time() - t0
            src_tag = f"ordered in {dt:.1f}s"
        else:
            src_tag = "cached"
            if cached_items.get("status") != "ok":
                pages_skipped_mismatch += 1
                continue

        pages_clean += 1
        kept_here = 0
        total_here = len(cached_items.get("words", []))
        for item in cached_items.get("words", []):
            if not item.get("decoded"):
                drops["decode_failed"] += 1
                continue
            label = item["label"]
            conf = float(item["avg_conf"])
            if conf < min_conf:
                drops["low_conf"] += 1
                continue
            strokes_mm = [np.asarray(st, dtype=float) for st in item["strokes_mm"]]
            exp_l = _expected_lifts(label)
            if len(strokes_mm) > exp_l + max_extra_lifts:
                drops["too_many_lifts"] += 1
                continue

            p3_rec, err = strokes_mm_to_record(
                word=label,
                strokes_mm=strokes_mm,
                source="scan",
                meta={"page": page_path.name, "order_conf": conf},
                step_mm=step_mm,
                smooth_passes=2,
                max_seq_len=max_seq_len,
                inline_diacritics=inline_diacritics,
            )
            if err is not None:
                drops[err] += 1
                continue
            records.append(p3_rec)
            kept_here += 1

        print(f"  [{pi:2d}/{len(pages)}] {page_path.name:<11} kept {kept_here:3d}/{total_here:3d} ({src_tag})")

    stats = {
        "pages_total": len(pages),
        "pages_clean": pages_clean,
        "pages_skipped_mismatch": pages_skipped_mismatch,
        "records_kept": len(records),
        "drops": dict(drops),
        "seconds": round(time.time() - t_all, 1),
    }
    print(f"Scans done: {len(records)} clean words kept from {pages_clean} pages | drops={dict(drops)}")
    return records, stats


# ── Source 2: Paper-aligned Wacom tablet words ────────────────────────────────

def build_tablet_records(
    raw_dir: Path,
    step_mm: float,
    max_seq_len: int,
    lowercase_only: bool = False,
    inline_diacritics: bool = True,
) -> tuple[list[dict], dict]:
    print(f"\n== Source 2: Paper-aligned Wacom tablet words ({raw_dir}) ==")
    words, load_issues = load_all(raw_dir)
    good = [w for w in words if not has_errors(validate_word(w))]
    rcfg = RenderConfig()  # exact validated paper match: x_stretch=1.48, slant_deg=13.5
    group_baselines = compute_group_baselines(good, group_size=20, min_group_size=8)

    records: list[dict] = []
    drops = Counter()

    for w, gbase in zip(good, group_baselines):
        text = (w.text or "").strip()
        if not text or not text.isalpha():
            drops["non_alpha"] += 1
            continue
        if lowercase_only and not text.islower():
            drops["capitalized"] += 1
            continue
        raw_strokes = [s.points[:, :2] for s in w.strokes if len(s.points) >= 1]
        if not raw_strokes:
            drops["no_strokes"] += 1
            continue

        aligned = _align_to_scan_domain(
            raw_strokes, rcfg.x_stretch, rcfg.slant_deg, baseline_y=gbase
        )
        all_xy = np.vstack(aligned)
        base_y = float(gbase) if gbase is not None else estimate_baseline_default(all_xy)
        x_left = float(all_xy[:, 0].min())

        # Convert image-down y -> baseline-relative y-up mm
        strokes_mm = [
            np.column_stack([st[:, 0] - x_left, base_y - st[:, 1]])
            for st in aligned
        ]

        p3_rec, err = strokes_mm_to_record(
            word=text,
            strokes_mm=strokes_mm,
            source="tablet",
            meta={"word_id": w.word_id},
            step_mm=step_mm,
            smooth_passes=0,   # tablet trajectories are already smooth
            max_seq_len=max_seq_len,
            inline_diacritics=inline_diacritics,
        )
        if err is not None:
            drops[err] += 1
            continue
        records.append(p3_rec)

    stats = {
        "tablet_valid": len(good),
        "records_kept": len(records),
        "drops": dict(drops),
        "x_stretch": rcfg.x_stretch,
        "slant_deg": rcfg.slant_deg,
    }
    print(f"Tablet done: {len(records)} exact-order words kept | drops={dict(drops)}")
    return records, stats


# ── Visual sanity-check SVG from saved (dx, dy, pen_up) deltas ────────────────

def save_sanity_svg(records: list[dict], out_path: Path, seed: int = 42) -> None:
    """Reconstruct 10 scan + 10 tablet words directly from saved (dx, dy, pen_up) deltas."""
    rng = random.Random(seed)
    scans = [r for r in records if r.get("source") == "scan"]
    tabs = [r for r in records if r.get("source") == "tablet"]
    rng.shuffle(scans)
    rng.shuffle(tabs)

    rows = []
    if scans:
        rows.append(("REAL SCANS (row 1)", scans[:5]))
        if len(scans) > 5:
            rows.append(("REAL SCANS (row 2)", scans[5:10]))
    if tabs:
        rows.append(("PAPER-ALIGNED TABLET (row 1)", tabs[:5]))
        if len(tabs) > 5:
            rows.append(("PAPER-ALIGNED TABLET (row 2)", tabs[5:10]))
    if not rows:
        return

    row_h = 135
    margin = 36
    scale = 8.0
    max_w = 1100
    svg_elems = []

    for r_idx, (row_title, items) in enumerate(rows):
        base_y = 68 + r_idx * row_h
        svg_elems.append(
            f'  <text x="{margin}" y="{base_y - 44}" font-size="11" fill="#555" font-weight="bold">{row_title}</text>'
        )
        x_cursor = float(margin)
        for rec in items:
            # Exact P4 InferenceEngine delta accumulation
            pts: list[StrokePoint] = []
            x = y = 0.0
            for dx, dy, pu in rec["strokes"]:
                x += dx
                y += dy
                pts.append(StrokePoint(x=x, y=y, pen_up=int(pu)))
            path_d = _strokes_to_path(pts, x_cursor, base_y)
            stroke_col = "#123456" if rec.get("source") == "scan" else "#1b6b3a"
            svg_elems.append(
                f'  <path d="{path_d}" stroke="{stroke_col}" stroke-width="1.5" '
                f'fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
            )
            lbl = f'{rec["word"]} ({len(rec["strokes"])}pt, {rec["n_strokes"]}st)'
            svg_elems.append(
                f'  <text x="{x_cursor:.1f}" y="{base_y + 28}" font-size="10" fill="#777">{lbl}</text>'
            )
            word_w_px = max((p.x for p in pts), default=10.0) * scale
            x_cursor += max(word_w_px, 60.0) + 34.0
        max_w = max(max_w, int(x_cursor) + margin)
        svg_elems.insert(
            len(svg_elems) - (len(items) * 2),
            f'  <line x1="{margin // 2}" y1="{base_y}" x2="{max_w - margin // 2}" y2="{base_y}" '
            f'stroke="#d0d7de" stroke-width="1" stroke-dasharray="4,4"/>',
        )

    total_h = 40 + len(rows) * row_h
    svg = "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{max_w}" height="{total_h}" '
        f'viewBox="0 0 {max_w} {total_h}" style="background:#fafafa;font-family:monospace">',
        '  <title>P3 Training Sequence Sanity Preview (Reconstructed from Deltas)</title>',
        *svg_elems,
        '</svg>',
    ])
    out_path.write_text(svg, encoding="utf-8")


# ── Main CLI ──────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scans", default="../dataset/scans/session1", help="folder of scanned pages")
    ap.add_argument("--tablet", default="../dataset/tablet/raw", help="folder of raw Wacom JSONL sessions")
    ap.add_argument("--model", default="../dataset/tablet/orderer_rnn_chunks.pt", help="trained stroke orderer")
    ap.add_argument("--page-cache", default="../dataset/ordered_pages", help="per-page ordered cache dir")
    ap.add_argument("--out", default="../dataset/training", help="output P3 training dir")
    ap.add_argument("--device", default="auto", help="auto (cuda if available else cpu), cuda, mps, or cpu")
    ap.add_argument("--beam", type=int, default=10)
    ap.add_argument("--decode-mode", choices=["standard", "bridge-guard", "bridge-split"], default="standard")
    ap.add_argument("--min-conf", type=float, default=0.82, help="minimum avg per-step order confidence for scans")
    ap.add_argument("--max-extra-lifts", type=int, default=2, help="max extra strokes above expected i/j/t/f/x lifts")
    ap.add_argument("--step-mm", type=float, default=0.45, help="uniform arc-length resampling step (mm)")
    ap.add_argument("--max-seq-len", type=int, default=500, help="max points per word sequence")
    ap.add_argument("--train-split", type=float, default=0.90)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--scans-only", action="store_true", help="skip tablet words")
    ap.add_argument("--tablet-only", action="store_true", help="skip scanned pages")
    ap.add_argument("--lowercase-only", action="store_true", help="drop capitalized tablet words")
    ap.add_argument("--force-reorder", action="store_true", help="ignore per-page order cache")
    ap.add_argument("--no-inline-diacritics", action="store_true", help="keep delayed i/j dots & t bars at end of word")
    args = ap.parse_args()

    device = pick_device(args.device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    scan_records, scan_stats = [], {}
    tablet_records, tablet_stats = [], {}

    if not args.tablet_only:
        scan_records, scan_stats = build_scan_records(
            scans_dir=Path(args.scans),
            model_path=Path(args.model),
            cache_dir=Path(args.page_cache),
            device=device,
            beam=args.beam,
            decode_mode=args.decode_mode,
            min_conf=args.min_conf,
            max_extra_lifts=args.max_extra_lifts,
            step_mm=args.step_mm,
            max_seq_len=args.max_seq_len,
            force_reorder=args.force_reorder,
            inline_diacritics=not args.no_inline_diacritics,
        )

    if not args.scans_only:
        tablet_records, tablet_stats = build_tablet_records(
            raw_dir=Path(args.tablet),
            step_mm=args.step_mm,
            max_seq_len=args.max_seq_len,
            lowercase_only=args.lowercase_only,
            inline_diacritics=not args.no_inline_diacritics,
        )

    all_records = deduplicate(scan_records + tablet_records)
    if not all_records:
        raise SystemExit("No training records produced — check paths and filters.")

    vocab = build_vocab([r["word"] for r in all_records])
    stats = compute_corpus_stats(all_records)
    train_recs, val_recs = split_records_by_word(all_records, train_split=args.train_split, seed=args.seed)

    (out_dir / "train.json").write_text(json.dumps(train_recs, ensure_ascii=False), encoding="utf-8")
    (out_dir / "val.json").write_text(json.dumps(val_recs, ensure_ascii=False), encoding="utf-8")
    (out_dir / "vocab.json").write_text(json.dumps(vocab, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    # Also save scans-only split for optional paper-style fine-tuning after combined training
    scan_dedup = deduplicate(scan_records)
    if len(scan_dedup) >= 20:
        tr_s, va_s = split_records_by_word(scan_dedup, train_split=args.train_split, seed=args.seed)
        (out_dir / "train_scans.json").write_text(json.dumps(tr_s, ensure_ascii=False), encoding="utf-8")
        (out_dir / "val_scans.json").write_text(json.dumps(va_s, ensure_ascii=False), encoding="utf-8")

    preview_path = out_dir / "preview_samples.svg"
    save_sanity_svg(all_records, preview_path, seed=args.seed)

    seq_lens = [len(r["strokes"]) for r in all_records]
    summary = {
        "total_records": len(all_records),
        "train_records": len(train_recs),
        "val_records": len(val_recs),
        "unique_words": len({r["word"].lower() for r in all_records}),
        "vocab_size": len(vocab),
        "sources": {
            "scan": sum(1 for r in all_records if r.get("source") == "scan"),
            "tablet": sum(1 for r in all_records if r.get("source") == "tablet"),
        },
        "seq_len_p50": round(float(np.percentile(seq_lens, 50)), 1),
        "seq_len_p90": round(float(np.percentile(seq_lens, 90)), 1),
        "seq_len_max": int(max(seq_lens)),
        "inline_diacritics": not args.no_inline_diacritics,
        "diacritics_spliced_total": sum(int(r.get("diacritics_spliced", 0)) for r in all_records),
        "scan_stats": scan_stats,
        "tablet_stats": tablet_stats,
    }
    (out_dir / "build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n== P3 Dataset Ready ==")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved dataset -> {out_dir}")
    print(f"Visual sanity check -> {preview_path}")


if __name__ == "__main__":
    main()
