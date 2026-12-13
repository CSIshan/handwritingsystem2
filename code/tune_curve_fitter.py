"""
Curve Fitter Benchmark, Derivative-Free Tuner & Page-Count Curve
================================================================
Uses ONLY the current ink-only P1 route (binarize + find_words + ComponentExtractor
+ CurveFitter) and evaluates every method on the same fixed-ruler skeleton_fidelity.

Outputs (debug PNGs and JSON) go to ../dataset/tuning_debug so code/ stays clean.

Usage (from handwriting_work/code/):
  # 1. Head-to-head benchmark across 5 real pages (none vs fidelity vs recenter,
  #    ZhangSuen vs Hybrid, bridge_missing off vs on, with loop-only breakdown):
  uv run python tune_curve_fitter.py benchmark

  # 2. Derivative-free tuning (random search + coordinate hill-climbing) on train
  #    pages, verified on held-out validation pages + visual 4-panel PNGs:
  uv run python tune_curve_fitter.py tune --trials 35

  # 3. Page-count curve: tune on 1, 2, 4, 6 pages and evaluate on the SAME 3
  #    held-out pages to see where adding more tuning pages stops helping:
  uv run python tune_curve_fitter.py page-curve --sizes 1,2,4,6 --trials 25
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import dataclasses
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from p1_scan_pipeline.component_extractor import Component, ComponentExtractor
from p1_scan_pipeline.config import ScanConfig
from p1_scan_pipeline.curve_fitter import (
    CorrectionParams,
    CurveFitter,
    CurveFitterConfig,
    HybridExtractor,
    ZhangSuenExtractor,
    _find_branch_and_endpoints,
    _split_into_segments,
    correct_skeleton_from_fidelity,
    correct_skeleton_hybrid,
    prune_spurs,
    recenter_skeleton,
    render_fidelity_diff,
    render_fit_stages,
    skeleton_fidelity,
)
from p1_scan_pipeline.corrector import load_clean_grayscale
from p1_scan_pipeline.page_scale import provisional_scale
from p1_scan_pipeline.steps.binarize import binarize
from p1_scan_pipeline.word_finder import find_words

DEFAULT_SCANS_DIR = "../dataset/scans/session1"
DEFAULT_OUT_DIR = "../dataset/tuning_debug"
DEFAULT_BENCH_PAGES = "page6.png,page20.png,page32.png,page50.png,page65.png"
DEFAULT_TRAIN_PAGES = "page6.png,page15.png,page20.png,page32.png,page42.png,page50.png"
DEFAULT_VAL_PAGES = "page60.png,page68.png,page74.png"


@dataclass(eq=False)
class ComponentSample:
    page: str
    index: int
    component: Component
    has_loop: bool
    # Cached baseline skeletons (ZhangSuen + prune_spurs) so tuning trials don't redo thinning
    zs_pruned: np.ndarray
    zs_fid: dict
    zs_segments: int
    hyb_pruned: np.ndarray | None = None
    hyb_fid: dict | None = None
    hyb_segments: int | None = None


def _has_enclosed_hole(mask: np.ndarray, min_hole_area: int = 6) -> bool:
    """True when the binary ink mask contains at least one real enclosed loop hole."""
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return False
    for idx, h in enumerate(hierarchy[0]):
        if h[3] != -1 and cv2.contourArea(contours[idx]) >= min_hole_area:
            return True
    return False


def _count_segments(skeleton: np.ndarray) -> int:
    if not np.any(skeleton):
        return 0
    branches, ends = _find_branch_and_endpoints(skeleton)
    return len(_split_into_segments(skeleton, branches, ends))


def load_page_components(
    page_path: Path,
    dpi: float | None = None,
    min_area: int = 25,
    max_comps: int | None = None,
    seed: int = 0,
) -> list[ComponentSample]:
    """Extract cleaned ink components from one scanned page using the active ink-only route."""
    # Load grayscale with any blue exclusion boxes / marker dots blanked out
    grey, _ = load_clean_grayscale(page_path)

    scale = provisional_scale(grey.shape[1], dpi)
    cfg = dataclasses.replace(ScanConfig(), dpi=scale.dpi)
    ink = binarize(grey, cfg)
    px = scale.px_per_mm

    words, _ = find_words(ink, 1.2 * px, 3.0 * px, min_ink_px=15, min_height_px=1.5 * px)
    ce = ComponentExtractor(min_component_area=min_area, max_merge_height_px=max(1, int(round(5.0 * px))))
    zs = ZhangSuenExtractor()

    raw_comps: list[Component] = []
    for w in words:
        for wc in w.components:
            for c in ce.filter(ce.extract(wc.mask, wc.origin_offset)):
                raw_comps.append(c)

    if max_comps is not None and len(raw_comps) > max_comps:
        rng = np.random.default_rng(seed)
        pick = sorted(rng.choice(len(raw_comps), size=max_comps, replace=False).tolist())
        raw_comps = [raw_comps[i] for i in pick]

    samples: list[ComponentSample] = []
    for i, c in enumerate(raw_comps):
        skel = prune_spurs(zs.extract(c.mask), max_spur_length=2)
        if not np.any(skel):
            continue
        fid = skeleton_fidelity(c.mask, skel)
        samples.append(ComponentSample(
            page=page_path.name,
            index=i,
            component=c,
            has_loop=_has_enclosed_hole(c.mask),
            zs_pruned=skel,
            zs_fid=fid,
            zs_segments=_count_segments(skel),
        ))
    return samples


def load_pages(scans_dir: Path, page_names: list[str], dpi: float | None,
               max_comps_per_page: int | None) -> list[ComponentSample]:
    all_samples: list[ComponentSample] = []
    for name in page_names:
        p = scans_dir / name.strip()
        s = load_page_components(p, dpi=dpi, max_comps=max_comps_per_page)
        n_loops = sum(1 for x in s if x.has_loop)
        print(f"  loaded {p.name:<12} -> {len(s):4d} components ({n_loops:3d} with loops)")
        all_samples.extend(s)
    return all_samples


def _ensure_base_cached(samples: list[ComponentSample], extractor_name: str) -> None:
    """Populate cached pruned skeleton, fidelity, and segment count once per sample."""
    if extractor_name != "hybrid":
        return
    hybrid = HybridExtractor()
    for s in samples:
        if s.hyb_pruned is None:
            mask = s.component.mask
            hb = prune_spurs(hybrid.extract(mask), max_spur_length=2)
            s.hyb_pruned = hb if np.any(hb) else s.zs_pruned
            s.hyb_fid = skeleton_fidelity(mask, s.hyb_pruned)
            s.hyb_segments = _count_segments(s.hyb_pruned)


def _pack_for_workers(samples: list[ComponentSample], extractor_name: str) -> list[tuple]:
    """Pack only minimal numpy arrays/scalars needed by worker processes."""
    _ensure_base_cached(samples, extractor_name)
    packed = []
    for s in samples:
        if extractor_name == "zhangsuen":
            base, base_fid, base_segs = s.zs_pruned, s.zs_fid, s.zs_segments
        else:
            base, base_fid, base_segs = s.hyb_pruned, s.hyb_fid, s.hyb_segments
        packed.append((s.component.mask, base, base_fid, base_segs, s.zs_fid["iou"], s.has_loop))
    return packed


_WORKER_ITEMS: list[tuple] = []


def _init_worker(items: list[tuple]) -> None:
    global _WORKER_ITEMS
    cv2.setNumThreads(1)
    _WORKER_ITEMS = items


def _eval_packed_fidelity(items: list[tuple], params: CorrectionParams) -> dict:
    """Evaluate `correct_skeleton_from_fidelity` on packed items (skips work on rollback)."""
    ious, loop_ious, nonloop_ious = [], [], []
    reds, blues, segs = [], [], []
    wins = ties = losses = 0
    t0 = time.time()

    for mask, base, base_fid, base_segs, zs_iou, has_loop in items:
        cand = correct_skeleton_from_fidelity(mask, base, params=params)
        if np.array_equal(cand, base):
            fid = base_fid
            n_seg = base_segs
        else:
            fid = skeleton_fidelity(mask, cand)
            n_seg = _count_segments(cand)

        iou = fid["iou"]
        ious.append(iou)
        (loop_ious if has_loop else nonloop_ious).append(iou)
        reds.append(fid["missed_pixels"])
        blues.append(fid["extra_pixels"])
        segs.append(n_seg)

        diff = iou - zs_iou
        if diff > 1e-6:
            wins += 1
        elif diff < -1e-6:
            losses += 1
        else:
            ties += 1

    elapsed = time.time() - t0
    base_iou = float(np.mean([it[4] for it in items]))
    base_loop = float(np.mean([it[4] for it in items if it[5]])) if loop_ious else None
    mean_iou = float(np.mean(ious))
    mean_loop = float(np.mean(loop_ious)) if loop_ious else None
    return {
        "n_comps": len(items),
        "n_loops": len(loop_ious),
        "mean_iou": mean_iou,
        "delta_iou": mean_iou - base_iou,
        "loop_iou": mean_loop,
        "delta_loop_iou": None if mean_loop is None else mean_loop - base_loop,
        "nonloop_iou": float(np.mean(nonloop_ious)) if nonloop_ious else None,
        "wins": wins, "ties": ties, "losses": losses,
        "mean_missed_red": float(np.mean(reds)),
        "mean_extra_blue": float(np.mean(blues)),
        "mean_segments": float(np.mean(segs)),
        "ms_per_comp": 1000.0 * elapsed / max(len(items), 1),
    }


def _worker_eval_trial(params: CorrectionParams) -> tuple[CorrectionParams, dict]:
    return params, _eval_packed_fidelity(_WORKER_ITEMS, params)


def evaluate_config(
    samples: list[ComponentSample],
    extractor_name: str = "zhangsuen",
    correction: str = "fidelity",
    correction_params: CorrectionParams = CorrectionParams(),
) -> dict:
    """Score one extractor/correction configuration on a list of ComponentSamples."""
    _ensure_base_cached(samples, extractor_name)
    if correction == "fidelity":
        return _eval_packed_fidelity(_pack_for_workers(samples, extractor_name), correction_params)

    ious, loop_ious, nonloop_ious = [], [], []
    reds, blues, segs = [], [], []
    wins = ties = losses = 0
    t0 = time.time()

    for s in samples:
        mask = s.component.mask
        if extractor_name == "zhangsuen":
            base, base_fid, base_segs = s.zs_pruned, s.zs_fid, s.zs_segments
        else:
            base, base_fid, base_segs = s.hyb_pruned, s.hyb_fid, s.hyb_segments

        if correction == "fidelity":
            cand = correct_skeleton_from_fidelity(mask, base, params=correction_params)
        elif correction == "recenter":
            cand = recenter_skeleton(mask, base)
        elif correction == "hybrid":
            cand = correct_skeleton_hybrid(mask, base, params=correction_params)
        else:
            cand = base

        if np.array_equal(cand, base):
            fid = base_fid
            n_seg = base_segs
        else:
            fid = skeleton_fidelity(mask, cand)
            n_seg = _count_segments(cand)

        iou = fid["iou"]
        ious.append(iou)
        (loop_ious if s.has_loop else nonloop_ious).append(iou)
        reds.append(fid["missed_pixels"])
        blues.append(fid["extra_pixels"])
        segs.append(n_seg)

        diff = iou - s.zs_fid["iou"]
        if diff > 1e-6:
            wins += 1
        elif diff < -1e-6:
            losses += 1
        else:
            ties += 1

    elapsed = time.time() - t0
    base_iou = float(np.mean([s.zs_fid["iou"] for s in samples]))
    base_loop = float(np.mean([s.zs_fid["iou"] for s in samples if s.has_loop])) if loop_ious else None
    mean_iou = float(np.mean(ious))
    mean_loop = float(np.mean(loop_ious)) if loop_ious else None
    return {
        "n_comps": len(samples),
        "n_loops": len(loop_ious),
        "mean_iou": mean_iou,
        "delta_iou": mean_iou - base_iou,
        "loop_iou": mean_loop,
        "delta_loop_iou": None if mean_loop is None else mean_loop - base_loop,
        "nonloop_iou": float(np.mean(nonloop_ious)) if nonloop_ious else None,
        "wins": wins, "ties": ties, "losses": losses,
        "mean_missed_red": float(np.mean(reds)),
        "mean_extra_blue": float(np.mean(blues)),
        "mean_segments": float(np.mean(segs)),
        "ms_per_comp": 1000.0 * elapsed / max(len(samples), 1),
    }


# ── Derivative-free search space over CorrectionParams ───────────────────────

SEARCH_SPACE = {
    "max_iterations":           [1, 2, 3, 4],
    "max_spur_length":          [2, 3, 4, 6, 8],
    "max_shift_ratio":          [0.25, 0.35, 0.5, 0.65, 0.8],
    "ray_limit_ratio":          [1.8, 2.2, 2.6, 3.0, 3.6],
    "tangent_lookback":         [2, 3, 4, 5],
    "profile_smooth_radius":    [1, 2, 3, 4],
    "path_smoothing_per_point": [0.15, 0.25, 0.35, 0.5],
    "min_region_area_factor":   [0.25, 0.4, 0.5, 0.75, 1.0],
    "safe_interior_ratio":      [0.35, 0.5, 0.65],
}


def _sample_params(rng: np.random.Generator) -> CorrectionParams:
    kw = {k: vals[int(rng.integers(0, len(vals)))] for k, vals in SEARCH_SPACE.items()}
    return CorrectionParams(**kw)


def _objective(ev: dict, base_segs: float, base_loop_iou: float | None) -> float:
    """Maximize mean IoU while penalizing segment explosion or loop regression."""
    score = ev["mean_iou"]
    if ev["mean_segments"] > base_segs * 1.25:
        score -= 0.05 * (ev["mean_segments"] / base_segs - 1.25)
    if base_loop_iou is not None and ev["loop_iou"] is not None:
        drop = base_loop_iou - ev["loop_iou"]
        if drop > 0.002:
            score -= 2.0 * drop
    return score


def tune_correction_params(
    train_samples: list[ComponentSample],
    extractor_name: str = "hybrid",
    n_random: int = 30,
    refine: bool = True,
    max_climb_passes: int = 2,
    workers: int = 1,
    seed: int = 0,
    log=print,
) -> tuple[CorrectionParams, dict]:
    """Random search followed by parallel coordinate hill-climbing on `CorrectionParams`."""
    rng = np.random.default_rng(seed)
    packed = _pack_for_workers(train_samples, extractor_name)
    base_ev = evaluate_config(train_samples, extractor_name, "none", CorrectionParams())
    base_segs = base_ev["mean_segments"]
    base_loop = base_ev["loop_iou"]

    seen: dict[CorrectionParams, dict] = {}
    t_start = time.time()

    def eval_batch(pool, cands: list[CorrectionParams], tag: str) -> list[tuple[CorrectionParams, float, dict]]:
        todo = [c for c in dict.fromkeys(cands) if c not in seen]
        if todo:
            if pool is None:
                for idx, c in enumerate(todo, 1):
                    seen[c] = _eval_packed_fidelity(packed, c)
                    log(f"    [{tag} {idx:2d}/{len(todo)}  {time.time() - t_start:5.1f}s]")
            else:
                futs = [pool.submit(_worker_eval_trial, c) for c in todo]
                done = 0
                for fut in as_completed(futs):
                    c, ev = fut.result()
                    seen[c] = ev
                    done += 1
                    if done == len(todo) or done % max(1, len(todo) // 4) == 0:
                        log(f"    [{tag} {done:2d}/{len(todo)}  {time.time() - t_start:5.1f}s]")
        out = []
        for c in cands:
            ev = seen[c]
            out.append((c, _objective(ev, base_segs, base_loop), ev))
        return out

    # Prepare Phase 1 candidates (default + n_random unique draws)
    default_p = CorrectionParams()
    rand_cands = [default_p]
    while len(rand_cands) < n_random + 1:
        cand = _sample_params(rng)
        if cand not in rand_cands:
            rand_cands.append(cand)

    use_pool = workers > 1 and len(packed) > 0
    pool_ctx = ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(packed,)) if use_pool else None
    try:
        results = eval_batch(pool_ctx, rand_cands, "rand")
        best_p, best_score, best_ev = results[0]
        log(f"  default  iou={best_ev['mean_iou']:.4f}  loop={best_ev['loop_iou']:.4f}  "
            f"segs={best_ev['mean_segments']:.2f}  score={best_score:.4f}")

        for cand, sc, ev in results[1:]:
            if sc > best_score + 1e-6:
                best_score, best_p, best_ev = sc, cand, ev
        log(f"  after rand  BEST iou={best_ev['mean_iou']:.4f}  loop={best_ev['loop_iou']:.4f}  "
            f"segs={best_ev['mean_segments']:.2f}  ({time.time() - t_start:.1f}s)")

        # Phase 2: parallel steepest-ascent coordinate hill-climbing around best_p
        if refine:
            for p_idx in range(1, max_climb_passes + 1):
                nbrs = []
                for field_name, values in SEARCH_SPACE.items():
                    cur_val = getattr(best_p, field_name)
                    idx = values.index(cur_val)
                    for nbr_idx in (idx - 1, idx + 1):
                        if 0 <= nbr_idx < len(values):
                            nbrs.append(dataclasses.replace(best_p, **{field_name: values[nbr_idx]}))
                nbr_res = eval_batch(pool_ctx, nbrs, f"climb{p_idx}")
                improved = False
                for cand, sc, ev in nbr_res:
                    if sc > best_score + 1e-6:
                        best_score, best_p, best_ev = sc, cand, ev
                        improved = True
                if not improved:
                    break
                log(f"  climb pass {p_idx}  BEST iou={best_ev['mean_iou']:.4f}  "
                    f"loop={best_ev['loop_iou']:.4f}  segs={best_ev['mean_segments']:.2f}  "
                    f"({time.time() - t_start:.1f}s)")
    finally:
        if pool_ctx is not None:
            pool_ctx.shutdown(wait=True)

    return best_p, best_ev


def _make_extractor(name: str):
    return HybridExtractor() if name == "hybrid" else ZhangSuenExtractor()


def save_visual_checks(samples: list[ComponentSample], params: CorrectionParams, out_dir: Path,
                       extractor_name: str = "hybrid") -> None:
    """Save 4-panel visual PNGs for top improved, worst IoU, and loop components."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fitter = CurveFitter(
        extractor=_make_extractor(extractor_name),
        config=CurveFitterConfig(correction="fidelity", correction_params=params),
    )
    scored = []
    for s in samples:
        tr = fitter.fit_with_trace(s.component)
        if tr.fidelity_before is None or tr.fidelity_after is None:
            continue
        gain = tr.fidelity_after["iou"] - tr.fidelity_before["iou"]
        scored.append((gain, tr.fidelity_after["iou"], s, tr))

    if not scored:
        return

    picks = []
    for rank, (_, _, s, tr) in enumerate(sorted(scored, key=lambda x: -x[0])[:3], 1):
        picks.append((f"most_improved_{rank}_{Path(s.page).stem}_c{s.index}.png", s, tr))
    for rank, (_, _, s, tr) in enumerate(sorted(scored, key=lambda x: x[1])[:3], 1):
        picks.append((f"worst_iou_{rank}_{Path(s.page).stem}_c{s.index}.png", s, tr))
    loops = [x for x in scored if x[2].has_loop]
    for rank, (_, _, s, tr) in enumerate(sorted(loops, key=lambda x: -x[0])[:3], 1):
        picks.append((f"loop_{rank}_{Path(s.page).stem}_c{s.index}.png", s, tr))

    for fname, s, tr in picks:
        panel = render_fit_stages(s.component.mask, tr, scale=4)
        cv2.imwrite(str(out_dir / fname), panel)
    print(f"Saved {len(picks)} visual stage panels to {out_dir}")


# ── CLI commands ─────────────────────────────────────────────────────────────

def _print_row(label: str, ev: dict) -> None:
    d_loop = f"{ev['delta_loop_iou']:+.4f}" if ev["delta_loop_iou"] is not None else "   n/a"
    loop_s = f"{ev['loop_iou']:.4f}" if ev["loop_iou"] is not None else "  n/a"
    print(
        f"{label:<28} | {ev['mean_iou']:.4f} ({ev['delta_iou']:+.4f}) | "
        f"{loop_s} ({d_loop}) | {ev['wins']:3d}/{ev['ties']:3d}/{ev['losses']:3d} | "
        f"{ev['mean_segments']:5.2f} | {ev['ms_per_comp']:5.1f}ms"
    )


def cmd_benchmark(args) -> None:
    pages = [p.strip() for p in args.pages.split(",") if p.strip()]
    print(f"Loading {len(pages)} pages from {args.scans} ...")
    samples = load_pages(Path(args.scans), pages, args.dpi, args.max_comps)
    print(f"\nBenchmark on {len(samples)} components ({sum(s.has_loop for s in samples)} with loops):")
    print(f"{'Method':<28} | {'All IoU (delta)':<16} | {'Loop IoU (delta)':<16} | {'W/T/L':<11} | {'Segs':>5} | {'Speed':>7}")
    print("-" * 102)
    configs = [
        ("ZhangSuen + none",          "zhangsuen", "none"),
        ("ZhangSuen + fidelity",      "zhangsuen", "fidelity"),
        ("ZhangSuen + recenter",      "zhangsuen", "recenter"),
        ("Hybrid    + none",          "hybrid",    "none"),
        ("Hybrid    + fidelity",      "hybrid",    "fidelity"),
        ("Hybrid    + fid+recenter",  "hybrid",    "hybrid"),
    ]
    for name, ext, corr in configs:
        ev = evaluate_config(samples, ext, corr, CorrectionParams())
        _print_row(name, ev)


def _render_curves_tile(mask: np.ndarray, curves, scale: int) -> np.ndarray:
    h, w = mask.shape
    sh, sw = max(1, h * scale), max(1, w * scale)
    canvas = cv2.resize(
        cv2.cvtColor((mask > 0).astype(np.uint8) * 65, cv2.COLOR_GRAY2BGR),
        (sw, sh), interpolation=cv2.INTER_NEAREST,
    )
    palette = [(0, 255, 0), (255, 200, 0), (0, 180, 255), (255, 0, 255), (120, 255, 180)]
    for idx, c in enumerate(curves):
        col = palette[idx % len(palette)]
        pts = c.dense_points
        if c.degenerate or len(pts) < 2:
            y, x = int(round(pts[0, 0] * scale)), int(round(pts[0, 1] * scale))
            cv2.circle(canvas, (x, y), max(2, scale), col, -1)
        else:
            xy = np.rint(pts[:, ::-1] * scale).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [xy], False, col, max(1, scale // 2), lineType=cv2.LINE_AA)
    return canvas


def cmd_visuals(args) -> None:
    """Save side-by-side comparison PNGs of ALL 5 methods on real components from a page."""
    page_path = Path(args.scans) / args.page
    samples = load_page_components(page_path, dpi=args.dpi, min_area=120, max_comps=None)
    loops = [s for s in samples if s.has_loop]
    nonloops = [s for s in samples if not s.has_loop]
    # Pick a representative mix: largest/richest loops + normal components
    loops.sort(key=lambda s: -s.component.area)
    nonloops.sort(key=lambda s: -s.component.area)
    half = max(1, args.count // 2)
    chosen = loops[:half] + nonloops[: args.count - half]

    methods = [
        ("1. ZhangSuen (raw)",         "zhangsuen", "none"),
        ("2. ZS + fidelity (rays)",    "zhangsuen", "fidelity"),
        ("3. ZS + recenter (left+2nd)","zhangsuen", "recenter"),
        ("4. Hybrid (raw)",            "hybrid",    "none"),
        ("5. Hybrid + fidelity",       "hybrid",    "fidelity"),
        ("6. Hybrid + fid+recenter",   "hybrid",    "hybrid"),
    ]
    fitters = [
        (label, CurveFitter(extractor=_make_extractor(ext), config=CurveFitterConfig(correction=corr)))
        for label, ext, corr in methods
    ]

    out_dir = Path(args.out) / "method_compare"
    out_dir.mkdir(parents=True, exist_ok=True)
    header_h = 38
    scale = args.scale

    for rank, s in enumerate(chosen, 1):
        h, w = s.component.mask.shape
        sh, sw = max(1, h * scale), max(1, w * scale)
        col_w = max(sw, 260)
        pad_x = (col_w - sw) // 2
        sep = np.full((header_h + sh + 4 + sh, 2, 3), 180, dtype=np.uint8)
        cols = []
        for label, fitter in fitters:
            tr = fitter.fit_with_trace(s.component)
            diff_img = render_fidelity_diff(s.component.mask, tr.corrected_skeleton)
            top_tile = cv2.resize(diff_img, (sw, sh), interpolation=cv2.INTER_NEAREST)
            bot_tile = _render_curves_tile(s.component.mask, tr.curves, scale)
            col = np.zeros((header_h + sh + 4 + sh, col_w, 3), dtype=np.uint8)
            iou = tr.fidelity_after["iou"] if tr.fidelity_after else 0.0
            cv2.putText(col, label, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1, cv2.LINE_AA)
            cv2.putText(col, f"IoU={iou:.4f}  segs={len(tr.segments)}", (6, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 230, 160), 1, cv2.LINE_AA)
            col[header_h : header_h + sh, pad_x : pad_x + sw] = top_tile
            col[header_h + sh + 4 :, pad_x : pad_x + sw] = bot_tile
            cols.append(col)
            cols.append(sep)

        sheet = np.hstack(cols[:-1])
        tag = "loop" if s.has_loop else "word"
        fname = f"{rank:02d}_{tag}_{Path(s.page).stem}_c{s.index}.png"
        cv2.imwrite(str(out_dir / fname), sheet)

    print(f"Saved {len(chosen)} side-by-side {len(methods)}-method comparison sheets to {out_dir}")
    print("Top row = fidelity diff (green=covered, red=missed ink, blue=extra); Bottom row = fitted curves.")


def _log_flush(msg: str) -> None:
    print(msg, flush=True)


def cmd_tune(args) -> None:
    scans = Path(args.scans)
    train_names = [p.strip() for p in args.train_pages.split(",") if p.strip()]
    val_names = [p.strip() for p in args.val_pages.split(",") if p.strip()]
    print("Loading train pages:", flush=True)
    train_s = load_pages(scans, train_names, args.dpi, args.max_comps)
    print("Loading held-out val pages:", flush=True)
    val_s = load_pages(scans, val_names, args.dpi, args.max_comps)

    ext = args.extractor
    print(f"\nTuning CorrectionParams on {ext} ({args.trials} random trials + coordinate climb, "
          f"{args.workers} workers) on {len(train_s)} train components ...", flush=True)
    best_p, train_ev = tune_correction_params(
        train_s, extractor_name=ext, n_random=args.trials,
        workers=args.workers, seed=args.seed, log=_log_flush,
    )

    val_none = evaluate_config(val_s, ext, "none", CorrectionParams())
    val_def = evaluate_config(val_s, ext, "fidelity", CorrectionParams())
    val_best = evaluate_config(val_s, ext, "fidelity", best_p)

    print("\n== Held-out validation comparison ==")
    print(f"{'Method':<28} | {'All IoU (delta)':<16} | {'Loop IoU (delta)':<16} | {'W/T/L':<11} | {'Segs':>5} | {'Speed':>7}")
    print("-" * 102)
    _print_row(f"Val: {ext} + none", val_none)
    _print_row(f"Val: {ext} + fid (def)", val_def)
    _print_row(f"Val: {ext} + fid (tuned)", val_best)
    print("\nBest CorrectionParams:")
    print(json.dumps(dataclasses.asdict(best_p), indent=2))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tuned_correction_params.json").write_text(
        json.dumps({"extractor": ext, "params": dataclasses.asdict(best_p), "train": train_ev,
                    "val_default": val_def, "val_tuned": val_best}, indent=2),
        encoding="utf-8",
    )
    save_visual_checks(val_s, best_p, out_dir, extractor_name=ext)


def cmd_page_curve(args) -> None:
    scans = Path(args.scans)
    train_names = [p.strip() for p in args.train_pages.split(",") if p.strip()]
    val_names = [p.strip() for p in args.val_pages.split(",") if p.strip()]
    sizes = [int(x) for x in args.sizes.split(",") if x.strip()]
    ext = args.extractor

    print(f"Loading train pool pages (workers={args.workers}):", flush=True)
    by_page = [load_page_components(scans / name, dpi=args.dpi, max_comps=args.max_comps) for name in train_names]
    for name, s in zip(train_names, by_page):
        print(f"  {name:<12} -> {len(s):4d} components", flush=True)
    print("Loading held-out val pages:", flush=True)
    val_s = load_pages(scans, val_names, args.dpi, args.max_comps)
    val_def = evaluate_config(val_s, ext, "fidelity", CorrectionParams())
    print(f"\nHeld-out baseline ({ext} + default params): val_iou={val_def['mean_iou']:.4f}, val_loop={val_def['loop_iou']:.4f}\n", flush=True)

    rows = []
    for k in sizes:
        if k > len(by_page):
            print(f"  skip {k}: only {len(by_page)} train pages supplied", flush=True)
            continue
        sub = [s for grp in by_page[:k] for s in grp]
        print(f"--- Tuning on {k} page(s) ({len(sub)} comps) ---", flush=True)
        best_p, tr_ev = tune_correction_params(
            sub, extractor_name=ext, n_random=args.trials,
            workers=args.workers, seed=args.seed, log=_log_flush,
        )
        val_ev = evaluate_config(val_s, ext, "fidelity", best_p)
        gain = val_ev["mean_iou"] - val_def["mean_iou"]
        print(f"  => k={k} pages: train_iou={tr_ev['mean_iou']:.4f}  val_iou={val_ev['mean_iou']:.4f}  "
              f"val_loop={val_ev['loop_iou']:.4f}  gain_vs_def={gain:+.4f}\n", flush=True)
        rows.append({"pages": k, "extractor": ext, "train_comps": len(sub), "train_iou": tr_ev["mean_iou"],
                     "val_iou": val_ev["mean_iou"], "val_loop_iou": val_ev["loop_iou"],
                     "gain_vs_default": gain, "params": dataclasses.asdict(best_p)})

    print("== Page-count curve summary ==")
    print(f"{'Pages':>5} | {'TrainComps':>10} | {'Train IoU':>9} | {'Val IoU':>8} | {'Val Loop':>8} | {'Gain vs Def':>11}")
    print("-" * 68)
    for r in rows:
        print(f"{r['pages']:5d} | {r['train_comps']:10d} | {r['train_iou']:9.4f} | {r['val_iou']:8.4f} | "
              f"{r['val_loop_iou']:8.4f} | {r['gain_vs_default']:+11.4f}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "page_curve.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\nSaved curve results to {out_dir / 'page_curve.json'}")


def main() -> None:
    default_workers = min(6, os.cpu_count() or 1)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--scans", default=DEFAULT_SCANS_DIR)
        p.add_argument("--dpi", type=float, default=None)
        p.add_argument("--max-comps", type=int, default=80, help="max components sampled per page (0 = all)")
        p.add_argument("--out", default=DEFAULT_OUT_DIR)

    p = sub.add_parser("benchmark", help="head-to-head comparison on real pages")
    common(p)
    p.add_argument("--pages", default=DEFAULT_BENCH_PAGES)
    p.set_defaults(fn=cmd_benchmark)

    p = sub.add_parser("visuals", help="save 5-method side-by-side PNG sheets for visual inspection")
    common(p)
    p.add_argument("--page", default="page6.png")
    p.add_argument("--count", type=int, default=8, help="number of components to render")
    p.add_argument("--scale", type=int, default=3, help="zoom scale for rendering")
    p.set_defaults(fn=cmd_visuals)

    p = sub.add_parser("tune", help="derivative-free tuning + held-out validation + visual PNGs")
    common(p)
    p.add_argument("--extractor", choices=["hybrid", "zhangsuen"], default="hybrid")
    p.add_argument("--train-pages", default="page6.png,page20.png,page32.png")
    p.add_argument("--val-pages", default="page50.png,page65.png")
    p.add_argument("--trials", type=int, default=30)
    p.add_argument("--workers", type=int, default=default_workers, help="parallel CPU workers")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_tune)

    p = sub.add_parser("page-curve", help="check how many tuning pages are needed before val IoU flattens")
    common(p)
    p.add_argument("--extractor", choices=["hybrid", "zhangsuen"], default="hybrid")
    p.add_argument("--train-pages", default=DEFAULT_TRAIN_PAGES)
    p.add_argument("--val-pages", default=DEFAULT_VAL_PAGES)
    p.add_argument("--sizes", default="1,2,4,6")
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--workers", type=int, default=default_workers, help="parallel CPU workers")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_page_curve)

    args = ap.parse_args()
    if args.max_comps == 0:
        args.max_comps = None
    args.fn(args)


if __name__ == "__main__":
    main()
