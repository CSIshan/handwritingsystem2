"""
validate_word -- content checks on a parsed TabletWord.

It only REPORTS. It never edits or drops anything.
  error   = leave this word out of training
  warning = keep it, but it shows up in the report

Expected capture rate on the Intuos in a browser is ~60 points/second
(about 16-17 ms between points), so thresholds are set for that.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .loader import TabletWord


@dataclass(frozen=True)
class ValidationConfig:
    max_median_gap_ms: float = 30.0       # worse than this = low sample rate
    max_point_gap_mm: float = 3.0         # bigger step inside a stroke = "sparse"
    max_speed_mm_per_ms: float = 5.0      # 5000 mm/s = glitch, not handwriting
    min_word_width_mm: float = 0.5        # 'i', 'l' and 'I' are only ~1 mm wide
    max_word_width_mm: float = 200.0
    min_word_height_mm: float = 1.5
    max_word_height_mm: float = 60.0
    known_calibration_ids: Optional[frozenset] = None


@dataclass(frozen=True)
class Issue:
    level: str      # "error" or "warning"
    code: str
    message: str


def validate_word(word: TabletWord, cfg: ValidationConfig | None = None) -> list[Issue]:
    cfg = cfg or ValidationConfig()
    issues: list[Issue] = []

    def err(code, msg):
        issues.append(Issue("error", code, msg))

    def warn(code, msg):
        issues.append(Issue("warning", code, msg))

    if not word.text.strip():
        err("empty_text", "word text is empty")

    if cfg.known_calibration_ids is not None and word.calibration_id not in cfg.known_calibration_ids:
        warn("unknown_calibration", f"calibration id {word.calibration_id!r} is not in the known list")

    if not word.strokes:
        err("no_strokes", "word has no strokes")
        return issues

    if all(s.is_tap for s in word.strokes):
        err("only_taps", "every stroke is a single point")

    all_pts = np.vstack([s.points for s in word.strokes])

    pressure = all_pts[:, 3]
    if pressure.min() < 0 or pressure.max() > 1.0 + 1e-6:
        err("pressure_range", f"pressure outside 0..1 (min {pressure.min():.3f}, max {pressure.max():.3f})")

    width = float(np.ptp(all_pts[:, 0]))
    height = float(np.ptp(all_pts[:, 1]))
    if width < cfg.min_word_width_mm or width > cfg.max_word_width_mm:
        err("word_width", f"word width {width:.1f} mm outside {cfg.min_word_width_mm}-{cfg.max_word_width_mm}")
    if height < cfg.min_word_height_mm or height > cfg.max_word_height_mm:
        err("word_height", f"word height {height:.1f} mm outside {cfg.min_word_height_mm}-{cfg.max_word_height_mm}")

    # ── time order and step statistics ───────────────────────────────────────
    all_dt: list[np.ndarray] = []
    all_step: list[np.ndarray] = []
    prev_end = None
    for i, s in enumerate(word.strokes):
        t = s.points[:, 2]
        if prev_end is not None and t[0] < prev_end:
            err("time_backwards_between_strokes", f"stroke {i} starts before stroke {i - 1} ended")
        prev_end = t[-1]
        if s.n_points < 2:
            continue
        dt = np.diff(t)
        d = np.hypot(np.diff(s.points[:, 0]), np.diff(s.points[:, 1]))
        if np.any(dt < 0):
            err("time_backwards_in_stroke", f"stroke {i} has timestamps going backwards")
        all_dt.append(dt)
        all_step.append(d)

    if all_dt:
        dt = np.concatenate(all_dt)
        step = np.concatenate(all_step)

        pos = dt > 0
        if pos.any():
            med = float(np.median(dt[pos]))
            if med > cfg.max_median_gap_ms:
                warn("low_sample_rate", f"median gap {med:.1f} ms (limit {cfg.max_median_gap_ms})")
            speed = step[pos] / dt[pos]
            n_fast = int(np.sum(speed > cfg.max_speed_mm_per_ms))
            if n_fast:
                warn("speed_glitch", f"{n_fast} steps faster than {cfg.max_speed_mm_per_ms} mm/ms")

        n_zero = int(np.sum((dt == 0) & (step > 0)))
        if n_zero:
            warn("zero_time_steps", f"{n_zero} steps moved with zero elapsed time")

        n_sparse = int(np.sum(step > cfg.max_point_gap_mm))
        if n_sparse:
            warn("sparse_points",
                 f"{n_sparse} of {len(step)} steps ({100.0 * n_sparse / len(step):.1f}%) "
                 f"are bigger than {cfg.max_point_gap_mm} mm")

    return issues


def has_errors(issues: list[Issue]) -> bool:
    return any(i.level == "error" for i in issues)
