"""
session_report -- summary statistics for a set of TabletWords.

Use after the pilot to compare tablet writing with your paper scans
(word size, stroke counts) and to see how often each issue happens.
Percentiles, not averages (same style as the rest of P1).
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from .loader import TabletWord
from .validate import Issue, ValidationConfig, validate_word


def _dist(values) -> dict | None:
    a = np.asarray(list(values), dtype=float)
    if a.size == 0:
        return None
    p10, p25, p50, p75, p90 = np.percentile(a, [10, 25, 50, 75, 90])
    return {"n": int(a.size), "p10": float(p10), "p25": float(p25), "p50": float(p50),
            "p75": float(p75), "p90": float(p90), "max": float(a.max())}


def session_report(
    words: list[TabletWord],
    issue_map: dict[str, list[Issue]] | None = None,
    cfg: ValidationConfig | None = None,
) -> dict:
    """
    issue_map: word_id -> issues. If None, validate_word is run here.
    """
    if issue_map is None:
        issue_map = {w.word_id: validate_word(w, cfg) for w in words}

    code_counts: Counter = Counter()
    words_with_errors = 0
    for w in words:
        issues = issue_map.get(w.word_id, [])
        if any(i.level == "error" for i in issues):
            words_with_errors += 1
        for i in issues:
            code_counts[f"{i.level}:{i.code}"] += 1

    gaps_ms, steps_mm = [], []
    widths, heights, n_strokes, durations = [], [], [], []
    n_taps = 0
    for w in words:
        if not w.strokes:
            continue
        pts = np.vstack([s.points for s in w.strokes])
        widths.append(float(np.ptp(pts[:, 0])))
        heights.append(float(np.ptp(pts[:, 1])))
        durations.append(float(pts[:, 2].max() - pts[:, 2].min()))
        n_strokes.append(len(w.strokes))
        n_taps += sum(1 for s in w.strokes if s.is_tap)
        for s in w.strokes:
            if s.n_points >= 2:
                dt = np.diff(s.points[:, 2])
                gaps_ms.extend(dt[dt > 0].tolist())
                steps_mm.extend(np.hypot(np.diff(s.points[:, 0]), np.diff(s.points[:, 1])).tolist())

    return {
        "n_words": len(words),
        "words_with_errors": words_with_errors,
        "issue_counts": dict(code_counts),
        "strokes_per_word": _dist(n_strokes),
        "taps_total": n_taps,
        "point_gap_ms": _dist(gaps_ms),
        "point_step_mm": _dist(steps_mm),
        "word_width_mm": _dist(widths),
        "word_height_mm": _dist(heights),
        "word_duration_ms": _dist(durations),
    }
