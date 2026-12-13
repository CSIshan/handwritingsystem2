"""
Rules-only baseline. The learned model has to beat this to be worth its
complexity.

Rules:
  1. Start at the leftmost piece, begin at its left end.
  2. Keep going: if a piece starts where the pen is (within tol), continue
     into it (smoothest turn wins). Otherwise lift the pen and jump to the
     leftmost unused piece.
  3. Dots (very short pieces) and crossbars (short, nearly horizontal pieces
     with a free tip end) are written LAST, left to right.
It never predicts retrace, so words with retrace can never be exactly right.
Works on the baseline frame (x right, y up).
"""
from __future__ import annotations

import numpy as np

from .features import Prepared


def _unit(v):
    n = float(np.hypot(*v))
    return v / n if n > 1e-9 else np.zeros(2)


def _is_dot(length: float, dot_mm: float) -> bool:
    return length < dot_mm


def _is_bar(p0, p1, length, bar_max_mm, bar_angle_deg) -> bool:
    if length < 1.0 or length > bar_max_mm:
        return False
    d = p1 - p0
    angle = abs(np.degrees(np.arctan2(d[1], d[0])))
    angle = min(angle, 180 - angle)
    return angle < bar_angle_deg


def predict_order_rules(prep: Prepared, tol_mm: float = 1.0, dot_mm: float = 1.5,
                        bar_max_mm: float = 6.0, bar_angle_deg: float = 25.0) -> list[tuple[int, int]]:
    n = prep.n
    if n == 0:
        return []
    deferred = [i for i in range(n)
                if _is_dot(prep.lengths[i], dot_mm)
                or _is_bar(prep.start_f[i], prep.end_f[i], prep.lengths[i], bar_max_mm, bar_angle_deg)]
    main = [i for i in range(n) if i not in deferred]
    if not main:                                  # everything looked like a dot/bar
        main, deferred = list(range(n)), []

    def left_end_direction(i):
        return 1 if prep.start_f[i][0] <= prep.end_f[i][0] else -1

    def ends(i, d):
        return (prep.start_f[i], prep.end_f[i]) if d > 0 else (prep.end_f[i], prep.start_f[i])

    order: list[tuple[int, int]] = []
    unused = set(main)
    pen, heading = None, np.zeros(2)
    while unused:
        best = None
        if pen is not None:
            for i in unused:
                for d in (1, -1):
                    s, e = ends(i, d)
                    gap = float(np.hypot(*(s - pen)))
                    if gap <= tol_mm:
                        turn = float(np.dot(_unit(e - s), heading)) if prep.lengths[i] > 0 else 0.0
                        key = (gap - 0.5 * turn, i)            # close and straight ahead wins
                        if best is None or key < best[0]:
                            best = (key, i, d)
        if best is None:                                       # pen lift: leftmost remaining
            i = min(unused, key=lambda j: (min(prep.start_f[j][0], prep.end_f[j][0]), j))
            best = (None, i, left_end_direction(i))
        _, i, d = best
        s, e = ends(i, d)
        order.append((i, d))
        unused.discard(i)
        pen, heading = e, _unit(e - s)

    for i in sorted(deferred, key=lambda j: (min(prep.start_f[j][0], prep.end_f[j][0]), j)):
        order.append((i, left_end_direction(i)))
    return order
