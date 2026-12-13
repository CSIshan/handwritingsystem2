"""
Synthetic tablet words, for testing the pipeline before real recordings exist.

NOT real handwriting. They contain the situations the orderer must handle:
closed loops (o, a, d), crossings (t, x, e), retrace (l, n, m, u, p),
detached dots (i) and a consistent "writer habit":
    - i-dots are written AFTER the whole word
    - t-crossbars are written right after the t stem
A model that learns this habit proves the plumbing works. It says nothing
about real handwriting.

Units: mm. Output uses y DOWN (like the capture tool); templates are y UP
and flipped at the end.
"""
from __future__ import annotations

import numpy as np

from .tablet.loader import Stroke, TabletWord

LETTERS = "acdeilmnoptux"
LETTER_GAP_MM = 1.2
SAMPLE_MS = 16.7


def _line(p0, p1, n=20):
    t = np.linspace(0, 1, n)[:, None]
    return np.asarray(p0, float) * (1 - t) + np.asarray(p1, float) * t


def _arc(cx, cy, rx, ry, a0, a1, n=40):
    a = np.radians(np.linspace(a0, a1, n))
    return np.column_stack([cx + rx * np.cos(a), cy + ry * np.sin(a)])


def _cat(*parts):
    out = [parts[0]]
    for p in parts[1:]:
        out.append(p[1:])                       # no duplicated join point
    return np.vstack(out)


# Each template returns (list of strokes, width, kind) where kind marks strokes
# that are "late" (dot) so the habit rule can defer them.
def _o():
    return [_arc(1.9, 2.0, 1.9, 2.0, 90, 90 + 370)], 3.8, [False]


def _l():
    return [_cat(_line((0.5, 0), (1.5, 8)), _line((1.5, 8), (0.5, 0)))], 2.0, [False]


def _i():
    return [_line((1.0, 0), (1.0, 4)), np.array([[1.2, 5.8]])], 2.0, [False, True]


def _t():
    return [_line((1.0, 7), (1.0, 0)), _line((-0.2, 4.2), (2.2, 4.2))], 2.6, [False, False]


def _x():
    return [_line((0, 4), (3.6, 0)), _line((3.6, 4), (0, 0))], 3.6, [False, False]


def _n():
    return [_cat(_line((0.2, 4), (0.2, 0)), _line((0.2, 0), (0.2, 2.4)),
                 _arc(1.6, 2.4, 1.4, 1.6, 180, 0), _line((3.0, 2.4), (3.0, 0)))], 3.2, [False]


def _u():
    return [_cat(_line((0.2, 4), (0.2, 1.8)), _arc(1.6, 1.8, 1.4, 1.8, 180, 360),
                 _line((3.0, 1.8), (3.0, 4)), _line((3.0, 4), (3.0, 0)))], 3.2, [False]


def _a():
    return [_arc(1.8, 2.0, 1.7, 2.0, 60, 60 + 365), _line((3.5, 4), (3.5, 0))], 3.8, [False, False]


def _d():
    return [_arc(1.8, 2.0, 1.7, 2.0, 60, 60 + 365), _line((3.5, 8), (3.5, 0))], 3.8, [False, False]


def _p():
    return [_cat(_line((0.2, 4), (0.2, -3)), _line((0.2, -3), (0.25, 2.68)),
                 _arc(2.0, 2.0, 1.8, 2.0, 160, -200))], 3.8, [False]


def _e():
    return [_cat(_line((0.2, 2), (3.4, 2)), _arc(1.8, 2.0, 1.6, 2.0, 0, 315))], 3.6, [False]


def _c():
    return [_arc(1.8, 2.0, 1.6, 2.0, 40, 320)], 3.4, [False]


def _m():
    return [_cat(_line((0.2, 4), (0.2, 0)), _line((0.2, 0), (0.2, 2.4)),
                 _arc(1.55, 2.4, 1.35, 1.6, 180, 0), _line((2.9, 2.4), (2.9, 0)),
                 _line((2.9, 0), (2.9, 2.4)), _arc(4.25, 2.4, 1.35, 1.6, 180, 0),
                 _line((5.6, 2.4), (5.6, 0)))], 5.8, [False]


TEMPLATES = {"o": _o, "l": _l, "i": _i, "t": _t, "x": _x, "n": _n, "u": _u,
             "a": _a, "d": _d, "p": _p, "e": _e, "c": _c, "m": _m}


def _sample_stroke(path: np.ndarray, t_start: float, rng: np.random.Generator,
                   noise_mm: float = 0.03, sample_ms: float = SAMPLE_MS) -> np.ndarray:
    """Walk along `path` with an eased speed, sampled every ~16.7 ms. Returns (N,4)."""
    if len(path) == 1:
        p = path[0] + rng.normal(0, noise_mm, 2)
        return np.array([[p[0], p[1], t_start, 0.3]])
    seg = np.hypot(*np.diff(path, axis=0).T)
    u = np.r_[0, np.cumsum(seg)]
    length = u[-1]
    speed = rng.uniform(45, 85)                                 # mm/s
    total_ms = max(60.0, 1000.0 * length / speed)
    times = np.arange(0.0, total_ms, sample_ms + rng.normal(0, 0.4))
    times = np.r_[times, total_ms]
    tau = np.clip(times / total_ms, 0, 1)
    s = length * (tau * tau * (3 - 2 * tau) * 0.5 + tau * 0.5)  # gentle ease in/out
    x = np.interp(s, u, path[:, 0]) + rng.normal(0, noise_mm, len(s))
    y = np.interp(s, u, path[:, 1]) + rng.normal(0, noise_mm, len(s))
    pressure = 0.15 + 0.35 * np.sin(np.pi * tau)
    return np.column_stack([x, y, t_start + times, pressure])


def make_synthetic_word(text: str, rng: np.random.Generator, word_id: str | None = None,
                        x0: float = 10.0, baseline_y: float = 40.0,
                        noise_mm: float = 0.03, sample_ms: float = SAMPLE_MS) -> TabletWord:
    """text: letters from LETTERS only."""
    bad = set(text) - set(TEMPLATES)
    if bad:
        raise ValueError(f"unsupported letters {sorted(bad)}")

    normal: list[np.ndarray] = []         # strokes written in order
    late: list[np.ndarray] = []           # i-dots: written after the word
    cursor = x0
    for ch in text:
        strokes, width, late_flags = TEMPLATES[ch]()
        scale = rng.uniform(0.92, 1.08)
        slant = rng.uniform(0.10, 0.22)
        for pts, is_late in zip(strokes, late_flags):
            p = pts.copy() * scale
            p[:, 0] += slant * p[:, 1] + cursor                  # slant + position
            p[:, 1] = baseline_y - p[:, 1]                       # flip to y down
            (late if is_late else normal).append(p)
        cursor += width * scale + LETTER_GAP_MM

    ordered = normal + late
    t = 0.0
    out: list[Stroke] = []
    for i, path in enumerate(ordered):
        pts = _sample_stroke(path, t, rng, noise_mm, sample_ms)
        out.append(Stroke(points=pts))
        t = pts[-1, 2] + rng.uniform(70, 180)                    # pen-up pause
    wid = word_id or f"syn_{text}"
    return TabletWord(word_id=wid, text=text, session_id="synthetic", calibration_id="synthetic",
                      strokes=out, meta={"synthetic": True})


def make_synthetic_words(n: int, seed: int = 0, min_len: int = 2, max_len: int = 5,
                         noise_mm: float = 0.03, sample_ms: float = SAMPLE_MS) -> list[TabletWord]:
    """n words with unique texts."""
    rng = np.random.default_rng(seed)
    seen, words = set(), []
    guard = 0
    while len(words) < n and guard < 100 * n + 100:
        guard += 1
        length = int(rng.integers(min_len, max_len + 1))
        text = "".join(rng.choice(list(LETTERS), size=length))
        if text in seen:
            continue
        seen.add(text)
        words.append(make_synthetic_word(text, rng, word_id=f"syn{len(words):04d}",
                                         noise_mm=noise_mm, sample_ms=sample_ms))
    return words
