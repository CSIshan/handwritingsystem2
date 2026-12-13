"""
Numpy-only preparation for the ordering model (no torch needed here).

Pieces -> features:
  each piece is resampled to 16 points, in mm in the baseline frame
  (x from the word's left edge, y above the baseline), plus length, what
  kind of end each side is (tip / junction / open) and a closed-loop flag.
  A piece is described twice: forward and reversed.

Decoding rules (the SAME function is used in training labels and in beam
search, so they can never disagree):
  - candidate index 2*i = piece i forward, 2*i+1 = piece i reversed,
    index 2*N = STOP
  - a piece can be chosen while it has been visited fewer than max_visits times
    (retrace and overlapping strokes need repeats)
  - STOP is allowed only when every REQUIRED piece (length >= required_min_mm,
    or an isolated floating dot with no junction at either end) has been visited
    at least once, and at least one piece was drawn. Tiny junction stubs remain
    optional.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .sample import OrderingSample

N_RESAMPLE = 16
FEAT_DIM = 2 * N_RESAMPLE * 2 + 1 + 3 + 3 + 1
MAX_VISITS = 4
REQUIRED_MIN_MM = 1.0
_KIND = {"tip": 0, "junction": 1, "open": 2}

# Character vocabulary for optional word-text conditioning:
# 0 = <PAD>, 1 = <UNK>, 2..96 = printable ASCII (32..126)
CHAR_PAD = 0
CHAR_UNK = 1
VOCAB_SIZE = 2 + (127 - 32)


def encode_text(text: str) -> np.ndarray:
    """Encode a word string into int64 character IDs (empty array if blank)."""
    s = (text or "").strip()
    if not s:
        return np.zeros((0,), dtype=np.int64)
    ids = [2 + (ord(ch) - 32) if 32 <= ord(ch) < 127 else CHAR_UNK for ch in s]
    return np.array(ids, dtype=np.int64)


def resample_polyline(points: np.ndarray, n: int = N_RESAMPLE) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    if len(pts) == 1:
        return np.repeat(pts, n, axis=0)
    u = np.r_[0.0, np.cumsum(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])))]
    if u[-1] == 0:
        return np.repeat(pts[:1], n, axis=0)
    t = np.linspace(0.0, u[-1], n)
    return np.column_stack([np.interp(t, u, pts[:, 0]), np.interp(t, u, pts[:, 1])])


def _length(points: np.ndarray) -> float:
    if len(points) < 2:
        return 0.0
    return float(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1])).sum())


def _end_tangents(points: np.ndarray, look_mm: float = 0.6) -> tuple[np.ndarray, np.ndarray]:
    """Unit (outgoing start tangent, incoming end tangent) along `points` in mm."""
    pts = np.asarray(points, dtype=float)
    if len(pts) < 2:
        z = np.zeros(2, dtype=float)
        return z, z.copy()
    seg = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    u = np.r_[0.0, np.cumsum(seg)]
    if u[-1] <= 1e-9:
        z = np.zeros(2, dtype=float)
        return z, z.copy()

    # Outgoing tangent leaving pts[0]
    idx_s = int(np.searchsorted(u, min(look_mm, u[-1]), side="left"))
    idx_s = max(1, min(idx_s, len(pts) - 1))
    vs = pts[idx_s] - pts[0]
    ns = float(np.hypot(vs[0], vs[1]))
    tan_s = (vs / ns) if ns > 1e-9 else np.zeros(2, dtype=float)

    # Incoming tangent arriving at pts[-1]
    target_e = max(0.0, u[-1] - look_mm)
    idx_e = int(np.searchsorted(u, target_e, side="right")) - 1
    idx_e = max(0, min(idx_e, len(pts) - 2))
    ve = pts[-1] - pts[idx_e]
    ne = float(np.hypot(ve[0], ve[1]))
    tan_e = (ve / ne) if ne > 1e-9 else np.zeros(2, dtype=float)
    return tan_s, tan_e


def _oriented_features(points, start_kind, end_kind, closed, length, word_width: float) -> np.ndarray:
    r = resample_polyline(points)
    # Width-invariant position: x normalized to [0, 1] across the word so 12-letter
    # scanned words never go out-of-distribution; y stays in real mm above baseline.
    pos = np.column_stack([r[:, 0] / word_width, r[:, 1] / 10.0])
    onehot = np.zeros(6)
    onehot[_KIND.get(start_kind, 2)] = 1.0
    onehot[3 + _KIND.get(end_kind, 2)] = 1.0
    return np.concatenate([
        pos.ravel(), ((r - r[0]) / 5.0).ravel(),
        [np.log1p(length)], onehot, [float(closed)],
    ])


@dataclass(eq=False)
class Prepared:
    n: int
    feats_f: np.ndarray        # (N, FEAT_DIM)
    feats_r: np.ndarray
    start_f: np.ndarray        # (N, 2) start point when drawn forward
    end_f: np.ndarray          # (N, 2)
    tan_start_f: np.ndarray    # (N, 2) unit tangent leaving start_f when drawn forward
    tan_end_f: np.ndarray      # (N, 2) unit tangent arriving at end_f when drawn forward
    word_width: float          # mm span of the word (>= 1.0)
    lengths: np.ndarray        # (N,) mm
    required: np.ndarray       # (N,) bool
    visits: np.ndarray         # (V, 2) int: piece, direction (+1/-1); empty for unlabeled scans
    word_id: str = ""
    text: str = ""


def prepare(sample: OrderingSample) -> Prepared:
    n = len(sample.pieces)
    ff = np.zeros((n, FEAT_DIM))
    fr = np.zeros((n, FEAT_DIM))
    start = np.zeros((n, 2))
    end = np.zeros((n, 2))
    tan_s = np.zeros((n, 2))
    tan_e = np.zeros((n, 2))
    lengths = np.zeros(n)
    if n > 0:
        all_x = np.concatenate([np.asarray(pts, dtype=float)[:, 0] for pts in sample.pieces if len(pts)])
        word_width = max(1.0, float(all_x.max() - all_x.min())) if len(all_x) else 1.0
    else:
        word_width = 1.0
    isolated_ends = np.zeros(n, dtype=bool)
    for i, pts in enumerate(sample.pieces):
        L = _length(pts)
        lengths[i] = L
        isolated_ends[i] = (
            sample.start_kind[i] != "junction"
            and sample.end_kind[i] != "junction"
        )
        ff[i] = _oriented_features(pts, sample.start_kind[i], sample.end_kind[i], sample.closed[i], L, word_width)
        fr[i] = _oriented_features(pts[::-1], sample.end_kind[i], sample.start_kind[i], sample.closed[i], L, word_width)
        start[i], end[i] = pts[0], pts[-1]
        tan_s[i], tan_e[i] = _end_tangents(pts)

    # A true floating dot (i/j dot) has no junction endpoints AND sits separated
    # in space (> 1.25 mm) from all other pieces' endpoints. Tiny broken fragments
    # inside a letter crossing stay optional so labeler & decoder always agree.
    floating_dot = np.zeros(n, dtype=bool)
    for i in range(n):
        if not isolated_ends[i]:
            continue
        ei = (start[i], end[i])
        near_other = False
        for j in range(n):
            if j == i:
                continue
            ej = (start[j], end[j])
            if any(float(np.hypot(*(p - q))) <= 1.25 for p in ei for q in ej):
                near_other = True
                break
        if not near_other:
            floating_dot[i] = True

    visits = np.array(sample.visits, dtype=np.int64).reshape(-1, 2)
    required = (lengths >= REQUIRED_MIN_MM) | floating_dot
    return Prepared(n, ff, fr, start, end, tan_s, tan_e, word_width,
                    lengths, required, visits,
                    sample.word_id, sample.text)


def prepare_pieces(pieces, start_kind, end_kind, closed, text: str = "") -> Prepared:
    """For scans: pieces already in the baseline frame, no labels (optional known text)."""
    s = OrderingSample("", text or "", 0, list(pieces), list(start_kind), list(end_kind),
                       list(closed), [], [])
    return prepare(s)


def permute(prep: Prepared, perm: np.ndarray) -> Prepared:
    """New piece i = old piece perm[i]. Visits are renumbered to match."""
    inv = np.empty_like(perm)
    inv[perm] = np.arange(len(perm))
    visits = prep.visits.copy()
    if len(visits):
        visits[:, 0] = inv[visits[:, 0]]
    return Prepared(prep.n, prep.feats_f[perm], prep.feats_r[perm], prep.start_f[perm],
                    prep.end_f[perm], prep.tan_start_f[perm], prep.tan_end_f[perm],
                    prep.word_width, prep.lengths[perm], prep.required[perm], visits,
                    prep.word_id, prep.text)


def valid_mask(counts: np.ndarray, required: np.ndarray, max_visits: int = MAX_VISITS) -> np.ndarray:
    """(2N+1,) bool: which choices are allowed right now."""
    n = len(counts)
    mask = np.zeros(2 * n + 1, dtype=bool)
    ok = counts < max_visits
    mask[0:2 * n:2] = ok
    mask[1:2 * n:2] = ok
    mask[2 * n] = (bool(np.all(counts[required] >= 1)) and int(counts.sum()) >= 1) if n else True
    return mask


def token_to_visit(token: int) -> tuple[int, int]:
    return token // 2, (1 if token % 2 == 0 else -1)


def visit_to_token(piece: int, direction: int) -> int:
    return 2 * piece + (0 if direction > 0 else 1)


def oriented_end(prep: Prepared, piece: int, direction: int) -> np.ndarray:
    return prep.end_f[piece] if direction > 0 else prep.start_f[piece]


def oriented_end_dir(prep: Prepared, piece: int, direction: int) -> np.ndarray:
    """Unit direction vector the pen is moving in as it finishes (piece, direction)."""
    return prep.tan_end_f[piece] if direction > 0 else -prep.tan_start_f[piece]


def build_steps(prep: Prepared, max_visits: int = MAX_VISITS) -> dict:
    """
    Teacher-forcing inputs: one step per visit plus a final STOP step.
    Raises ValueError if the labels break the decoding rules.
    """
    n = prep.n
    counts = np.zeros(n, dtype=np.int32)
    prev_token, prev_piece, pen = -1, -1, np.zeros(2)
    prev_dir = np.zeros(2)
    out = {k: [] for k in ("prev_token", "pen_xy", "prev_dir", "counts", "prev_piece", "mask", "target")}
    items = [tuple(v) for v in prep.visits.tolist()] + [None]
    for item in items:
        mask = valid_mask(counts, prep.required, max_visits)
        if item is None:
            target = 2 * n
        else:
            target = visit_to_token(item[0], item[1])
        if not mask[target]:
            raise ValueError(f"label for {prep.word_id!r} breaks the decoding rules at step {len(out['target'])}")
        out["prev_token"].append(prev_token)
        out["pen_xy"].append(pen.copy())
        out["prev_dir"].append(prev_dir.copy())
        out["counts"].append(counts.copy())
        out["prev_piece"].append(prev_piece)
        out["mask"].append(mask)
        out["target"].append(target)
        if item is not None:
            p, d = item
            counts[p] += 1
            prev_token, prev_piece = target, p
            pen = oriented_end(prep, p, d)
            prev_dir = oriented_end_dir(prep, p, d)
    return {k: np.array(v) for k, v in out.items()}
