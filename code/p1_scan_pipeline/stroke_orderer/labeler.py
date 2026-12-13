"""
Labeler: tablet time order -> piece visit sequence.

Input
  dense : list of (M_k, 3) arrays per tablet stroke  (x_mm, y_mm, t_ms)
  pieces: list of Piece in the SAME mm frame as `dense`

Output  LabelResult
  visits : ordered list of Visit(piece, direction, ...). A retrace is a visit
           to the same piece in the opposite direction, right after the first.
           A piece may be visited up to max_visits times (retrace, overlapping strokes).
  flags  : everything doubtful. severity "hard" = do not use this word for
           training, "soft" = keep it but report it. Nothing is guessed silently.

How it works (plain words)
  1. Every tablet point is matched to the pieces it lies on.
  2. A small Viterbi decoder picks, for every point, ONE piece (or "none"),
     preferring to stay on the same piece. Switching costs something, except
     right after a real pen lift (then it is free).
  3. Runs of points on one piece are cut where the pen turns around
     (retrace) or lifts, giving visits with a direction taken from how the
     position along the piece changes over time.
  4. Checks: every piece visited? direction clear? revisits only as an
     immediate turn-around? too many unmatched points?
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from .pieces import Piece

_INF = 1e9


@dataclass(frozen=True)
class LabelConfig:
    max_dist_mm: float = 1.0          # a tablet point matches pieces this close
    sigma_mm: float = 0.35
    none_cost: float = 4.0            # cost of saying "no piece" for a point
    switch_cost: float = 3.0          # piece -> piece without a pen lift
    none_switch_cost: float = 2.0
    piece_step_mm: float = 0.1
    knn: int = 24
    min_visit_mm: float = 0.6         # shorter visits to long pieces are noise
    min_dir_mm: float = 0.3           # below this the direction is unclear
    turn_hysteresis_mm: float = 0.9   # reversal bigger than this = real turn-around
    min_coverage: float = 0.5         # first visit covering less than this is a soft flag
    max_unassigned_frac: float = 0.12
    tiny_piece_mm: float = 1.0        # pieces this short: direction is arbitrary, visit optional
    max_visits: int = 4               # a piece may be drawn up to 4 times (e.g. two retraced halves meeting on one curve)


@dataclass
class Visit:
    piece: int
    direction: int            # +1 = along the piece as stored, -1 = reversed
    s0: float
    s1: float
    t0: float
    t1: float
    stroke: int               # tablet stroke index (changes = real pen lift)
    lift_before: bool
    n_points: int
    coverage: float


@dataclass(frozen=True)
class LabelFlag:
    code: str
    severity: str             # "hard" | "soft"
    detail: str = ""


@dataclass
class LabelResult:
    visits: list[Visit]
    flags: list[LabelFlag]
    stats: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not any(f.severity == "hard" for f in self.flags)

    def codes(self) -> set[str]:
        return {f.code for f in self.flags}


# ── helpers ──────────────────────────────────────────────────────────────────

def _densify_piece(points: np.ndarray, step: float):
    """Samples every ~step mm along a piece; returns (samples (K,2), s (K,), length)."""
    pts = np.asarray(points, float)
    if len(pts) == 1:
        return pts.copy(), np.zeros(1), 0.0
    seg = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    u = np.r_[0.0, np.cumsum(seg)]
    length = float(u[-1])
    if length == 0:
        return pts[:1].copy(), np.zeros(1), 0.0
    k = max(2, int(np.ceil(length / step)) + 1)
    s = np.linspace(0.0, length, k)
    return np.column_stack([np.interp(s, u, pts[:, 0]), np.interp(s, u, pts[:, 1])]), s, length


def unwrap_circular(s: np.ndarray, length: float) -> np.ndarray:
    """
    On a closed loop the position jumps from ~length back to ~0 when the pen
    passes the start node. Remove those jumps so position keeps increasing
    (or decreasing) through the node.
    """
    out = s.copy()
    shift = 0.0
    for i in range(1, len(s)):
        d = s[i] - s[i - 1]
        if d > length / 2:
            shift -= length
        elif d < -length / 2:
            shift += length
        out[i] = s[i] + shift
    return out


def monotone_segments(s: np.ndarray, hyst: float) -> list[tuple[int, int]]:
    """
    Cut a 1-D position signal into monotone stretches (index pairs, inclusive).
    A reversal counts only if it is bigger than `hyst` (zig-zag detection).
    """
    n = len(s)
    if n < 2:
        return [(0, max(0, n - 1))]
    pivots = [0]
    direction, ext = 0, 0
    for i in range(1, n):
        if direction == 0:
            if s[i] - s[ext] >= hyst:
                direction, ext = 1, i
            elif s[ext] - s[i] >= hyst:
                direction, ext = -1, i
        elif direction == 1:
            if s[i] > s[ext]:
                ext = i
            elif s[ext] - s[i] >= hyst:
                pivots.append(ext)
                direction, ext = -1, i
        else:
            if s[i] < s[ext]:
                ext = i
            elif s[i] - s[ext] >= hyst:
                pivots.append(ext)
                direction, ext = 1, i
    pivots.append(n - 1)
    return [(pivots[j], pivots[j + 1]) for j in range(len(pivots) - 1)]


# ── main entry ───────────────────────────────────────────────────────────────

def label_pieces(dense: list[np.ndarray], pieces: list[Piece],
                 cfg: LabelConfig = LabelConfig()) -> LabelResult:
    flags: list[LabelFlag] = []

    def hard(code, detail=""):
        flags.append(LabelFlag(code, "hard", detail))

    def soft(code, detail=""):
        flags.append(LabelFlag(code, "soft", detail))

    if not pieces:
        hard("no_pieces")
        return LabelResult([], flags)
    if not dense:
        hard("no_strokes")
        return LabelResult([], flags)

    P = len(pieces)
    lengths = np.zeros(P)
    samples, owner, arc = [], [], []
    for i, pc in enumerate(pieces):
        smp, s, L = _densify_piece(pc.points, cfg.piece_step_mm)
        lengths[i] = L
        samples.append(smp)
        owner.append(np.full(len(smp), i))
        arc.append(s)
    samples = np.vstack(samples)
    owner = np.concatenate(owner)
    arc = np.concatenate(arc)
    tree = cKDTree(samples)

    # all tablet points, in time order, with their stroke index
    xy = np.vstack([d[:, :2] for d in dense])
    tt = np.concatenate([d[:, 2] for d in dense])
    stroke_id = np.concatenate([np.full(len(d), k) for k, d in enumerate(dense)])
    M = len(xy)

    # ── 1. which pieces is each point near? ──────────────────────────────────
    k = min(cfg.knn, len(samples))
    dist, idx = tree.query(xy, k=k, distance_upper_bound=cfg.max_dist_mm)
    if k == 1:
        dist, idx = dist[:, None], idx[:, None]
    emit = np.full((M, P + 1), _INF)
    spos = np.zeros((M, P))
    rows = np.arange(M)
    for j in range(k):
        valid = np.isfinite(dist[:, j])
        p = owner[np.minimum(idx[:, j], len(owner) - 1)]
        free = valid & (emit[rows, p] >= _INF / 2)
        r = rows[free]
        emit[r, p[free]] = 0.5 * (dist[free, j] / cfg.sigma_mm) ** 2
        spos[r, p[free]] = arc[idx[free, j]]
    emit[:, P] = cfg.none_cost

    # ── 2. Viterbi: one piece (or none) per point ────────────────────────────
    T = np.full((P + 1, P + 1), cfg.switch_cost)
    T[P, :] = cfg.none_switch_cost
    T[:, P] = cfg.none_switch_cost
    np.fill_diagonal(T, 0.0)
    T_free = np.zeros_like(T)

    cost = emit[0].copy()
    back = np.zeros((M, P + 1), dtype=np.int32)
    cols = np.arange(P + 1)
    for m in range(1, M):
        trans = T_free if stroke_id[m] != stroke_id[m - 1] else T
        cand = cost[:, None] + trans
        best = np.argmin(cand, axis=0)
        back[m] = best
        cost = emit[m] + cand[best, cols]
    state = np.zeros(M, dtype=np.int32)
    state[-1] = int(np.argmin(cost))
    for m in range(M - 1, 0, -1):
        state[m - 1] = back[m, state[m]]

    n_none = int(np.sum(state == P))
    unassigned = n_none / M
    if unassigned > cfg.max_unassigned_frac:
        hard("too_many_unmatched_points", f"{100 * unassigned:.1f}% of tablet points match no piece")
    elif n_none:
        soft("some_unmatched_points", f"{100 * unassigned:.1f}%")

    # ── 3. runs -> visits (cut at pen lifts and turn-arounds) ────────────────
    visits: list[Visit] = []
    noise_runs = 0
    m = 0
    while m < M:
        e = m
        while e + 1 < M and state[e + 1] == state[m] and stroke_id[e + 1] == stroke_id[m]:
            e += 1
        p = int(state[m])
        if p != P:
            idxs = np.arange(m, e + 1)
            s_run = spos[idxs, p]
            L = lengths[p]
            if pieces[p].closed and L > 0:
                s_run = unwrap_circular(s_run, L)
            hyst = min(cfg.turn_hysteresis_mm, max(0.15, 0.3 * L))
            for a, b in monotone_segments(s_run, hyst):
                s0, s1 = float(s_run[a]), float(s_run[b])
                span = abs(s1 - s0)
                tiny = L <= cfg.tiny_piece_mm
                if span < cfg.min_visit_mm and not tiny:
                    noise_runs += 1
                    continue
                if span < cfg.min_dir_mm:
                    if tiny:
                        direction = 1
                        soft("arbitrary_direction", f"piece {p} is tiny")
                    else:
                        hard("unknown_direction", f"piece {p} span {span:.2f} mm")
                        direction = 1
                else:
                    direction = 1 if s1 > s0 else -1
                visits.append(Visit(p, direction, s0, s1,
                                    float(tt[idxs[a]]), float(tt[idxs[b]]),
                                    int(stroke_id[m]), False, int(b - a + 1),
                                    min(1.0, span / L) if L > 0 else 1.0))
        m = e + 1
    if noise_runs:
        soft("ignored_short_runs", f"{noise_runs} very short visits ignored")

    # merge neighbours that are really one visit (flicker at junctions)
    merged: list[Visit] = []
    for v in visits:
        if merged:
            u = merged[-1]
            if u.piece == v.piece and u.direction == v.direction and u.stroke == v.stroke:
                u.s1, u.t1 = v.s1, v.t1
                u.n_points += v.n_points
                L = lengths[u.piece]
                u.coverage = min(1.0, abs(u.s1 - u.s0) / L) if L > 0 else 1.0
                continue
        merged.append(v)
    visits = merged
    for i, v in enumerate(visits):
        v.lift_before = (i > 0 and v.stroke != visits[i - 1].stroke)

    if not visits:
        hard("no_visits", "no tablet point could be matched to any piece")

    # ── 4. checks ─────────────────────────────────────────────────────────────
    by_piece: dict[int, list[int]] = {}
    for i, v in enumerate(visits):
        by_piece.setdefault(v.piece, []).append(i)

    for p in range(P):
        vs = by_piece.get(p, [])
        if not vs:
            if lengths[p] < cfg.tiny_piece_mm:
                soft("tiny_piece_unvisited", f"piece {p}")
            else:
                hard("unvisited_piece", f"piece {p}, {lengths[p]:.1f} mm")
        elif len(vs) > cfg.max_visits:
            hard("too_many_visits", f"piece {p} visited {len(vs)} times (max {cfg.max_visits})")
        elif len(vs) >= 2:
            immediate = any(b == a + 1 and visits[a].direction == -visits[b].direction
                            for a, b in zip(vs, vs[1:]))
            if immediate:
                soft("retrace", f"piece {p}")
                if any(visits[b].lift_before for a, b in zip(vs, vs[1:]) if b == a + 1):
                    soft("retrace_with_lift", f"piece {p}")
            else:
                soft("overlap_revisit", f"piece {p} drawn {len(vs)} times, not as an immediate turn-around")
        if vs and visits[vs[0]].coverage < cfg.min_coverage and lengths[p] > cfg.tiny_piece_mm:
            soft("partial_visit", f"piece {p} covered {100 * visits[vs[0]].coverage:.0f}%")

    stats = {
        "n_points": M, "n_pieces": P, "n_visits": len(visits),
        "n_turnarounds": sum(1 for f in flags if f.code == "retrace"),
        "n_revisits": sum(1 for f in flags if f.code in ("retrace", "overlap_revisit")),
        "unassigned_frac": unassigned,
    }
    return LabelResult(visits, flags, stats)


# ── free validation of the geometric pen-lift rule ───────────────────────────

def oriented_ends(piece: Piece, direction: int):
    pts = piece.points
    return (pts[0], pts[-1]) if direction >= 0 else (pts[-1], pts[0])


def lift_rule_agreement(pieces: list[Piece], visits: list[Visit], tol_mm: float) -> dict:
    """
    Compare the geometric rule "gap between consecutive visits > tol means pen
    lift" with the REAL lifts recorded by the tablet.
    """
    tp = fp = fn = tn = 0
    for a, b in zip(visits, visits[1:]):
        end_a = oriented_ends(pieces[a.piece], a.direction)[1]
        start_b = oriented_ends(pieces[b.piece], b.direction)[0]
        predicted = float(np.hypot(*(end_a - start_b))) > tol_mm
        actual = b.lift_before
        tp += predicted and actual
        fp += predicted and not actual
        fn += (not predicted) and actual
        tn += (not predicted) and (not actual)
    n = tp + fp + fn + tn
    return {"n": n, "agree": (tp + tn) / n if n else None,
            "missed_lifts": int(fn), "false_lifts": int(fp)}
