"""
Beam search for scan time (standard, bridge-guard, and bridge-split modes).

Instead of committing to the single best choice at each step, keep the best
`beam` partial orders and extend all of them. The hard rules (valid_mask)
are applied at every step, so a returned traversal is always valid:
every required piece is used and no piece is used more than max_visits times.

Modes:
  - "standard"     : whole-word beam search with anti-teleport & connected-body-first.
  - "bridge-guard" : whole-word beam search + graph-bridge guard (never abandon a
                     left-side letter loop across a single connecting ligature).
  - "bridge-split" : literally splits long words at clean inter-letter bridges into
                     smaller chunks, decodes each chunk, and stitches them together.

If no complete traversal is found, returns None. It never invents one.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch

from .features import (MAX_VISITS, Prepared, oriented_end, oriented_end_dir,
                       prepare, token_to_visit, valid_mask)
from .model import OrderingModel
from .sample import OrderingSample
from .torch_data import collate_inputs


@dataclass
class Hypothesis:
    h: torch.Tensor
    counts: np.ndarray
    prev_piece: int
    prev_token: int
    pen: np.ndarray
    prev_dir: np.ndarray
    seq: list
    logp: float


@dataclass
class DecodeResult:
    visits: list[tuple[int, int]]      # (piece, direction)
    logp: float
    alternatives: list                  # other finished hypotheses: (visits, logp)


@dataclass
class _Bridge:
    piece: int                 # connecting ligature piece index
    dir_lr: int                # +1 if start_f -> end_f goes left-to-right, else -1
    left_set: set[int]         # pieces strictly left of bridge in same component
    left_body_mask: np.ndarray # (n,) bool: required non-crossbar pieces in left_set
    right_set: set[int]        # pieces strictly right of bridge in same component


def _build_adjacency(prep: Prepared, conn_tol_mm: float = 1.25) -> list[list[int]]:
    n = prep.n
    adj: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        ei = (prep.start_f[i], prep.end_f[i])
        for j in range(i + 1, n):
            ej = (prep.start_f[j], prep.end_f[j])
            if any(float(np.hypot(*(p - q))) <= conn_tol_mm for p in ei for q in ej):
                adj[i].append(j)
                adj[j].append(i)
    return adj


def _piece_components(prep: Prepared, conn_tol_mm: float = 1.25) -> np.ndarray:
    """Group pieces into connected ink bodies (e.g. main cursive body vs floating i-dots/t-bars)."""
    n = prep.n
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for i in range(n):
        ei = (prep.start_f[i], prep.end_f[i])
        for j in range(i + 1, n):
            ej = (prep.start_f[j], prep.end_f[j])
            if any(float(np.hypot(*(p - q))) <= conn_tol_mm for p in ei for q in ej):
                union(i, j)
    return np.array([find(i) for i in range(n)], dtype=np.int32)


def _is_delayed_crossbar(prep: Prepared, i: int) -> bool:
    """True for high horizontal wing pieces (e.g. t-bars) that are legitimately drawn last."""
    # feats_f layout: [pos(32), rel(32), log1p(L)(1), start_onehot(3), end_onehot(3), closed(1)]
    has_tip = bool(prep.feats_f[i, 65] > 0.5 or prep.feats_f[i, 68] > 0.5)
    is_closed = bool(prep.feats_f[i, 71] > 0.5)
    if not has_tip or is_closed:
        return False
    p0, p1 = prep.start_f[i], prep.end_f[i]
    min_y = min(float(p0[1]), float(p1[1]))
    if min_y < 2.2:
        return False
    dx = abs(float(p1[0] - p0[0]))
    dy = abs(float(p1[1] - p0[1]))
    return dx >= 1.1 * dy


def _find_bridges(prep: Prepared, comp_id: np.ndarray, conn_tol_mm: float = 1.25) -> list[_Bridge]:
    """Find inter-letter cut-pieces whose removal splits their connected body into Left and Right."""
    n = prep.n
    if n < 5:
        return []
    adj = _build_adjacency(prep, conn_tol_mm)
    mid_x = 0.5 * (prep.start_f[:, 0] + prep.end_f[:, 0])
    is_xbar = np.array([_is_delayed_crossbar(prep, i) for i in range(n)], dtype=bool)
    body_req = prep.required & (~is_xbar)

    bridges: list[_Bridge] = []
    for b in range(n):
        if len(adj[b]) < 2:
            continue
        # Neighbors attached near start_f[b] vs end_f[b]
        nb_s = [j for j in adj[b]
                if min(float(np.hypot(*(prep.start_f[b] - prep.start_f[j]))),
                       float(np.hypot(*(prep.start_f[b] - prep.end_f[j])))) <= conn_tol_mm]
        nb_e = [j for j in adj[b]
                if min(float(np.hypot(*(prep.end_f[b] - prep.start_f[j]))),
                       float(np.hypot(*(prep.end_f[b] - prep.end_f[j])))) <= conn_tol_mm]
        if not nb_s or not nb_e:
            continue
        # BFS from nb_s without passing through b
        vis_s: set[int] = set()
        q = deque(nb_s)
        while q:
            u = q.popleft()
            if u == b or u in vis_s:
                continue
            vis_s.add(u)
            for v in adj[u]:
                if v != b and v not in vis_s:
                    q.append(v)
        # If any end-neighbor is still reachable without b, b is part of a loop, not a bridge
        if any(j in vis_s for j in nb_e):
            continue
        # Collect the other side reachable from nb_e without b
        vis_e: set[int] = set()
        q = deque(nb_e)
        while q:
            u = q.popleft()
            if u == b or u in vis_e:
                continue
            vis_e.add(u)
            for v in adj[u]:
                if v != b and v not in vis_e:
                    q.append(v)
        if not vis_s or not vis_e:
            continue

        mx_s = float(np.mean([mid_x[i] for i in vis_s]))
        mx_e = float(np.mean([mid_x[i] for i in vis_e]))
        if abs(mx_e - mx_s) < 0.8:
            continue
        if mx_s < mx_e:
            left_set, right_set, dir_lr = vis_s, vis_e, +1
        else:
            left_set, right_set, dir_lr = vis_e, vis_s, -1

        left_body = np.zeros(n, dtype=bool)
        for i in left_set:
            if body_req[i]:
                left_body[i] = True
        right_has_body = any(body_req[i] for i in right_set)
        if not left_body.any() or not right_has_body:
            continue

        bridges.append(_Bridge(b, dir_lr, left_set, left_body, right_set))

    bridges.sort(key=lambda br: len(br.left_set))
    return bridges


def _decode_mask(
    a: Hypothesis,
    prep: Prepared,
    cand_start_np: np.ndarray,
    comp_id: np.ndarray,
    max_visits: int,
    revisit_dist_mm: float = 1.5,
    bridges: list[_Bridge] | None = None,
    start_allowed_mask: np.ndarray | None = None,
    required_end_token: int | None = None,
) -> np.ndarray:
    """Apply hard rules + anti-zombie-loop + connected-body-first + optional bridge guards."""
    base = valid_mask(a.counts, prep.required, max_visits)
    n = prep.n
    if a.prev_token < 0:
        if start_allowed_mask is not None:
            m0 = base.copy()
            m0[: 2 * n] &= start_allowed_mask
            if np.any(m0[: 2 * n]):
                return m0
        return base

    m = base.copy()
    if required_end_token is not None and a.prev_token != required_end_token:
        # Chunked split mode: only allow STOP right after exiting along the target bridge
        m[2 * n] = False

    # 1. Never teleport (> revisit_dist_mm) onto an already-visited piece:
    #    retraces happen where the pen already is, never by jumping across the word.
    dists = np.hypot(cand_start_np[:, 0] - a.pen[0], cand_start_np[:, 1] - a.pen[1])
    visited_cand = np.repeat(a.counts >= 1, 2)
    m[: 2 * n] &= ~(visited_cand & (dists > revisit_dist_mm))
    # 2. Never ping-pong 3x in a row on the exact same piece (A+ -> A- -> A+)
    if len(a.seq) >= 2 and a.seq[-1][0] == a.seq[-2][0]:
        pp = a.seq[-1][0]
        m[2 * pp] = False
        m[2 * pp + 1] = False
    m_guard = m if np.any(m) else base

    # 3. Connected-body-first: finish all required pieces of the current connected
    #    cursive body before jumping off to detached pieces (i-dots, detached t-bars).
    cur_comp = comp_id[a.prev_piece]
    if np.any((comp_id == cur_comp) & prep.required & (a.counts == 0)):
        m_body = m_guard.copy()
        other_cand = np.repeat(comp_id != cur_comp, 2)
        m_body[: 2 * n] &= ~other_cand
        if np.any(m_body):
            m_guard = m_body

    # 4. Optional bridge-guard: finish left-side letter loops before crossing a single
    #    inter-letter bridge into the right side (delayed high t-bars are exempt).
    if bridges:
        m_br = m_guard.copy()
        blocked_any = False
        for br in bridges:
            if a.prev_piece in br.left_set and np.any(br.left_body_mask & (a.counts == 0)):
                exit_tok = 2 * br.piece + (0 if br.dir_lr > 0 else 1)
                m_br[exit_tok] = False
                for r in br.right_set:
                    m_br[2 * r] = False
                    m_br[2 * r + 1] = False
                blocked_any = True
        if blocked_any and np.any(m_br):
            return m_br

    return m_guard


@torch.no_grad()
def beam_decode(
    model: OrderingModel,
    prep: Prepared,
    beam: int = 10,
    max_visits: int = MAX_VISITS,
    device="cpu",
    bridge_guard: bool = False,
    start_allowed_mask: np.ndarray | None = None,
    required_end_token: int | None = None,
) -> DecodeResult | None:
    model.eval()
    n = prep.n
    if n == 0:
        return None
    C = 2 * n
    inputs = collate_inputs([prep], device)
    cache1 = model.encode(inputs)
    cand_start_np = inputs["cand_start"][0].cpu().numpy()
    comp_id = _piece_components(prep)
    bridges = _find_bridges(prep, comp_id) if bridge_guard else None
    d = model.d

    alive = [Hypothesis(torch.zeros(d, device=device), np.zeros(n, np.int32), -1, -1,
                        np.zeros(2), np.zeros(2), [], 0.0)]
    finished: list[Hypothesis] = []
    max_steps = min(n * max_visits + 1, int(n * 2.5) + 12)
    no_expand = {"cand_piece", "cand_idx"}

    for _ in range(max_steps):
        if not alive:
            break
        K = len(alive)
        cache = {k: v.expand(K, *v.shape[1:]) if v.dim() > 0 and k not in no_expand else v
                 for k, v in cache1.items()}
        h = torch.stack([a.h for a in alive])
        prev_token = torch.tensor([a.prev_token for a in alive], device=device)
        prev_is_start = prev_token < 0
        pen = torch.tensor(np.stack([a.pen for a in alive]), dtype=torch.float32, device=device)
        prev_dir = torch.tensor(np.stack([a.prev_dir for a in alive]), dtype=torch.float32, device=device)
        counts = torch.tensor(np.stack([a.counts for a in alive]), dtype=torch.float32, device=device)
        prev_piece = torch.tensor([a.prev_piece for a in alive], device=device)

        h_new, logits = model.step(cache, h, prev_token, prev_is_start, pen, prev_dir, counts, prev_piece)
        mask = torch.tensor(
            np.stack([
                _decode_mask(
                    a, prep, cand_start_np, comp_id, max_visits,
                    bridges=bridges,
                    start_allowed_mask=start_allowed_mask,
                    required_end_token=required_end_token,
                )
                for a in alive
            ]),
            device=device,
        )
        logp = torch.log_softmax(logits.masked_fill(~mask, -1e9), dim=-1)

        scored = []
        for i, a in enumerate(alive):
            lp = logp[i].cpu().numpy()
            order = np.argsort(-lp)[:beam]
            for tok in order:
                if mask[i, tok]:
                    scored.append((a.logp + float(lp[tok]), i, int(tok)))
        scored.sort(key=lambda x: -x[0])

        new_alive: list[Hypothesis] = []
        for score, i, tok in scored[: beam]:
            a = alive[i]
            if tok == C:
                finished.append(Hypothesis(h_new[i], a.counts, a.prev_piece, a.prev_token,
                                           a.pen, a.prev_dir, a.seq, score))
                continue
            piece, direction = token_to_visit(tok)
            counts_i = a.counts.copy()
            counts_i[piece] += 1
            new_alive.append(Hypothesis(h_new[i], counts_i, piece, tok,
                                        oriented_end(prep, piece, direction),
                                        oriented_end_dir(prep, piece, direction),
                                        a.seq + [(piece, direction)], score))
        alive = new_alive
        if len(finished) >= beam and alive and max(f.logp for f in finished) >= max(a.logp for a in alive):
            break                                       # nothing alive can still win

    if not finished:
        return None
    finished.sort(key=lambda f: -f.logp)
    best = finished[0]
    return DecodeResult(best.seq, best.logp, [(f.seq, f.logp) for f in finished[1:beam]])


def _sub_prepare(pieces, start_kinds, end_kinds, closed, indices: list[int]) -> Prepared:
    """Build a local Prepared for a subset of pieces, shifted so chunk x starts at 0."""
    sub_pts = [np.asarray(pieces[i], dtype=float) for i in indices]
    x_min = min(float(p[:, 0].min()) for p in sub_pts)
    shifted = [np.column_stack([p[:, 0] - x_min, p[:, 1]]) for p in sub_pts]
    sample = OrderingSample(
        "", "", 0, shifted,
        [start_kinds[i] for i in indices],
        [end_kinds[i] for i in indices],
        [closed[i] for i in indices],
        [], [],
    )
    return prepare(sample)


def _choose_split_bridge(
    full_prep: Prepared,
    min_split_pieces: int = 22,
    min_chunk_pieces: int = 6,
    conn_tol_mm: float = 1.25,
) -> tuple[int, _Bridge, np.ndarray] | None:
    """Return (main_comp, best_bridge, comp_id) if the word has a clean middle bridge, else None."""
    if full_prep.n < min_split_pieces:
        return None
    comp_id = _piece_components(full_prep, conn_tol_mm)
    uniq, cnts = np.unique(comp_id, return_counts=True)
    main_comp = int(uniq[int(np.argmax(cnts))])
    bridges = [
        br for br in _find_bridges(full_prep, comp_id, conn_tol_mm)
        if comp_id[br.piece] == main_comp
        and len(br.left_set) >= min_chunk_pieces
        and len(br.right_set) >= min_chunk_pieces
    ]
    if not bridges:
        return None
    best_br = min(bridges, key=lambda br: abs(len(br.left_set) - len(br.right_set)))
    return main_comp, best_br, comp_id


def make_bridge_chunk_samples(
    sample: OrderingSample,
    min_split_pieces: int = 22,
    min_chunk_pieces: int = 6,
    conn_tol_mm: float = 1.25,
) -> list[OrderingSample]:
    """
    Create real-ground-truth Left and Right sub-word training samples from a full
    tablet OrderingSample using the EXACT same bridge split used at scan time.
    """
    full_prep = prepare(sample)
    picked = _choose_split_bridge(full_prep, min_split_pieces, min_chunk_pieces, conn_tol_mm)
    if picked is None:
        return []
    _, best_br, _ = picked
    n = full_prep.n
    is_xbar = np.array([_is_delayed_crossbar(full_prep, i) for i in range(n)], dtype=bool)
    left_delayed_set = {i for i in best_br.left_set if is_xbar[i] and full_prep.required[i]}

    left_indices = [i for i in sorted(best_br.left_set) if i not in left_delayed_set] + [best_br.piece]
    right_indices = sorted(best_br.right_set)

    out: list[OrderingSample] = []
    for tag, idxs in (("L", left_indices), ("R", right_indices)):
        if len(idxs) < min_chunk_pieces:
            continue
        remap = {orig: loc for loc, orig in enumerate(idxs)}
        sub_visits = [(remap[p], d) for (p, d) in sample.visits if p in remap]
        sub_lifts = [lb for (p, _), lb in zip(sample.visits, sample.lift_before) if p in remap]
        if not sub_visits:
            continue
        sub_pts = [np.asarray(sample.pieces[i], dtype=float) for i in idxs]
        x_min = min(float(p[:, 0].min()) for p in sub_pts)
        shifted = [np.column_stack([p[:, 0] - x_min, p[:, 1]]) for p in sub_pts]
        out.append(OrderingSample(
            word_id=f"{sample.word_id}__{tag}",
            text="",   # matches scan-time chunk decoding where char split is unknown
            variant=sample.variant,
            pieces=shifted,
            start_kind=[sample.start_kind[i] for i in idxs],
            end_kind=[sample.end_kind[i] for i in idxs],
            closed=[sample.closed[i] for i in idxs],
            visits=sub_visits,
            lift_before=sub_lifts,
        ))
    return out


@torch.no_grad()
def bridge_split_decode(
    model: OrderingModel,
    pieces,
    start_kinds,
    end_kinds,
    closed,
    text: str = "",
    beam: int = 10,
    max_visits: int = MAX_VISITS,
    device="cpu",
    min_split_pieces: int = 22,
    min_chunk_pieces: int = 6,
    conn_tol_mm: float = 1.25,
) -> DecodeResult | None:
    """
    Literally cut a long word at clean inter-letter bridge(s), decode each chunk
    independently with forced continuity at the bridge, and stitch them together.
    Falls back to standard whole-word decoding if no clean middle bridge exists.
    """
    full_sample = OrderingSample(
        "", text or "", 0, list(pieces), list(start_kinds), list(end_kinds), list(closed), [], []
    )
    full_prep = prepare(full_sample)
    n = full_prep.n
    picked = _choose_split_bridge(full_prep, min_split_pieces, min_chunk_pieces, conn_tol_mm)
    if picked is None:
        return beam_decode(model, full_prep, beam=beam, max_visits=max_visits,
                           device=device, bridge_guard=False)

    main_comp, best_br, comp_id = picked

    # Keep delayed high crossbars in left_set and detached pieces (i-dots) for the end
    is_xbar = np.array([_is_delayed_crossbar(full_prep, i) for i in range(n)], dtype=bool)
    left_delayed = [i for i in sorted(best_br.left_set) if is_xbar[i] and full_prep.required[i]]
    left_delayed_set = set(left_delayed)
    detached_req = [i for i in range(n) if comp_id[i] != main_comp and full_prep.required[i]]

    left_indices = [i for i in sorted(best_br.left_set) if i not in left_delayed_set] + [best_br.piece]
    right_indices = sorted(best_br.right_set)

    # 1. Decode Left chunk, forced to end by exiting along the bridge left-to-right
    prep_L = _sub_prepare(pieces, start_kinds, end_kinds, closed, left_indices)
    br_local_idx = len(left_indices) - 1
    req_end_tok = 2 * br_local_idx + (0 if best_br.dir_lr > 0 else 1)
    res_L = beam_decode(
        model, prep_L, beam=beam, max_visits=max_visits, device=device,
        bridge_guard=False, required_end_token=req_end_tok,
    )
    if res_L is None:
        return beam_decode(model, full_prep, beam=beam, max_visits=max_visits,
                           device=device, bridge_guard=False)

    # 2. Decode Right chunk, forced to start at a piece touching the bridge's exit endpoint
    bridge_exit_pt = oriented_end(full_prep, best_br.piece, best_br.dir_lr)
    prep_R = _sub_prepare(pieces, start_kinds, end_kinds, closed, right_indices)
    start_mask_R = np.zeros(2 * prep_R.n, dtype=bool)
    for local_i, orig_i in enumerate(right_indices):
        if float(np.hypot(*(full_prep.start_f[orig_i] - bridge_exit_pt))) <= conn_tol_mm + 0.5:
            start_mask_R[2 * local_i] = True
        if float(np.hypot(*(full_prep.end_f[orig_i] - bridge_exit_pt))) <= conn_tol_mm + 0.5:
            start_mask_R[2 * local_i + 1] = True
    res_R = beam_decode(
        model, prep_R, beam=beam, max_visits=max_visits, device=device,
        bridge_guard=False, start_allowed_mask=start_mask_R if start_mask_R.any() else None,
    )
    if res_R is None:
        return beam_decode(model, full_prep, beam=beam, max_visits=max_visits,
                           device=device, bridge_guard=False)

    # 3. Stitch Left + Right + delayed left t-bars & floating i-dots
    visits: list[tuple[int, int]] = []
    for p_loc, d in res_L.visits:
        visits.append((left_indices[p_loc], d))
    for p_loc, d in res_R.visits:
        visits.append((right_indices[p_loc], d))

    # Append delayed left crossbars & detached floating dots nearest-neighbor from current pen
    leftover = left_delayed + detached_req
    if leftover:
        cur_pen = oriented_end(full_prep, visits[-1][0], visits[-1][1])
        rem = list(leftover)
        while rem:
            best_k = min(
                range(len(rem)),
                key=lambda k: min(
                    float(np.hypot(*(full_prep.start_f[rem[k]] - cur_pen))),
                    float(np.hypot(*(full_prep.end_f[rem[k]] - cur_pen))),
                ),
            )
            p_orig = rem.pop(best_k)
            # Draw crossbars/dots left-to-right
            d = +1 if full_prep.start_f[p_orig][0] <= full_prep.end_f[p_orig][0] else -1
            visits.append((p_orig, d))
            cur_pen = oriented_end(full_prep, p_orig, d)

    # Combine logp scaled cleanly for summary confidence display
    return DecodeResult(visits, float(res_L.logp + res_R.logp), [])
