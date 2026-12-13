"""
Metrics for comparing a predicted visit sequence with the true one.

A sequence is a list of (piece, direction). All scores are per word and then
averaged. Remember the ceiling: some words have more than one valid order, so
exact match can never reach 100% on real handwriting. Report the pieces:
  exact        whole word identical
  step_acc     fraction of true steps predicted correctly at the same position
  first_piece  first piece correct (ignores direction)
  first_token  first piece AND direction correct
  dir_acc      direction correct among positions where the piece is right
  edit_dist    Levenshtein distance / true length (lower is better)
  retrace_f1   F1 on immediate turn-arounds (same piece, opposite direction, back to back)
"""
from __future__ import annotations

import numpy as np


def _edit_distance(a: list, b: list) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def _turnarounds(seq: list) -> set:
    return {i for i in range(1, len(seq)) if seq[i][0] == seq[i - 1][0] and seq[i][1] == -seq[i - 1][1]}


def compare(pred: list, true: list) -> dict:
    pred = [tuple(x) for x in pred]
    true = [tuple(x) for x in true]
    n = max(len(true), 1)
    same = sum(1 for p, t in zip(pred, true) if p == t)
    both_piece = [(p, t) for p, t in zip(pred, true) if p[0] == t[0]]
    tp = len(_turnarounds(pred) & _turnarounds(true))
    return {
        "exact": float(pred == true),
        "step_acc": same / n,
        "first_piece": float(bool(pred) and bool(true) and pred[0][0] == true[0][0]),
        "first_token": float(bool(pred) and bool(true) and pred[0] == true[0]),
        "dir_acc": (sum(1 for p, t in both_piece if p[1] == t[1]) / len(both_piece)) if both_piece else 0.0,
        "edit_dist": _edit_distance(pred, true) / n,
        "n_true_turns": len(_turnarounds(true)),
        "n_pred_turns": len(_turnarounds(pred)),
        "turn_tp": tp,
    }


def aggregate(rows: list[dict]) -> dict:
    """Mean of each per-word score, plus pooled retrace precision/recall."""
    if not rows:
        return {}
    keys = ["exact", "step_acc", "first_piece", "first_token", "dir_acc", "edit_dist"]
    out = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    tp = sum(r["turn_tp"] for r in rows)
    nt = sum(r["n_true_turns"] for r in rows)
    npd = sum(r["n_pred_turns"] for r in rows)
    out["retrace_recall"] = tp / nt if nt else None
    out["retrace_precision"] = tp / npd if npd else None
    out["n_words"] = len(rows)
    return out
