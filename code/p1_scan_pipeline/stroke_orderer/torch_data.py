"""
Batching for the ordering model.

collate_inputs : only what the encoder needs (used by beam search on scans)
collate_batch  : inputs + teacher-forcing steps and targets (used for training)

Words have different numbers of pieces, so everything is padded to the
largest word in the batch. Padded pieces are masked out of every choice.
"""
from __future__ import annotations

import numpy as np
import torch

from .features import CHAR_PAD, FEAT_DIM, MAX_VISITS, Prepared, build_steps, encode_text


def collate_inputs(
    preps: list[Prepared],
    device="cpu",
    text_drop_prob: float = 0.0,
    rng: np.random.Generator | None = None,
) -> dict:
    B = len(preps)
    Nmax = max(max(p.n for p in preps), 1)
    C = 2 * Nmax
    feats_f = np.zeros((B, Nmax, FEAT_DIM), np.float32)
    feats_r = np.zeros((B, Nmax, FEAT_DIM), np.float32)
    piece_mask = np.zeros((B, Nmax), bool)
    required = np.zeros((B, Nmax), bool)
    cand_start = np.zeros((B, C, 2), np.float32)
    cand_tan = np.zeros((B, C, 2), np.float32)
    cand_len = np.zeros((B, C), np.float32)
    word_width = np.ones((B,), np.float32)

    encoded_texts = []
    for p in preps:
        if text_drop_prob > 0.0 and rng is not None and rng.random() < text_drop_prob:
            encoded_texts.append(np.zeros((0,), dtype=np.int64))
        else:
            encoded_texts.append(encode_text(p.text))
    Lmax = max(max((len(e) for e in encoded_texts), default=0), 1)
    char_ids = np.full((B, Lmax), CHAR_PAD, np.int64)
    char_mask = np.zeros((B, Lmax), bool)
    char_pos = np.zeros((B, Lmax), np.float32)

    for b, p in enumerate(preps):
        n = p.n
        feats_f[b, :n], feats_r[b, :n] = p.feats_f, p.feats_r
        piece_mask[b, :n] = True
        required[b, :n] = p.required
        cand_start[b, 0:2 * n:2] = p.start_f        # forward starts at the stored start
        cand_start[b, 1:2 * n:2] = p.end_f          # reversed starts at the stored end
        cand_tan[b, 0:2 * n:2] = p.tan_start_f      # forward leaves along +tan_start_f
        cand_tan[b, 1:2 * n:2] = -p.tan_end_f       # reversed leaves along -tan_end_f
        cand_len[b, 0:2 * n:2] = p.lengths
        cand_len[b, 1:2 * n:2] = p.lengths
        word_width[b] = p.word_width
        et = encoded_texts[b]
        L = len(et)
        if L > 0:
            char_ids[b, :L] = et
            char_mask[b, :L] = True
            char_pos[b, :L] = np.linspace(0.0, 1.0, L, dtype=np.float32) if L > 1 else 0.5
    out = dict(feats_f=feats_f, feats_r=feats_r, piece_mask=piece_mask, required=required,
               cand_start=cand_start, cand_tan=cand_tan, cand_len=cand_len, word_width=word_width,
               char_ids=char_ids, char_mask=char_mask, char_pos=char_pos)
    return {k: torch.from_numpy(v).to(device) for k, v in out.items()}


def collate_batch(
    preps: list[Prepared],
    device="cpu",
    max_visits: int = MAX_VISITS,
    text_drop_prob: float = 0.0,
    rng: np.random.Generator | None = None,
) -> dict:
    batch = collate_inputs(preps, device, text_drop_prob=text_drop_prob, rng=rng)
    B = len(preps)
    Nmax = batch["feats_f"].shape[1]
    C = 2 * Nmax
    steps = [build_steps(p, max_visits) for p in preps]
    T = max(len(s["target"]) for s in steps)

    prev_token = np.full((B, T), -1, np.int64)
    pen_xy = np.zeros((B, T, 2), np.float32)
    prev_dir = np.zeros((B, T, 2), np.float32)
    counts = np.zeros((B, T, Nmax), np.float32)
    prev_piece = np.full((B, T), -1, np.int64)
    mask = np.zeros((B, T, C + 1), bool)
    target = np.full((B, T), -100, np.int64)
    for b, (p, s) in enumerate(zip(preps, steps)):
        t, n = len(s["target"]), p.n
        prev_token[b, :t] = s["prev_token"]
        pen_xy[b, :t] = s["pen_xy"]
        prev_dir[b, :t] = s["prev_dir"]
        counts[b, :t, :n] = s["counts"]
        prev_piece[b, :t] = s["prev_piece"]
        mask[b, :t, 0:2 * n] = s["mask"][:, :2 * n]
        mask[b, :t, C] = s["mask"][:, 2 * n]                 # STOP always sits at index C
        tgt = s["target"].copy()
        tgt[tgt == 2 * n] = C
        target[b, :t] = tgt
    # padded steps: allow STOP so the softmax is well-defined (they are ignored in the loss)
    pad_steps = target == -100
    mask[..., C] |= pad_steps

    extra = dict(prev_token=prev_token, prev_is_start=prev_token < 0, pen_xy=pen_xy, prev_dir=prev_dir,
                 counts=counts, prev_piece=prev_piece, mask=mask, target=target)
    batch.update({k: torch.from_numpy(v).to(device) for k, v in extra.items()})
    return batch
