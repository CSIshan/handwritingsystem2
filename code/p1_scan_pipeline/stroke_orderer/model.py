"""
Ordering model: small piece encoder -> Transformer (a SET of pieces, no
position-in-list information) -> GRU pointer decoder.

At every step the decoder:
  - remembers where the pen is (end of the last chosen piece),
  - scores every candidate (piece forward / piece reversed / STOP),
  - gets the gap from the pen to each candidate's start as extra input,
    because "where does the next piece begin" is the strongest clue.
Rules (already-used pieces, STOP only when done) are applied as a mask OUTSIDE
the network, so they cannot be unlearned.

Size with defaults is roughly 0.4 million parameters.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import CHAR_PAD, FEAT_DIM, MAX_VISITS, VOCAB_SIZE

GEO_DIM = 18


class OrderingModel(nn.Module):
    def __init__(self, feat_dim: int = FEAT_DIM, d: int = 96, heads: int = 4,
                 layers: int = 2, ff: int = 256, dropout: float = 0.0,
                 max_visits: int = MAX_VISITS, vocab_size: int = VOCAB_SIZE,
                 use_text: bool = True, encoder_type: str = "transformer"):
        super().__init__()
        if encoder_type not in ("transformer", "rnn"):
            raise ValueError(f"encoder_type must be 'transformer' or 'rnn', got {encoder_type!r}")
        self.config = dict(feat_dim=feat_dim, d=d, heads=heads, layers=layers, ff=ff,
                           dropout=dropout, max_visits=max_visits, vocab_size=vocab_size,
                           use_text=use_text, encoder_type=encoder_type)
        self.d = d
        self.max_visits = max_visits
        self.use_text = use_text
        self.encoder_type = encoder_type
        self.piece_mlp = nn.Sequential(nn.Linear(feat_dim, d), nn.GELU(), nn.Linear(d, d))
        self.fuse = nn.Sequential(nn.Linear(2 * d, d), nn.GELU())
        if encoder_type == "rnn":
            self.rnn_encoder = nn.GRU(
                d, d // 2, num_layers=layers, batch_first=True,
                bidirectional=True, dropout=dropout if layers > 1 else 0.0,
            )
            self.rnn_norm = nn.LayerNorm(d)
        else:
            layer = nn.TransformerEncoderLayer(d, heads, ff, dropout, activation="gelu",
                                               batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        if use_text:
            self.char_emb = nn.Embedding(vocab_size, d, padding_idx=CHAR_PAD)
            self.char_pos_proj = nn.Linear(1, d)
            self.char_gru = nn.GRU(d, d // 2, batch_first=True, bidirectional=True)
            self.text_attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
            self.text_norm = nn.LayerNorm(d)
            self.text_gate = nn.Parameter(torch.zeros(1))
        self.cand_proj = nn.Sequential(nn.Linear(2 * d, d), nn.GELU())
        self.start_emb = nn.Parameter(torch.randn(d) * 0.02)
        self.stop_emb = nn.Parameter(torch.randn(d) * 0.02)
        self.in_proj = nn.Linear(d + 5, d)
        self.gru = nn.GRUCell(d, d)
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.geo_to_key = nn.Linear(GEO_DIM, d)
        self.geo_bias = nn.Sequential(nn.Linear(GEO_DIM, 32), nn.GELU(), nn.Linear(32, 1))

    # ── encode all pieces once per word ──────────────────────────────────────
    def encode(self, inputs: dict) -> dict:
        f = self.piece_mlp(inputs["feats_f"])
        r = self.piece_mlp(inputs["feats_r"])
        x = self.fuse(torch.cat([f + r, (f - r).abs()], dim=-1))     # same for either direction
        if self.encoder_type == "rnn":
            # Sort real pieces left-to-right by midpoint x so BiGRU scans geometrically
            # across the word while staying 100% invariant to input piece shuffling.
            B, N, d = x.shape
            pmask = inputs["piece_mask"]
            start_f = inputs["cand_start"][:, 0::2, 0]               # (B, N)
            end_f = inputs["cand_start"][:, 1::2, 0]                 # (B, N)
            mid_x = 0.5 * (start_f + end_f)
            sort_key = mid_x.masked_fill(~pmask, 1e9)
            order = torch.argsort(sort_key, dim=1)                   # (B, N)
            x_sorted = torch.gather(x, 1, order.unsqueeze(-1).expand(B, N, d))
            lengths = pmask.sum(dim=1).clamp(min=1).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(
                x_sorted, lengths, batch_first=True, enforce_sorted=False,
            )
            out_packed, _ = self.rnn_encoder(packed)
            out_sorted, _ = nn.utils.rnn.pad_packed_sequence(
                out_packed, batch_first=True, total_length=N,
            )
            inv_order = torch.argsort(order, dim=1)
            x_rnn = torch.gather(out_sorted, 1, inv_order.unsqueeze(-1).expand(B, N, d))
            x = self.rnn_norm(x + x_rnn)
        else:
            x = self.encoder(x, src_key_padding_mask=~inputs["piece_mask"])
        if self.use_text and "char_mask" in inputs:
            cmask = inputs["char_mask"]                              # (B, L) bool
            has_txt = cmask.any(dim=1)                               # (B,) bool
            if bool(has_txt.any()):
                c_in = (self.char_emb(inputs["char_ids"][has_txt])
                        + self.char_pos_proj(inputs["char_pos"][has_txt, :, None]))
                c_enc, _ = self.char_gru(c_in)                       # (B_t, L, d)
                attn_out, _ = self.text_attn(
                    x[has_txt], c_enc, c_enc,
                    key_padding_mask=~cmask[has_txt],
                    need_weights=False,
                )
                x = x.clone()
                x[has_txt] = self.text_norm(x[has_txt] + torch.tanh(self.text_gate) * attn_out)
        cf = self.cand_proj(torch.cat([x, f], dim=-1))
        cr = self.cand_proj(torch.cat([x, r], dim=-1))
        B, N, d = cf.shape
        cands = torch.stack([cf, cr], dim=2).reshape(B, 2 * N, d)    # f0, r0, f1, r1, ...
        return {
            "cands": cands,
            "cand_start": inputs["cand_start"],
            "cand_tan": inputs["cand_tan"],
            "cand_len": inputs["cand_len"],
            "required": inputs["required"],
            "word_width": inputs["word_width"],
            "cand_piece": torch.arange(N, device=cands.device).repeat_interleave(2),
            "cand_idx": torch.arange(2 * N, device=cands.device),
        }

    # ── one decoding step (used by training and by beam search) ──────────────
    def step(self, cache: dict, h, prev_token, prev_is_start, pen_xy, prev_dir, counts, prev_piece):
        cands = cache["cands"]
        B, C, d = cands.shape
        ww = cache["word_width"].clamp(min=1.0)                       # (B,)
        picked = torch.gather(cands, 1, prev_token.clamp(min=0)[:, None, None].expand(B, 1, d)).squeeze(1)
        prev_emb = torch.where(prev_is_start[:, None], self.start_emb.expand(B, d), picked)
        is_first = prev_is_start.float()
        pen_norm = torch.stack([pen_xy[:, 0] / ww, pen_xy[:, 1] / 10.0], dim=-1)
        inp = self.in_proj(torch.cat([prev_emb, pen_norm, prev_dir, is_first[:, None]], dim=-1))
        h = self.gru(inp, h)

        start = cache["cand_start"]                                   # (B, C, 2)
        ctan = cache["cand_tan"]                                      # (B, C, 2)
        cp = cache["cand_piece"]
        cidx = cache["cand_idx"]
        gap = start - pen_xy[:, None, :]
        dist = gap.norm(dim=-1)
        nf = (1.0 - is_first)[:, None]
        cnt = counts[:, cp]                                           # (B, C)

        # Turn angle between incoming pen direction and outgoing candidate tangent
        cos_turn = (prev_dir[:, None, 0] * ctan[..., 0] + prev_dir[:, None, 1] * ctan[..., 1]) * nf
        sin_turn = (prev_dir[:, None, 0] * ctan[..., 1] - prev_dir[:, None, 1] * ctan[..., 0]) * nf
        is_connected = (dist <= 1.0).float() * nf
        is_far_jump = (dist > 2.5).float() * nf
        is_unvisited = (cnt == 0).float()
        rev_token = prev_token.clamp(min=0) ^ 1
        is_imm_reverse = (cidx[None, :] == rev_token[:, None]).float() * nf

        req = cache["required"].float()                               # (B, N)
        unvis_req = ((counts == 0).float() * req).sum(dim=-1)
        unvis_frac = (unvis_req / req.sum(dim=-1).clamp(min=1.0))[:, None]  # (B, 1)

        geo_c = torch.stack([
            gap[..., 0] / 5 * nf, gap[..., 1] / 5 * nf, dist / 5 * nf, torch.log1p(dist) * nf,
            start[..., 0] / ww[:, None], start[..., 1] / 10,
            (cp[None, :] == prev_piece[:, None]).float(),
            cnt / self.max_visits,
            is_first[:, None].expand(B, C),
            cache["cand_len"] / 10,
            cos_turn,
            sin_turn,
            is_connected,
            is_far_jump,
            is_unvisited,
            is_imm_reverse,
            unvis_frac.expand(B, C),
            torch.zeros(B, C, device=cands.device),
        ], dim=-1)
        geo_stop = torch.zeros(B, 1, GEO_DIM, device=cands.device)
        geo_stop[..., -2] = unvis_frac
        geo_stop[..., -1] = 1.0
        geo = torch.cat([geo_c, geo_stop], dim=1)                     # (B, C+1, G)

        keys_in = torch.cat([cands, self.stop_emb.expand(B, 1, d)], dim=1)
        keys = self.k(keys_in) + self.geo_to_key(geo)
        logits = (self.q(h)[:, None, :] * keys).sum(-1) / math.sqrt(d) + self.geo_bias(geo).squeeze(-1)
        return h, logits

    # ── teacher-forced pass (with optional scheduled sampling) ───────────────
    def forward(self, batch: dict, ss_prob: float = 0.0) -> torch.Tensor:
        cache = self.encode(batch)
        B, T = batch["target"].shape
        C = cache["cands"].shape[1]
        device = batch["target"].device
        h = torch.zeros(B, self.d, device=device)
        out = []

        use_ss = self.training and ss_prob > 0.0
        if use_ss:
            cand_start = cache["cand_start"]
            cand_tan = cache["cand_tan"]
            b_idx = torch.arange(B, device=device)
            override = torch.zeros(B, dtype=torch.bool, device=device)
            ov_tok = torch.zeros(B, dtype=torch.long, device=device)
            ov_piece = torch.zeros(B, dtype=torch.long, device=device)
            ov_pen = torch.zeros(B, 2, dtype=cand_start.dtype, device=device)
            ov_dir = torch.zeros(B, 2, dtype=cand_tan.dtype, device=device)

        for t in range(T):
            prev_tok = batch["prev_token"][:, t]
            prev_is_start = batch["prev_is_start"][:, t]
            pen_xy = batch["pen_xy"][:, t]
            prev_dir = batch["prev_dir"][:, t]
            prev_piece = batch["prev_piece"][:, t]

            if use_ss and t > 0:
                use_ov = override & (~prev_is_start)
                if bool(use_ov.any()):
                    prev_tok = torch.where(use_ov, ov_tok, prev_tok)
                    prev_piece = torch.where(use_ov, ov_piece, prev_piece)
                    pen_xy = torch.where(use_ov[:, None], ov_pen, pen_xy)
                    prev_dir = torch.where(use_ov[:, None], ov_dir, prev_dir)

            h, logits = self.step(
                cache, h, prev_tok, prev_is_start,
                pen_xy, prev_dir, batch["counts"][:, t], prev_piece,
            )
            masked = logits.masked_fill(~batch["mask"][:, t], -1e9)
            out.append(masked)

            if use_ss and t + 1 < T:
                with torch.no_grad():
                    probs = F.softmax(masked.detach(), dim=-1)
                    sampled = torch.multinomial(probs, num_samples=1).squeeze(1)
                    valid_nonstop = (sampled < C) & (batch["target"][:, t] != -100)
                    override = (torch.rand(B, device=device) < ss_prob) & valid_nonstop
                    safe_tok = sampled.clamp(0, max(C - 1, 0))
                    opp_tok = safe_tok ^ 1
                    ov_tok = safe_tok
                    ov_piece = safe_tok // 2
                    ov_pen = cand_start[b_idx, opp_tok]
                    ov_dir = -cand_tan[b_idx, opp_tok]

        return torch.stack(out, dim=1)                                # (B, T, C+1)


def ordering_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    flat_logits = logits.reshape(-1, logits.shape[-1])
    flat_target = target.reshape(-1)
    if label_smoothing <= 0.0 or mask is None:
        return F.cross_entropy(flat_logits, flat_target, ignore_index=-100)
    valid_step = flat_target != -100
    if not bool(valid_step.any()):
        return flat_logits.sum() * 0.0
    l = flat_logits[valid_step]
    y = flat_target[valid_step]
    m = mask.reshape(-1, mask.shape[-1])[valid_step]
    log_p = F.log_softmax(l, dim=-1)
    nll = -log_p.gather(1, y[:, None]).squeeze(1)
    # Smooth ONLY over currently valid choices so -1e9 masked entries never enter the loss
    safe_log_p = log_p.masked_fill(~m, 0.0)
    n_valid = m.float().sum(dim=-1).clamp(min=1.0)
    smooth_loss = -safe_log_p.sum(dim=-1) / n_valid
    return ((1.0 - label_smoothing) * nll + label_smoothing * smooth_loss).mean()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
