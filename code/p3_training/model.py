"""
P3 Model — Seq2Seq BiLSTM + Graves Gaussian Window Attention + MDN
===================================================================
Encoder: Bidirectional LSTM over character embeddings
Decoder: 2-layer LSTMCell with monotonic Gaussian window attention (Graves 2013)
         so the pen smoothly focuses letter-by-letter across the word
Output:  MDN parameters + pen_up logits/probs + stop logits/probs

Runs identically on NVIDIA CUDA, Apple MPS, and CPU.
"""
from __future__ import annotations

import random as _random
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import TrainConfig
from .mdn import mdn_loss, mdn_sample


class Encoder(nn.Module):
    """
    Encodes a character sequence into contextual character embeddings.
    Bidirectional so each char sees left + right neighbors (cursive ligatures).
    """

    def __init__(self, cfg: TrainConfig, vocab_size: int):
        super().__init__()
        self.embedding = nn.Embedding(
            vocab_size, cfg.embed_dim, padding_idx=0
        )
        self.lstm = nn.LSTM(
            input_size=cfg.embed_dim,
            hidden_size=cfg.encoder_hidden,
            num_layers=cfg.encoder_layers,
            batch_first=True,
            bidirectional=True,
            dropout=cfg.dropout if cfg.encoder_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(
        self,
        char_ids:  torch.Tensor,  # [B, char_len]
        char_lens: torch.Tensor,  # [B]
    ) -> tuple[torch.Tensor, tuple]:
        embedded = self.dropout(self.embedding(char_ids))
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, char_lens.cpu(), batch_first=True, enforce_sorted=False
        )
        outputs_packed, (h_n, c_n) = self.lstm(packed)
        outputs, _ = nn.utils.rnn.pad_packed_sequence(
            outputs_packed, batch_first=True, total_length=char_ids.size(1)
        )
        return outputs, (h_n, c_n)


class Decoder(nn.Module):
    """
    Generates stroke sequence conditioned on encoder character outputs.

    With `use_attention=True` (default):
      - LSTM1 sees [prev_stroke (3), prev_window (E)]
      - Graves Gaussian window attention computes monotonic spotlight phi [B, L]
        over the characters and extracts `window = phi @ enc_out`
      - LSTM2 sees [prev_stroke (3), h1 (H), window (E)] (Graves skip connection)
      - MDN / pen_up / stop heads read from h2

    With `use_attention=False`: falls back to mean-pooled context for ablations.
    """

    def __init__(self, cfg: TrainConfig):
        super().__init__()
        self.cfg = cfg
        E = cfg.encoder_output_dim
        H = cfg.decoder_hidden
        self.use_attention = cfg.use_attention
        self.attn_k = cfg.attn_components
        self.use_abs_y = bool(getattr(cfg, "use_abs_y", False))
        self.stroke_in_dim = 4 if self.use_abs_y else 3

        self.hidden_proj = nn.Linear(E, H)
        self.cell_proj = nn.Linear(E, H)

        self.lstm1 = nn.LSTMCell(self.stroke_in_dim + E, H)
        if self.use_attention:
            self.window_head = nn.Linear(H, 3 * self.attn_k)
        self.lstm2 = nn.LSTMCell(self.stroke_in_dim + H + E, H)
        self.dropout = nn.Dropout(cfg.dropout)

        mdn_out_dim = cfg.mdn_components * 6
        self.mdn_head = nn.Linear(H, mdn_out_dim)
        self.pen_head = nn.Linear(H, 1)
        self.stop_head = nn.Linear(H, 1)

    def _char_mask(self, encoder_outputs: torch.Tensor, char_lens: torch.Tensor) -> torch.Tensor:
        L = encoder_outputs.size(1)
        pos = torch.arange(L, device=encoder_outputs.device).unsqueeze(0)
        return (pos < char_lens.unsqueeze(1)).float()  # [B, L]

    def _mean_context(self, encoder_outputs: torch.Tensor, char_mask: torch.Tensor) -> torch.Tensor:
        m = char_mask.unsqueeze(-1)
        return (encoder_outputs * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)

    def _init_state(
        self,
        encoder_outputs: torch.Tensor,  # [B, L, E]
        char_lens:       torch.Tensor,  # [B]
    ) -> dict:
        B = encoder_outputs.size(0)
        device = encoder_outputs.device
        char_mask = self._char_mask(encoder_outputs, char_lens)
        mean_ctx = self._mean_context(encoder_outputs, char_mask)

        h0 = torch.tanh(self.hidden_proj(mean_ctx))
        c0 = torch.tanh(self.cell_proj(mean_ctx))
        window = encoder_outputs[:, 0, :] if self.use_attention else mean_ctx
        kappa = torch.zeros(B, self.attn_k, device=device)
        u = torch.arange(encoder_outputs.size(1), device=device, dtype=encoder_outputs.dtype)

        return {
            "h1": h0,
            "c1": c0,
            "h2": h0.clone(),
            "c2": c0.clone(),
            "window": window,
            "kappa": kappa,
            "char_mask": char_mask,
            "mean_ctx": mean_ctx,
            "u": u,  # [L]
        }

    def _parse_mdn(self, mdn_raw: torch.Tensor) -> tuple:
        """Vectorized split of [..., K*6] into (pi, mu_x, mu_y, sigma_x, sigma_y, rho)."""
        K = self.cfg.mdn_components
        raw = mdn_raw.reshape(*mdn_raw.shape[:-1], K, 6)
        pi = torch.softmax(raw[..., 0], dim=-1)
        mu_x = raw[..., 1]
        mu_y = raw[..., 2]
        sigma_x = F.softplus(raw[..., 3]).clamp(min=1e-4, max=self.cfg.sigma_max)
        sigma_y = F.softplus(raw[..., 4]).clamp(min=1e-4, max=self.cfg.sigma_max)
        rho = torch.tanh(raw[..., 5]) * 0.95
        return pi, mu_x, mu_y, sigma_x, sigma_y, rho

    def step(
        self,
        inp_stroke:      torch.Tensor,  # [B, 3]
        encoder_outputs: torch.Tensor,  # [B, L, E]
        state:           dict,
    ) -> tuple[torch.Tensor, dict]:
        """Single decoder step (shared by training and inference)."""
        h1, c1 = self.lstm1(
            torch.cat([inp_stroke, state["window"]], dim=-1),
            (state["h1"], state["c1"]),
        )

        if self.use_attention:
            w_params = self.window_head(h1)  # [B, 3*K_a]
            a_hat, b_hat, k_hat = w_params.chunk(3, dim=-1)
            alpha = torch.softmax(a_hat, dim=-1)                    # [B, K_a]
            beta = F.softplus(b_hat) + 0.05                         # [B, K_a]
            # Monotonic advance scaled gently (~0.05-0.1 chars/step)
            kappa = state["kappa"] + 0.1 * F.softplus(k_hat)        # [B, K_a]

            # phi[b, l] = sum_k alpha[b,k] * exp(-beta[b,k] * (kappa[b,k] - u[l])^2)
            diff = kappa.unsqueeze(-1) - state["u"].view(1, 1, -1)  # [B, K_a, L]
            phi = (alpha.unsqueeze(-1) * torch.exp(-beta.unsqueeze(-1) * (diff * diff))).sum(dim=1)
            phi = phi * state["char_mask"]                          # [B, L]
            window = torch.bmm(phi.unsqueeze(1), encoder_outputs).squeeze(1)
        else:
            kappa = state["kappa"]
            window = state["mean_ctx"]

        h1_drop = self.dropout(h1)
        h2, c2 = self.lstm2(
            torch.cat([inp_stroke, h1_drop, window], dim=-1),
            (state["h2"], state["c2"]),
        )
        out = self.dropout(h2)

        next_state = {
            **state,
            "h1": h1,
            "c1": c1,
            "h2": h2,
            "c2": c2,
            "window": window,
            "kappa": kappa,
        }
        return out, next_state

    def forward(
        self,
        encoder_outputs: torch.Tensor,  # [B, char_len, enc_dim]
        char_lens:       torch.Tensor,  # [B]
        target_strokes:  torch.Tensor,  # [B, T, 3]
        stroke_lens:     torch.Tensor,  # [B]
        teacher_forcing_ratio: float = 1.0,
    ) -> dict:
        B, T, _ = target_strokes.shape
        device = encoder_outputs.device
        state = self._init_state(encoder_outputs, char_lens)

        prev_stroke = torch.zeros(B, 3, device=device, dtype=target_strokes.dtype)
        b_idx = torch.arange(B, device=device)
        scale = float(getattr(self.cfg, "coord_scale", 1.0)) or 1.0
        y_abs_gt = torch.cumsum(target_strokes[:, :, 1], dim=1) / scale if self.use_abs_y else None
        cur_y = torch.zeros(B, device=device, dtype=target_strokes.dtype)

        h_outs = []
        for t in range(T):
            if t == 0:
                inp3 = prev_stroke
                cur_y = torch.zeros(B, device=device, dtype=target_strokes.dtype)
            elif teacher_forcing_ratio >= 1.0 or _random.random() < teacher_forcing_ratio:
                inp3 = target_strokes[:, t - 1, :]
                if self.use_abs_y:
                    cur_y = y_abs_gt[:, t - 1]
            else:
                inp3 = prev_stroke
                if self.use_abs_y:
                    cur_y = cur_y + prev_stroke[:, 1] / scale

            if self.use_abs_y:
                y_norm = (cur_y / 10.0).clamp(-2.5, 2.5).unsqueeze(-1)
                inp_stroke = torch.cat([inp3, y_norm], dim=-1)
            else:
                inp_stroke = inp3

            out, state = self.step(inp_stroke, encoder_outputs, state)
            h_outs.append(out)

            # Only compute predicted next input when scheduled sampling might use it
            if teacher_forcing_ratio < 1.0 and t + 1 < T:
                with torch.no_grad():
                    pi_t, mux_t, muy_t, _, _, _ = self._parse_mdn(self.mdn_head(out))
                    top_k = pi_t.argmax(dim=-1)
                    pred_dx = mux_t[b_idx, top_k]
                    pred_dy = muy_t[b_idx, top_k]
                    pred_pu = (self.pen_head(out).squeeze(-1) > 0.0).float()
                    prev_stroke = torch.stack([pred_dx, pred_dy, pred_pu], dim=-1)

        # Single vectorized projection across all timesteps [B, T, H]
        H_all = torch.stack(h_outs, dim=1)
        pi, mu_x, mu_y, sigma_x, sigma_y, rho = self._parse_mdn(self.mdn_head(H_all))
        pen_logits = self.pen_head(H_all).squeeze(-1)    # [B, T]
        stop_logits = self.stop_head(H_all).squeeze(-1)  # [B, T]

        return {
            "pi":          pi,
            "mu_x":        mu_x,
            "mu_y":        mu_y,
            "sigma_x":     sigma_x,
            "sigma_y":     sigma_y,
            "rho":         rho,
            "pen_logits":  pen_logits,
            "stop_logits": stop_logits,
            "pen_up":      torch.sigmoid(pen_logits),
            "stop":        torch.sigmoid(stop_logits),
        }


class HandwritingModel(nn.Module):
    """Full model: BiLSTM Encoder + Graves-Attention LSTM MDN Decoder."""

    def __init__(self, cfg: TrainConfig, vocab_size: int):
        super().__init__()
        self.cfg = cfg
        self.encoder = Encoder(cfg, vocab_size)
        self.decoder = Decoder(cfg)

    def forward(
        self,
        char_ids:    torch.Tensor,
        char_lens:   torch.Tensor,
        strokes:     torch.Tensor,
        stroke_lens: torch.Tensor,
        teacher_forcing_ratio: float = 1.0,
    ) -> dict:
        enc_out, _ = self.encoder(char_ids, char_lens)
        return self.decoder(
            enc_out, char_lens, strokes, stroke_lens, teacher_forcing_ratio
        )

    def compute_loss(
        self,
        outputs:     dict,
        strokes:     torch.Tensor,   # [B, T, 3]
        stroke_lens: torch.Tensor,   # [B]
    ) -> dict:
        """Compute total loss and individual components."""
        B, T, _ = strokes.shape
        device = strokes.device

        mask = (torch.arange(T, device=device).unsqueeze(0) < stroke_lens.unsqueeze(1)).float()
        n_valid = mask.sum().clamp(min=1.0)

        target_dx = strokes[:, :, 0]
        target_dy = strokes[:, :, 1]
        target_pu = strokes[:, :, 2].clamp(0.0, 1.0)

        loss_mdn = mdn_loss(
            outputs["pi"],
            outputs["mu_x"],
            outputs["mu_y"],
            outputs["sigma_x"],
            outputs["sigma_y"],
            outputs["rho"],
            target_dx, target_dy, mask,
        )

        # Stable logit-space BCE with proper positive class weighting
        pen_pw = torch.tensor([self.cfg.pen_pos_weight], device=device, dtype=strokes.dtype)
        pen_elem = F.binary_cross_entropy_with_logits(
            outputs["pen_logits"], target_pu, pos_weight=pen_pw, reduction="none"
        )
        loss_pen = (pen_elem * mask).sum() / n_valid

        stop_target = torch.zeros(B, T, device=device, dtype=strokes.dtype)
        last_idx = (stroke_lens - 1).clamp(min=0, max=T - 1)
        valid_seq = stroke_lens > 0
        if bool(valid_seq.any()):
            stop_target[torch.arange(B, device=device)[valid_seq], last_idx[valid_seq]] = 1.0

        stop_pw = torch.tensor([self.cfg.stop_pos_weight], device=device, dtype=strokes.dtype)
        stop_elem = F.binary_cross_entropy_with_logits(
            outputs["stop_logits"], stop_target, pos_weight=stop_pw, reduction="none"
        )
        loss_stop = (stop_elem * mask).sum() / n_valid

        total = loss_mdn + loss_pen + loss_stop
        return {
            "total": total,
            "mdn":   loss_mdn,
            "pen":   loss_pen,
            "stop":  loss_stop,
        }

    @torch.no_grad()
    def generate(
        self,
        word:        str,
        vocab:       dict,
        temperature: float = 1.0,
        max_steps:   int   = 500,
        device:      torch.device | None = None,
    ) -> list:
        """
        Inference: generate stroke sequence for a word.
        Returns list of [dx, dy, pen_up] in training scale (divide by cfg.coord_scale for mm).
        """
        if not word:
            return []
        self.eval()
        if device is None:
            device = next(self.parameters()).device

        unk_id = vocab.get("<UNK>", 1)
        char_ids = torch.tensor(
            [[vocab.get(c, unk_id) for c in word]],
            dtype=torch.long, device=device,
        )
        char_lens = torch.tensor([len(word)], dtype=torch.long, device=device)

        enc_out, _ = self.encoder(char_ids, char_lens)
        state = self.decoder._init_state(enc_out, char_lens)
        prev_stroke = torch.zeros(1, self.decoder.stroke_in_dim, device=device)
        scale = float(getattr(self.cfg, "coord_scale", 1.0)) or 1.0
        cur_y = 0.0
        generated = []

        for step in range(max_steps):
            out, state = self.decoder.step(prev_stroke, enc_out, state)
            pi, mu_x, mu_y, sx, sy, rho = self.decoder._parse_mdn(
                self.decoder.mdn_head(out).squeeze(0)
            )
            pen_prob = torch.sigmoid(self.decoder.pen_head(out)).item()
            stop_prob = torch.sigmoid(self.decoder.stop_head(out)).item()

            dx, dy = mdn_sample(pi, mu_x, mu_y, sx, sy, rho, temperature)
            pen_up = 1 if pen_prob > 0.5 else 0
            generated.append([dx, dy, pen_up])
            cur_y += dy / scale

            if stop_prob > 0.5 and step > 5:
                break

            if self.decoder.use_abs_y:
                y_norm = max(-2.5, min(2.5, cur_y / 10.0))
                prev_stroke = torch.tensor(
                    [[dx, dy, float(pen_up), y_norm]], dtype=torch.float32, device=device
                )
            else:
                prev_stroke = torch.tensor(
                    [[dx, dy, float(pen_up)]], dtype=torch.float32, device=device
                )

        return generated

    def get_bbox(self, word: str, vocab: dict, device=None) -> tuple:
        """
        Generate strokes and return (width_mm, ascent_mm, descent_mm).
        Used by ModelBBoxProvider in P6 layout engine.
        """
        strokes = self.generate(word, vocab, temperature=0.8, device=device)
        if not strokes:
            return (10.0, 5.0, 1.0)

        scale = float(getattr(self.cfg, "coord_scale", 1.0)) or 1.0
        abs_x, abs_y = [], []
        x, y = 0.0, 0.0
        for dx, dy, _ in strokes:
            x += dx / scale
            y += dy / scale
            abs_x.append(x)
            abs_y.append(y)

        width = max(abs_x) - min(abs_x)
        ascent = max(0.0, max(abs_y))
        descent = max(0.0, -min(abs_y))
        return (width, ascent, descent)
