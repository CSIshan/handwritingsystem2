"""
P3 Stroke-to-Text CTC Verifier
===============================
A tiny (~550K params, ~2 MB) 1D-Conv + BiGRU + CTC handwriting recognizer
trained directly on your existing `dataset/training/train.json` (zero extra
labelling required!).

At inference time inside `InferenceEngine.generate_best()`, it scores each
Best-of-N candidate by how clearly the generated strokes actually spell the
target word (NLL per character under CTC), automatically rejecting dropped
letters, mashed loops, and squiggles in ~1-2 ms on CPU.

Usage (from handwriting_work/code/):
    # Windows CUDA GPU (~1-2 min) or Mac CPU (~4-6 min):
    python -m p3_training.verifier --data ../dataset/training --out ../dataset/model/verifier_best.pt --epochs 40
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import TrainConfig
from .dataset import HandwritingDataset, collate_fn
from .prep import PAD_TOKEN, UNK_TOKEN


def _strokes_to_features(strokes: torch.Tensor) -> torch.Tensor:
    """
    Convert raw [B, T, 3] (dx, dy, pen_up) in mm into normalized 4-channel features:
        [dx / 5, dy / 5, pen_up, y_abs / 10]
    """
    dx = strokes[:, :, 0]
    dy = strokes[:, :, 1]
    pu = strokes[:, :, 2].clamp(0.0, 1.0)
    y_abs = torch.cumsum(dy, dim=1)
    return torch.stack(
        [
            (dx / 5.0).clamp(-5.0, 5.0),
            (dy / 5.0).clamp(-5.0, 5.0),
            pu,
            (y_abs / 10.0).clamp(-2.5, 2.5),
        ],
        dim=-1,
    )


def _augment_strokes(strokes: torch.Tensor, stroke_lens: torch.Tensor) -> torch.Tensor:
    """
    Light stroke-level augmentation so the recognizer generalizes smoothly to
    P3-generated strokes: mild x/y scale jitter (+-12%), tiny Gaussian step
    jitter (0.04 mm), and subtle vertical start offset (+-0.8 mm).
    """
    B, T, _ = strokes.shape
    device = strokes.device
    out = strokes.clone()

    sx = torch.empty(B, 1, device=device).uniform_(0.88, 1.12)
    sy = torch.empty(B, 1, device=device).uniform_(0.88, 1.12)
    out[:, :, 0] = out[:, :, 0] * sx
    out[:, :, 1] = out[:, :, 1] * sy

    # Tiny step jitter on pen-down segments
    noise = torch.randn(B, T, 2, device=device) * 0.04
    mask = (torch.arange(T, device=device).unsqueeze(0) < stroke_lens.unsqueeze(1)).unsqueeze(-1)
    out[:, :, :2] = out[:, :, :2] + noise * mask.float()

    # Subtle baseline start shift on step 0
    out[:, 0, 1] = out[:, 0, 1] + torch.empty(B, device=device).uniform_(-0.8, 0.8)
    return out


class StrokeCTCVerifier(nn.Module):
    """
    Compact 1D-Conv + 2-layer BiGRU + CTC stroke-to-text recognizer.
    Blank token is index 0 (matches vocab['<PAD>'] = 0).
    """

    def __init__(
        self,
        vocab_size:  int,
        conv_dim:    int   = 128,
        hidden_size: int   = 128,
        num_layers:  int   = 2,
        dropout:     float = 0.15,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.conv_dim = conv_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.conv = nn.Sequential(
            nn.Conv1d(4, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Conv1d(64, conv_dim, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(conv_dim),
            nn.GELU(),
        )
        self.gru = nn.GRU(
            input_size=conv_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size * 2, vocab_size)

    @staticmethod
    def out_lengths(stroke_lens: torch.Tensor) -> torch.Tensor:
        """Exact output time length after stride-2 conv (k=5, pad=2)."""
        return (stroke_lens + 1) // 2

    def forward(
        self,
        strokes:     torch.Tensor,   # [B, T, 3]
        stroke_lens: torch.Tensor,   # [B]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            log_probs: [T_out, B, V] (time-major, ready for F.ctc_loss)
            out_lens:  [B]
        """
        feats = _strokes_to_features(strokes)            # [B, T, 4]
        x = self.conv(feats.transpose(1, 2)).transpose(1, 2)  # [B, T_out, C]
        out_lens = self.out_lengths(stroke_lens).clamp(min=1, max=x.size(1))

        packed = nn.utils.rnn.pack_padded_sequence(
            x, out_lens.cpu(), batch_first=True, enforce_sorted=False
        )
        gru_packed, _ = self.gru(packed)
        gru_out, _ = nn.utils.rnn.pad_packed_sequence(
            gru_packed, batch_first=True, total_length=x.size(1)
        )
        logits = self.head(self.dropout(gru_out))        # [B, T_out, V]
        log_probs = F.log_softmax(logits, dim=-1).transpose(0, 1)  # [T_out, B, V]
        return log_probs, out_lens

    @torch.no_grad()
    def greedy_decode(
        self,
        log_probs: torch.Tensor,  # [T_out, B, V]
        out_lens:  torch.Tensor,  # [B]
        inv_vocab: Dict[int, str],
    ) -> List[str]:
        preds = log_probs.argmax(dim=-1).transpose(0, 1).cpu().tolist()  # [B, T_out]
        lens = out_lens.cpu().tolist()
        out_words: List[str] = []
        for seq, L in zip(preds, lens):
            chars = []
            prev = 0
            for idx in seq[:L]:
                if idx != 0 and idx != prev:
                    ch = inv_vocab.get(idx, "")
                    if ch not in (PAD_TOKEN, UNK_TOKEN):
                        chars.append(ch)
                prev = idx
            out_words.append("".join(chars))
        return out_words

    @torch.no_grad()
    def score_deltas(
        self,
        deltas_mm:   Sequence[Sequence[float]],  # [[dx, dy, pen_up], ...]
        target_word: str,
        vocab:       Dict[str, int],
        device:      Optional[torch.device] = None,
    ) -> float:
        """
        Return CTC NLL per character for `target_word` given a stroke delta sequence.
        Lower is better (~0.05 = crisp match, >1.5 = missing/garbled letters).
        """
        if not deltas_mm or not target_word:
            return 10.0
        self.eval()
        if device is None:
            device = next(self.parameters()).device

        unk_id = vocab.get(UNK_TOKEN, 1)
        t_ids = [vocab.get(c, unk_id) for c in target_word]
        # Exclude any blank/pad id 0 just in case
        t_ids = [i for i in t_ids if i != 0]
        if not t_ids:
            return 0.0

        strokes = torch.tensor([deltas_mm], dtype=torch.float32, device=device)
        s_lens = torch.tensor([len(deltas_mm)], dtype=torch.long, device=device)
        log_probs, out_lens = self.forward(strokes, s_lens)

        if int(out_lens[0].item()) < len(t_ids):
            return 10.0

        targets = torch.tensor(t_ids, dtype=torch.long, device=device)
        target_lens = torch.tensor([len(t_ids)], dtype=torch.long, device=device)
        loss = F.ctc_loss(
            log_probs, targets, out_lens, target_lens,
            blank=0, reduction="mean", zero_infinity=True,
        )
        val = float(loss.item())
        return 10.0 if (math.isnan(val) or math.isinf(val)) else val


def stroke_points_to_deltas(points) -> List[List[float]]:
    """Convert list[StrokePoint] (absolute mm) back to [[dx, dy, pen_up], ...]."""
    deltas: List[List[float]] = []
    px, py = 0.0, 0.0
    for p in points:
        deltas.append([float(p.x) - px, float(p.y) - py, float(p.pen_up)])
        px, py = float(p.x), float(p.y)
    return deltas


def load_verifier(
    checkpoint_path: str | Path,
    device: Optional[torch.device] = None,
) -> Tuple[StrokeCTCVerifier, Dict[str, int]]:
    """Load a saved StrokeCTCVerifier checkpoint + its vocab."""
    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    vocab = ckpt["vocab"]
    arch = ckpt.get("arch", {})
    model = StrokeCTCVerifier(
        vocab_size=len(vocab),
        conv_dim=arch.get("conv_dim", 128),
        hidden_size=arch.get("hidden_size", 128),
        num_layers=arch.get("num_layers", 2),
        dropout=arch.get("dropout", 0.15),
    )
    model.load_state_dict(ckpt["model_state"])
    if device is not None:
        model.to(device)
    model.eval()
    return model, vocab


def _edit_distance(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]


def train_verifier(
    data_dir:   str | Path,
    out_path:   str | Path,
    epochs:     int   = 40,
    batch_size: int   = 64,
    lr:         float = 2e-3,
    device_str: str   = "auto",
    seed:       int   = 42,
) -> Path:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    data_dir = Path(data_dir)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    vocab = json.loads((data_dir / "vocab.json").read_text(encoding="utf-8"))
    inv_vocab = {idx: ch for ch, idx in vocab.items()}

    cfg = TrainConfig(device=device_str)
    device = cfg.resolve_device()
    use_pin = device.type == "cuda"

    train_ds = HandwritingDataset(data_dir / "train.json", vocab, max_seq_len=500, coord_scale=1.0)
    val_ds = HandwritingDataset(data_dir / "val.json", vocab, max_seq_len=500, coord_scale=1.0)

    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        collate_fn=collate_fn, generator=g, num_workers=0, pin_memory=use_pin,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=0, pin_memory=use_pin,
    )

    model = StrokeCTCVerifier(vocab_size=len(vocab)).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"StrokeCTCVerifier: {n_params:,} params | device={device} | train={len(train_ds)} val={len(val_ds)}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)
    ctc_loss_fn = nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)

    best_cer = float("inf")
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        tr_steps = 0
        for batch in train_loader:
            strokes = batch["strokes"].to(device, non_blocking=use_pin)
            s_lens = batch["stroke_lens"].to(device, non_blocking=use_pin)
            c_ids = batch["char_ids"].to(device, non_blocking=use_pin)
            c_lens = batch["char_lens"].to(device, non_blocking=use_pin)

            strokes = _augment_strokes(strokes, s_lens)
            log_probs, out_lens = model(strokes, s_lens)

            # Flatten targets to 1D for CTC
            targets = torch.cat([c_ids[i, :c_lens[i]] for i in range(len(c_lens))])
            loss = ctc_loss_fn(log_probs, targets, out_lens, c_lens)
            if torch.isnan(loss) or torch.isinf(loss):
                continue

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            tr_loss += float(loss.item())
            tr_steps += 1

        scheduler.step()

        # Validation
        model.eval()
        val_loss = 0.0
        val_steps = 0
        ed_sum = 0
        char_sum = 0
        exact_ok = 0
        total_words = 0

        with torch.no_grad():
            for batch in val_loader:
                strokes = batch["strokes"].to(device, non_blocking=use_pin)
                s_lens = batch["stroke_lens"].to(device, non_blocking=use_pin)
                c_ids = batch["char_ids"].to(device, non_blocking=use_pin)
                c_lens = batch["char_lens"].to(device, non_blocking=use_pin)
                words = batch["words"]

                log_probs, out_lens = model(strokes, s_lens)
                targets = torch.cat([c_ids[i, :c_lens[i]] for i in range(len(c_lens))])
                loss = ctc_loss_fn(log_probs, targets, out_lens, c_lens)
                val_loss += float(loss.item())
                val_steps += 1

                decoded = model.greedy_decode(log_probs, out_lens, inv_vocab)
                for pred, gt in zip(decoded, words):
                    ed_sum += _edit_distance(pred, gt)
                    char_sum += max(1, len(gt))
                    if pred == gt:
                        exact_ok += 1
                    total_words += 1

        cer = ed_sum / max(1, char_sum)
        w_acc = exact_ok / max(1, total_words)
        is_best = cer < best_cer
        if is_best:
            best_cer = cer
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "vocab": vocab,
                    "arch": {
                        "conv_dim": model.conv_dim,
                        "hidden_size": model.hidden_size,
                        "num_layers": model.num_layers,
                        "dropout": 0.15,
                    },
                    "epoch": epoch,
                    "val_cer": round(cer, 4),
                    "val_word_acc": round(w_acc, 4),
                },
                str(out_path),
            )

        if epoch == 1 or epoch % 5 == 0 or is_best:
            star = " *BEST" if is_best else ""
            print(
                f"Epoch {epoch:3d}/{epochs} | "
                f"tr_ctc={tr_loss / max(1, tr_steps):.4f} | "
                f"val_ctc={val_loss / max(1, val_steps):.4f} | "
                f"CER={cer * 100:5.2f}% | word_acc={w_acc * 100:5.1f}% | "
                f"{time.time() - t0:.0f}s{star}"
            )

    print(f"\nSaved best verifier (CER={best_cer * 100:.2f}%) -> {out_path}")
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Train tiny Stroke-to-Text CTC verifier for Best-of-N filtering")
    ap.add_argument("--data", default="../dataset/training", help="P3 training dir containing train.json/val.json/vocab.json")
    ap.add_argument("--out", default="../dataset/model/verifier_best.pt", help="output verifier checkpoint path")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--device", default="auto", help="auto (CUDA->MPS->CPU), cuda, mps, or cpu")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    train_verifier(
        data_dir=args.data,
        out_path=args.out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device_str=args.device,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
