"""
P3 Trainer
===========
Cross-platform training loop (NVIDIA CUDA -> Apple MPS -> CPU) with:
- AdamW + Cosine LR annealing + Gradient clipping
- Teacher forcing decay
- Honest teacher-forced validation NLL + periodic free-running SVG previews
- Copies vocab.json alongside checkpoints for portable inference
- Checkpoint every N epochs + early stopping + Ctrl+C emergency save
"""
import json
import logging
import signal
import sys
import time
from pathlib import Path
from typing import Dict

import torch
import torch.optim as optim

from .config import TrainConfig
from .dataset import make_dataloaders
from .model import HandwritingModel

log = logging.getLogger(__name__)


class Trainer:

    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg
        self.device = cfg.resolve_device()
        if self.device.type == "cuda":
            log.info(f"Device: {self.device} ({torch.cuda.get_device_name(self.device)})")
        else:
            log.info(f"Device: {self.device}")

        vocab_path = Path(cfg.training_dir) / "vocab.json"
        if not vocab_path.exists():
            raise FileNotFoundError(
                f"vocab.json not found in {cfg.training_dir}. "
                f"Run prep.prepare_dataset() or sequence_builder first."
            )
        self.vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
        self.vocab_size = len(self.vocab)

        self.model = HandwritingModel(cfg, self.vocab_size).to(self.device)
        log.info(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")

        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=max(cfg.epochs, 1), eta_min=1e-5
        )

        self.train_loader, self.val_loader = make_dataloaders(
            cfg.training_dir,
            cfg.batch_size,
            self.vocab,
            cfg.max_seq_len,
            cfg.seed,
            coord_scale=cfg.coord_scale,
            pin_memory=(self.device.type == "cuda"),
        )

        self.epoch = 0
        self.best_val = float("inf")
        self.no_improve = 0
        self.train_log = []

        self.model_dir = Path(cfg.model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        # Keep vocab.json alongside checkpoints so moving model_dir across machines works
        (self.model_dir / "vocab.json").write_text(
            json.dumps(self.vocab, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        # Pick up to 6 fixed validation words for periodic visual preview SVGs
        self.preview_words = list(dict.fromkeys(
            r["word"] for r in self.val_loader.dataset.records
        ))[:6]

        for sig_name in ("SIGINT", "SIGTERM"):
            sig = getattr(signal, sig_name, None)
            if sig is not None:
                try:
                    signal.signal(sig, self._handle_signal)
                except (ValueError, OSError):
                    pass

    def _handle_signal(self, sig, frame):
        log.warning(f"\nSignal {sig} received — saving emergency checkpoint...")
        self._save_checkpoint("emergency")
        self._save_log()
        sys.exit(0)

    def _teacher_forcing_ratio(self) -> float:
        cfg = self.cfg
        progress = (self.epoch - 1) / max(cfg.epochs - 1, 1)
        return cfg.teacher_forcing_start + progress * (
            cfg.teacher_forcing_end - cfg.teacher_forcing_start
        )

    def _train_epoch(self) -> Dict[str, float]:
        self.model.train()
        total_loss = total_mdn = total_pen = total_stop = 0.0
        n_batches = 0
        tf_ratio = self._teacher_forcing_ratio()
        non_blocking = self.device.type == "cuda"

        for batch in self.train_loader:
            char_ids = batch["char_ids"].to(self.device, non_blocking=non_blocking)
            strokes = batch["strokes"].to(self.device, non_blocking=non_blocking)
            char_lens = batch["char_lens"].to(self.device, non_blocking=non_blocking)
            stroke_lens = batch["stroke_lens"].to(self.device, non_blocking=non_blocking)

            self.optimizer.zero_grad(set_to_none=True)
            outputs = self.model(char_ids, char_lens, strokes, stroke_lens, tf_ratio)
            losses = self.model.compute_loss(outputs, strokes, stroke_lens)

            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
            self.optimizer.step()

            total_loss += losses["total"].item()
            total_mdn += losses["mdn"].item()
            total_pen += losses["pen"].item()
            total_stop += losses["stop"].item()
            n_batches += 1

        n = max(n_batches, 1)
        return {
            "loss":     total_loss / n,
            "mdn":      total_mdn / n,
            "pen":      total_pen / n,
            "stop":     total_stop / n,
            "tf_ratio": tf_ratio,
        }

    @torch.no_grad()
    def _val_epoch(self) -> Dict[str, float]:
        self.model.eval()
        total_loss = total_mdn = total_pen = total_stop = 0.0
        total_pen_correct = total_pen_points = 0.0
        n_batches = 0
        non_blocking = self.device.type == "cuda"

        for batch in self.val_loader:
            char_ids = batch["char_ids"].to(self.device, non_blocking=non_blocking)
            strokes = batch["strokes"].to(self.device, non_blocking=non_blocking)
            char_lens = batch["char_lens"].to(self.device, non_blocking=non_blocking)
            stroke_lens = batch["stroke_lens"].to(self.device, non_blocking=non_blocking)

            # Teacher-forced validation measures true held-out NLL without time-alignment drift
            outputs = self.model(char_ids, char_lens, strokes, stroke_lens,
                                 teacher_forcing_ratio=1.0)
            losses = self.model.compute_loss(outputs, strokes, stroke_lens)

            mask = (torch.arange(strokes.size(1), device=self.device)
                    .unsqueeze(0) < stroke_lens.unsqueeze(1))
            pen_pred = (outputs["pen_up"] > 0.5).float()
            pen_target = strokes[:, :, 2].clamp(0.0, 1.0)
            total_pen_correct += ((pen_pred == pen_target) * mask).sum().item()
            total_pen_points += mask.sum().item()

            total_loss += losses["total"].item()
            total_mdn += losses["mdn"].item()
            total_pen += losses["pen"].item()
            total_stop += losses["stop"].item()
            n_batches += 1

        n = max(n_batches, 1)
        return {
            "loss":         total_loss / n,
            "mdn":          total_mdn / n,
            "pen":          total_pen / n,
            "stop":         total_stop / n,
            "pen_accuracy": total_pen_correct / max(total_pen_points, 1.0),
        }

    def _save_preview_svg(self, epoch: int):
        if not self.preview_words:
            return
        try:
            from p4_inference.engine import InferenceEngine
            from p4_inference.preview import preview_words
            preview_dir = self.model_dir / "previews"
            preview_dir.mkdir(parents=True, exist_ok=True)
            engine = InferenceEngine(self.model, self.vocab, self.device)
            preview_words(
                engine,
                self.preview_words,
                str(preview_dir / f"epoch_{epoch:04d}.svg"),
                temperature=0.25,
            )
        except Exception as e:
            log.warning(f"Preview SVG skipped at epoch {epoch}: {e}")

    def _save_checkpoint(self, tag: str):
        path = self.model_dir / f"checkpoint_{tag}.pt"
        torch.save({
            "epoch":           self.epoch,
            "model_state":     self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
            "best_val":        self.best_val,
            "config":          self.cfg.__dict__,
            "vocab_size":      self.vocab_size,
        }, path)
        log.info(f"Checkpoint saved: {path}")

    def _save_log(self):
        log_path = self.model_dir / "training_log.json"
        log_path.write_text(json.dumps(self.train_log, indent=2), encoding="utf-8")

    def train(self):
        log.info(
            f"Starting training: {self.cfg.epochs} epochs, "
            f"batch={self.cfg.batch_size}, device={self.device}, "
            f"attention={self.cfg.use_attention}"
        )
        log.info(
            f"Train: {len(self.train_loader.dataset)} words  "
            f"Val: {len(self.val_loader.dataset)} words"
        )

        for epoch in range(1, self.cfg.epochs + 1):
            t0 = time.time()
            self.epoch = epoch

            train_metrics = self._train_epoch()
            val_metrics = self._val_epoch()
            self.scheduler.step()

            lr = self.optimizer.param_groups[0]["lr"]
            dt = time.time() - t0

            log_entry = {
                "epoch":       epoch,
                "train_loss":  round(train_metrics["loss"], 4),
                "train_mdn":   round(train_metrics["mdn"], 4),
                "train_pen":   round(train_metrics["pen"], 4),
                "train_stop":  round(train_metrics["stop"], 4),
                "val_loss":    round(val_metrics["loss"], 4),
                "val_mdn":     round(val_metrics["mdn"], 4),
                "val_pen_acc": round(val_metrics["pen_accuracy"], 4),
                "tf_ratio":    round(train_metrics["tf_ratio"], 3),
                "lr":          round(lr, 6),
                "seconds":     round(dt, 2),
            }
            self.train_log.append(log_entry)
            self._save_log()

            log.info(
                f"Epoch {epoch:3d}/{self.cfg.epochs} ({dt:5.1f}s)  "
                f"train={train_metrics['loss']:.4f}  "
                f"val={val_metrics['loss']:.4f} (mdn={val_metrics['mdn']:.3f})  "
                f"pen_acc={val_metrics['pen_accuracy']:.3f}  "
                f"tf={train_metrics['tf_ratio']:.2f}  lr={lr:.2e}"
            )

            if val_metrics["loss"] < self.best_val:
                self.best_val = val_metrics["loss"]
                self.no_improve = 0
                self._save_checkpoint("best")
                log.info(f"  -> New best val_loss={self.best_val:.4f}")
            else:
                self.no_improve += 1

            if self.cfg.checkpoint_every > 0 and epoch % self.cfg.checkpoint_every == 0:
                self._save_checkpoint(f"epoch_{epoch:04d}")

            if self.cfg.preview_every > 0 and (epoch == 1 or epoch % self.cfg.preview_every == 0):
                self._save_preview_svg(epoch)

            if self.no_improve >= self.cfg.early_stop_patience:
                log.info(
                    f"Early stopping: no improvement for "
                    f"{self.cfg.early_stop_patience} epochs"
                )
                break

        self._save_checkpoint("final")
        self._save_preview_svg(self.epoch)

        config_path = self.model_dir / "train_config.json"
        config_path.write_text(json.dumps(self.cfg.__dict__, indent=2), encoding="utf-8")

        log.info(f"Training complete. Best val_loss={self.best_val:.4f} at checkpoint_best.pt")


def run_training(cfg: TrainConfig | None = None):
    """
    Entry point. Run from handwriting_work/code/:
        uv run python -m p3_training --device auto --epochs 100
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    cfg = cfg or TrainConfig()
    trainer = Trainer(cfg)
    trainer.train()
