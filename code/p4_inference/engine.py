"""
P4 Inference Engine
====================
Loads trained model weights and provides a clean interface
for generating handwriting strokes from word strings.

Usage:
    engine = InferenceEngine.load("dataset/model/checkpoint_best.pt")
    strokes = engine.generate("hello")
    width, ascent, descent = engine.get_bbox("hello")
"""
import json
import logging
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Dict

log = logging.getLogger(__name__)


@dataclass
class StrokePoint:
    """
    Single point in a stroke sequence.
    Coordinates in mm, baseline-normalized:
        y > 0  → above baseline (ascenders)
        y = 0  → on baseline
        y < 0  → below baseline (descenders)
    """
    x:      float
    y:      float
    pen_up: int    # 1 = lift pen after this point, 0 = keep drawing


class InferenceEngine:
    """
    Wraps the trained HandwritingModel for clean downstream use.

    Strokes:  NOT cached — every generate() call produces natural variation.
    BBoxes:   cached    — expected size is stable, no need to recompute.
    """

    def __init__(self, model, vocab: Dict[str, int], device, verifier=None, verifier_vocab: Optional[Dict[str, int]] = None):
        self._model = model
        self._vocab = vocab
        self._device = device
        self._verifier = verifier
        self._verifier_vocab = verifier_vocab or vocab
        self._unk_id = vocab.get("<UNK>", 1)
        self._coord_scale = float(getattr(getattr(model, "cfg", None), "coord_scale", 1.0)) or 1.0
        self._bbox_cache: Dict[str, Tuple[float, float, float]] = {}

        # Known chars for unknown-char detection
        self._known_chars = set(vocab.keys())

    # ── Loading ───────────────────────────────────────────────────────────────

    @classmethod
    def load(
        cls,
        checkpoint_path: str,
        device_str:      str = "auto",
        strict:          bool = True,
        verifier_path:   Optional[str] = "auto",
    ) -> "InferenceEngine":
        """
        Load engine from a training checkpoint.

        checkpoint_path: path to checkpoint_best.pt or any checkpoint
        device_str:      "auto" | "cuda" | "mps" | "cpu"
        strict:          whether to enforce exact weight matching
        verifier_path:   "auto" (load verifier_best.pt next to checkpoint if present),
                         explicit path, or None / "none" to disable CTC verifier.
        """
        import torch
        from p3_training.model import HandwritingModel
        from p3_training.config import TrainConfig

        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        # Load checkpoint onto CPU first — portable across CUDA / MPS / CPU
        ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)

        # Reconstruct config from saved values (Run 1 checkpoints predate `use_abs_y`)
        saved_cfg = dict(ckpt.get("config", {}))
        if "use_abs_y" not in saved_cfg:
            saved_cfg["use_abs_y"] = False
        cfg = TrainConfig(**{
            k: v for k, v in saved_cfg.items()
            if k in TrainConfig.__dataclass_fields__
        })

        # Load vocab — prefer alongside checkpoint, fall back to training dir
        vocab_path = checkpoint_path.parent / "vocab.json"
        if not vocab_path.exists():
            vocab_path = Path(cfg.training_dir) / "vocab.json"
        if not vocab_path.exists():
            raise FileNotFoundError(
                f"vocab.json not found near {checkpoint_path}. "
                f"Expected at {checkpoint_path.parent / 'vocab.json'}"
            )
        vocab = json.loads(vocab_path.read_text(encoding="utf-8"))

        # Resolve device
        device = cls._resolve_device(device_str)
        log.info(f"Loading model on {device}")

        # Build model + load weights
        vocab_size = ckpt.get("vocab_size", len(vocab))
        model = HandwritingModel(cfg, vocab_size)
        model.load_state_dict(ckpt["model_state"], strict=strict)
        model.to(device)
        model.eval()

        # Optionally load Stroke-to-Text CTC verifier for Best-of-N quality filtering
        verifier = None
        verifier_vocab = None
        v_path: Optional[Path] = None
        if verifier_path == "auto":
            cand = checkpoint_path.parent / "verifier_best.pt"
            if cand.exists():
                v_path = cand
        elif verifier_path and str(verifier_path).lower() != "none":
            v_path = Path(verifier_path)
            if not v_path.exists():
                raise FileNotFoundError(f"Verifier checkpoint not found: {v_path}")

        if v_path is not None:
            from p3_training.verifier import load_verifier
            verifier, verifier_vocab = load_verifier(v_path, device=device)
            log.info(f"Loaded CTC verifier from {v_path.name}")

        epoch = ckpt.get("epoch", "?")
        log.info(
            f"Loaded checkpoint (epoch {epoch}) "
            f"from {checkpoint_path.name}"
        )

        return cls(model, vocab, device, verifier=verifier, verifier_vocab=verifier_vocab)

    @staticmethod
    def _resolve_device(device_str: str):
        import torch
        if device_str == "auto":
            if torch.cuda.is_available():
                try:
                    torch.zeros(1, device="cuda")
                    log.info(f"Using CUDA ({torch.cuda.get_device_name(0)})")
                    return torch.device("cuda")
                except Exception:
                    pass
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                try:
                    torch.zeros(1, device="mps")
                    log.info("Using MPS (Apple Silicon)")
                    return torch.device("mps")
                except Exception:
                    pass
            log.info("Using CPU")
            return torch.device("cpu")
        return torch.device(device_str)

    # ── Core generation ───────────────────────────────────────────────────────

    def generate(
        self,
        word:        str,
        temperature: float = 0.25,
        max_steps:   int   = 500,
    ) -> List[StrokePoint]:
        """
        Generate stroke sequence for a word.
        Returns different result each call (natural variation).

        temperature: 0.1=ultra-neat, 0.25=natural (default), 0.5=loose/casual
        """
        self._warn_unknown_chars(word)

        raw = self._model.generate(
            word        = word,
            vocab       = self._vocab,
            temperature = temperature,
            max_steps   = max_steps,
            device      = self._device,
        )

        # Convert from training scale back to mm and accumulate deltas -> absolute positions
        scale = self._coord_scale
        strokes = []
        x, y = 0.0, 0.0
        for dx_scaled, dy_scaled, pen_up in raw:
            x += dx_scaled / scale
            y += dy_scaled / scale
            strokes.append(StrokePoint(
                x=round(x, 4),
                y=round(y, 4),
                pen_up=int(pen_up),
            ))

        # Shift so x starts at 0 (word left edge)
        if strokes:
            x_min = min(s.x for s in strokes)
            for s in strokes:
                s.x = round(s.x - x_min, 4)

        return strokes

    def generate_best(
        self,
        word:         str,
        temperature:  float = 0.35,
        n_candidates: int   = 4,
        max_steps:    int   = 500,
    ) -> List[StrokePoint]:
        """
        Best-of-N rejection sampling: generate `n_candidates` draws and pick the
        cleanest one (stopped naturally, sane points/char and width/char, no wild spikes).
        Eliminates occasional stalled squiggles at low temp or outlier jumps.
        """
        n = max(1, int(n_candidates))
        if n == 1:
            return self.generate(word, temperature=temperature, max_steps=max_steps)

        n_chars = max(1, len(word))
        best_strokes: List[StrokePoint] = []
        best_penalty = float("inf")

        for _ in range(n):
            st = self.generate(word, temperature=temperature, max_steps=max_steps)
            if not st:
                continue
            penalty = 0.0
            # Heavy penalty if model failed to stop before max_steps
            if len(st) >= max_steps - 1:
                penalty += 100.0
            # Points per character sanity (normal cursive at 0.45mm step is ~10-28 pts/char)
            ppc = len(st) / n_chars
            if ppc < 5.0:
                penalty += (5.0 - ppc) * 6.0
            elif ppc > 32.0:
                penalty += (ppc - 32.0) * 1.5
            # Width per character sanity (normal cursive is ~2.0-5.5 mm/char)
            xs = [p.x for p in st]
            ys = [p.y for p in st]
            w_mm = max(xs) - min(xs)
            wpc = w_mm / n_chars
            if wpc < 1.4:
                penalty += (1.4 - wpc) * 15.0
            elif wpc > 6.5:
                penalty += (wpc - 6.5) * 4.0
            # Vertical explosion guard
            ascent = max(0.0, max(ys))
            descent = max(0.0, -min(ys))
            if ascent > 16.0:
                penalty += (ascent - 16.0) * 5.0
            if descent > 12.0:
                penalty += (descent - 12.0) * 5.0
            # Mild preference for natural stroke-length near ~17 pts/char
            penalty += abs(ppc - 17.0) * 0.05

            # If a trained Stroke-to-Text CTC verifier is loaded, score real spelling legibility
            ctc_nll = None
            if self._verifier is not None and penalty < 80.0:
                from p3_training.verifier import stroke_points_to_deltas
                ctc_nll = self._verifier.score_deltas(
                    stroke_points_to_deltas(st), word, self._verifier_vocab, self._device
                )
                penalty += 10.0 * ctc_nll

            if penalty < best_penalty:
                best_penalty = penalty
                best_strokes = st
                if self._verifier is not None:
                    if ctc_nll is not None and ctc_nll < 0.08 and (penalty - 10.0 * ctc_nll) < 0.5:
                        break
                elif penalty < 0.4:
                    break   # already spotless — no need to burn extra draws

        return best_strokes

    def generate_batch(
        self,
        words:       List[str],
        temperature: float = 0.25,
        max_steps:   int   = 500,
    ) -> List[List[StrokePoint]]:
        """
        Generate strokes for multiple words.
        Currently sequential — batched LSTM inference is a future optimisation.
        Returns list of stroke lists, one per word.
        """
        return [
            self.generate(w, temperature, max_steps)
            for w in words
        ]

    # ── Bounding box ──────────────────────────────────────────────────────────

    def get_bbox(
        self,
        word:        str,
        n_samples:   int = 5,
    ) -> Tuple[float, float, float]:
        """
        Return (width_mm, ascent_mm, descent_mm) for a word.
        Cached — same result returned on subsequent calls.

        Averages over n_samples generations to get stable bbox
        (single generation varies too much for layout purposes).
        Uses median of samples — robust to outlier generations.
        """
        if word in self._bbox_cache:
            return self._bbox_cache[word]

        import numpy as np

        widths, ascents, descents = [], [], []
        for _ in range(n_samples):
            strokes = self.generate(word, temperature=0.2)
            if not strokes:
                continue
            xs = [s.x for s in strokes]
            ys = [s.y for s in strokes]
            widths.append(max(xs) - min(xs))
            ascents.append(max(0.0,  max(ys)))
            descents.append(max(0.0, -min(ys)))

        if not widths:
            # Fallback if generation failed
            result = (10.0, 5.0, 1.0)
        else:
            result = (
                float(np.median(widths)),
                float(np.median(ascents)),
                float(np.median(descents)),
            )

        self._bbox_cache[word] = result
        return result

    def clear_bbox_cache(self):
        """Clear bbox cache — call if model weights are updated."""
        self._bbox_cache.clear()

    # ── Unknown character warning ─────────────────────────────────────────────

    def _warn_unknown_chars(self, word: str):
        unknown = [c for c in word if c not in self._known_chars]
        if unknown:
            log.warning(
                f"Word {word!r} contains unknown chars {unknown} "
                f"→ substituting <UNK>. Quality may degrade."
            )

    # ── Info ──────────────────────────────────────────────────────────────────

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    @property
    def known_chars(self) -> set:
        return self._known_chars.copy()

    def __repr__(self):
        return (
            f"InferenceEngine("
            f"vocab_size={self.vocab_size}, "
            f"device={self._device}, "
            f"bbox_cached={len(self._bbox_cache)} words)"
        )
