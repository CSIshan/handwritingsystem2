"""
P3 Training Configuration
==========================
All hyperparameters in one place.
Cross-platform: auto-selects NVIDIA CUDA -> Apple MPS -> CPU.
"""
from dataclasses import dataclass


@dataclass
class TrainConfig:
    # ── Model architecture ────────────────────────────────────────────────────
    embed_dim:      int   = 64      # character embedding dimension
    encoder_hidden: int   = 256     # encoder BiLSTM hidden size (each direction)
    decoder_hidden: int   = 512     # decoder LSTM hidden size
    encoder_layers: int   = 2
    decoder_layers: int   = 2
    mdn_components: int   = 20      # Gaussian mixture components
    attn_components: int  = 10      # Graves Gaussian window attention components
    use_attention:  bool  = True    # monotonic character attention (Graves 2013)
    use_abs_y:      bool  = True    # feed cumulative height above baseline (prevents drift)
    dropout:        float = 0.15

    # ── Loss & coordinate scaling ─────────────────────────────────────────────
    coord_scale:     float = 1.0    # 1.0 = raw mm (keeps pen-lift jumps numerically stable)
    sigma_max:       float = 20.0   # upper bound on MDN std (mm * coord_scale)
    pen_pos_weight:  float = 5.0    # upweight rare pen-up events
    stop_pos_weight: float = 20.0   # upweight single end-of-word stop event

    # ── Training ──────────────────────────────────────────────────────────────
    batch_size:     int   = 32
    epochs:         int   = 100
    learning_rate:  float = 1e-3
    weight_decay:   float = 1e-4
    grad_clip:      float = 1.0     # CRITICAL — prevents exploding gradients
    early_stop_patience: int = 15   # epochs with no val improvement -> stop

    # Teacher forcing: starts at 1.0 (always use ground truth),
    # linearly decays to 0.7 by end of training
    teacher_forcing_start: float = 1.0
    teacher_forcing_end:   float = 0.7

    # ── Data ─────────────────────────────────────────────────────────────────
    train_split:    float = 0.9
    seed:           int   = 42
    max_seq_len:    int   = 500     # max stroke points per word

    # ── Paths (relative to handwriting_work/code/) ────────────────────────────
    verified_dir:     str = "../dataset/verified"
    training_dir:     str = "../dataset/training"
    model_dir:        str = "../dataset/model"
    checkpoint_every: int = 5       # save checkpoint every N epochs
    preview_every:    int = 10      # save debug preview SVG every N epochs (0 disables)

    # ── Device ───────────────────────────────────────────────────────────────
    device:         str   = "auto"  # auto: CUDA -> MPS -> CPU

    @property
    def encoder_output_dim(self) -> int:
        # Bidirectional: concat fwd + bwd hidden states
        return self.encoder_hidden * 2

    def resolve_device(self):
        """Return torch.device, preferring NVIDIA CUDA, then Apple MPS, then CPU."""
        import torch
        if self.device == "auto":
            if torch.cuda.is_available():
                try:
                    torch.zeros(1, device="cuda")
                    return torch.device("cuda")
                except Exception:
                    pass
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                try:
                    torch.zeros(1, device="mps")
                    return torch.device("mps")
                except Exception:
                    pass
            return torch.device("cpu")
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"device {self.device!r} requested but CUDA is not available")
        if self.device == "mps" and not (
            getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
        ):
            raise RuntimeError("device 'mps' requested but MPS is not available")
        return torch.device(self.device)
