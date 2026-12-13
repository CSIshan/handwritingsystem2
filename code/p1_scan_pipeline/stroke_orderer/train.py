"""
Training, evaluation, the 20-word overfit test and the learning curve.

Typical use (from a script, inside `if __name__ == "__main__":`):

    samples, failures = build_dataset(words, settings, cache_dir=..., num_workers=4)
    train_s = [s for s in samples if splits[s.word_id] == "train"]
    test_s  = [s for s in samples if splits[s.word_id] == "test"]   # clean variant 0 only
    model, hist = train(train_s, test_s, TrainConfig(epochs=80))
    print(evaluate(model, test_s))          # learned model vs rules baseline

Every epoch the pieces of every word are shuffled again, so the model cannot
learn from the order the pieces happened to be extracted in.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, replace

import numpy as np
import torch

from .beam import beam_decode, make_bridge_chunk_samples
from .features import Prepared, build_steps, permute, prepare
from .metrics import aggregate, compare
from .model import OrderingModel, count_parameters, ordering_loss
from .rules_baseline import predict_order_rules
from .sample import OrderingSample
from .torch_data import collate_batch


@dataclass(frozen=True)
class TrainConfig:
    d: int = 128
    heads: int = 4
    layers: int = 2
    ff: int = 256
    dropout: float = 0.15
    text_drop_prob: float = 0.15
    encoder_type: str = "rnn"
    label_smoothing: float = 0.05
    sched_sample_max: float = 0.25
    sched_sample_warmup: int = 20
    train_chunks: bool = False
    lr: float = 2e-3
    weight_decay: float = 1e-4
    batch_size: int = 32
    epochs: int = 80
    grad_clip: float = 1.0
    seed: int = 0
    device: str = "auto"
    eval_every: int = 5
    eval_beam: int = 10
    eval_max_words: int = 100


def pick_device(name: str = "auto") -> str:
    """
    "auto" uses NVIDIA CUDA when available, otherwise CPU (safest on macOS).
    Pass "cuda", "mps", or "cpu" to force a specific backend.
    """
    if name == "auto":
        if torch.cuda.is_available():
            try:
                torch.zeros(1, device="cuda")
                return "cuda"
            except Exception:
                pass
        return "cpu"
    if name.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"device {name!r} requested but CUDA is not available on this machine")
        return name
    if name == "mps":
        import os
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        if not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
            raise RuntimeError("device 'mps' requested but not available on this machine")
    return name


def usable_samples(samples: list[OrderingSample], log=print) -> list[OrderingSample]:
    """Drop (and report) any sample whose labels break the decoding rules, so training never crashes mid-run."""
    keep, bad = [], 0
    for s in samples:
        try:
            build_steps(prepare(s))
            keep.append(s)
        except ValueError:
            bad += 1
    if bad:
        log(f"WARNING: {bad} of {len(samples)} samples break the decoding rules and were skipped")
    return keep


def _shuffled(preps: list[Prepared], rng: np.random.Generator) -> list[Prepared]:
    return [permute(p, rng.permutation(p.n)) for p in preps]


@torch.no_grad()
def teacher_forced_accuracy(model, preps: list[Prepared], device="cpu", batch_size=64) -> float:
    model.eval()
    right = total = 0
    for i in range(0, len(preps), batch_size):
        batch = collate_batch(preps[i:i + batch_size], device)
        pred = model(batch).argmax(-1)
        valid = batch["target"] != -100
        right += int(((pred == batch["target"]) & valid).sum())
        total += int(valid.sum())
    return right / max(total, 1)


def evaluate(model, samples: list[OrderingSample], device="cpu", beam: int = 4,
             max_words: int | None = None, seed: int = 123) -> dict:
    """Learned model (beam search) vs rules baseline, free-running, on shuffled pieces."""
    samples = usable_samples(samples, log=lambda *_: None)
    if not samples:
        raise ValueError("evaluate(): no samples to evaluate (is the held-out set empty?)")
    rng = np.random.default_rng(seed)
    preps = [prepare(s) for s in samples]
    if max_words:
        preps = preps[:max_words]
    preps = _shuffled(preps, rng)
    rows_model, rows_rules, failed = [], [], 0
    for p in preps:
        truth = [tuple(v) for v in p.visits.tolist()]
        res = beam_decode(model, p, beam=beam, device=device)
        if res is None:
            failed += 1
            rows_model.append(compare([], truth))
        else:
            rows_model.append(compare(res.visits, truth))
        rows_rules.append(compare(predict_order_rules(p), truth))
    return {"model": aggregate(rows_model), "rules": aggregate(rows_rules),
            "decode_failures": failed, "teacher_forced_step_acc": teacher_forced_accuracy(model, preps, device)}


def train(train_samples: list[OrderingSample], val_samples: list[OrderingSample],
          cfg: TrainConfig = TrainConfig(), log=print):
    train_samples = usable_samples(train_samples, log)
    if cfg.train_chunks:
        chunk_raw = []
        for s in train_samples:
            chunk_raw.extend(make_bridge_chunk_samples(s))
        chunks_ok = usable_samples(chunk_raw, log=lambda *_: None)
        log(f"bridge-split chunks added to training: {len(chunks_ok)} (from {len(train_samples)} full samples)")
        train_samples = list(train_samples) + chunks_ok
    if val_samples:
        val_samples = usable_samples(val_samples, log)
    if not train_samples:
        raise ValueError("train(): no usable training samples")
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    device = pick_device(cfg.device)
    model = OrderingModel(d=cfg.d, heads=cfg.heads, layers=cfg.layers, ff=cfg.ff,
                          dropout=cfg.dropout, encoder_type=cfg.encoder_type).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.epochs, 1), eta_min=cfg.lr * 0.05)
    train_preps = [prepare(s) for s in train_samples]
    log(f"device={device}  parameters={count_parameters(model):,}  train words={len(train_preps)}")

    history = []
    best_key = None
    best_state = None
    best_epoch = None
    t_start = time.time()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        if cfg.sched_sample_max > 0.0 and epoch > cfg.sched_sample_warmup:
            frac = (epoch - cfg.sched_sample_warmup) / max(1, cfg.epochs - cfg.sched_sample_warmup)
            ss_prob = float(cfg.sched_sample_max * min(1.0, frac))
        else:
            ss_prob = 0.0
        order = rng.permutation(len(train_preps))
        shuffled = _shuffled([train_preps[i] for i in order], rng)
        losses = []
        for i in range(0, len(shuffled), cfg.batch_size):
            batch = collate_batch(shuffled[i:i + cfg.batch_size], device,
                                  text_drop_prob=cfg.text_drop_prob, rng=rng)
            logits = model(batch, ss_prob=ss_prob)
            loss = ordering_loss(logits, batch["target"], mask=batch["mask"],
                                 label_smoothing=cfg.label_smoothing)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            losses.append(loss.item())
        sched.step()
        rec = {"epoch": epoch, "loss": float(np.mean(losses)), "ss": ss_prob, "seconds": time.time() - t_start}
        if val_samples and (epoch % cfg.eval_every == 0 or epoch == cfg.epochs):
            ev = evaluate(model, val_samples, device, cfg.eval_beam, cfg.eval_max_words)
            rec["val_exact"] = ev["model"].get("exact")
            rec["val_step_acc"] = ev["model"].get("step_acc")
            rec["val_edit"] = ev["model"].get("edit_dist")
            rec["val_tf_acc"] = ev["teacher_forced_step_acc"]
            rec["rules_exact"] = ev["rules"].get("exact")
            key = (-rec["val_edit"], rec["val_exact"], rec["val_tf_acc"])
            if best_key is None or key > best_key:
                best_key = key
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append(rec)
        if epoch == 1 or epoch % cfg.eval_every == 0 or epoch == cfg.epochs:
            log("  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()))
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        log(f"restored best validation weights from epoch {best_epoch}")
    return model, history


def overfit_test(samples: list[OrderingSample], cfg: TrainConfig = TrainConfig(epochs=150, batch_size=20, dropout=0.0),
                 log=print) -> dict:
    """
    The gate before full training: can the model memorise ~20 words?
    Trains and tests on the SAME words (pieces shuffled). If exact match is not
    near 100%, do not move on to full training.
    """
    model, hist = train(samples, [], replace(cfg, dropout=0.0, label_smoothing=0.0, sched_sample_max=0.0), log)
    device = pick_device(cfg.device)
    result = evaluate(model, samples, device, beam=cfg.eval_beam)
    result["final_loss"] = hist[-1]["loss"]
    result["seconds"] = hist[-1]["seconds"]
    return {"model": model, "result": result, "history": hist}


def learning_curve(train_samples: list[OrderingSample], test_samples: list[OrderingSample],
                   sizes=(250, 500, 1000, 2000), cfg: TrainConfig = TrainConfig(), log=print) -> list[dict]:
    """
    Train on growing numbers of WORDS and test on the same held-out words.
    Samples of one word (clean + augmented) always go in together.
    When held-out exact match stops rising, more data won't help.
    """
    if not test_samples:
        raise ValueError("learning_curve(): the held-out set is empty; record more words first")
    words = list(dict.fromkeys(s.word_id for s in train_samples))
    # random order, fixed seed: recording order is "most informative words first", which would
    # make small subsets look better than they should. Subsets are nested (each contains the smaller ones).
    words = [words[i] for i in np.random.default_rng(cfg.seed).permutation(len(words))]
    rows = []
    for n in sizes:
        if n > len(words):
            log(f"skip {n}: only {len(words)} words available")
            continue
        keep = set(words[:n])
        subset = [s for s in train_samples if s.word_id in keep]
        model, _ = train(subset, [], replace(cfg), log=lambda *_: None)
        ev = evaluate(model, test_samples, pick_device(cfg.device), cfg.eval_beam, cfg.eval_max_words)
        row = {
            "words": n, "samples": len(subset),
            "exact": ev["model"]["exact"],
            "step_acc": ev["model"]["step_acc"],
            "edit_dist": ev["model"]["edit_dist"],
            "tf_acc": ev["teacher_forced_step_acc"],
            "retrace_recall": ev["model"]["retrace_recall"],
            "rules_exact": ev["rules"]["exact"],
        }
        log(row)
        rows.append(row)
    return rows
