"""
Command-line runner for the stroke orderer. Put it in your repo root.

  python run_stroke_orderer.py preflight                # RUN THIS FIRST: checks the whole machine
  python run_stroke_orderer.py synthetic-overfit        # gate 1: no tablet data needed
  python run_stroke_orderer.py report   --raw dataset/tablet/raw
  python run_stroke_orderer.py pilot    --raw dataset/tablet/raw --px-per-mm 9.6
  python run_stroke_orderer.py train    --raw dataset/tablet/raw --px-per-mm 9.6 --out dataset/tablet/orderer.pt
  python run_stroke_orderer.py curve    --raw dataset/tablet/raw --px-per-mm 9.6

--px-per-mm must match the scale of your real scans (244 DPI = 9.6 px/mm; your
scans measured 240-248 DPI, still unresolved). It is never guessed silently:
the default is 9.6 and every run prints the value it used.

`pilot` is the one to run after the first 20-300 recorded words. It prints:
how many words were dropped and why, how often retrace happens, and how well
the geometric pen-lift rule matches the real lifts.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from p1_scan_pipeline.stroke_orderer.tablet.loader import load_all
from p1_scan_pipeline.stroke_orderer.tablet.report import session_report
from p1_scan_pipeline.stroke_orderer.tablet.splits import make_splits
from p1_scan_pipeline.stroke_orderer.tablet.validate import has_errors, validate_word


def _print(title, obj):
    print(f"\n== {title}")
    print(json.dumps(obj, indent=2, default=float) if not isinstance(obj, str) else obj)


def load_and_validate(raw_dir):
    words, load_issues = load_all(raw_dir)
    for i in load_issues:
        print(f"LOAD ISSUE {i.file}:{i.line}  {i.message}")
    if not words:
        raise SystemExit(f"No tablet words could be loaded from {raw_dir}")
    issue_map = {w.word_id: validate_word(w) for w in words}
    good = [w for w in words if not has_errors(issue_map[w.word_id])]
    bad = [w for w in words if has_errors(issue_map[w.word_id])]
    for w in bad:
        print("DROPPED", w.word_id, w.text, [i.code for i in issue_map[w.word_id] if i.level == "error"])
    return words, good, issue_map


def cmd_report(a):
    words, good, issue_map = load_and_validate(a.raw)
    _print("tablet report", session_report(words, issue_map))


def lift_rule_stats(samples, tol_mm):
    tp = fp = fn = tn = 0
    for s in samples:
        for k in range(1, len(s.visits)):
            (pa, da), (pb, db) = s.visits[k - 1], s.visits[k]
            end_a = s.pieces[pa][-1] if da > 0 else s.pieces[pa][0]
            start_b = s.pieces[pb][0] if db > 0 else s.pieces[pb][-1]
            predicted = float(np.hypot(*(end_a - start_b))) > tol_mm
            actual = s.lift_before[k]
            tp += predicted and actual
            fp += predicted and not actual
            fn += (not predicted) and actual
            tn += (not predicted) and (not actual)
    n = tp + fp + fn + tn
    return {"pairs": n, "agreement": (tp + tn) / n if n else None,
            "missed_lifts": int(fn), "false_lifts": int(fp)}


def build_all(a, show=True):
    # imported here so that `report` and `preflight` work even if torch/skimage are missing
    from p1_scan_pipeline.stroke_orderer.dataset import BuildSettings, build_dataset, failure_summary
    from p1_scan_pipeline.stroke_orderer.render import RenderConfig
    words, good, _ = load_and_validate(a.raw)
    splits_path = Path(a.raw).parent / "splits.json"
    splits = make_splits(good, test_fraction=a.test_fraction, seed=0, path=splits_path)
    print(f"\npx_per_mm = {a.px_per_mm}  (must match your scans)")
    rcfg = RenderConfig(px_per_mm=a.px_per_mm)
    cache = Path(a.raw).parent / "derived_cache"
    train_words = [w for w in good if splits[w.word_id] == "train"]
    test_words = [w for w in good if splits[w.word_id] == "test"]

    tr, f_tr = build_dataset(train_words, BuildSettings(rcfg=rcfg, n_variants=a.variants),
                             cache_dir=cache, num_workers=a.workers)
    te, f_te = build_dataset(test_words, BuildSettings(rcfg=rcfg, n_variants=1),
                             cache_dir=cache, num_workers=a.workers)
    if show:
        clean = [s for s in tr + te if s.variant == 0]
        flag_words = Counter()
        for s in clean:
            for c in {f.code for f in s.flags}:
                flag_words[c] += 1
        fails = f_tr + f_te
        n_words = len(good)
        _print("dataset", {
            "words_valid": n_words, "train_words": len(train_words), "test_words": len(test_words),
            "samples_train": len(tr), "samples_test": len(te),
            "dropped_by_labeler": failure_summary(fails),
            "words_with_flag (clean variant)": dict(flag_words),
            "lift_rule_vs_real_lifts (tol 0.8 mm)": lift_rule_stats(clean, 0.8),
        })
    return tr, te


def cmd_pilot(a):
    build_all(a, show=True)


def cmd_train(a):
    from p1_scan_pipeline.stroke_orderer.infer import save_model
    from p1_scan_pipeline.stroke_orderer.train import TrainConfig, evaluate, pick_device, train
    tr, te = build_all(a, show=True)
    cfg = TrainConfig(
        d=a.d,
        dropout=a.dropout,
        epochs=a.epochs,
        device=a.device,
        encoder_type=a.encoder,
        label_smoothing=a.label_smoothing,
        sched_sample_max=a.ss_max,
        train_chunks=a.train_chunks,
        text_drop_prob=0.35 if a.train_chunks else 0.15,
    )
    model, _ = train(tr, [s for s in te if s.variant == 0], cfg)
    if a.out:                                   # save FIRST so a later problem can never lose the model
        save_model(model, a.out, {
            "px_per_mm": a.px_per_mm,
            "epochs": a.epochs,
            "encoder": a.encoder,
            "d": a.d,
            "variants": a.variants,
            "ss_max": a.ss_max,
            "label_smoothing": a.label_smoothing,
        })
        print("saved", a.out)
    if not te:
        print("\nNo held-out words yet (too few words recorded), so there is no accuracy to report. "
              "Record more words, or raise --test-fraction.")
        return
    ev = evaluate(model, te, pick_device(a.device), beam=cfg.eval_beam)
    _print("held-out words: learned model vs rules baseline", ev)


def cmd_curve(a):
    from p1_scan_pipeline.stroke_orderer.train import TrainConfig, learning_curve
    tr, te = build_all(a, show=False)
    rows = learning_curve(tr, [s for s in te if s.variant == 0],
                          sizes=tuple(int(x) for x in a.sizes.split(",")),
                          cfg=TrainConfig(d=a.d, dropout=a.dropout, epochs=a.epochs,
                                          device=a.device, encoder_type=a.encoder,
                                          label_smoothing=a.label_smoothing,
                                          sched_sample_max=a.ss_max))
    _print("learning curve", rows)


def cmd_preflight(a):
    from p1_scan_pipeline.stroke_orderer.preflight import run_preflight
    from p1_scan_pipeline.stroke_orderer.train import pick_device
    ok = run_preflight(device=pick_device(a.device), raw_dir=a.raw, port=a.port)
    raise SystemExit(0 if ok else 1)


def cmd_synthetic(a):
    from p1_scan_pipeline.stroke_orderer.synthetic import make_synthetic_words
    from p1_scan_pipeline.stroke_orderer.train import TrainConfig, overfit_test
    from p1_scan_pipeline.stroke_orderer.dataset import BuildSettings, build_dataset
    words = make_synthetic_words(a.words, seed=11)
    samples, fails = build_dataset(words, BuildSettings(n_variants=1))
    print(f"{len(samples)} synthetic samples, {len(fails)} dropped")
    out = overfit_test(samples, TrainConfig(epochs=a.epochs, batch_size=a.words, lr=3e-3,
                                            device=a.device, eval_every=100))
    _print("overfit result (gate: exact should be ~1.0)", out["result"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, need_data=True):
        if need_data:
            p.add_argument("--raw", default="dataset/tablet/raw")
            p.add_argument("--px-per-mm", type=float, default=9.6)
            p.add_argument("--variants", type=int, default=6, help="1 clean + (n-1) augmented per training word")
            p.add_argument("--test-fraction", type=float, default=0.15)
            p.add_argument("--workers", type=int, default=0, help="cores for the slow dataset build (0 = one)")
        p.add_argument("--device", default="auto", help="auto = cuda if available else cpu; or cuda / mps / cpu")

    def model_args(p, default_epochs: int):
        p.add_argument("--epochs", type=int, default=default_epochs)
        p.add_argument("--encoder", choices=["transformer", "rnn"], default="rnn")
        p.add_argument("--d", type=int, default=128, help="hidden dimension (default 128)")
        p.add_argument("--dropout", type=float, default=0.15)
        p.add_argument("--label-smoothing", type=float, default=0.05)
        p.add_argument("--ss-max", type=float, default=0.25, help="max scheduled sampling prob (0 disables)")
        p.add_argument("--train-chunks", action="store_true",
                       help="also train on Left/Right bridge-split sub-word chunks")

    p = sub.add_parser("preflight", help="check this machine before recording or training")
    p.add_argument("--raw", default="dataset/tablet/raw"); p.add_argument("--port", type=int, default=8765)
    p.add_argument("--device", default="auto", help="auto (cuda if available else cpu), cuda, mps, or cpu")
    p.set_defaults(fn=cmd_preflight)
    p = sub.add_parser("report"); p.add_argument("--raw", default="dataset/tablet/raw"); p.set_defaults(fn=cmd_report)
    p = sub.add_parser("pilot"); common(p); p.set_defaults(fn=cmd_pilot)
    p = sub.add_parser("train"); common(p); model_args(p, default_epochs=80)
    p.add_argument("--out", default="dataset/tablet/orderer.pt"); p.set_defaults(fn=cmd_train)
    p = sub.add_parser("curve"); common(p); model_args(p, default_epochs=60)
    p.add_argument("--sizes", default="250,500,1000,2000"); p.set_defaults(fn=cmd_curve)
    p = sub.add_parser("synthetic-overfit"); common(p, need_data=False)
    p.add_argument("--words", type=int, default=20); p.add_argument("--epochs", type=int, default=600)
    p.set_defaults(fn=cmd_synthetic)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
