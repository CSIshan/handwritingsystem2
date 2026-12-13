import argparse

from .config import TrainConfig
from .trainer import run_training


def main():
    ap = argparse.ArgumentParser(description="Train the P3 handwriting generation model")
    ap.add_argument("--training-dir", default="../dataset/training")
    ap.add_argument("--model-dir", default="../dataset/model")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="auto", help="auto (CUDA->MPS->CPU), cuda, mps, or cpu")
    ap.add_argument("--no-attention", action="store_true", help="ablation: disable Graves attention")
    args = ap.parse_args()

    cfg = TrainConfig(
        training_dir=args.training_dir,
        model_dir=args.model_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        device=args.device,
        use_attention=not args.no_attention,
    )
    run_training(cfg)


if __name__ == "__main__":
    main()
