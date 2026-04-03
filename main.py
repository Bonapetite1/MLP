"""
Motor RUL Prediction — Main Entry Point
=========================================

Usage:
    # 1. Preprocess raw CSVs (place motor CSVs in data/raw/)
    python main.py preprocess

    # 2. Train with cross-validation
    python main.py train

    # 3. Train final model on all data (for deployment)
    python main.py train --final

    # 4. Predict RUL for a new motor
    python main.py predict path/to/motor.csv

Expected CSV format:
    Each motor file should have columns: torque, temperature, motor_type
    Sampled at 1 kHz (1 row per millisecond), run-to-failure.
    The motor_type column should contain the same string for every row in a file.
    Place all 50 training CSVs in data/raw/
"""

import argparse
import sys
import numpy as np
import torch

from config import Config
from preprocess import preprocess_all, load_processed, compute_global_stats
from train import run_cross_validation, train_final_model
from predict import predict_from_csv


def cmd_preprocess(cfg: Config):
    """Preprocess all raw motor CSVs → aggregated feature windows."""
    motor_data = preprocess_all(cfg)
    mean, std = compute_global_stats(motor_data)
    np.savez(cfg.processed_dir / "norm_stats.npz", mean=mean, std=std)
    print(f"\nNormalization stats saved to {cfg.processed_dir / 'norm_stats.npz'}")
    print(f"Feature means: {mean}")
    print(f"Feature stds:  {std}")


def cmd_train(cfg: Config, final: bool = False):
    """Run cross-validation and/or train final model."""
    # Load preprocessed data
    motor_data = load_processed(cfg)
    if not motor_data:
        print("No preprocessed data found. Run `python main.py preprocess` first.")
        sys.exit(1)

    stats = np.load(cfg.processed_dir / "norm_stats.npz")
    mean, std = stats["mean"], stats["std"]

    print(f"Loaded {len(motor_data)} motors")
    total_windows = sum(X.shape[0] for X, _, _ in motor_data.values())
    print(f"Total training windows: {total_windows:,}")

    if final:
        train_final_model(motor_data, mean, std, cfg)
    else:
        fold_results = run_cross_validation(motor_data, mean, std, cfg)
        print("\nTo train the final deployment model, run:")
        print("  python main.py train --final")


def cmd_predict(csv_path: str, model_path: str):
    """Predict RUL for a single motor CSV."""
    predict_from_csv(csv_path, model_path)


def main():
    parser = argparse.ArgumentParser(
        description="Motor Remaining Useful Life Prediction Pipeline"
    )
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # preprocess
    sub_pre = subparsers.add_parser("preprocess", help="Preprocess raw motor CSVs")
    sub_pre.add_argument("--data-dir", default="data/raw", help="Raw CSV directory")

    # train
    sub_train = subparsers.add_parser("train", help="Train RUL model")
    sub_train.add_argument("--final", action="store_true",
                           help="Train final model on all data (skip CV)")
    sub_train.add_argument("--epochs", type=int, default=None)
    sub_train.add_argument("--lr", type=float, default=None)
    sub_train.add_argument("--batch-size", type=int, default=None)
    sub_train.add_argument("--seq-len", type=int, default=None)

    # predict
    sub_pred = subparsers.add_parser("predict", help="Predict RUL for a motor")
    sub_pred.add_argument("csv", help="Path to motor CSV")
    sub_pred.add_argument("--model", default="models/final_model.pt")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    cfg = Config()

    if args.command == "preprocess":
        cfg.raw_data_dir = args.data_dir
        cmd_preprocess(cfg)

    elif args.command == "train":
        if args.epochs is not None:
            cfg.epochs = args.epochs
        if args.lr is not None:
            cfg.lr = args.lr
        if args.batch_size is not None:
            cfg.batch_size = args.batch_size
        if args.seq_len is not None:
            cfg.seq_len = args.seq_len
        cmd_train(cfg, final=args.final)

    elif args.command == "predict":
        cmd_predict(args.csv, args.model)


if __name__ == "__main__":
    torch.manual_seed(Config.seed)
    np.random.seed(Config.seed)
    main()
