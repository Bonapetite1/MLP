"""Training loop with leave-K-motors-out cross-validation."""

import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import KFold
from pathlib import Path

from config import Config
from model import CNNBiLSTM
from dataset import RULDataset, build_datasets_for_fold


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    n = 0
    for X_batch, y_batch, t_batch in loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)
        t_batch = t_batch.to(device)

        optimizer.zero_grad()
        preds = model(X_batch, t_batch)
        loss = criterion(preds, y_batch)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(y_batch)
        n += len(y_batch)

    return total_loss / n


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []
    n = 0

    for X_batch, y_batch, t_batch in loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)
        t_batch = t_batch.to(device)

        preds = model(X_batch, t_batch)
        loss = criterion(preds, y_batch)

        total_loss += loss.item() * len(y_batch)
        n += len(y_batch)
        all_preds.append(preds.cpu().numpy())
        all_targets.append(y_batch.cpu().numpy())

    avg_loss = total_loss / n
    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)
    mae = np.mean(np.abs(all_preds - all_targets))
    rmse = np.sqrt(np.mean((all_preds - all_targets) ** 2))

    return avg_loss, mae, rmse


def train_fold(
    fold: int,
    motor_data: dict,
    train_ids: list,
    val_ids: list,
    mean: np.ndarray,
    std: np.ndarray,
    cfg: Config,
    device: torch.device,
) -> dict:
    """Train and evaluate one CV fold. Returns best model state_dict and metrics."""

    print(f"\n{'='*60}")
    print(f"FOLD {fold + 1}/{cfg.n_folds}")
    print(f"  Train motors: {train_ids}")
    print(f"  Val motors:   {val_ids}")
    print(f"{'='*60}")

    train_ds, val_ds = build_datasets_for_fold(
        motor_data, train_ids, val_ids, mean, std, augment_train=True
    )

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True,
        num_workers=0, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=0, pin_memory=True,
    )

    n_motor_types = max(len(cfg.motor_type_map), 1)
    model = CNNBiLSTM(
        n_features=cfg.n_features,
        cnn_filters=cfg.cnn_filters,
        cnn_kernel=cfg.cnn_kernel,
        lstm_hidden=cfg.lstm_hidden,
        lstm_layers=cfg.lstm_layers,
        dropout=cfg.dropout,
        n_motor_types=n_motor_types,
        type_embed_dim=cfg.type_embed_dim,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )
    criterion = nn.HuberLoss(delta=0.1)

    best_val_loss = float("inf")
    best_state = None
    wait = 0

    for epoch in range(cfg.epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_mae, val_rmse = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        lr_now = optimizer.param_groups[0]["lr"]

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(
                f"  Epoch {epoch+1:3d}/{cfg.epochs} | "
                f"train_loss={train_loss:.5f} | "
                f"val_loss={val_loss:.5f} | "
                f"val_MAE={val_mae:.4f} | "
                f"val_RMSE={val_rmse:.4f} | "
                f"lr={lr_now:.1e}"
            )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= cfg.patience:
                print(f"  Early stopping at epoch {epoch+1}")
                break

    # Final evaluation with best model
    model.load_state_dict(best_state)
    final_loss, final_mae, final_rmse = evaluate(model, val_loader, criterion, device)
    print(f"  Best val: loss={final_loss:.5f} MAE={final_mae:.4f} RMSE={final_rmse:.4f}")

    return {
        "fold": fold,
        "best_state": best_state,
        "val_loss": final_loss,
        "val_mae": final_mae,
        "val_rmse": final_rmse,
        "train_ids": train_ids,
        "val_ids": val_ids,
    }


def run_cross_validation(motor_data: dict, mean: np.ndarray, std: np.ndarray, cfg: Config):
    """Run leave-K-motors-out CV across all folds."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    motor_ids = sorted(motor_data.keys())
    kf = KFold(n_splits=cfg.n_folds, shuffle=True, random_state=cfg.seed)

    fold_results = []
    for fold, (train_idx, val_idx) in enumerate(kf.split(motor_ids)):
        train_ids = [motor_ids[i] for i in train_idx]
        val_ids = [motor_ids[i] for i in val_idx]

        result = train_fold(
            fold, motor_data, train_ids, val_ids, mean, std, cfg, device
        )
        fold_results.append(result)

    # Summary
    print(f"\n{'='*60}")
    print("CROSS-VALIDATION SUMMARY")
    print(f"{'='*60}")
    maes = [r["val_mae"] for r in fold_results]
    rmses = [r["val_rmse"] for r in fold_results]
    for r in fold_results:
        print(f"  Fold {r['fold']+1}: MAE={r['val_mae']:.4f}  RMSE={r['val_rmse']:.4f}")
    print(f"  Mean MAE:  {np.mean(maes):.4f} ± {np.std(maes):.4f}")
    print(f"  Mean RMSE: {np.mean(rmses):.4f} ± {np.std(rmses):.4f}")

    # Save best fold model
    best_fold = min(fold_results, key=lambda r: r["val_loss"])
    cfg.model_dir.mkdir(parents=True, exist_ok=True)
    save_path = cfg.model_dir / "best_model.pt"
    torch.save(
        {
            "model_state_dict": best_fold["best_state"],
            "mean": mean,
            "std": std,
            "config": {
                "n_features": cfg.n_features,
                "cnn_filters": cfg.cnn_filters,
                "cnn_kernel": cfg.cnn_kernel,
                "lstm_hidden": cfg.lstm_hidden,
                "lstm_layers": cfg.lstm_layers,
                "dropout": cfg.dropout,
                "seq_len": cfg.seq_len,
                "agg_window_ms": cfg.agg_window_ms,
                "sampling_rate_hz": cfg.sampling_rate_hz,
                "n_motor_types": max(len(cfg.motor_type_map), 1),
                "type_embed_dim": cfg.type_embed_dim,
                "motor_type_map": cfg.motor_type_map,
            },
            "fold": best_fold["fold"],
            "val_mae": best_fold["val_mae"],
            "val_rmse": best_fold["val_rmse"],
        },
        save_path,
    )
    print(f"\nBest model (fold {best_fold['fold']+1}) saved to {save_path}")

    # Also save normalization stats
    np.savez(cfg.model_dir / "norm_stats.npz", mean=mean, std=std)

    return fold_results


def train_final_model(motor_data: dict, mean: np.ndarray, std: np.ndarray, cfg: Config):
    """Train on ALL motors (no validation split) for production deployment."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nTraining final model on all {len(motor_data)} motors...")

    all_ids = sorted(motor_data.keys())
    all_X = np.concatenate([motor_data[m][0] for m in all_ids], axis=0)
    all_y = np.concatenate([motor_data[m][1] for m in all_ids], axis=0)
    all_t = np.concatenate([motor_data[m][2] for m in all_ids], axis=0)

    train_ds = RULDataset(all_X, all_y, all_t, mean, std, augment=True)
    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True,
        num_workers=0, pin_memory=True,
    )

    n_motor_types = max(len(cfg.motor_type_map), 1)
    model = CNNBiLSTM(
        n_features=cfg.n_features,
        cnn_filters=cfg.cnn_filters,
        cnn_kernel=cfg.cnn_kernel,
        lstm_hidden=cfg.lstm_hidden,
        lstm_layers=cfg.lstm_layers,
        dropout=cfg.dropout,
        n_motor_types=n_motor_types,
        type_embed_dim=cfg.type_embed_dim,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    criterion = nn.HuberLoss(delta=0.1)

    for epoch in range(cfg.epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        scheduler.step()

        if (epoch + 1) % 10 == 0:
            lr_now = optimizer.param_groups[0]["lr"]
            print(f"  Epoch {epoch+1:3d}/{cfg.epochs} | loss={train_loss:.5f} | lr={lr_now:.1e}")

    cfg.model_dir.mkdir(parents=True, exist_ok=True)
    save_path = cfg.model_dir / "final_model.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "mean": mean,
            "std": std,
            "config": {
                "n_features": cfg.n_features,
                "cnn_filters": cfg.cnn_filters,
                "cnn_kernel": cfg.cnn_kernel,
                "lstm_hidden": cfg.lstm_hidden,
                "lstm_layers": cfg.lstm_layers,
                "dropout": cfg.dropout,
                "seq_len": cfg.seq_len,
                "agg_window_ms": cfg.agg_window_ms,
                "sampling_rate_hz": cfg.sampling_rate_hz,
                "n_motor_types": n_motor_types,
                "type_embed_dim": cfg.type_embed_dim,
                "motor_type_map": cfg.motor_type_map,
            },
        },
        save_path,
    )
    print(f"Final model saved to {save_path}")
