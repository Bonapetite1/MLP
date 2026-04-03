"""
Inference: predict RUL for a live or new motor given its torque/temperature
time series collected so far.
"""

import numpy as np
import torch
from pathlib import Path

from config import Config
from model import CNNBiLSTM
from preprocess import load_raw_motor, aggregate_features


def load_model(model_path: Path, device: torch.device = None):
    """Load a saved model checkpoint and return (model, mean, std, saved_config)."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    saved_cfg = checkpoint["config"]

    model = CNNBiLSTM(
        n_features=saved_cfg["n_features"],
        cnn_filters=saved_cfg["cnn_filters"],
        cnn_kernel=saved_cfg["cnn_kernel"],
        lstm_hidden=saved_cfg["lstm_hidden"],
        lstm_layers=saved_cfg["lstm_layers"],
        dropout=saved_cfg["dropout"],
        n_motor_types=saved_cfg.get("n_motor_types", 1),
        type_embed_dim=saved_cfg.get("type_embed_dim", 8),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    mean = checkpoint["mean"]
    std = checkpoint["std"]

    return model, mean, std, saved_cfg


@torch.no_grad()
def predict_rul(
    model,
    raw_data: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    motor_type_idx: int = 0,
    agg_window: int = 1000,
    seq_len: int = 60,
    device: torch.device = None,
) -> dict:
    """
    Predict RUL from raw torque/temperature data.

    Parameters
    ----------
    model : trained CNNBiLSTM
    raw_data : shape (N, 2) — [torque, temperature] at 1 kHz
    mean, std : normalization statistics
    motor_type_idx : integer index for the motor type
    agg_window : aggregation window in samples
    seq_len : model's expected sequence length

    Returns
    -------
    dict with:
        current_rul:   predicted RUL [0, 1] at the latest available window
        rul_history:   array of RUL predictions over time (one per aggregated step)
        agg_features:  aggregated feature matrix
    """
    if device is None:
        device = next(model.parameters()).device

    features = aggregate_features(raw_data, agg_window)  # (T, 12)
    n_steps = len(features)

    if n_steps < seq_len:
        # Pad with first step if not enough data
        pad = np.tile(features[0:1], (seq_len - n_steps, 1))
        features_padded = np.vstack([pad, features])
    else:
        features_padded = features

    type_tensor = torch.tensor([motor_type_idx], dtype=torch.long, device=device)

    # Predict RUL at every possible position (stride=1 for full history)
    rul_history = []
    for i in range(seq_len, len(features_padded) + 1):
        window = features_padded[i - seq_len : i]            # (seq_len, 12)
        window_norm = (window - mean) / std
        x = torch.from_numpy(window_norm).unsqueeze(0).to(device)  # (1, seq_len, 12)
        pred = model(x, type_tensor).item()
        rul_history.append(pred)

    rul_history = np.array(rul_history, dtype=np.float32)

    return {
        "current_rul": float(rul_history[-1]),
        "rul_history": rul_history,
        "agg_features": features,
    }


def predict_from_csv(csv_path: str, model_path: str = "models/final_model.pt"):
    """Convenience function: load model + CSV → print RUL prediction."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, mean, std, saved_cfg = load_model(Path(model_path), device)

    raw, motor_type = load_raw_motor(Path(csv_path))

    # Look up motor type index from saved mapping
    type_map = saved_cfg.get("motor_type_map", {})
    if motor_type in type_map:
        type_idx = type_map[motor_type]
    else:
        print(f"  WARNING: motor_type '{motor_type}' not seen during training. "
              f"Known types: {list(type_map.keys())}. Using index 0.")
        type_idx = 0

    result = predict_rul(
        model, raw, mean, std,
        motor_type_idx=type_idx,
        agg_window=saved_cfg["agg_window_ms"],
        seq_len=saved_cfg["seq_len"],
        device=device,
    )

    pct = result["current_rul"] * 100
    print(f"Motor type: {motor_type}")
    print(f"Predicted Remaining Useful Life: {pct:.1f}%")
    print(f"  (based on {len(raw):,} raw samples → "
          f"{len(result['agg_features'])} aggregated steps)")

    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Predict RUL for a motor")
    parser.add_argument("csv", help="Path to motor CSV (columns: torque, temperature)")
    parser.add_argument("--model", default="models/final_model.pt", help="Model checkpoint")
    args = parser.parse_args()

    predict_from_csv(args.csv, args.model)
