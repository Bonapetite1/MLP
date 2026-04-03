"""
Preprocessing pipeline:
  1. Load raw motor CSVs (torque, temperature, motor_type at 1 kHz)
  2. Aggregate into 1-second statistical features
  3. Assign piece-wise linear RUL labels
  4. Create sliding-window samples
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import kurtosis
from tqdm import tqdm

from config import Config


def load_raw_motor(csv_path: Path) -> tuple:
    """
    Load a single motor CSV.
    Expected columns: torque, temperature, motor_type
    Returns (raw_array, motor_type_str).
    """
    df = pd.read_csv(csv_path)
    cols = [c.lower().strip() for c in df.columns]
    df.columns = cols
    torque_col = [c for c in cols if "torque" in c][0]
    temp_col = [c for c in cols if "temp" in c][0]

    # Extract motor_type — constant for the whole file
    type_col = [c for c in cols if "type" in c or "motor_type" in c]
    if type_col:
        motor_type = str(df[type_col[0]].iloc[0]).strip()
    else:
        motor_type = "unknown"

    raw = df[[torque_col, temp_col]].values.astype(np.float32)
    return raw, motor_type


def compute_rms(x: np.ndarray) -> float:
    return np.sqrt(np.mean(x ** 2))


def aggregate_features(raw: np.ndarray, window: int) -> np.ndarray:
    """
    Aggregate raw 2-channel data into statistical features per window.

    Input:  raw shape (N, 2) — [torque, temperature]
    Output: features shape (N // window, 12)

    Per channel (6 each):
      mean, std, max, min, rms, kurtosis   (torque)
      mean, std, max, min, rms, delta       (temperature — rate of change)
    """
    n = len(raw)
    n_windows = n // window
    raw_trimmed = raw[: n_windows * window].reshape(n_windows, window, 2)

    torque = raw_trimmed[:, :, 0]  # (n_windows, window)
    temp = raw_trimmed[:, :, 1]

    features = np.column_stack([
        torque.mean(axis=1),
        torque.std(axis=1),
        torque.max(axis=1),
        torque.min(axis=1),
        np.sqrt((torque ** 2).mean(axis=1)),          # RMS
        kurtosis(torque, axis=1, fisher=True),         # excess kurtosis

        temp.mean(axis=1),
        temp.std(axis=1),
        temp.max(axis=1),
        temp.min(axis=1),
        np.sqrt((temp ** 2).mean(axis=1)),             # RMS
        temp[:, -1] - temp[:, 0],                      # delta (rate of change)
    ]).astype(np.float32)

    return features  # (n_windows, 12)


def assign_rul_labels(n_steps: int, cap_frac: float) -> np.ndarray:
    """
    Piece-wise linear RUL label.

    The last step has RUL = 0 (failure). Working backwards:
      - In the final `cap_frac` fraction of total life → linear 0..1
      - Before that → clamped at 1.0

    Returns array of shape (n_steps,) in [0, 1].
    """
    rul = np.zeros(n_steps, dtype=np.float32)
    cap_steps = max(int(n_steps * cap_frac), 1)

    # Last cap_steps: linearly from 0 (failure) to 1 (boundary)
    rul[-cap_steps:] = np.linspace(1.0, 0.0, cap_steps, dtype=np.float32)
    # Everything before: clamped at 1.0
    rul[:-cap_steps] = 1.0

    return rul


def create_sliding_windows(
    features: np.ndarray,
    labels: np.ndarray,
    seq_len: int,
    stride: int,
) -> tuple:
    """
    Create overlapping windows from feature time series.

    Returns:
        X: (n_samples, seq_len, n_features)
        y: (n_samples,) — label is the RUL at the END of each window
    """
    n_steps = len(features)
    X_list = []
    y_list = []

    for start in range(0, n_steps - seq_len + 1, stride):
        end = start + seq_len
        X_list.append(features[start:end])
        y_list.append(labels[end - 1])  # label at window's last step

    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.float32)


def preprocess_motor(
    csv_path: Path, cfg: Config
) -> tuple:
    """Full pipeline for one motor: raw → features → windows + type index."""
    raw, motor_type = load_raw_motor(csv_path)
    features = aggregate_features(raw, cfg.agg_window_samples)
    labels = assign_rul_labels(len(features), cfg.rul_cap_frac)
    X, y = create_sliding_windows(features, labels, cfg.seq_len, cfg.stride)

    # Map motor_type string → integer index
    if motor_type not in cfg.motor_type_map:
        cfg.motor_type_map[motor_type] = len(cfg.motor_type_map)
    type_idx = cfg.motor_type_map[motor_type]

    # Repeat for every window sample
    t = np.full(len(y), type_idx, dtype=np.int64)

    return X, y, t, motor_type


def preprocess_all(cfg: Config) -> dict:
    """
    Process all motors. Returns dict keyed by motor filename stem:
        { "motor_01": (X, y, type_indices), ... }

    Also populates cfg.motor_type_map and saves it to disk.
    """
    cfg.processed_dir.mkdir(parents=True, exist_ok=True)
    csv_files = sorted(cfg.raw_data_dir.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in {cfg.raw_data_dir}. "
            "Place one CSV per motor with columns: torque, temperature, motor_type"
        )

    motor_data = {}
    for csv_path in tqdm(csv_files, desc="Preprocessing motors"):
        motor_id = csv_path.stem
        X, y, t, motor_type = preprocess_motor(csv_path, cfg)
        motor_data[motor_id] = (X, y, t)

        # Cache to disk
        np.savez_compressed(
            cfg.processed_dir / f"{motor_id}.npz", X=X, y=y, t=t
        )

    # Save motor_type_map
    with open(cfg.processed_dir / "motor_type_map.json", "w") as f:
        json.dump(cfg.motor_type_map, f, indent=2)

    print(f"Preprocessed {len(motor_data)} motors.")
    print(f"Motor types found: {cfg.motor_type_map}")
    for mid, (X, y, t) in motor_data.items():
        type_name = [k for k, v in cfg.motor_type_map.items() if v == t[0]][0]
        print(f"  {mid}: {X.shape[0]} windows, type={type_name}")

    return motor_data


def load_processed(cfg: Config) -> dict:
    """Load cached preprocessed data and motor_type_map."""
    motor_data = {}
    for npz_path in sorted(cfg.processed_dir.glob("*.npz")):
        data = np.load(npz_path)
        motor_data[npz_path.stem] = (data["X"], data["y"], data["t"])

    # Load motor_type_map
    map_path = cfg.processed_dir / "motor_type_map.json"
    if map_path.exists():
        with open(map_path) as f:
            cfg.motor_type_map = json.load(f)

    return motor_data


def compute_global_stats(motor_data: dict) -> tuple:
    """Compute global mean/std across all motors for normalization."""
    all_X = np.concatenate([X for X, _, _ in motor_data.values()], axis=0)
    # all_X shape: (total_windows, seq_len, n_features)
    # Compute stats over windows and time steps
    flat = all_X.reshape(-1, all_X.shape[-1])
    mean = flat.mean(axis=0).astype(np.float32)
    std = flat.std(axis=0).astype(np.float32)
    std[std < 1e-8] = 1.0  # prevent division by zero
    return mean, std
