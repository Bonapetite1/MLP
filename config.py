from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


@dataclass
class Config:
    # ── Paths ──────────────────────────────────────────────────────
    raw_data_dir: Path = Path("data/raw")        # one CSV per motor
    processed_dir: Path = Path("data/processed") # cached feature arrays
    model_dir: Path = Path("models")

    # ── Raw data format ────────────────────────────────────────────
    #   Each motor CSV expected columns: torque, temperature
    #   Sampled at 1 kHz (1 ms between rows)
    sampling_rate_hz: int = 1000

    # ── Feature extraction ────────────────────────────────────────
    agg_window_ms: int = 1000          # aggregate 1 second of raw data
    agg_window_samples: int = 1000     # sampling_rate_hz * agg_window_ms/1000

    # ── Sliding window for model input ────────────────────────────
    seq_len: int = 60                  # 60 aggregated steps = 60 seconds
    stride: int = 10                   # stride in aggregated steps

    # ── RUL labelling ─────────────────────────────────────────────
    #   Piece-wise linear: RUL stays at 1.0 until (1 - rul_cap_frac)
    #   fraction of total life, then decays linearly to 0.0 at failure.
    rul_cap_frac: float = 0.3         # only last 30% of life decays

    # ── Model ─────────────────────────────────────────────────────
    n_features: int = 12              # features per aggregated step
    cnn_filters: List[int] = field(default_factory=lambda: [32, 64])
    cnn_kernel: int = 5
    lstm_hidden: int = 64
    lstm_layers: int = 1
    dropout: float = 0.3

    # ── Motor types ───────────────────────────────────────────────
    #   Maps motor_type string → integer index.  Built automatically
    #   during preprocessing if not provided.  The embedding layer
    #   uses len(motor_type_map) as num_embeddings.
    motor_type_map: Dict[str, int] = field(default_factory=dict)
    type_embed_dim: int = 8           # dimension of motor-type embedding

    # ── Training ──────────────────────────────────────────────────
    n_folds: int = 5                  # leave-K-motors-out CV
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 80
    patience: int = 10                # early stopping patience
    seed: int = 42

    def __post_init__(self):
        self.agg_window_samples = int(
            self.sampling_rate_hz * self.agg_window_ms / 1000
        )
        self.raw_data_dir = Path(self.raw_data_dir)
        self.processed_dir = Path(self.processed_dir)
        self.model_dir = Path(self.model_dir)
