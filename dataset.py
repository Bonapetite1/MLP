"""PyTorch Dataset for RUL sliding-window samples with motor type."""

import numpy as np
import torch
from torch.utils.data import Dataset


class RULDataset(Dataset):
    """
    Dataset that holds (X, y, motor_type) arrays, optionally z-score normalizes X.

    Parameters
    ----------
    X : np.ndarray, shape (N, seq_len, n_features)
    y : np.ndarray, shape (N,)
    t : np.ndarray, shape (N,) int64 — motor type indices
    mean : np.ndarray or None — per-feature mean for normalization
    std  : np.ndarray or None — per-feature std  for normalization
    """

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        t: np.ndarray,
        mean: np.ndarray = None,
        std: np.ndarray = None,
        augment: bool = False,
        noise_std: float = 0.01,
    ):
        if mean is not None and std is not None:
            X = (X - mean) / std

        self.X = torch.from_numpy(X)                     # (N, seq_len, n_features)
        self.y = torch.from_numpy(y)                      # (N,)
        self.t = torch.from_numpy(t.astype(np.int64))     # (N,)
        self.augment = augment
        self.noise_std = noise_std

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x = self.X[idx]   # (seq_len, n_features)
        y = self.y[idx]    # scalar
        t = self.t[idx]    # scalar int

        if self.augment:
            noise = torch.randn_like(x) * self.noise_std
            x = x + noise

        return x, y, t


def build_datasets_for_fold(
    motor_data: dict,
    train_ids: list,
    val_ids: list,
    mean: np.ndarray,
    std: np.ndarray,
    augment_train: bool = True,
) -> tuple:
    """
    Build train and val datasets from motor_data dict for one CV fold.

    Parameters
    ----------
    motor_data : { motor_id: (X, y, t) }
    train_ids, val_ids : lists of motor_id strings
    mean, std : global normalization stats

    Returns
    -------
    (train_dataset, val_dataset)
    """
    train_X = np.concatenate([motor_data[m][0] for m in train_ids], axis=0)
    train_y = np.concatenate([motor_data[m][1] for m in train_ids], axis=0)
    train_t = np.concatenate([motor_data[m][2] for m in train_ids], axis=0)
    val_X = np.concatenate([motor_data[m][0] for m in val_ids], axis=0)
    val_y = np.concatenate([motor_data[m][1] for m in val_ids], axis=0)
    val_t = np.concatenate([motor_data[m][2] for m in val_ids], axis=0)

    train_ds = RULDataset(train_X, train_y, train_t, mean, std, augment=augment_train)
    val_ds = RULDataset(val_X, val_y, val_t, mean, std, augment=False)

    return train_ds, val_ds
