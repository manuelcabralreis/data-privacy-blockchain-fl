from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class TONIoTDataset(Dataset):
    """
    X shape: [N, C, T]
    y shape: [N]
    """

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def load_toniot_full(dataset_cfg: dict):
    """
    Loads TON_IoT Modbus as a binary classification dataset.

    Expected output:
        X_all: [N, 1, F]
        y_all: [N]
        subjects: synthetic client ids, [N]
    """

    csv_path = Path(dataset_cfg.get(
        "csv_path",
        "data/raw/TON_IoT/Train_Test_datasets/Train_Test_IoT_dataset/Train_Test_IoT_Modbus.csv"
    ))

    if not csv_path.exists():
        raise FileNotFoundError(f"TON_IoT CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)

    label_col = dataset_cfg.get("label_col", "label")

    drop_cols = set(dataset_cfg.get("drop_cols", ["date", "time", "type"]))
    drop_cols.add(label_col)

    feature_cols = [c for c in df.columns if c not in drop_cols]

    if label_col not in df.columns:
        raise ValueError(f"Label column '{label_col}' not found in {csv_path}")

    if not feature_cols:
        raise ValueError("No feature columns found for TON_IoT.")

    X = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(df[label_col], errors="coerce")

    valid = X.notna().all(axis=1) & y.notna()
    X = X.loc[valid].to_numpy(dtype=np.float32)
    y = y.loc[valid].to_numpy(dtype=np.int64)

    y = (y > 0).astype(np.int64)

    # Optional balanced cap per class
    max_per_class = dataset_cfg.get("max_per_class", None)
    seed = int(dataset_cfg.get("seed", 42))

    if max_per_class is not None:
        rng = np.random.default_rng(seed)
        selected = []

        for cls in np.unique(y):
            idx = np.where(y == cls)[0]
            rng.shuffle(idx)
            selected.append(idx[: int(max_per_class)])

        selected = np.concatenate(selected)
        rng.shuffle(selected)

        X = X[selected]
        y = y[selected]

    # Standardization
    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True)
    std[std < 1e-8] = 1.0
    X = (X - mean) / std

    # CNN1D-compatible shape: [N, C, T]
    # Here: C=1, T=number of numerical Modbus features
    X = X[:, None, :].astype(np.float32)

    # Synthetic subjects: one subject id per sample.
    # This is only needed to keep compatibility with the existing interface.
    subjects = np.arange(len(y), dtype=np.int64)

    return X, y, subjects