from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class SyntheticGaussianDataset(Dataset):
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


def load_synthetic_gaussian_full(dataset_cfg: dict):
    """
    Controlled synthetic binary benchmark.

    Generates two Gaussian classes with moderate overlap.
    The non-IID structure is imposed later by the existing Dirichlet partitioner.
    """

    seed = int(dataset_cfg.get("seed", 42))
    n_samples = int(dataset_cfg.get("n_samples", 12000))
    n_features = int(dataset_cfg.get("n_features", 16))
    class_sep = float(dataset_cfg.get("class_sep", 1.25))
    noise_std = float(dataset_cfg.get("noise_std", 1.0))
    imbalance_ratio = float(dataset_cfg.get("imbalance_ratio", 0.5))

    rng = np.random.default_rng(seed)

    n_class1 = int(n_samples * imbalance_ratio)
    n_class0 = n_samples - n_class1

    mean0 = np.zeros(n_features, dtype=np.float32)
    mean1 = np.zeros(n_features, dtype=np.float32)

    # Separation only on a subset of informative dimensions
    informative = max(2, n_features // 4)
    mean0[:informative] = -class_sep / 2.0
    mean1[:informative] = class_sep / 2.0

    x0 = rng.normal(loc=mean0, scale=noise_std, size=(n_class0, n_features)).astype(np.float32)
    x1 = rng.normal(loc=mean1, scale=noise_std, size=(n_class1, n_features)).astype(np.float32)

    y0 = np.zeros(n_class0, dtype=np.int64)
    y1 = np.ones(n_class1, dtype=np.int64)

    X = np.concatenate([x0, x1], axis=0)
    y = np.concatenate([y0, y1], axis=0)

    perm = rng.permutation(len(y))
    X = X[perm]
    y = y[perm]

    # Standardize globally
    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True)
    std[std < 1e-8] = 1.0
    X = (X - mean) / std

    # CNN1D-compatible: [N, C, T]
    X = X[:, None, :].astype(np.float32)

    # Compatibility placeholder
    subjects = np.arange(len(y), dtype=np.int64)

    return X, y, subjects