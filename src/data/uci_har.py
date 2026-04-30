from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class UCIHARDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        """
        X shape: [N, C, T]
        y shape: [N]
        """
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def _load_signals(split_root: Path, split_name: str):
    """
    split_name in {'train', 'test'}
    returns X with shape [N, 9, 128]
    """
    signals_dir = split_root / split_name / "Inertial Signals"

    signal_files = [
        "body_acc_x_{}.txt",
        "body_acc_y_{}.txt",
        "body_acc_z_{}.txt",
        "body_gyro_x_{}.txt",
        "body_gyro_y_{}.txt",
        "body_gyro_z_{}.txt",
        "total_acc_x_{}.txt",
        "total_acc_y_{}.txt",
        "total_acc_z_{}.txt",
    ]

    channels = []
    for pattern in signal_files:
        file_path = signals_dir / pattern.format(split_name)
        data = np.loadtxt(file_path)  # [N, 128]
        channels.append(data)

    # stack -> [9, N, 128] -> transpose -> [N, 9, 128]
    X = np.stack(channels, axis=0).transpose(1, 0, 2)
    return X


def _load_labels(split_root: Path, split_name: str):
    y_path = split_root / split_name / f"y_{split_name}.txt"
    y = np.loadtxt(y_path).astype(int) - 1  # 0-based labels
    return y


def _load_subjects(split_root: Path, split_name: str):
    s_path = split_root / split_name / f"subject_{split_name}.txt"
    subjects = np.loadtxt(s_path).astype(int)
    return subjects


def load_uci_har_full(root: str):
    root = Path(root)

    X_train = _load_signals(root, "train")
    y_train = _load_labels(root, "train")
    s_train = _load_subjects(root, "train")

    X_test = _load_signals(root, "test")
    y_test = _load_labels(root, "test")
    s_test = _load_subjects(root, "test")

    X_all = np.concatenate([X_train, X_test], axis=0)
    y_all = np.concatenate([y_train, y_test], axis=0)
    s_all = np.concatenate([s_train, s_test], axis=0)

    return X_all, y_all, s_all


def build_subject_client_map(subjects: np.ndarray):
    """
    Returns dict: subject_id -> np.ndarray(indices)
    """
    client_map = {}
    for sid in np.unique(subjects):
        client_map[int(sid)] = np.where(subjects == sid)[0]
    return client_map