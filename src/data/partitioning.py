import numpy as np


def natural_subject_split(subject_client_map: dict):
    """
    For UCI HAR, 1 subject = 1 client
    """
    return subject_client_map


def train_test_split_within_client(indices, test_ratio=0.2, seed=1):
    rng = np.random.default_rng(seed)
    indices = np.array(indices)
    shuffled = rng.permutation(indices)

    n_test = max(1, int(len(indices) * test_ratio))
    test_idx = shuffled[:n_test]
    train_idx = shuffled[n_test:]

    # safety
    if len(train_idx) == 0:
        train_idx = test_idx[:1]
        test_idx = test_idx[1:]

    return train_idx, test_idx


def build_client_splits(client_map: dict, test_ratio=0.2, seed=1):
    """
    Returns:
        dict client_id -> {"train": np.ndarray, "test": np.ndarray}
    """
    splits = {}
    for i, (client_id, indices) in enumerate(client_map.items()):
        tr, te = train_test_split_within_client(indices, test_ratio=test_ratio, seed=seed + i)
        splits[client_id] = {"train": tr, "test": te}
    return splits