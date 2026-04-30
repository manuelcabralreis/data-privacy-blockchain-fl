from pathlib import Path
import json
import shutil
import numpy as np


SOURCE_DIR = Path("data/processed/uci_har")
OUTPUT_ROOT = Path("data/processed")

SCENARIOS = {
    "iid": {
        "output": "uci_har_iid",
        "alpha": None,
    },
    "noniid_mild": {
        "output": "uci_har_noniid_mild",
        "alpha": 10.0,
    },
    "noniid_moderate": {
        "output": "uci_har_noniid_moderate",
        "alpha": 1.0,
    },
    "noniid_severe": {
        "output": "uci_har_noniid_severe",
        "alpha": 0.2,
    },
}


def load_source():
    x_train = np.load(SOURCE_DIR / "x_train.npy")
    y_train = np.load(SOURCE_DIR / "y_train.npy")
    x_test = np.load(SOURCE_DIR / "x_test.npy")
    y_test = np.load(SOURCE_DIR / "y_test.npy")

    metadata_path = SOURCE_DIR / "metadata.json"
    if metadata_path.exists():
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
    else:
        metadata = {}

    return x_train, y_train, x_test, y_test, metadata


def make_iid_partition(y, num_clients, seed):
    rng = np.random.default_rng(seed)
    indices = np.arange(len(y))
    rng.shuffle(indices)
    return np.array_split(indices, num_clients)


def make_dirichlet_partition(y, num_clients, alpha, seed, min_size=5):
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    classes = np.unique(y)

    while True:
        client_indices = [[] for _ in range(num_clients)]

        for c in classes:
            class_indices = np.where(y == c)[0]
            rng.shuffle(class_indices)

            proportions = rng.dirichlet(alpha * np.ones(num_clients))
            proportions = proportions / proportions.sum()

            split_points = (np.cumsum(proportions)[:-1] * len(class_indices)).astype(int)
            splits = np.split(class_indices, split_points)

            for client_id, split in enumerate(splits):
                client_indices[client_id].extend(split.tolist())

        sizes = [len(idx) for idx in client_indices]
        if min(sizes) >= min_size:
            break

    for idx in client_indices:
        rng.shuffle(idx)

    return [np.asarray(idx, dtype=np.int64) for idx in client_indices]


def save_partitioned_dataset(
    output_dir,
    x_train,
    y_train,
    x_test,
    y_test,
    partitions,
    metadata,
    scenario,
    alpha,
    seed,
):
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    clients_dir = output_dir / "clients"
    clients_dir.mkdir(parents=True, exist_ok=True)

    # Keep global test set unchanged across scenarios.
    np.save(output_dir / "x_test.npy", x_test)
    np.save(output_dir / "y_test.npy", y_test)

    client_meta = {}

    for client_id, idx in enumerate(partitions, start=1):
        client_dir = clients_dir / str(client_id)
        client_dir.mkdir(parents=True, exist_ok=True)

        np.save(client_dir / "x_train.npy", x_train[idx])
        np.save(client_dir / "y_train.npy", y_train[idx])

        labels, counts = np.unique(y_train[idx], return_counts=True)
        label_distribution = {
            str(int(label)): int(count)
            for label, count in zip(labels, counts)
        }

        client_meta[str(client_id)] = {
            "num_train": int(len(idx)),
            "label_distribution": label_distribution,
        }

    out_meta = dict(metadata)
    out_meta.update({
        "scenario": scenario,
        "alpha": alpha,
        "seed": seed,
        "num_clients": len(partitions),
        "num_classes": int(len(np.unique(y_train))),
        "num_train": int(len(y_train)),
        "num_test": int(len(y_test)),
        "clients": client_meta,
    })

    with open(output_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(out_meta, f, indent=2)

    print(f"Saved {scenario}: {output_dir}")
    print(f"  clients: {len(partitions)}")
    print(f"  train samples: {len(y_train)}")
    print(f"  test samples: {len(y_test)}")


def main():
    if not SOURCE_DIR.exists():
        raise FileNotFoundError(
            f"Missing source dataset: {SOURCE_DIR}. "
            "Run scripts/prepare_uci_har.py first."
        )

    x_train, y_train, x_test, y_test, metadata = load_source()

    num_clients = int(metadata.get("num_clients", 30))
    seed = 42

    print("Source loaded:")
    print(f"  x_train: {x_train.shape}")
    print(f"  y_train: {y_train.shape}")
    print(f"  x_test:  {x_test.shape}")
    print(f"  y_test:  {y_test.shape}")
    print(f"  clients: {num_clients}")

    for scenario, cfg in SCENARIOS.items():
        output_dir = OUTPUT_ROOT / cfg["output"]
        alpha = cfg["alpha"]

        if alpha is None:
            partitions = make_iid_partition(y_train, num_clients, seed)
        else:
            partitions = make_dirichlet_partition(
                y_train=y_train,
                num_clients=num_clients,
                alpha=alpha,
                seed=seed,
            )

        save_partitioned_dataset(
            output_dir=output_dir,
            x_train=x_train,
            y_train=y_train,
            x_test=x_test,
            y_test=y_test,
            partitions=partitions,
            metadata=metadata,
            scenario=scenario,
            alpha=alpha,
            seed=seed,
        )

    print("\nNon-IID sweep datasets prepared successfully.")


if __name__ == "__main__":
    main()