from pathlib import Path
import json

from src.utils.config import load_yaml
from src.utils.io import ensure_dir, save_json
from src.data.uci_har import load_uci_har_full, build_subject_client_map
from src.data.partitioning import natural_subject_split, build_client_splits


def main():
    dataset_cfg = load_yaml("configs/datasets/uci_har.yaml")
    root = dataset_cfg["root"]
    processed_root = Path(dataset_cfg["processed_root"])
    splits_root = Path(dataset_cfg["splits_root"])

    ensure_dir(processed_root)
    ensure_dir(splits_root)

    X_all, y_all, subjects = load_uci_har_full(root)
    client_map = build_subject_client_map(subjects)
    client_map = natural_subject_split(client_map)
    client_splits = build_client_splits(client_map, test_ratio=0.2, seed=1)

    summary = {
        "num_samples": int(len(y_all)),
        "num_clients": int(len(client_map)),
        "num_classes": int(len(set(y_all.tolist()))),
        "input_shape": [int(X_all.shape[1]), int(X_all.shape[2])],
        "clients": {
            str(cid): {
                "num_total": int(len(client_map[cid])),
                "num_train": int(len(client_splits[cid]["train"])),
                "num_test": int(len(client_splits[cid]["test"])),
            }
            for cid in client_map
        }
    }

    save_json(summary, processed_root / "dataset_summary.json")
    print("UCI HAR prepared successfully.")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()