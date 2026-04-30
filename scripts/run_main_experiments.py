from pathlib import Path
import argparse
from datetime import datetime

import numpy as np
from torch.utils.data import ConcatDataset

from src.utils.config import load_experiment_config
from src.utils.seed import set_seed
from src.utils.io import ensure_dir, save_json, save_csv

from src.data.synthetic_gaussian import load_synthetic_gaussian_full, SyntheticGaussianDataset

from src.data.uci_har import load_uci_har_full, build_subject_client_map, UCIHARDataset
from src.data.toniot import load_toniot_full, TONIoTDataset
from src.data.partitioning import natural_subject_split, build_client_splits
from src.models.cnn1d import CNN1D
from src.fl.client import FLClient
from src.fl.server import FLServer
from src.trust.trust_engine import TrustEngine

from src.fl.energy import (
    initialize_client_energy,
    get_energy_eligible_clients,
    consume_energy_for_selected_clients,
    get_energy_summary,
)
from src.utils.energy_logging import save_energy_history


TRUST_BASED_METHODS = {
    "trust_aware",
    "hybrid_trust_trimmed_mean",
}


def build_model_fn(dataset_cfg):
    def model_fn():
        return CNN1D(
            input_channels=dataset_cfg["input_channels"],
            num_classes=dataset_cfg["num_classes"],
        )

    return model_fn


def subset_dataset(X_all, y_all, indices, dataset_class):
    return dataset_class(X_all[indices], y_all[indices])
    
def make_iid_client_map(num_samples, num_clients, seed):
    rng = np.random.default_rng(seed)
    indices = np.arange(num_samples)
    rng.shuffle(indices)

    splits = np.array_split(indices, num_clients)

    return {
        client_id + 1: split.astype(np.int64)
        for client_id, split in enumerate(splits)
    }


def make_dirichlet_client_map(y_all, num_clients, alpha, seed, min_size=10):
    rng = np.random.default_rng(seed)
    y_all = np.asarray(y_all)
    classes = np.unique(y_all)

    while True:
        client_indices = [[] for _ in range(num_clients)]

        for c in classes:
            class_indices = np.where(y_all == c)[0]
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

    client_map = {}

    for client_id, idx in enumerate(client_indices, start=1):
        idx = np.asarray(idx, dtype=np.int64)
        rng.shuffle(idx)
        client_map[client_id] = idx

    return client_map


def build_client_map_from_config(X_all, y_all, subjects, config):
    dataset_cfg = config.get("dataset_cfg", {})
    partition_cfg = dataset_cfg.get("partition", {})

    mode = partition_cfg.get("mode", "natural_subject")
    seed = config.get("seed", 42)

    if mode == "natural_subject":
        client_map = build_subject_client_map(subjects)
        client_map = natural_subject_split(client_map)
        return client_map

    num_clients = int(partition_cfg.get("num_clients", 30))

    if mode == "iid":
        return make_iid_client_map(
            num_samples=len(y_all),
            num_clients=num_clients,
            seed=seed,
        )

    if mode == "dirichlet":
        alpha = float(partition_cfg.get("alpha", 1.0))
        min_size = int(partition_cfg.get("min_size", 10))
        return make_dirichlet_client_map(
            y_all=y_all,
            num_clients=num_clients,
            alpha=alpha,
            seed=seed,
            min_size=min_size,
        )

    raise ValueError(f"Unknown partition mode: {mode}")


def assign_malicious_clients(clients, config):
    attack_cfg = config.get("attacks", {})
    if not attack_cfg.get("enabled", False):
        return []

    malicious_ratio = attack_cfg.get("malicious_ratio", 0.0)
    n_clients = len(clients)
    n_malicious = int(round(malicious_ratio * n_clients))

    rng = np.random.default_rng(config["seed"] + 999)
    malicious_indices = rng.choice(n_clients, size=n_malicious, replace=False)

    malicious_ids = []

    for idx, client in enumerate(clients):
        is_malicious = idx in malicious_indices
        client.set_malicious(is_malicious)
        if is_malicious:
            malicious_ids.append(client.client_id)

    return malicious_ids


def select_clients_energy_aware(clients, round_idx, config, client_energy):
    client_fraction = config["federated"]["client_fraction"]
    min_clients = config["federated"]["min_clients"]

    n_total = len(clients)
    n_select = max(min_clients, int(np.ceil(client_fraction * n_total)))
    n_select = min(n_select, n_total)

    rng = np.random.default_rng(config["seed"] + round_idx)
    shuffled_indices = rng.permutation(n_total).tolist()

    candidate_ids = [clients[i].client_id for i in shuffled_indices]

    eligible_ids = get_energy_eligible_clients(
        candidate_client_ids=candidate_ids,
        client_energy=client_energy,
        config=config,
    )

    selected_ids = eligible_ids[:n_select]

    selected_clients = [
        client for client in clients
        if client.client_id in selected_ids
    ]

    return selected_clients


def get_partition_info(config):
    dataset_cfg = config.get("dataset_cfg", {})
    partition_cfg = dataset_cfg.get("partition", {})

    mode = partition_cfg.get("mode", "natural_subject")
    alpha = partition_cfg.get("alpha", None)

    if mode == "dirichlet":
        return f"dirichlet_alpha{alpha}"

    return mode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    config = load_experiment_config(args.config)
    set_seed(config["seed"])

    dataset_cfg = config["dataset_cfg"]

    dataset_overrides = config.get("dataset_overrides", {})
    if dataset_overrides:
        for key, value in dataset_overrides.items():
            if isinstance(value, dict) and isinstance(dataset_cfg.get(key), dict):
                dataset_cfg[key].update(value)
            else:
                dataset_cfg[key] = value

    root = dataset_cfg["root"]

    method_name = config["method"]["name"]
    method = method_name.lower()

    attack_cfg = config.get("attacks", {})
    partition_info = get_partition_info(config)

    attack_suffix = "clean"
    if attack_cfg.get("enabled", False):
        attack_suffix = (
            f"{attack_cfg.get('type', 'attack')}_"
            f"mr{attack_cfg.get('malicious_ratio', 0.0)}"
        )

    run_id = (
        f"{config['experiment_name']}_"
        f"{partition_info}_"
        f"{method_name}_"
        f"{attack_suffix}_"
        f"{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )

    run_dir = Path("results/logs") / run_id
    ensure_dir(run_dir)
    save_json(config, run_dir / "run_config.json")

    dataset_name = dataset_cfg.get("name", "uci_har")

    if dataset_name == "uci_har":
        X_all, y_all, subjects = load_uci_har_full(root)
        dataset_class = UCIHARDataset
    elif dataset_name == "synthetic_gaussian":
        dataset_cfg["seed"] = config["seed"]
        X_all, y_all, subjects = load_synthetic_gaussian_full(dataset_cfg)
        dataset_class = SyntheticGaussianDataset    
    else:
        raise ValueError(f"Unknown dataset name: {dataset_name}")

    client_map = build_client_map_from_config(
        X_all=X_all,
        y_all=y_all,
        subjects=subjects,
        config=config,
    )

    client_splits = build_client_splits(
        client_map,
        test_ratio=0.2,
        seed=config["seed"],
    )

    model_fn = build_model_fn(dataset_cfg)

    clients = []
    client_test_datasets = []

    for client_id, split in client_splits.items():
        train_dataset = subset_dataset(X_all, y_all, split["train"], dataset_class)
        test_dataset = subset_dataset(X_all, y_all, split["test"], dataset_class)
        
        client = FLClient(
            client_id=client_id,
            model_fn=model_fn,
            train_dataset=train_dataset,
            test_dataset=test_dataset,
            config=config,
            device=config["device"],
        )

        clients.append(client)
        client_test_datasets.append(test_dataset)

    clients = sorted(clients, key=lambda c: c.client_id)

    malicious_ids = assign_malicious_clients(clients, config)

    global_test_dataset = ConcatDataset(client_test_datasets)

    trust_engine = None
    if method in TRUST_BASED_METHODS:
        trust_engine = TrustEngine(
            client_ids=[client.client_id for client in clients],
            config=config,
        )

    server = FLServer(
        model_fn=model_fn,
        global_test_dataset=global_test_dataset,
        config=config,
        device=config["device"],
        trust_engine=trust_engine,
    )

    client_energy = initialize_client_energy(
        num_clients=len(clients),
        config=config,
    )

    round_logs = []
    trust_logs = []
    energy_history = []

    rounds = config["training"]["rounds"]

    for round_idx in range(rounds):
        selected_clients = select_clients_energy_aware(
            clients=clients,
            round_idx=round_idx,
            config=config,
            client_energy=client_energy,
        )

        selected_client_ids = [client.client_id for client in selected_clients]

        consume_energy_for_selected_clients(
            selected_client_ids=selected_client_ids,
            client_energy=client_energy,
            config=config,
        )

        client_payloads = []
        local_losses = []
        malicious_selected = 0
        updates_for_trust = {}

        for client in selected_clients:
            client.set_global_weights(server.global_state)
            client_state, num_samples, local_metrics = client.local_train()

            payload = {
                "client_id": client.client_id,
                "state": client_state,
                "num_samples": num_samples,
                "is_malicious": local_metrics.get("is_malicious", False),
            }

            client_payloads.append(payload)
            local_losses.append(local_metrics["local_loss"])
            updates_for_trust[client.client_id] = local_metrics["submitted_update"]

            if local_metrics.get("is_malicious", False):
                malicious_selected += 1

        if len(client_payloads) == 0:
            raise RuntimeError(
                "No clients selected. Energy constraints may be too strict."
            )

        consistency_scores = {}

        if (
            method in TRUST_BASED_METHODS
            and trust_engine is not None
            and len(updates_for_trust) > 0
        ):
            trust_before = trust_engine.get_all_trust()
            consistency_scores = trust_engine.compute_consistency_scores(updates_for_trust)
            trust_engine.update_trust(consistency_scores)
            trust_after = trust_engine.get_all_trust()

            for client in selected_clients:
                cid = client.client_id
                trust_logs.append({
                    "round": round_idx + 1,
                    "client_id": cid,
                    "selected": True,
                    "is_malicious": client.is_malicious,
                    "trust_before": trust_before.get(cid),
                    "consistency_score": consistency_scores.get(cid),
                    "trust_after": trust_after.get(cid),
                })

        server.aggregate(client_payloads)
        eval_metrics = server.evaluate_global()

        avg_trust_selected = None
        avg_consistency_selected = None

        if method in TRUST_BASED_METHODS and trust_engine is not None:
            all_trust = trust_engine.get_all_trust()

            if selected_client_ids:
                avg_trust_selected = (
                    sum(all_trust[cid] for cid in selected_client_ids)
                    / len(selected_client_ids)
                )

            if consistency_scores:
                valid_scores = [
                    consistency_scores[cid]
                    for cid in selected_client_ids
                    if cid in consistency_scores
                ]
                if valid_scores:
                    avg_consistency_selected = sum(valid_scores) / len(valid_scores)

        energy_summary = get_energy_summary(client_energy)

        round_log = {
            "round": round_idx + 1,
            "selected_clients": len(selected_clients),
            "malicious_selected": malicious_selected,
            "avg_local_loss": sum(local_losses) / max(len(local_losses), 1),
            "global_loss": eval_metrics["global_loss"],
            "global_accuracy": eval_metrics["global_accuracy"],
            "global_macro_f1": eval_metrics["global_macro_f1"],
            "global_balanced_accuracy": eval_metrics["global_balanced_accuracy"],
            "avg_trust_selected": avg_trust_selected,
            "avg_consistency_selected": avg_consistency_selected,
            "avg_energy": energy_summary["avg_energy"],
            "min_energy": energy_summary["min_energy"],
            "max_energy": energy_summary["max_energy"],
            "num_depleted_clients": energy_summary["num_depleted_clients"],
        }

        round_logs.append(round_log)

        energy_history.append({
            "round": round_idx + 1,
            "selected_client_ids": selected_client_ids,
            "avg_energy": energy_summary["avg_energy"],
            "min_energy": energy_summary["min_energy"],
            "max_energy": energy_summary["max_energy"],
            "num_depleted_clients": energy_summary["num_depleted_clients"],
            "client_energy": {
                str(k): v for k, v in client_energy.items()
            },
        })

        print(
            f"Round {round_idx + 1}/{rounds} | "
            f"acc={eval_metrics['global_accuracy']:.4f} | "
            f"f1={eval_metrics['global_macro_f1']:.4f} | "
            f"selected={len(selected_clients)} | "
            f"depleted={energy_summary['num_depleted_clients']}"
        )

    save_csv(round_logs, run_dir / "round_metrics.csv")

    if trust_logs:
        save_csv(trust_logs, run_dir / "trust_metrics.csv")

    save_energy_history(run_dir, energy_history)

    final = round_logs[-1]
    final_energy_summary = get_energy_summary(client_energy)

    partition_cfg = dataset_cfg.get("partition", {})

    final_summary = {
        "run_id": run_id,
        "method": method_name,
        "partition_mode": partition_cfg.get("mode", "natural_subject"),
        "partition_alpha": partition_cfg.get("alpha", None),
        "attack_enabled": attack_cfg.get("enabled", False),
        "attack_type": attack_cfg.get("type", "none"),
        "malicious_ratio": attack_cfg.get("malicious_ratio", 0.0),
        "malicious_client_ids": malicious_ids,
        "final_round": final["round"],
        "final_global_accuracy": final["global_accuracy"],
        "final_global_macro_f1": final["global_macro_f1"],
        "final_global_balanced_accuracy": final["global_balanced_accuracy"],
        "final_global_loss": final["global_loss"],
        "final_avg_trust_selected": final.get("avg_trust_selected"),
        "final_avg_consistency_selected": final.get("avg_consistency_selected"),
        "num_clients": len(clients),
        "num_rounds": len(round_logs),
        "energy_enabled": config.get("energy", {}).get("enabled", False),
        "final_avg_energy": final_energy_summary["avg_energy"],
        "final_min_energy": final_energy_summary["min_energy"],
        "final_max_energy": final_energy_summary["max_energy"],
        "final_num_depleted_clients": final_energy_summary["num_depleted_clients"],
    }

    save_json(final_summary, run_dir / "final_summary.json")

    print(f"Run completed: {run_id}")
    print(final_summary)


if __name__ == "__main__":
    main()