from pathlib import Path
import subprocess
import sys
import yaml


SEEDS = [42, 123, 999]

METHODS = [
    "fedavg",
    "trimmed_mean",
    "trust_aware",
]

PARTITIONS = [
    {
        "name": "iid",
        "mode": "iid",
        "alpha": None,
    },
    {
        "name": "natural_subject",
        "mode": "natural_subject",
        "alpha": None,
    },
    {
        "name": "dirichlet_alpha1",
        "mode": "dirichlet",
        "alpha": 1.0,
    },
    {
        "name": "dirichlet_alpha02",
        "mode": "dirichlet",
        "alpha": 0.2,
    },
]


def build_config(method, partition, seed):
    cfg = {
        "experiment_name": "noniid_sweep_v160",
        "defaults": "configs/defaults.yaml",
        "dataset": "configs/datasets/uci_har.yaml",
        "seed": seed,
        "method": {
            "name": method,
        },
        "training": {
            "rounds": 20,
            "local_epochs": 1,
            "batch_size": 32,
            "learning_rate": 0.001,
        },
        "federated": {
            "client_fraction": 0.3,
            "min_clients": 5,
        },
        "attacks": {
            "enabled": True,
            "type": "sign_flip",
            "malicious_ratio": 0.4,
            "scale_factor": 5.0,
            "noise_std": 0.01,
        },
        "energy": {
            "enabled": False,
        },
        "dataset_overrides": {
            "partition": {
                "mode": partition["mode"],
                "num_clients": 30,
            }
        },
    }

    if partition["alpha"] is not None:
        cfg["dataset_overrides"]["partition"]["alpha"] = partition["alpha"]
        cfg["dataset_overrides"]["partition"]["min_size"] = 10

    if method == "trimmed_mean":
        cfg["aggregation"] = {
            "trim_ratio": 0.1,
        }

    if method == "trust_aware":
        cfg["aggregation"] = {
            "trust_alpha": 4.0,
            "w_min": 0.01,
            "w_max": 0.45,
        }

        cfg["trust"] = {
            "tau0": 0.8,
            "tau_min": 0.05,
            "tau_max": 1.0,
            "beta": 0.35,
            "kappa": 4.0,
        }

    return cfg


def main():
    out_dir = Path("configs/experiments/generated_noniid_sweep_v160")
    out_dir.mkdir(parents=True, exist_ok=True)

    for partition in PARTITIONS:
        for method in METHODS:
            for seed in SEEDS:
                cfg = build_config(method=method, partition=partition, seed=seed)

                cfg_name = f"{partition['name']}_{method}_seed{seed}.yaml"
                cfg_path = out_dir / cfg_name

                with open(cfg_path, "w", encoding="utf-8") as f:
                    yaml.safe_dump(cfg, f, sort_keys=False)

                print(f"\nRunning: {cfg_path}")

                cmd = [
                    sys.executable,
                    "scripts/run_main_experiments.py",
                    "--config",
                    str(cfg_path),
                ]

                subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()