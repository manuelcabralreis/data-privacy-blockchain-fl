from pathlib import Path
import subprocess
import sys
import yaml


METHODS = ["fedavg", "trimmed_mean", "trust_aware"]
SEEDS = [42, 123, 999]
MALICIOUS_RATIOS = [0.2, 0.3, 0.4]


def write_config(path, method, malicious_ratio, seed):
    cfg = {
        "experiment_name": "trust_sweep_uci_har_v141",
        "defaults": "configs/defaults.yaml",
        "dataset": "configs/datasets/uci_har.yaml",
        "seed": seed,
        "method": {
            "name": method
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
            "malicious_ratio": malicious_ratio,
            "scale_factor": 5.0,
            "noise_std": 0.01,
        },
    }

    if method == "trimmed_mean":
        cfg["aggregation"] = {
            "trim_ratio": 0.1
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

    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


def main():
    tmp_dir = Path("configs/experiments/generated_trust_sweep_v141")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    for method in METHODS:
        for ratio in MALICIOUS_RATIOS:
            for seed in SEEDS:
                cfg_name = f"{method}_sign_flip_mr{ratio}_seed{seed}.yaml"
                cfg_path = tmp_dir / cfg_name

                write_config(
                    path=cfg_path,
                    method=method,
                    malicious_ratio=ratio,
                    seed=seed,
                )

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