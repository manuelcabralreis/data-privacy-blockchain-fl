from pathlib import Path
import subprocess
import sys
import yaml


BASE_CONFIGS = [
    {
        "method": "fedavg",
        "attack_type": "sign_flip",
        "scale_factor": 5.0,
        "noise_std": 0.01,
    },
    {
        "method": "trimmed_mean",
        "attack_type": "sign_flip",
        "scale_factor": 5.0,
        "noise_std": 0.01,
    },
    {
        "method": "fedavg",
        "attack_type": "random",
        "scale_factor": 5.0,
        "noise_std": 0.01,
    },
    {
        "method": "fedavg",
        "attack_type": "scaled",
        "scale_factor": 3.0,
        "noise_std": 0.01,
    },
]

SEEDS = [42, 123, 999]
MALICIOUS_RATIOS = [0.1, 0.2, 0.3, 0.4]


def write_config(path, method, attack_type, malicious_ratio, seed, scale_factor, noise_std):
    cfg = {
        "experiment_name": "attack_sweep_uci_har_v121",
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
            "type": attack_type,
            "malicious_ratio": malicious_ratio,
            "scale_factor": scale_factor,
            "noise_std": noise_std,
        },
    }

    if method == "trimmed_mean":
        cfg["aggregation"] = {
            "trim_ratio": 0.1
        }

    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


def main():
    tmp_dir = Path("configs/experiments/generated_attack_sweep_v121")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    for item in BASE_CONFIGS:
        method = item["method"]
        attack_type = item["attack_type"]
        scale_factor = item["scale_factor"]
        noise_std = item["noise_std"]

        for ratio in MALICIOUS_RATIOS:
            for seed in SEEDS:
                cfg_name = f"{method}_{attack_type}_mr{ratio}_seed{seed}.yaml"
                cfg_path = tmp_dir / cfg_name

                write_config(
                    path=cfg_path,
                    method=method,
                    attack_type=attack_type,
                    malicious_ratio=ratio,
                    seed=seed,
                    scale_factor=scale_factor,
                    noise_std=noise_std,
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