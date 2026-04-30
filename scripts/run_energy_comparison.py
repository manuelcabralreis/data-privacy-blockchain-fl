from pathlib import Path
import subprocess
import sys
import yaml


SEEDS = [42, 123, 999]

ENERGY_SCENARIOS = [
    {
        "name": "off",
        "enabled": False,
        "initial_budget": 100.0,
        "cost_per_round": 8.0,
        "min_energy_to_participate": 8.0,
    },
    {
        "name": "mild",
        "enabled": True,
        "initial_budget": 100.0,
        "cost_per_round": 8.0,
        "min_energy_to_participate": 8.0,
    },
    {
        "name": "moderate",
        "enabled": True,
        "initial_budget": 70.0,
        "cost_per_round": 10.0,
        "min_energy_to_participate": 10.0,
    },
    {
        "name": "severe",
        "enabled": True,
        "initial_budget": 60.0,
        "cost_per_round": 10.0,
        "min_energy_to_participate": 10.0,
    },
]


def write_config(path, scenario, seed):
    cfg = {
        "experiment_name": "energy_stress_v151",
        "defaults": "configs/defaults.yaml",
        "dataset": "configs/datasets/uci_har.yaml",
        "seed": seed,
        "method": {
            "name": "trust_aware"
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
        "aggregation": {
            "trust_alpha": 4.0,
            "w_min": 0.01,
            "w_max": 0.45,
        },
        "trust": {
            "tau0": 0.8,
            "tau_min": 0.05,
            "tau_max": 1.0,
            "beta": 0.35,
            "kappa": 4.0,
        },
        "energy": {
            "enabled": scenario["enabled"],
            "scenario": scenario["name"],
            "initial_budget": scenario["initial_budget"],
            "cost_per_round": scenario["cost_per_round"],
            "min_energy_to_participate": scenario["min_energy_to_participate"],
        },
    }

    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


def main():
    tmp_dir = Path("configs/experiments/generated_energy_stress_v151")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    for scenario in ENERGY_SCENARIOS:
        for seed in SEEDS:
            cfg_name = f"trust_aware_energy_{scenario['name']}_seed{seed}.yaml"
            cfg_path = tmp_dir / cfg_name

            write_config(
                path=cfg_path,
                scenario=scenario,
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