from pathlib import Path
import yaml

OUT_DIR = Path("configs/experiments/generated_synthetic_v191")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEFAULTS = "configs/defaults.yaml"
DATASET = "configs/datasets/synthetic_gaussian_diag.yaml"

SEEDS = [42, 123, 999]
ALPHAS = [0.1, 1.0]
METHODS = [
    ("fedavg", "fedavg"),
    ("trust_aware", "trust_aware"),
    ("hybrid", "hybrid_trust_trimmed_mean"),
]

BASE_CFG = {
    "defaults": DEFAULTS,
    "dataset": DATASET,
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
    "aggregation": {
        "trust_alpha": 4.0,
        "w_min": 0.01,
        "w_max": 0.45,
        "trim_ratio": 0.1,
    },
    "trust": {
        "tau0": 0.8,
        "tau_min": 0.05,
        "tau_max": 1.0,
        "beta": 0.35,
        "kappa": 4.0,
    },
}

def make_cfg(seed, alpha, method_key, method_name):
    cfg = {
        "experiment_name": "synthetic_v191",
        "seed": seed,
        "method": {
            "name": method_name
        },
        "dataset_overrides": {
            "partition": {
                "mode": "dirichlet",
                "num_clients": 30,
                "alpha": float(alpha),
                "min_size": 20,
            }
        }
    }

    # merge base
    for k, v in BASE_CFG.items():
        cfg[k] = v

    return cfg

def main():
    for alpha in ALPHAS:
        alpha_tag = str(alpha).replace(".", "")
        for method_key, method_name in METHODS:
            for seed in SEEDS:
                cfg = make_cfg(seed, alpha, method_key, method_name)

                filename = f"dirichlet_alpha{alpha_tag}_{method_key}_seed{seed}.yaml"
                out_path = OUT_DIR / filename

                with open(out_path, "w", encoding="utf-8") as f:
                    yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)

                print(f"[OK] Wrote {out_path}")

if __name__ == "__main__":
    main()