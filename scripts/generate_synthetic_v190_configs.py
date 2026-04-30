from pathlib import Path
import copy
import yaml


OUT_DIR = Path("configs/experiments/generated_synthetic_v190")
TEMPLATE = Path("configs/experiments/generated_hybrid_v170/dirichlet_alpha1_hybrid_seed42.yaml")

SEEDS = [42, 123, 999]
ALPHAS = {
    "alpha01": 0.1,
    "alpha1": 1.0,
}

METHODS = {
    "fedavg": "fedavg",
    "trust_aware": "trust_aware",
    "hybrid": "hybrid_trust_trimmed_mean",
}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(TEMPLATE, "r", encoding="utf-8") as f:
        base = yaml.safe_load(f)

    for alpha_tag, alpha_value in ALPHAS.items():
        for method_tag, method_name in METHODS.items():
            for seed in SEEDS:
                cfg = copy.deepcopy(base)

                cfg["experiment_name"] = "synthetic_v190"
                cfg["dataset"] = "configs/datasets/synthetic_gaussian_binary.yaml"
                cfg["seed"] = seed

                cfg.setdefault("method", {})
                cfg["method"]["name"] = method_name

                cfg.setdefault("dataset_overrides", {})
                cfg["dataset_overrides"]["partition"] = {
                    "mode": "dirichlet",
                    "num_clients": 30,
                    "alpha": alpha_value,
                    "min_size": 20,
                }

                cfg.setdefault("attacks", {})
                cfg["attacks"]["enabled"] = True
                cfg["attacks"]["type"] = "sign_flip"
                cfg["attacks"]["malicious_ratio"] = 0.4

                out = OUT_DIR / f"synthetic_{alpha_tag}_{method_tag}_seed{seed}.yaml"
                with open(out, "w", encoding="utf-8") as f:
                    yaml.safe_dump(cfg, f, sort_keys=False)

                print(f"Saved: {out}")


if __name__ == "__main__":
    main()