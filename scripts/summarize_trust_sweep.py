from pathlib import Path
import json
import pandas as pd


RUN_PREFIX = "trust_sweep_uci_har_v141"


def main():
    logs_root = Path("results/logs")
    output_dir = Path("results/summaries")
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []

    for summary_path in logs_root.glob("*/final_summary.json"):
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)

        run_id = summary.get("run_id", "")

        if not run_id.startswith(RUN_PREFIX):
            continue

        run_dir = summary_path.parent

        row = {
            "run_id": run_id,
            "run_dir": str(run_dir),
            "method": summary.get("method"),
            "attack_enabled": summary.get("attack_enabled"),
            "attack_type": summary.get("attack_type"),
            "malicious_ratio": summary.get("malicious_ratio"),
            "final_round": summary.get("final_round"),
            "accuracy": summary.get("final_global_accuracy"),
            "macro_f1": summary.get("final_global_macro_f1"),
            "balanced_accuracy": summary.get("final_global_balanced_accuracy"),
            "loss": summary.get("final_global_loss"),
            "final_avg_trust_selected": summary.get("final_avg_trust_selected"),
            "final_avg_consistency_selected": summary.get("final_avg_consistency_selected"),
            "num_clients": summary.get("num_clients"),
            "num_rounds": summary.get("num_rounds"),
        }

        config_path = run_dir / "run_config.json"

        if config_path.exists():
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)

            row["seed"] = cfg.get("seed")
            row["client_fraction"] = cfg.get("federated", {}).get("client_fraction")
            row["local_epochs"] = cfg.get("training", {}).get("local_epochs")
            row["rounds"] = cfg.get("training", {}).get("rounds")
            row["trust_alpha"] = cfg.get("aggregation", {}).get("trust_alpha")
            row["w_min"] = cfg.get("aggregation", {}).get("w_min")
            row["w_max"] = cfg.get("aggregation", {}).get("w_max")
            row["beta"] = cfg.get("trust", {}).get("beta")
            row["kappa"] = cfg.get("trust", {}).get("kappa")
        else:
            row["seed"] = None

        rows.append(row)

    df = pd.DataFrame(rows)

    all_path = output_dir / "trust_sweep_all_runs_v141.csv"
    df.to_csv(all_path, index=False)

    if df.empty:
        print("No trust sweep v141 runs found.")
        return

    group_cols = ["method", "attack_type", "malicious_ratio"]

    agg = (
        df
        .groupby(group_cols)
        .agg(
            n_runs=("run_id", "count"),
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            balanced_accuracy_std=("balanced_accuracy", "std"),
            loss_mean=("loss", "mean"),
            loss_std=("loss", "std"),
            avg_trust_selected_mean=("final_avg_trust_selected", "mean"),
            avg_consistency_selected_mean=("final_avg_consistency_selected", "mean"),
        )
        .reset_index()
        .sort_values(["malicious_ratio", "method"])
    )

    out_path = output_dir / "trust_sweep_summary_v141.csv"
    agg.to_csv(out_path, index=False)

    print(f"Saved: {all_path}")
    print(f"Saved: {out_path}")
    print("\nTrust sweep summary v1.4.1:")
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()