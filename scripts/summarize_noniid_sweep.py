from pathlib import Path
import json
import pandas as pd


LOGS_ROOT = Path("results/logs")
OUT_SUMMARY = Path("results/summaries/noniid_sweep_summary_v160.csv")
OUT_ALL = Path("results/summaries/noniid_sweep_all_runs_v160.csv")


def collect_runs():
    rows = []

    if not LOGS_ROOT.exists():
        return pd.DataFrame()

    for run_dir in LOGS_ROOT.iterdir():
        if not run_dir.is_dir():
            continue

        if not run_dir.name.startswith("noniid_sweep_v160_"):
            continue

        summary_path = run_dir / "final_summary.json"
        if not summary_path.exists():
            continue

        try:
            with open(summary_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            continue

        partition_mode = data.get("partition_mode")
        method = data.get("method")
        seed = data.get("seed", None)

        # Only keep valid runs from the corrected sweep
        if partition_mode not in {"iid", "natural_subject", "dirichlet"}:
            continue

        row = {
            "run_id": data.get("run_id"),
            "method": method,
            "partition_mode": partition_mode,
            "partition_alpha": data.get("partition_alpha"),
            "attack_type": data.get("attack_type"),
            "malicious_ratio": data.get("malicious_ratio"),
            "final_global_accuracy": data.get("final_global_accuracy"),
            "final_global_macro_f1": data.get("final_global_macro_f1"),
            "final_global_balanced_accuracy": data.get("final_global_balanced_accuracy"),
            "final_global_loss": data.get("final_global_loss"),
            "final_avg_trust_selected": data.get("final_avg_trust_selected"),
            "final_avg_consistency_selected": data.get("final_avg_consistency_selected"),
        }

        rows.append(row)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)

    # Deduplicate by scenario, keeping the most recent run_id lexicographically
    # run_id contains timestamp suffix YYYYMMDD_HHMMSS so sorting works.
    df = df.sort_values("run_id")

    group_cols = ["partition_mode", "partition_alpha", "method", "attack_type", "malicious_ratio"]

    # keep latest 3 runs per scenario (because SEEDS=3)
    df_latest = (
        df.groupby(group_cols, dropna=False, group_keys=False)
          .tail(3)
          .reset_index(drop=True)
    )

    return df_latest


def make_partition_label(row):
    if row["partition_mode"] == "iid":
        return "IID"
    if row["partition_mode"] == "natural_subject":
        return "Natural subject"
    if row["partition_mode"] == "dirichlet":
        return f"Dirichlet α={row['partition_alpha']}"
    return str(row["partition_mode"])


def main():
    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)

    df = collect_runs()

    if df.empty:
        print("No valid non-IID sweep runs found.")
        return

    df["partition_label"] = df.apply(make_partition_label, axis=1)

    df.to_csv(OUT_ALL, index=False)
    print(f"Saved: {OUT_ALL}")

    summary = (
        df.groupby(
            ["partition_label", "partition_mode", "partition_alpha", "method"],
            dropna=False
        )
        .agg(
            n_runs=("run_id", "count"),
            accuracy_mean=("final_global_accuracy", "mean"),
            accuracy_std=("final_global_accuracy", "std"),
            macro_f1_mean=("final_global_macro_f1", "mean"),
            macro_f1_std=("final_global_macro_f1", "std"),
            balanced_accuracy_mean=("final_global_balanced_accuracy", "mean"),
            balanced_accuracy_std=("final_global_balanced_accuracy", "std"),
            loss_mean=("final_global_loss", "mean"),
            loss_std=("final_global_loss", "std"),
            avg_trust_mean=("final_avg_trust_selected", "mean"),
            avg_consistency_mean=("final_avg_consistency_selected", "mean"),
        )
        .reset_index()
    )

    order = {
        "IID": 0,
        "Natural subject": 1,
        "Dirichlet α=1.0": 2,
        "Dirichlet α=0.2": 3,
    }
    summary["sort_key"] = summary["partition_label"].map(order)
    summary = summary.sort_values(["sort_key", "method"]).drop(columns=["sort_key"])

    summary.to_csv(OUT_SUMMARY, index=False)
    print(f"Saved: {OUT_SUMMARY}")

    print("\nNon-IID sweep summary (latest valid 3 runs per scenario):")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()