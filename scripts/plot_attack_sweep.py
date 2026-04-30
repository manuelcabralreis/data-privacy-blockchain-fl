from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def plot_metric(df, attack_type, metric_mean, metric_std, output_path):
    sub = df[df["attack_type"] == attack_type].copy()

    if sub.empty:
        return

    plt.figure(figsize=(7, 5))

    for method in sorted(sub["method"].unique()):
        m = sub[sub["method"] == method].sort_values("malicious_ratio")

        plt.errorbar(
            m["malicious_ratio"],
            m[metric_mean],
            yerr=m[metric_std],
            marker="o",
            capsize=4,
            label=method,
        )

    plt.xlabel("Malicious client ratio")
    plt.ylabel(metric_mean.replace("_mean", "").replace("_", " ").title())
    plt.title(f"{attack_type}: robustness sweep")
    plt.ylim(0.0, 1.0)
    plt.grid(True)
    plt.legend()

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {output_path}")


def main():
    summary_path = Path("results/summaries/attack_sweep_summary_v121.csv")
    output_dir = Path("results/figures")
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(summary_path)

    for attack_type in sorted(df["attack_type"].unique()):
        plot_metric(
            df=df,
            attack_type=attack_type,
            metric_mean="accuracy_mean",
            metric_std="accuracy_std",
            output_path=output_dir / f"attack_sweep_v121_{attack_type}_accuracy.png",
        )

        plot_metric(
            df=df,
            attack_type=attack_type,
            metric_mean="macro_f1_mean",
            metric_std="macro_f1_std",
            output_path=output_dir / f"attack_sweep_v121_{attack_type}_macro_f1.png",
        )


if __name__ == "__main__":
    main()