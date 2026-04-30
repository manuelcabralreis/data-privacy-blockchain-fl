from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def plot_metric(df, metric_mean, metric_std, output_path):
    plt.figure(figsize=(7, 5))

    for method in sorted(df["method"].unique()):
        m = df[df["method"] == method].sort_values("malicious_ratio")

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
    plt.title("Sign-flip robustness comparison")
    plt.ylim(0.0, 1.0)
    plt.grid(True)
    plt.legend()

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {output_path}")


def main():
    summary_path = Path("results/summaries/trust_sweep_summary_v141.csv")
    output_dir = Path("results/figures")
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(summary_path)

    plot_metric(
        df=df,
        metric_mean="accuracy_mean",
        metric_std="accuracy_std",
        output_path=output_dir / "trust_sweep_v141_sign_flip_accuracy.png",
    )

    plot_metric(
        df=df,
        metric_mean="macro_f1_mean",
        metric_std="macro_f1_std",
        output_path=output_dir / "trust_sweep_v141_sign_flip_macro_f1.png",
    )

    plot_metric(
        df=df,
        metric_mean="balanced_accuracy_mean",
        metric_std="balanced_accuracy_std",
        output_path=output_dir / "trust_sweep_v141_sign_flip_balanced_accuracy.png",
    )


if __name__ == "__main__":
    main()