from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


INPUT = Path("results/summaries/noniid_sweep_summary_v160.csv")
OUT_DIR = Path("results/figures")


PARTITION_ORDER = ["IID", "Natural subject", "Dirichlet α=1.0", "Dirichlet α=0.2"]
METHOD_ORDER = ["fedavg", "trimmed_mean", "trust_aware"]
METHOD_LABELS = {
    "fedavg": "FedAvg",
    "trimmed_mean": "Trimmed mean",
    "trust_aware": "Trust-aware",
}


def prepare():
    df = pd.read_csv(INPUT)
    df["partition_label"] = pd.Categorical(df["partition_label"], categories=PARTITION_ORDER, ordered=True)
    df["method"] = pd.Categorical(df["method"], categories=METHOD_ORDER, ordered=True)
    df = df.sort_values(["partition_label", "method"])
    return df


def grouped_bar(df, mean_col, std_col, ylabel, filename):
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    partitions = PARTITION_ORDER
    methods = METHOD_ORDER

    x = np.arange(len(partitions))
    width = 0.24

    fig, ax = plt.subplots(figsize=(10, 5))

    for i, method in enumerate(methods):
        sub = df[df["method"] == method].set_index("partition_label").reindex(partitions)
        means = sub[mean_col].values
        stds = sub[std_col].fillna(0).values
        ax.bar(x + (i - 1) * width, means, width, yerr=stds, capsize=4, label=METHOD_LABELS[method])

    ax.set_xticks(x)
    ax.set_xticklabels(partitions, rotation=15)
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    out_path = OUT_DIR / filename
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def main():
    if not INPUT.exists():
        print(f"Missing input: {INPUT}")
        return

    df = prepare()

    grouped_bar(df, "accuracy_mean", "accuracy_std", "Final global accuracy", "noniid_sweep_v160_accuracy.png")
    grouped_bar(df, "macro_f1_mean", "macro_f1_std", "Final global macro-F1", "noniid_sweep_v160_macro_f1.png")
    grouped_bar(df, "balanced_accuracy_mean", "balanced_accuracy_std", "Final balanced accuracy", "noniid_sweep_v160_balanced_accuracy.png")
    grouped_bar(df, "loss_mean", "loss_std", "Final global loss", "noniid_sweep_v160_loss.png")


if __name__ == "__main__":
    main()