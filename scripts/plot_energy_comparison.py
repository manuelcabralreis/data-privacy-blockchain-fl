from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


SCENARIO_ORDER = ["off", "mild", "moderate", "severe"]


def ordered(df):
    df = df.copy()
    df["scenario"] = pd.Categorical(df["scenario"], categories=SCENARIO_ORDER, ordered=True)
    return df.sort_values("scenario")


def plot_bar(df, metric_mean, metric_std, ylabel, output_path):
    df = ordered(df)

    plt.figure(figsize=(7, 5))
    x = range(len(df))

    plt.bar(x, df[metric_mean])
    plt.errorbar(
        x,
        df[metric_mean],
        yerr=df[metric_std] if metric_std in df else None,
        fmt="none",
        capsize=4,
    )

    plt.xticks(x, df["scenario"])
    plt.ylabel(ylabel)
    plt.title(ylabel + " under energy stress")
    plt.grid(axis="y")
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {output_path}")


def plot_line(df, metric, ylabel, output_path):
    df = ordered(df)

    plt.figure(figsize=(7, 5))
    plt.plot(df["scenario"], df[metric], marker="o")
    plt.ylabel(ylabel)
    plt.xlabel("Energy scenario")
    plt.title(ylabel + " across energy scenarios")
    plt.grid(True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {output_path}")


def main():
    summary_path = Path("results/summaries/energy_stress_summary_v151.csv")
    output_dir = Path("results/figures")
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(summary_path)

    plot_bar(
        df=df,
        metric_mean="accuracy_mean",
        metric_std="accuracy_std",
        ylabel="Accuracy",
        output_path=output_dir / "energy_stress_v151_accuracy.png",
    )

    plot_bar(
        df=df,
        metric_mean="macro_f1_mean",
        metric_std="macro_f1_std",
        ylabel="Macro-F1",
        output_path=output_dir / "energy_stress_v151_macro_f1.png",
    )

    plot_line(
        df=df,
        metric="avg_selected_clients_mean",
        ylabel="Average selected clients",
        output_path=output_dir / "energy_stress_v151_selected_clients.png",
    )

    plot_line(
        df=df,
        metric="final_num_depleted_clients_mean",
        ylabel="Final depleted clients",
        output_path=output_dir / "energy_stress_v151_depleted_clients.png",
    )

    plot_line(
        df=df,
        metric="final_avg_energy_mean",
        ylabel="Final average energy",
        output_path=output_dir / "energy_stress_v151_final_avg_energy.png",
    )


if __name__ == "__main__":
    main()