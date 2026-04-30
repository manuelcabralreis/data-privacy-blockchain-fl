from pathlib import Path
import pandas as pd
import numpy as np


INPUT = Path("results/summaries/noniid_sweep_summary_v160.csv")
OUT_CSV = Path("results/tables/noniid_sweep_paper_table.csv")
OUT_XLSX = Path("results/tables/noniid_sweep_paper_table.xlsx")
OUT_TEX = Path("results/tables/noniid_sweep_paper_table.tex")


def fmt_pm(mean, std, decimals=3):
    if pd.isna(mean):
        return "-"
    if pd.isna(std):
        return f"{mean:.{decimals}f}"
    return f"{mean:.{decimals}f} ± {std:.{decimals}f}"


def main():
    if not INPUT.exists():
        print(f"Missing input: {INPUT}")
        return

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT)

    table = pd.DataFrame({
        "Partition": df["partition_label"],
        "Method": df["method"].map({
            "fedavg": "FedAvg",
            "trimmed_mean": "Trimmed mean",
            "trust_aware": "Trust-aware",
        }).fillna(df["method"]),
        "Runs": df["n_runs"],
        "Accuracy": [fmt_pm(m, s) for m, s in zip(df["accuracy_mean"], df["accuracy_std"])],
        "Macro-F1": [fmt_pm(m, s) for m, s in zip(df["macro_f1_mean"], df["macro_f1_std"])],
        "Balanced accuracy": [fmt_pm(m, s) for m, s in zip(df["balanced_accuracy_mean"], df["balanced_accuracy_std"])],
        "Loss": [fmt_pm(m, s) for m, s in zip(df["loss_mean"], df["loss_std"])],
        "Avg trust": [f"{x:.3f}" if not pd.isna(x) else "-" for x in df["avg_trust_mean"]],
        "Avg consistency": [f"{x:.3f}" if not pd.isna(x) else "-" for x in df["avg_consistency_mean"]],
    })

    table.to_csv(OUT_CSV, index=False)
    table.to_excel(OUT_XLSX, index=False)

    # LaTeX export
    tex_df = table.copy()

    latex = tex_df.to_latex(
        index=False,
        escape=False,
        column_format="llrllllll",
        caption="Performance under 40\\% sign-flip attacks across IID, natural-subject, and Dirichlet non-IID partitions on UCI-HAR (mean $\\pm$ std over 3 seeds).",
        label="tab:noniid_sweep_v160",
    )

    with open(OUT_TEX, "w", encoding="utf-8") as f:
        f.write(latex)

    print(f"Saved: {OUT_CSV}")
    print(f"Saved: {OUT_XLSX}")
    print(f"Saved: {OUT_TEX}")

    print("\nPaper-ready non-IID table:")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()