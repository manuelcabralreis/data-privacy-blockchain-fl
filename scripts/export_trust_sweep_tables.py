from pathlib import Path
import pandas as pd


def fmt_mean_std(mean, std, decimals=3):
    return f"{mean:.{decimals}f} ± {std:.{decimals}f}"


def main():
    input_path = Path("results/summaries/trust_sweep_summary_v141.csv")
    output_dir = Path("results/tables")
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)

    rows = []

    for ratio in sorted(df["malicious_ratio"].unique()):
        sub = df[df["malicious_ratio"] == ratio].copy()

        fedavg = sub[sub["method"] == "fedavg"].iloc[0]

        for _, row in sub.iterrows():
            acc_gain = row["accuracy_mean"] - fedavg["accuracy_mean"]
            f1_gain = row["macro_f1_mean"] - fedavg["macro_f1_mean"]
            loss_reduction = fedavg["loss_mean"] - row["loss_mean"]

            rows.append({
                "Malicious ratio": ratio,
                "Method": row["method"],
                "Accuracy": fmt_mean_std(row["accuracy_mean"], row["accuracy_std"]),
                "Macro-F1": fmt_mean_std(row["macro_f1_mean"], row["macro_f1_std"]),
                "Balanced accuracy": fmt_mean_std(
                    row["balanced_accuracy_mean"],
                    row["balanced_accuracy_std"]
                ),
                "Loss": fmt_mean_std(row["loss_mean"], row["loss_std"]),
                "Accuracy gain vs FedAvg": f"{acc_gain:+.3f}",
                "Macro-F1 gain vs FedAvg": f"{f1_gain:+.3f}",
                "Loss reduction vs FedAvg": f"{loss_reduction:+.3f}",
            })

    table_df = pd.DataFrame(rows)

    csv_path = output_dir / "trust_sweep_paper_table.csv"
    xlsx_path = output_dir / "trust_sweep_paper_table.xlsx"
    tex_path = output_dir / "trust_sweep_paper_table.tex"

    table_df.to_csv(csv_path, index=False)
    table_df.to_excel(xlsx_path, index=False)

    latex = table_df.to_latex(
        index=False,
        escape=False,
        column_format="llcccccc"
    )

    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(latex)

    print(f"Saved: {csv_path}")
    print(f"Saved: {xlsx_path}")
    print(f"Saved: {tex_path}")

    print("\nPaper-ready table:")
    print(table_df.to_string(index=False))


if __name__ == "__main__":
    main()