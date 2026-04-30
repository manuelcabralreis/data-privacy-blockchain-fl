from pathlib import Path
import pandas as pd
import numpy as np


INPUT_SUMMARY = Path("results/summaries/energy_stress_summary_v151.csv")
OUTPUT_DIR = Path("results/tables")


SCENARIO_ORDER = ["off", "mild", "moderate", "severe"]


def fmt_mean_std(mean_val, std_val, decimals=3):
    if pd.isna(mean_val):
        return "-"
    if pd.isna(std_val):
        return f"{mean_val:.{decimals}f}"
    return f"{mean_val:.{decimals}f} ± {std_val:.{decimals}f}"


def fmt_mean(mean_val, decimals=1):
    if pd.isna(mean_val):
        return "-"
    return f"{mean_val:.{decimals}f}"


def scenario_label(s):
    mapping = {
        "off": "Off",
        "mild": "Mild",
        "moderate": "Moderate",
        "severe": "Severe",
    }
    return mapping.get(s, s)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not INPUT_SUMMARY.exists():
        raise FileNotFoundError(f"Missing input summary: {INPUT_SUMMARY}")

    df = pd.read_csv(INPUT_SUMMARY)

    # Keep canonical order
    df["scenario_order"] = df["scenario"].map({k: i for i, k in enumerate(SCENARIO_ORDER)})
    df = df.sort_values("scenario_order").drop(columns=["scenario_order"]).reset_index(drop=True)

    # Baseline = off
    baseline_row = df[df["scenario"] == "off"]
    if baseline_row.empty:
        raise ValueError("Baseline scenario 'off' not found in summary.")

    baseline_acc = float(baseline_row["accuracy_mean"].iloc[0])
    baseline_f1 = float(baseline_row["macro_f1_mean"].iloc[0])

    rows = []
    for _, r in df.iterrows():
        acc_gain = r["accuracy_mean"] - baseline_acc
        f1_gain = r["macro_f1_mean"] - baseline_f1

        rows.append({
            "Scenario": scenario_label(r["scenario"]),
            "Runs": int(r["n_runs"]),
            "Accuracy": fmt_mean_std(r["accuracy_mean"], r["accuracy_std"], 3),
            "Macro-F1": fmt_mean_std(r["macro_f1_mean"], r["macro_f1_std"], 3),
            "Balanced accuracy": fmt_mean_std(r["balanced_accuracy_mean"], r["balanced_accuracy_std"], 3),
            "Loss": fmt_mean_std(r["loss_mean"], r["loss_std"], 3),
            "Final avg energy": fmt_mean(r["final_avg_energy_mean"], 1),
            "Final depleted clients": fmt_mean(r["final_num_depleted_clients_mean"], 1),
            "Avg selected clients": fmt_mean(r["avg_selected_clients_mean"], 2),
            "Min selected clients": fmt_mean(r["min_selected_clients_mean"], 2),
            "Accuracy gain vs Off": f"{acc_gain:+.3f}",
            "Macro-F1 gain vs Off": f"{f1_gain:+.3f}",
        })

    paper_df = pd.DataFrame(rows)

    csv_path = OUTPUT_DIR / "energy_stress_paper_table.csv"
    xlsx_path = OUTPUT_DIR / "energy_stress_paper_table.xlsx"
    tex_path = OUTPUT_DIR / "energy_stress_paper_table.tex"

    paper_df.to_csv(csv_path, index=False)
    paper_df.to_excel(xlsx_path, index=False)

    # LaTeX export
    latex_df = paper_df.copy()

    # Escape ± nicely remains as plain text in LaTeX table
    latex_str = latex_df.to_latex(
        index=False,
        escape=True,
        caption="Energy-aware participation under increasing energy stress (trust-aware, sign-flip attack, malicious ratio 0.4).",
        label="tab:energy_stress_v151",
        column_format="lrrrrrrrrrrr",
    )

    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(latex_str)

    print(f"Saved: {csv_path}")
    print(f"Saved: {xlsx_path}")
    print(f"Saved: {tex_path}")

    print("\nPaper-ready energy table:")
    print(paper_df.to_string(index=False))


if __name__ == "__main__":
    main()