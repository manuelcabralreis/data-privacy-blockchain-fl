from pathlib import Path
import json
import pandas as pd

LOGS_DIR = Path("results/logs")
OUT_SUMMARY_DIR = Path("results/summaries")
OUT_TABLES_DIR = Path("results/tables")

OUT_SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
OUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)

RUN_PREFIX = "synthetic_v191_"

METHOD_ORDER = [
    "fedavg",
    "trust_aware",
    "hybrid_trust_trimmed_mean",
]

METHOD_LABELS = {
    "fedavg": "fedavg",
    "trust_aware": "trust_aware",
    "hybrid_trust_trimmed_mean": "hybrid_trust_trimmed_mean",
}

def collect_final_summaries():
    rows = []
    for run_dir in LOGS_DIR.iterdir():
        if not run_dir.is_dir():
            continue
        if not run_dir.name.startswith(RUN_PREFIX):
            continue

        final_summary_path = run_dir / "final_summary.json"
        if not final_summary_path.exists():
            continue

        try:
            with open(final_summary_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            rows.append(data)
        except Exception as e:
            print(f"[WARN] Failed to read {final_summary_path}: {e}")

    if not rows:
        raise RuntimeError(f"No runs found with prefix {RUN_PREFIX}")

    df = pd.DataFrame(rows)
    return df

def normalize_partition_alpha(x):
    try:
        return float(x)
    except Exception:
        return x

def summarize(df):
    df = df.copy()
    df["partition_alpha"] = df["partition_alpha"].apply(normalize_partition_alpha)

    keep_cols = [
        "run_id",
        "method",
        "partition_mode",
        "partition_alpha",
        "attack_enabled",
        "attack_type",
        "malicious_ratio",
        "final_global_accuracy",
        "final_global_macro_f1",
        "final_global_balanced_accuracy",
        "final_global_loss",
        "final_avg_trust_selected",
        "final_avg_consistency_selected",
        "num_clients",
        "num_rounds",
    ]
    df_runs = df[keep_cols].copy()

    summary = (
        df_runs
        .groupby(["partition_alpha", "method"], as_index=False)
        .agg(
            accuracy_mean=("final_global_accuracy", "mean"),
            accuracy_std=("final_global_accuracy", "std"),
            macro_f1_mean=("final_global_macro_f1", "mean"),
            macro_f1_std=("final_global_macro_f1", "std"),
            bal_acc_mean=("final_global_balanced_accuracy", "mean"),
            bal_acc_std=("final_global_balanced_accuracy", "std"),
            loss_mean=("final_global_loss", "mean"),
            loss_std=("final_global_loss", "std"),
            n_runs=("run_id", "count"),
        )
    )

    summary["accuracy_pm"] = summary.apply(
        lambda r: f"{r['accuracy_mean']:.4f} $\\pm$ {0.0 if pd.isna(r['accuracy_std']) else r['accuracy_std']:.4f}",
        axis=1,
    )
    summary["macro_f1_pm"] = summary.apply(
        lambda r: f"{r['macro_f1_mean']:.4f} $\\pm$ {0.0 if pd.isna(r['macro_f1_std']) else r['macro_f1_std']:.4f}",
        axis=1,
    )
    summary["bal_acc_pm"] = summary.apply(
        lambda r: f"{r['bal_acc_mean']:.4f} $\\pm$ {0.0 if pd.isna(r['bal_acc_std']) else r['bal_acc_std']:.4f}",
        axis=1,
    )

    summary["method_order"] = summary["method"].apply(
        lambda x: METHOD_ORDER.index(x) if x in METHOD_ORDER else 999
    )

    summary = summary.sort_values(
        by=["partition_alpha", "method_order"]
    ).drop(columns=["method_order"])

    return df_runs, summary

def build_paper_table(summary):
    paper = summary[[
        "partition_alpha",
        "method",
        "accuracy_pm",
        "macro_f1_pm",
        "n_runs",
    ]].copy()

    paper["method"] = paper["method"].map(lambda x: METHOD_LABELS.get(x, x))

    tex = paper.to_latex(
        index=False,
        escape=False,
        caption="Synthetic Gaussian binary benchmark under sign-flip attack (MR=0.4). Mean $\\pm$ std over 3 seeds.",
        label="tab:synthetic_v191_main",
    )
    return paper, tex

def main():
    df = collect_final_summaries()
    df_runs, summary = summarize(df)
    paper, tex = build_paper_table(summary)

    runs_csv = OUT_SUMMARY_DIR / "synthetic_v191_all_runs.csv"
    summary_csv = OUT_SUMMARY_DIR / "synthetic_v191_summary.csv"
    summary_xlsx = OUT_SUMMARY_DIR / "synthetic_v191_summary.xlsx"
    tex_path = OUT_TABLES_DIR / "synthetic_v191_paper_table.tex"

    df_runs.to_csv(runs_csv, index=False)
    summary.to_csv(summary_csv, index=False)
    summary.to_excel(summary_xlsx, index=False)

    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(tex)

    print(f"[OK] Saved: {runs_csv}")
    print(f"[OK] Saved: {summary_csv}")
    print(f"[OK] Saved: {summary_xlsx}")
    print(f"[OK] Saved: {tex_path}")

    print("\n=== Paper subset preview ===")
    print(paper.to_string(index=False))

if __name__ == "__main__":
    main()