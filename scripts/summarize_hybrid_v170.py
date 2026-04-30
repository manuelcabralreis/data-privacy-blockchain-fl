from __future__ import annotations

import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


LOGS_DIR = Path("results/logs")
OUT_SUMMARY_DIR = Path("results/summaries")
OUT_TABLE_DIR = Path("results/tables")


TARGET_METHODS = {"fedavg", "trust_aware", "hybrid_trust_trimmed_mean"}
TARGET_ALPHAS = {0.1, 1.0}
TARGET_ATTACK = "sign_flip"
TARGET_MR = 0.4
TARGET_PARTITION = "dirichlet"


def safe_mean(series: pd.Series) -> float | None:
    s = series.dropna()
    if len(s) == 0:
        return None
    return float(s.mean())


def safe_std(series: pd.Series) -> float | None:
    s = series.dropna()
    if len(s) <= 1:
        return 0.0 if len(s) == 1 else None
    return float(s.std(ddof=1))


def fmt_pm(mean_val: float | None, std_val: float | None, digits: int = 4) -> str:
    if mean_val is None or (isinstance(mean_val, float) and math.isnan(mean_val)):
        return "--"
    if std_val is None or (isinstance(std_val, float) and math.isnan(std_val)):
        return f"{mean_val:.{digits}f}"
    return f"{mean_val:.{digits}f} $\\pm$ {std_val:.{digits}f}"


def load_json(path: Path) -> dict[str, Any] | None:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def parse_timestamp_from_run_id(run_id: str) -> datetime | None:
    m = re.search(r"_(\d{8})_(\d{6})$", run_id)
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
    except Exception:
        return None


def infer_seed_from_run_id(run_id: str) -> int | None:
    for token in run_id.split("_"):
        if token.startswith("seed"):
            try:
                return int(token.replace("seed", ""))
            except Exception:
                pass
    return None


def collect_runs() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    if not LOGS_DIR.exists():
        raise FileNotFoundError(f"Logs directory not found: {LOGS_DIR}")

    for run_dir in sorted(LOGS_DIR.iterdir()):
        if not run_dir.is_dir():
            continue

        summary_path = run_dir / "final_summary.json"
        if not summary_path.exists():
            continue

        data = load_json(summary_path)
        if not data:
            continue

        run_id = data.get("run_id", run_dir.name)

        rows.append(
            {
                "run_dir": run_dir.name,
                "run_id": run_id,
                "timestamp": parse_timestamp_from_run_id(run_id),
                "seed": data.get("seed", infer_seed_from_run_id(run_id)),
                "method": data.get("method"),
                "partition_mode": data.get("partition_mode"),
                "partition_alpha": data.get("partition_alpha"),
                "attack_enabled": data.get("attack_enabled"),
                "attack_type": data.get("attack_type"),
                "malicious_ratio": data.get("malicious_ratio"),
                "final_round": data.get("final_round"),
                "final_global_accuracy": data.get("final_global_accuracy"),
                "final_global_macro_f1": data.get("final_global_macro_f1"),
                "final_global_balanced_accuracy": data.get("final_global_balanced_accuracy"),
                "final_global_loss": data.get("final_global_loss"),
                "final_avg_trust_selected": data.get("final_avg_trust_selected"),
                "final_avg_consistency_selected": data.get("final_avg_consistency_selected"),
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("No runs found with final_summary.json in results/logs")
    return df


def filter_latest_campaign(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df = df[
        (df["partition_mode"] == TARGET_PARTITION)
        & (df["attack_type"] == TARGET_ATTACK)
        & (df["malicious_ratio"] == TARGET_MR)
        & (df["partition_alpha"].isin(TARGET_ALPHAS))
        & (df["method"].isin(TARGET_METHODS))
    ].copy()

    # ordena por timestamp e mantém os 3 mais recentes por (alpha, method)
    df = df.sort_values(["partition_alpha", "method", "timestamp"])
    df = (
        df.groupby(["partition_alpha", "method"], group_keys=False)
        .tail(3)
        .reset_index(drop=True)
    )

    return df


def build_group_summary(df: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["partition_alpha", "method"]

    rows = []
    for keys, g in df.groupby(group_cols, dropna=False):
        row = dict(zip(group_cols, keys))

        acc_mean = safe_mean(g["final_global_accuracy"])
        acc_std = safe_std(g["final_global_accuracy"])
        f1_mean = safe_mean(g["final_global_macro_f1"])
        f1_std = safe_std(g["final_global_macro_f1"])
        bacc_mean = safe_mean(g["final_global_balanced_accuracy"])
        bacc_std = safe_std(g["final_global_balanced_accuracy"])
        loss_mean = safe_mean(g["final_global_loss"])
        loss_std = safe_std(g["final_global_loss"])

        row.update(
            {
                "n_runs": len(g),
                "accuracy_mean": acc_mean,
                "accuracy_std": acc_std,
                "macro_f1_mean": f1_mean,
                "macro_f1_std": f1_std,
                "balanced_accuracy_mean": bacc_mean,
                "balanced_accuracy_std": bacc_std,
                "loss_mean": loss_mean,
                "loss_std": loss_std,
                "accuracy_pm": fmt_pm(acc_mean, acc_std),
                "macro_f1_pm": fmt_pm(f1_mean, f1_std),
                "balanced_accuracy_pm": fmt_pm(bacc_mean, bacc_std),
                "loss_pm": fmt_pm(loss_mean, loss_std),
            }
        )
        rows.append(row)

    summary_df = pd.DataFrame(rows)
    method_order = {"fedavg": 0, "trust_aware": 1, "hybrid_trust_trimmed_mean": 2}
    summary_df["method_order"] = summary_df["method"].map(method_order).fillna(99)

    return summary_df.sort_values(["partition_alpha", "method_order"]).reset_index(drop=True)


def build_paper_table(summary_df: pd.DataFrame) -> str:
    method_label = {
        "fedavg": "FedAvg",
        "trust_aware": "Trust-aware",
        "hybrid_trust_trimmed_mean": "Hybrid",
    }

    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(
        r"\caption{Final global performance under sign-flip attacks with malicious ratio $0.4$ and partial participation (9/30 clients). Results are reported as mean $\pm$ standard deviation across three random seeds.}"
    )
    lines.append(r"\label{tab:dirichlet_robustness_v170}")
    lines.append(r"\begin{tabular}{llcc}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Partition} & \textbf{Method} & \textbf{Accuracy} & \textbf{Macro-F1} \\")
    lines.append(r"\midrule")

    alphas = [0.1, 1.0]
    for i, alpha in enumerate(alphas):
        block = summary_df[summary_df["partition_alpha"] == alpha].copy()
        if block.empty:
            continue

        best_acc = block["accuracy_mean"].max()
        best_f1 = block["macro_f1_mean"].max()

        for _, row in block.iterrows():
            part_label = f"Dirichlet ($\\alpha={alpha:.1f}$)"
            mlabel = method_label[row["method"]]

            acc_txt = row["accuracy_pm"]
            f1_txt = row["macro_f1_pm"]

            if row["accuracy_mean"] == best_acc:
                acc_txt = r"\mathbf{" + acc_txt + "}"
            if row["macro_f1_mean"] == best_f1:
                f1_txt = r"\mathbf{" + f1_txt + "}"

            lines.append(f"{part_label} & {mlabel} & ${acc_txt}$ & ${f1_txt}$ \\\\")

        if i < len(alphas) - 1:
            lines.append(r"\midrule")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    lines.append("")

    return "\n".join(lines)


def main() -> None:
    OUT_SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    OUT_TABLE_DIR.mkdir(parents=True, exist_ok=True)

    df_all = collect_runs()
    df_campaign = filter_latest_campaign(df_all)
    df_summary = build_group_summary(df_campaign)

    campaign_csv = OUT_SUMMARY_DIR / "hybrid_v170_latest_campaign_runs.csv"
    summary_csv = OUT_SUMMARY_DIR / "hybrid_v170_latest_campaign_summary.csv"
    paper_tex = OUT_TABLE_DIR / "hybrid_v170_latest_campaign_paper_table.tex"

    df_campaign.to_csv(campaign_csv, index=False)
    df_summary.to_csv(summary_csv, index=False)
    paper_tex.write_text(build_paper_table(df_summary), encoding="utf-8")

    print(f"[OK] Saved: {campaign_csv}")
    print(f"[OK] Saved: {summary_csv}")
    print(f"[OK] Saved: {paper_tex}")

    print("\n=== Clean paper subset ===")
    print(df_summary[["partition_alpha", "method", "accuracy_pm", "macro_f1_pm", "n_runs"]].to_string(index=False))


if __name__ == "__main__":
    main()