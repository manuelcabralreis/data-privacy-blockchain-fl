from pathlib import Path
import json
import pandas as pd


RUN_PREFIX = "energy_stress_v151"
KEEP_LAST_N_PER_SCENARIO = 3


def main():
    logs_root = Path("results/logs")
    output_dir = Path("results/summaries")
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []

    for summary_path in logs_root.glob("*/final_summary.json"):
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)

        run_id = summary.get("run_id", "")
        if not run_id.startswith(RUN_PREFIX):
            continue

        run_dir = summary_path.parent
        config_path = run_dir / "run_config.json"

        scenario = "unknown"
        seed = None
        initial_budget = None
        cost_per_round = None
        min_energy_to_participate = None

        if config_path.exists():
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)

            seed = cfg.get("seed")
            energy_cfg = cfg.get("energy", {})
            scenario = energy_cfg.get("scenario", "unknown")
            initial_budget = energy_cfg.get("initial_budget")
            cost_per_round = energy_cfg.get("cost_per_round")
            min_energy_to_participate = energy_cfg.get("min_energy_to_participate")

        row = {
            "run_id": run_id,
            "run_dir": str(run_dir),
            "run_timestamp": run_dir.stat().st_mtime,
            "scenario": scenario,
            "seed": seed,
            "energy_enabled": summary.get("energy_enabled"),
            "accuracy": summary.get("final_global_accuracy"),
            "macro_f1": summary.get("final_global_macro_f1"),
            "balanced_accuracy": summary.get("final_global_balanced_accuracy"),
            "loss": summary.get("final_global_loss"),
            "final_avg_energy": summary.get("final_avg_energy"),
            "final_min_energy": summary.get("final_min_energy"),
            "final_max_energy": summary.get("final_max_energy"),
            "final_num_depleted_clients": summary.get("final_num_depleted_clients"),
            "initial_budget": initial_budget,
            "cost_per_round": cost_per_round,
            "min_energy_to_participate": min_energy_to_participate,
        }

        round_metrics_path = run_dir / "round_metrics.csv"
        if round_metrics_path.exists():
            rm = pd.read_csv(round_metrics_path)
            row["avg_selected_clients"] = rm["selected_clients"].mean()
            row["min_selected_clients"] = rm["selected_clients"].min()
            row["avg_depleted_clients"] = rm["num_depleted_clients"].mean()
            row["max_depleted_clients"] = rm["num_depleted_clients"].max()
            row["avg_round_energy"] = rm["avg_energy"].dropna().mean() if "avg_energy" in rm else None
        else:
            row["avg_selected_clients"] = None
            row["min_selected_clients"] = None
            row["avg_depleted_clients"] = None
            row["max_depleted_clients"] = None
            row["avg_round_energy"] = None

        rows.append(row)

    df = pd.DataFrame(rows)

    if df.empty:
        print("No energy stress v151 runs found.")
        return

    # Keep only the most recent N runs per scenario.
    df = (
        df.sort_values(["scenario", "run_timestamp"], ascending=[True, False])
          .groupby("scenario", group_keys=False)
          .head(KEEP_LAST_N_PER_SCENARIO)
          .copy()
    )

    scenario_order = {"off": 0, "mild": 1, "moderate": 2, "severe": 3}
    df["order"] = df["scenario"].map(scenario_order)
    df = df.sort_values(["order", "seed"]).drop(columns=["order"])

    all_path = output_dir / "energy_stress_all_runs_v151_latest3.csv"
    df.to_csv(all_path, index=False)

    agg = (
        df
        .groupby("scenario")
        .agg(
            n_runs=("run_id", "count"),
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            balanced_accuracy_std=("balanced_accuracy", "std"),
            loss_mean=("loss", "mean"),
            loss_std=("loss", "std"),
            final_avg_energy_mean=("final_avg_energy", "mean"),
            final_min_energy_mean=("final_min_energy", "mean"),
            final_num_depleted_clients_mean=("final_num_depleted_clients", "mean"),
            avg_selected_clients_mean=("avg_selected_clients", "mean"),
            min_selected_clients_mean=("min_selected_clients", "mean"),
            avg_depleted_clients_mean=("avg_depleted_clients", "mean"),
            max_depleted_clients_mean=("max_depleted_clients", "mean"),
        )
        .reset_index()
    )

    agg["order"] = agg["scenario"].map(scenario_order)
    agg = agg.sort_values("order").drop(columns=["order"])

    summary_path = output_dir / "energy_stress_summary_v151_latest3.csv"
    agg.to_csv(summary_path, index=False)

    # Also overwrite canonical path so plot script continues to work.
    canonical_summary_path = output_dir / "energy_stress_summary_v151.csv"
    agg.to_csv(canonical_summary_path, index=False)

    print(f"Saved: {all_path}")
    print(f"Saved: {summary_path}")
    print(f"Saved: {canonical_summary_path}")

    print("\nEnergy stress summary v1.5.1, latest 3 runs per scenario:")
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()