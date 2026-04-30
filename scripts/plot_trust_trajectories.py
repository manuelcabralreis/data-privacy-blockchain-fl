import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=str, required=True)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    trust_path = run_dir / "trust_metrics.csv"

    if not trust_path.exists():
        raise FileNotFoundError(f"Missing trust_metrics.csv in {run_dir}")

    df = pd.read_csv(trust_path)

    plt.figure(figsize=(8, 5))

    for client_id in sorted(df["client_id"].unique()):
        c = df[df["client_id"] == client_id].sort_values("round")
        is_malicious = bool(c["is_malicious"].iloc[0])

        label = f"C{client_id}"
        linestyle = "--" if is_malicious else "-"

        plt.plot(
            c["round"],
            c["trust_after"],
            linestyle=linestyle,
            alpha=0.7,
            label=label if is_malicious else None,
        )

    plt.xlabel("Round")
    plt.ylabel("Trust score")
    plt.title("Trust trajectories")
    plt.ylim(0, 1.05)
    plt.grid(True)

    out_path = run_dir / "trust_trajectories.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()