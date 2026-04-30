import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=str, required=True)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    csv_path = run_dir / "round_metrics.csv"

    df = pd.read_csv(csv_path)

    plt.figure()
    plt.plot(df["round"], df["global_accuracy"], marker="o")
    plt.xlabel("Round")
    plt.ylabel("Global accuracy")
    plt.title("FedAvg convergence on UCI HAR")
    plt.grid(True)

    out_path = run_dir / "convergence_accuracy.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()