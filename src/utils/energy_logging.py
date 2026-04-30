from pathlib import Path
import json


def save_energy_history(run_dir, energy_history):
    run_dir = Path(run_dir)
    out_path = run_dir / "energy_history.json"

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(energy_history, f, indent=2)

    print(f"Saved energy history: {out_path}")