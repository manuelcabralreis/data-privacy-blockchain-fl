from pathlib import Path
import json
import pandas as pd


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def save_json(obj, path):
    ensure_dir(Path(path).parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def save_csv(rows, path):
    ensure_dir(Path(path).parent)
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)