from pathlib import Path
import yaml


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def deep_update(base: dict, override: dict) -> dict:
    result = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = deep_update(result[k], v)
        else:
            result[k] = v
    return result


def load_experiment_config(exp_path: str) -> dict:
    exp_cfg = load_yaml(exp_path)

    defaults_path = exp_cfg.get("defaults")
    if defaults_path:
        base_cfg = load_yaml(defaults_path)
    else:
        base_cfg = {}

    dataset_cfg = load_yaml(exp_cfg["dataset"])

    merged = deep_update(base_cfg, exp_cfg)
    merged["dataset_cfg"] = dataset_cfg
    return merged