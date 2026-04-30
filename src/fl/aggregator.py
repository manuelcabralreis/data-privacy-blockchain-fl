from __future__ import annotations

from typing import Any, Dict, List, Tuple

import torch


StateDict = Dict[str, torch.Tensor]
ClientPayload = Dict[str, Any]
TuplePayload = Tuple[StateDict, float]


# ============================================================
# Helpers
# ============================================================

def _is_floating_tensor(x: torch.Tensor) -> bool:
    return torch.is_tensor(x) and torch.is_floating_point(x)


def _all_finite_state(state: StateDict) -> bool:
    for value in state.values():
        if _is_floating_tensor(value) and not torch.isfinite(value).all():
            return False
    return True


def _clone_nonfloat_tensor(x: torch.Tensor) -> torch.Tensor:
    return x.clone() if torch.is_tensor(x) else x


def _normalise_weights(weights: torch.Tensor) -> torch.Tensor:
    weights = torch.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)
    weights = torch.clamp(weights, min=0.0)

    if weights.numel() == 0:
        raise ValueError("Cannot normalise an empty weight vector.")

    s = weights.sum().item()
    if s <= 0:
        return torch.ones_like(weights) / weights.numel()

    return weights / weights.sum()


def _get_state(payload: ClientPayload) -> StateDict:
    for key in ("state", "state_dict", "model_state", "weights", "params"):
        if key in payload:
            return payload[key]
    raise KeyError("Client payload does not contain a model state dict.")


def _get_num_samples(payload: ClientPayload) -> float:
    for key in ("num_samples", "n_samples", "samples", "num_train"):
        if key in payload:
            return float(payload[key])
    return 1.0


def _get_client_id(payload: ClientPayload, default: int) -> int:
    for key in ("client_id", "id", "cid"):
        if key in payload:
            return int(payload[key])
    return int(default)


def _get_trust(payload: ClientPayload) -> float:
    for key in ("trust", "trust_score", "trust_weight", "weight"):
        if key in payload and payload[key] is not None:
            return float(payload[key])
    return 1.0


def _state_dict_difference(local_state: StateDict, global_state: StateDict) -> StateDict:
    diff: StateDict = {}

    for key, global_value in global_state.items():
        if _is_floating_tensor(global_value):
            diff[key] = local_state[key].to(global_value.device) - global_value
        else:
            diff[key] = _clone_nonfloat_tensor(global_value)

    return diff


def _apply_update_to_global(global_state: StateDict, update: StateDict) -> StateDict:
    new_state: StateDict = {}

    for key, global_value in global_state.items():
        if _is_floating_tensor(global_value):
            new_state[key] = global_value + update[key].to(global_value.device)
        else:
            new_state[key] = _clone_nonfloat_tensor(global_value)

    return new_state


def _tuple_payloads_to_client_payloads(tuple_payloads: List[TuplePayload]) -> List[ClientPayload]:
    """
    Convert legacy tuple payloads [(state_dict, num_samples), ...]
    into the dict payload format used elsewhere.
    """
    converted: List[ClientPayload] = []

    for idx, item in enumerate(tuple_payloads, start=1):
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError(
                "Expected tuple payloads as (state_dict, num_samples)."
            )

        state, num_samples = item
        converted.append({
            "client_id": idx,
            "state": state,
            "num_samples": float(num_samples),
        })

    return converted


def _weighted_average_states_from_payloads(
    client_payloads: List[ClientPayload],
    weights: torch.Tensor,
) -> StateDict:
    if not client_payloads:
        raise ValueError("No client payloads provided.")

    states = [_get_state(p) for p in client_payloads]
    weights = _normalise_weights(weights)

    aggregated: StateDict = {}

    for key in states[0].keys():
        ref = states[0][key]

        if not _is_floating_tensor(ref):
            aggregated[key] = _clone_nonfloat_tensor(ref)
            continue

        out = torch.zeros_like(ref)
        for w, state in zip(weights, states):
            out = out + state[key].to(ref.device) * w.to(ref.device)

        aggregated[key] = out

    return aggregated


def _weighted_average_updates_from_payloads(
    global_state_dict: StateDict,
    client_payloads: List[ClientPayload],
    weights: torch.Tensor,
) -> StateDict:
    if not client_payloads:
        raise ValueError("No client payloads provided.")

    weights = _normalise_weights(weights)
    states = [_get_state(p) for p in client_payloads]
    updates = [_state_dict_difference(state, global_state_dict) for state in states]

    aggregated_update: StateDict = {}

    for key, global_value in global_state_dict.items():
        if not _is_floating_tensor(global_value):
            aggregated_update[key] = _clone_nonfloat_tensor(global_value)
            continue

        out = torch.zeros_like(global_value)
        for w, update in zip(weights, updates):
            out = out + update[key].to(global_value.device) * w.to(global_value.device)

        aggregated_update[key] = out

    return _apply_update_to_global(global_state_dict, aggregated_update)


# ============================================================
# Baselines expected by current server.py
# API:
#   fedavg_aggregate(global_state_dict, tuple_payloads, **kwargs) -> StateDict
#   trimmed_mean_aggregate(global_state_dict, tuple_payloads, trim_ratio=..., **kwargs) -> StateDict
# ============================================================

def fedavg_aggregate(
    global_state_dict: StateDict,
    tuple_payloads: List[TuplePayload],
    **kwargs,
) -> StateDict:
    """
    Compatible with current server.py:
        fedavg_aggregate(self.global_state, tuple_payloads)
    """
    client_payloads = _tuple_payloads_to_client_payloads(tuple_payloads)

    sample_counts = torch.tensor(
        [_get_num_samples(p) for p in client_payloads],
        dtype=torch.float32,
    )
    sample_counts = torch.clamp(sample_counts, min=1.0)
    weights = _normalise_weights(sample_counts)

    # For FedAvg in your code path, local states are already full model states.
    return _weighted_average_states_from_payloads(client_payloads, weights)


def trimmed_mean_aggregate(
    global_state_dict: StateDict,
    tuple_payloads: List[TuplePayload],
    trim_ratio: float = 0.1,
    **kwargs,
) -> StateDict:
    """
    Compatible with current server.py:
        trimmed_mean_aggregate(self.global_state, tuple_payloads, trim_ratio=...)
    """
    client_payloads = _tuple_payloads_to_client_payloads(tuple_payloads)
    states = [_get_state(p) for p in client_payloads]

    if not states:
        raise ValueError("trimmed_mean_aggregate received no client payloads.")

    n_clients = len(states)
    trim_k = int(trim_ratio * n_clients)

    if 2 * trim_k >= n_clients:
        trim_k = max(0, (n_clients - 1) // 2 - 1)

    aggregated: StateDict = {}

    for key in states[0].keys():
        ref = states[0][key]

        if not _is_floating_tensor(ref):
            aggregated[key] = _clone_nonfloat_tensor(ref)
            continue

        stacked = torch.stack([state[key].to(ref.device) for state in states], dim=0)

        if trim_k <= 0 or n_clients <= 2 * trim_k:
            aggregated[key] = stacked.mean(dim=0)
        else:
            sorted_values, _ = torch.sort(stacked, dim=0)
            trimmed = sorted_values[trim_k:n_clients - trim_k]
            aggregated[key] = trimmed.mean(dim=0)

    return aggregated


# ============================================================
# Trust-aware expected by current server.py
# API:
#   trust_aware_aggregate(
#       global_state_dict=...,
#       client_payloads=...,
#       trust_scores=...,
#       config=...,
#   ) -> (StateDict, aggregation_info)
# ============================================================

def trust_aware_aggregate(
    global_state_dict: StateDict,
    client_payloads: List[ClientPayload],
    trust_scores: Dict[int, float] | None = None,
    config: Dict[str, Any] | None = None,
    **kwargs,
) -> Tuple[StateDict, Dict[str, Any]]:
    if not client_payloads:
        raise ValueError("trust_aware_aggregate received no client payloads.")

    trust_scores = trust_scores or {}
    config = config or {}
    aggregation_cfg = config.get("aggregation", {})

    w_min = float(aggregation_cfg.get("w_min", 0.02))
    w_max = float(aggregation_cfg.get("w_max", 0.35))

    num_samples = torch.tensor(
        [_get_num_samples(payload) for payload in client_payloads],
        dtype=torch.float32,
    )
    data_weights = _normalise_weights(torch.clamp(num_samples, min=1.0))

    trust_values = []
    for i, payload in enumerate(client_payloads):
        cid = _get_client_id(payload, default=i + 1)
        value = trust_scores.get(cid, None)
        if value is None:
            value = _get_trust(payload)
        trust_values.append(float(value))

    trust_values = torch.tensor(trust_values, dtype=torch.float32)
    trust_values = torch.nan_to_num(trust_values, nan=1.0, posinf=1.0, neginf=0.0)
    trust_values = torch.clamp(trust_values, min=0.0)

    prelim = data_weights * trust_values
    normalized = _normalise_weights(prelim)
    clipped = torch.clamp(normalized, min=w_min, max=w_max)
    final_weights = _normalise_weights(clipped)

    new_state = _weighted_average_updates_from_payloads(
        global_state_dict=global_state_dict,
        client_payloads=client_payloads,
        weights=final_weights,
    )

    if not _all_finite_state(new_state):
        # Safe fallback to pure FedAvg over full states
        new_state = _weighted_average_states_from_payloads(client_payloads, data_weights)

    aggregation_info = {
        "weights": final_weights.detach().cpu().tolist(),
        "data_weights": data_weights.detach().cpu().tolist(),
        "trust_values": trust_values.detach().cpu().tolist(),
        "prelim_weights": prelim.detach().cpu().tolist(),
        "normalized_pre_clip": normalized.detach().cpu().tolist(),
        "clipped_weights": clipped.detach().cpu().tolist(),
        "w_min": w_min,
        "w_max": w_max,
    }

    return new_state, aggregation_info


# ============================================================
# Hybrid (already aligned conceptually; preserved and hardened)
# API:
#   hybrid_trust_trimmed_mean_aggregate(
#       global_state_dict=...,
#       client_payloads=...,
#       trust_scores=...,
#       config=...,
#   ) -> (StateDict, aggregation_info)
# ============================================================

def hybrid_trust_trimmed_mean_aggregate(
    global_state_dict: StateDict,
    client_payloads: List[ClientPayload],
    trust_scores: Dict[int, float] | None = None,
    config: Dict[str, Any] | None = None,
) -> Tuple[StateDict, Dict[str, Any]]:
    if not client_payloads:
        raise ValueError("hybrid_trust_trimmed_mean_aggregate received no client payloads.")

    trust_scores = trust_scores or {}
    config = config or {}
    aggregation_cfg = config.get("aggregation", {})

    trim_ratio = float(aggregation_cfg.get("trim_ratio", 0.2))
    trust_alpha = float(aggregation_cfg.get("trust_alpha", 4.0))
    w_min = float(aggregation_cfg.get("w_min", 0.01))
    w_max = float(aggregation_cfg.get("w_max", 0.45))
    max_abs_update = float(aggregation_cfg.get("max_abs_update", 10.0))

    n_clients = len(client_payloads)
    trim_k = int(trim_ratio * n_clients)

    if trim_k <= 0 and n_clients >= 5:
        trim_k = 1
    if 2 * trim_k >= n_clients:
        trim_k = max(0, (n_clients - 1) // 2 - 1)

    states = [_get_state(payload) for payload in client_payloads]

    num_samples = torch.tensor(
        [_get_num_samples(payload) for payload in client_payloads],
        dtype=torch.float32,
    )
    data_weights = _normalise_weights(torch.clamp(num_samples, min=1.0))

    trust_values = []
    for i, payload in enumerate(client_payloads):
        cid = _get_client_id(payload, default=i + 1)
        value = trust_scores.get(cid, None)
        if value is None:
            value = _get_trust(payload)
        trust_values.append(float(value))

    trust_values = torch.tensor(trust_values, dtype=torch.float32)
    trust_values = torch.nan_to_num(trust_values, nan=0.8, posinf=1.0, neginf=1e-6)
    trust_values = torch.clamp(trust_values, min=1e-6, max=1.0)

    prelim = data_weights * torch.pow(trust_values, trust_alpha)
    normalized = _normalise_weights(prelim)
    clipped = torch.clamp(normalized, min=w_min, max=w_max)
    final_weights = _normalise_weights(clipped)

    # Fallback uses trust-aware update aggregation
    fallback_state, fallback_info = trust_aware_aggregate(
        global_state_dict=global_state_dict,
        client_payloads=client_payloads,
        trust_scores=trust_scores,
        config=config,
    )
    fallback_update = _state_dict_difference(fallback_state, global_state_dict)

    updates = [
        _state_dict_difference(state, global_state_dict)
        for state in states
    ]

    weighted_update: StateDict = {}
    fallback_layers = 0
    nonfinite_layers = 0

    for key, global_value in global_state_dict.items():
        if not _is_floating_tensor(global_value):
            weighted_update[key] = fallback_update[key]
            continue

        stacked = torch.stack(
            [update[key].detach().clone().to(global_value.device) for update in updates],
            dim=0,
        )

        if not torch.isfinite(stacked).all():
            weighted_update[key] = fallback_update[key]
            nonfinite_layers += 1
            fallback_layers += 1
            continue

        flat = stacked.reshape(n_clients, -1)

        if trim_k > 0 and n_clients > 2 * trim_k:
            sorted_vals, sorted_idx = torch.sort(flat, dim=0)

            keep_idx = sorted_idx[trim_k:n_clients - trim_k, :]
            kept_vals = torch.gather(flat, 0, keep_idx)

            weights_device = final_weights.to(flat.device)
            kept_weights = weights_device[keep_idx]
            kept_weights = kept_weights / torch.clamp(
                kept_weights.sum(dim=0, keepdim=True),
                min=1e-12,
            )

            agg_flat = (kept_vals * kept_weights).sum(dim=0)
        else:
            weights_device = final_weights.to(flat.device)
            agg_flat = (flat * weights_device.view(-1, 1)).sum(dim=0)

        agg_flat = torch.clamp(
            agg_flat,
            min=-max_abs_update,
            max=max_abs_update,
        )

        if not torch.isfinite(agg_flat).all():
            weighted_update[key] = fallback_update[key]
            nonfinite_layers += 1
            fallback_layers += 1
        else:
            weighted_update[key] = agg_flat.reshape_as(global_value)

    new_state = _apply_update_to_global(global_state_dict, weighted_update)

    if not _all_finite_state(new_state):
        new_state = fallback_state
        fallback_layers = len(global_state_dict)

    aggregation_info = {
        "weights": final_weights.detach().cpu().tolist(),
        "data_weights": data_weights.detach().cpu().tolist(),
        "trust_values": trust_values.detach().cpu().tolist(),
        "prelim_weights": prelim.detach().cpu().tolist(),
        "normalized_pre_clip": normalized.detach().cpu().tolist(),
        "clipped_weights": clipped.detach().cpu().tolist(),
        "trim_ratio": trim_ratio,
        "trim_k": trim_k,
        "trust_alpha": trust_alpha,
        "w_min": w_min,
        "w_max": w_max,
        "max_abs_update": max_abs_update,
        "hybrid_fallback_layers": fallback_layers,
        "hybrid_nonfinite_layers": nonfinite_layers,
    }

    return new_state, aggregation_info