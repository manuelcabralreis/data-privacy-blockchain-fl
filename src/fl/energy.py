from typing import Dict, List


def initialize_client_energy(num_clients: int, config) -> Dict[int, float]:
    """
    Initialize per-client energy budgets.
    Client IDs are assumed to be 1..num_clients.
    """
    energy_cfg = config.get("energy", {})

    enabled = energy_cfg.get("enabled", False)
    initial_budget = float(energy_cfg.get("initial_budget", 100.0))

    if not enabled:
        # Still initialize for consistent logging / compatibility
        return {client_id: float("inf") for client_id in range(1, num_clients + 1)}

    return {
        client_id: initial_budget
        for client_id in range(1, num_clients + 1)
    }


def get_energy_eligible_clients(
    candidate_client_ids: List[int],
    client_energy: Dict[int, float],
    config
) -> List[int]:
    """
    Filter clients that still have enough energy to participate.
    """
    energy_cfg = config.get("energy", {})
    enabled = energy_cfg.get("enabled", False)

    if not enabled:
        return list(candidate_client_ids)

    min_energy_to_participate = float(energy_cfg.get("min_energy_to_participate", 1.0))

    eligible = [
        client_id
        for client_id in candidate_client_ids
        if client_energy.get(client_id, 0.0) >= min_energy_to_participate
    ]

    return eligible


def consume_energy_for_selected_clients(
    selected_client_ids: List[int],
    client_energy: Dict[int, float],
    config
):
    """
    Deduct per-round energy cost from selected clients.
    """
    energy_cfg = config.get("energy", {})
    enabled = energy_cfg.get("enabled", False)

    if not enabled:
        return

    cost_per_round = float(energy_cfg.get("cost_per_round", 5.0))

    for client_id in selected_client_ids:
        current = float(client_energy.get(client_id, 0.0))
        new_value = max(0.0, current - cost_per_round)
        client_energy[client_id] = new_value


def get_energy_summary(client_energy: Dict[int, float]):
    finite_values = [v for v in client_energy.values() if v != float("inf")]

    if len(finite_values) == 0:
        return {
            "avg_energy": None,
            "min_energy": None,
            "max_energy": None,
            "num_depleted_clients": 0,
        }

    avg_energy = sum(finite_values) / len(finite_values)
    min_energy = min(finite_values)
    max_energy = max(finite_values)
    num_depleted_clients = sum(1 for v in finite_values if v <= 0.0)

    return {
        "avg_energy": avg_energy,
        "min_energy": min_energy,
        "max_energy": max_energy,
        "num_depleted_clients": num_depleted_clients,
    }