import random

from src.fl.energy import get_energy_eligible_clients


def select_clients(num_clients, client_fraction, min_clients, round_idx, seed=42, client_energy=None, config=None):
    """
    Random client selection with optional energy-aware eligibility filtering.
    Client IDs are assumed to be 1..num_clients.
    """
    rng = random.Random(seed + round_idx)

    all_clients = list(range(1, num_clients + 1))

    target_k = max(min_clients, int(num_clients * client_fraction))
    target_k = min(target_k, num_clients)

    shuffled = all_clients[:]
    rng.shuffle(shuffled)

    # Over-sample slightly so energy filtering still has enough clients
    oversample_k = min(num_clients, max(target_k, int(target_k * 1.5)))
    candidate_clients = shuffled[:oversample_k]

    if client_energy is not None and config is not None:
        eligible_candidates = get_energy_eligible_clients(
            candidate_client_ids=candidate_clients,
            client_energy=client_energy,
            config=config,
        )
    else:
        eligible_candidates = candidate_clients

    if len(eligible_candidates) >= target_k:
        selected = eligible_candidates[:target_k]
    else:
        # Fallback: scan the remaining shuffled clients for more eligible ones
        remaining = shuffled[oversample_k:]

        for client_id in remaining:
            if client_id in eligible_candidates:
                continue

            if client_energy is None or config is None:
                eligible = True
            else:
                eligible = client_id in get_energy_eligible_clients(
                    candidate_client_ids=[client_id],
                    client_energy=client_energy,
                    config=config,
                )

            if eligible:
                eligible_candidates.append(client_id)

            if len(eligible_candidates) >= target_k:
                break

        selected = eligible_candidates

    return selected