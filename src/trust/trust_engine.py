import torch


class TrustEngine:
    def __init__(self, client_ids, config):
        trust_cfg = config.get("trust", {})

        self.tau0 = trust_cfg.get("tau0", 0.8)
        self.tau_min = trust_cfg.get("tau_min", 0.05)
        self.tau_max = trust_cfg.get("tau_max", 1.0)
        self.beta = trust_cfg.get("beta", 0.2)
        self.kappa = trust_cfg.get("kappa", 1.0)

        self.trust = {
            int(client_id): float(self.tau0)
            for client_id in client_ids
        }

    def get_trust(self, client_id):
        return self.trust.get(int(client_id), self.tau0)

    def get_all_trust(self):
        return dict(self.trust)

    def flatten_update(self, update_state):
        vectors = []

        for key, tensor in update_state.items():
            if torch.is_floating_point(tensor):
                vectors.append(tensor.detach().flatten().cpu())

        if not vectors:
            return torch.tensor([])

        return torch.cat(vectors)

    def compute_consistency_scores(self, client_updates):
        """
        client_updates:
            dict client_id -> update_state_dict

        Returns:
            dict client_id -> consistency score phi in [0,1]
        """
        client_ids = list(client_updates.keys())

        flat_updates = {
            cid: self.flatten_update(client_updates[cid])
            for cid in client_ids
        }

        stacked = torch.stack([flat_updates[cid] for cid in client_ids], dim=0)

        reference = torch.median(stacked, dim=0).values

        distances = {}
        for cid in client_ids:
            diff = flat_updates[cid] - reference
            distances[cid] = torch.norm(diff, p=2).item()

        # Normalize distances to avoid excessively sharp penalties
        max_dist = max(distances.values()) if distances else 1.0
        max_dist = max(max_dist, 1e-12)

        consistency = {}
        for cid, dist in distances.items():
            normalized_dist = dist / max_dist
            phi = 1.0 / (1.0 + self.kappa * normalized_dist)
            consistency[cid] = float(phi)

        return consistency

    def update_trust(self, consistency_scores):
        """
        EMA update:
            tau_{t+1} = (1-beta) tau_t + beta phi_t
        """
        for cid, phi in consistency_scores.items():
            old_tau = self.get_trust(cid)
            new_tau = (1.0 - self.beta) * old_tau + self.beta * phi
            new_tau = max(self.tau_min, min(self.tau_max, new_tau))
            self.trust[int(cid)] = float(new_tau)