from copy import deepcopy
from tqdm import tqdm


TRUST_BASED_METHODS = {
    "trust_aware",
    "hybrid_trust_trimmed_mean",
}


class FLSimulator:
    def __init__(self, server, clients, config, trust_engine=None):
        self.server = server
        self.clients = clients
        self.config = config
        self.trust_engine = trust_engine

    def run(self):
        rounds = self.config["training"]["rounds"]
        method = self.config["method"]["name"].lower()
        is_trust_based = method in TRUST_BASED_METHODS

        round_logs = []
        trust_logs = []

        for round_idx in tqdm(range(rounds), desc="FL rounds"):
            selected_clients = self.server.select_clients(self.clients, round_idx)

            client_payloads = []
            local_losses = []
            malicious_selected = 0

            updates_for_trust = {}

            for client in selected_clients:
                client.set_global_weights(deepcopy(self.server.global_state))
                client_state, num_samples, local_metrics = client.local_train()

                client_payload = {
                    "client_id": client.client_id,
                    "state": client_state,
                    "num_samples": num_samples,
                    "is_malicious": local_metrics.get("is_malicious", False),
                }

                client_payloads.append(client_payload)
                local_losses.append(local_metrics["local_loss"])

                updates_for_trust[client.client_id] = local_metrics["submitted_update"]

                if local_metrics.get("is_malicious", False):
                    malicious_selected += 1

            consistency_scores = {}

            if is_trust_based and self.trust_engine is not None:
                trust_before = self.trust_engine.get_all_trust()
                consistency_scores = self.trust_engine.compute_consistency_scores(updates_for_trust)
                self.trust_engine.update_trust(consistency_scores)
                trust_after = self.trust_engine.get_all_trust()

                for client in selected_clients:
                    cid = client.client_id
                    trust_logs.append({
                        "round": round_idx + 1,
                        "client_id": cid,
                        "selected": True,
                        "is_malicious": client.is_malicious,
                        "trust_before": trust_before.get(cid),
                        "consistency_score": consistency_scores.get(cid),
                        "trust_after": trust_after.get(cid),
                    })

            aggregation_info = self.server.aggregate(client_payloads)
            eval_metrics = self.server.evaluate_global()

            avg_trust_selected = None
            avg_consistency_selected = None

            if is_trust_based and self.trust_engine is not None:
                selected_ids = [client.client_id for client in selected_clients]
                all_trust = self.trust_engine.get_all_trust()

                if selected_ids:
                    avg_trust_selected = (
                        sum(all_trust[cid] for cid in selected_ids)
                        / len(selected_ids)
                    )

                if consistency_scores and selected_ids:
                    valid_consistency = [
                        consistency_scores[cid]
                        for cid in selected_ids
                        if cid in consistency_scores
                    ]

                    if valid_consistency:
                        avg_consistency_selected = (
                            sum(valid_consistency)
                            / len(valid_consistency)
                        )

            round_log = {
                "round": round_idx + 1,
                "selected_clients": len(selected_clients),
                "malicious_selected": malicious_selected,
                "avg_local_loss": sum(local_losses) / max(len(local_losses), 1),
                "global_loss": eval_metrics["global_loss"],
                "global_accuracy": eval_metrics["global_accuracy"],
                "global_macro_f1": eval_metrics["global_macro_f1"],
                "global_balanced_accuracy": eval_metrics["global_balanced_accuracy"],
                "avg_trust_selected": avg_trust_selected,
                "avg_consistency_selected": avg_consistency_selected,
            }

            if aggregation_info:
                for key, value in aggregation_info.items():
                    if key not in round_log:
                        round_log[key] = value

            round_logs.append(round_log)

        return {
            "round_logs": round_logs,
            "trust_logs": trust_logs,
        }
