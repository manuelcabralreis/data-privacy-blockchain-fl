from copy import deepcopy

import math
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, balanced_accuracy_score

from src.fl.aggregator import (
    fedavg_aggregate,
    trimmed_mean_aggregate,
    trust_aware_aggregate,
    hybrid_trust_trimmed_mean_aggregate,
)


class FLServer:
    def __init__(self, model_fn, global_test_dataset, config, device="cpu", trust_engine=None):
        self.model_fn = model_fn
        self.global_test_dataset = global_test_dataset
        self.config = config
        self.device = device
        self.trust_engine = trust_engine

        self.global_model = self.model_fn().to(self.device)
        self.global_state = deepcopy(self.global_model.state_dict())

    def select_clients(self, clients, round_idx):
        client_fraction = self.config["federated"]["client_fraction"]
        min_clients = self.config["federated"]["min_clients"]

        n_total = len(clients)
        n_select = max(min_clients, math.ceil(client_fraction * n_total))
        n_select = min(n_select, n_total)

        rng = np.random.default_rng(self.config["seed"] + round_idx)
        selected_indices = rng.choice(n_total, size=n_select, replace=False)

        return [clients[i] for i in selected_indices]

    def aggregate(self, client_payloads):
        method = self.config["method"]["name"].lower()

        aggregation_info = {}

        if method in ["fedavg", "fedprox"]:
            tuple_payloads = [
                (payload["state"], payload["num_samples"])
                for payload in client_payloads
            ]
            self.global_state = fedavg_aggregate(self.global_state, tuple_payloads)

        elif method == "trimmed_mean":
            tuple_payloads = [
                (payload["state"], payload["num_samples"])
                for payload in client_payloads
            ]
            trim_ratio = self.config.get("aggregation", {}).get("trim_ratio", 0.1)

            self.global_state = trimmed_mean_aggregate(
                self.global_state,
                tuple_payloads,
                trim_ratio=trim_ratio,
            )

        elif method == "trust_aware":
            if self.trust_engine is None:
                raise RuntimeError("trust_aware method requires a TrustEngine.")

            trust_scores = self.trust_engine.get_all_trust()

            self.global_state, aggregation_info = trust_aware_aggregate(
                global_state_dict=self.global_state,
                client_payloads=client_payloads,
                trust_scores=trust_scores,
                config=self.config,
            )

        elif method == "hybrid_trust_trimmed_mean":
            if self.trust_engine is None:
                raise RuntimeError("hybrid_trust_trimmed_mean method requires a TrustEngine.")

            trust_scores = self.trust_engine.get_all_trust()

            self.global_state, aggregation_info = hybrid_trust_trimmed_mean_aggregate(
                global_state_dict=self.global_state,
                client_payloads=client_payloads,
                trust_scores=trust_scores,
                config=self.config,
            )

        else:
            raise NotImplementedError(f"Aggregation method '{method}' not implemented.")

        self.global_model.load_state_dict(deepcopy(self.global_state))

        return aggregation_info

    def evaluate_global(self):
        loader = DataLoader(
            self.global_test_dataset,
            batch_size=self.config["training"]["batch_size"],
            shuffle=False,
        )

        criterion = nn.CrossEntropyLoss()
        self.global_model.eval()

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        all_preds = []
        all_targets = []

        with torch.no_grad():
            for X, y in loader:
                X = X.to(self.device)
                y = y.to(self.device)

                logits = self.global_model(X)
                loss = criterion(logits, y)

                preds = torch.argmax(logits, dim=1)

                batch_size = y.size(0)
                total_loss += loss.item() * batch_size
                total_correct += (preds == y).sum().item()
                total_samples += batch_size

                all_preds.extend(preds.cpu().numpy().tolist())
                all_targets.extend(y.cpu().numpy().tolist())

        avg_loss = total_loss / max(total_samples, 1)
        accuracy = total_correct / max(total_samples, 1)

        macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
        balanced_acc = balanced_accuracy_score(all_targets, all_preds)

        return {
            "global_loss": avg_loss,
            "global_accuracy": accuracy,
            "global_macro_f1": macro_f1,
            "global_balanced_accuracy": balanced_acc,
        }
