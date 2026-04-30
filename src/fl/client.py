from copy import deepcopy

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.attacks.update_attacks import (
    state_dict_difference,
    apply_update_attack,
    apply_update_to_global,
)


class FLClient:
    def __init__(self, client_id, model_fn, train_dataset, test_dataset, config, device="cpu"):
        self.client_id = int(client_id)
        self.model_fn = model_fn
        self.train_dataset = train_dataset
        self.test_dataset = test_dataset
        self.config = config
        self.device = device

        self.batch_size = config["training"]["batch_size"]
        self.local_epochs = config["training"]["local_epochs"]
        self.lr = config["training"]["learning_rate"]
        self.optimizer_name = config["training"].get("optimizer", "adam").lower()

        self.is_malicious = False

    def set_malicious(self, is_malicious: bool):
        self.is_malicious = is_malicious

    def set_global_weights(self, global_state_dict):
        self.global_state_before_training = deepcopy(global_state_dict)

        self.model = self.model_fn().to(self.device)
        self.model.load_state_dict(deepcopy(global_state_dict))

    def _build_optimizer(self):
        if self.optimizer_name == "sgd":
            return torch.optim.SGD(self.model.parameters(), lr=self.lr, momentum=0.9)

        return torch.optim.Adam(self.model.parameters(), lr=self.lr)

    def local_train(self):
        train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True
        )

        criterion = nn.CrossEntropyLoss()
        optimizer = self._build_optimizer()

        self.model.train()
        total_loss = 0.0
        total_samples = 0

        prox_mu = self.config.get("fedprox", {}).get("mu", 0.0)
        use_fedprox = self.config["method"]["name"].lower() == "fedprox"

        global_params = None
        if use_fedprox and prox_mu > 0:
            global_params = {
                name: param.detach().clone()
                for name, param in self.model.named_parameters()
            }

        for _ in range(self.local_epochs):
            for X, y in train_loader:
                X = X.to(self.device)
                y = y.to(self.device)

                optimizer.zero_grad()
                logits = self.model(X)
                loss = criterion(logits, y)

                if use_fedprox and prox_mu > 0:
                    prox_term = 0.0
                    for name, param in self.model.named_parameters():
                        prox_term = prox_term + torch.sum((param - global_params[name]) ** 2)
                    loss = loss + (prox_mu / 2.0) * prox_term

                loss.backward()
                optimizer.step()

                batch_size = y.size(0)
                total_loss += loss.item() * batch_size
                total_samples += batch_size

        clean_local_state = deepcopy(self.model.state_dict())
        clean_update = state_dict_difference(clean_local_state, self.global_state_before_training)

        local_state = clean_local_state
        submitted_update = clean_update

        attack_cfg = self.config.get("attacks", {})
        attacks_enabled = attack_cfg.get("enabled", False)

        if attacks_enabled and self.is_malicious:
            submitted_update = apply_update_attack(
                update_state=clean_update,
                attack_type=attack_cfg.get("type", "none"),
                scale_factor=attack_cfg.get("scale_factor", 5.0),
                noise_std=attack_cfg.get("noise_std", 0.1),
            )

            local_state = apply_update_to_global(
                self.global_state_before_training,
                submitted_update
            )

        avg_loss = total_loss / max(total_samples, 1)

        return deepcopy(local_state), len(self.train_dataset), {
            "client_id": self.client_id,
            "local_loss": avg_loss,
            "is_malicious": self.is_malicious,
            "submitted_update": submitted_update,
        }