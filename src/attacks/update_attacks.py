import torch


def apply_update_attack(update_state, attack_type="none", scale_factor=5.0, noise_std=0.1):
    """
    Applies an attack directly to a model update dictionary.

    attack_type:
        none
        sign_flip
        scaled
        random
    """
    attack_type = attack_type.lower()

    if attack_type == "none":
        return update_state

    attacked = {}

    for key, tensor in update_state.items():
        if not torch.is_floating_point(tensor):
            attacked[key] = tensor
            continue

        if attack_type == "sign_flip":
            attacked[key] = -tensor

        elif attack_type == "scaled":
            attacked[key] = scale_factor * tensor

        elif attack_type == "random":
            attacked[key] = torch.randn_like(tensor) * noise_std

        else:
            raise ValueError(f"Unknown attack_type: {attack_type}")

    return attacked


def state_dict_difference(local_state, global_state):
    update = {}

    for key in local_state.keys():
        if torch.is_floating_point(local_state[key]):
            update[key] = local_state[key] - global_state[key]
        else:
            update[key] = local_state[key]

    return update


def apply_update_to_global(global_state, update_state):
    new_state = {}

    for key in global_state.keys():
        if torch.is_floating_point(global_state[key]):
            new_state[key] = global_state[key] + update_state[key]
        else:
            new_state[key] = global_state[key]

    return new_state