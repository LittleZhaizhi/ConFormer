"""Atomic weight saving and explicit checkpoint identity for Tokyo models."""


def save_weights(model, path):
    import torch

    state = model.state_dict()
    variant = getattr(model, "variant", "full")
    payload = state if variant == "full" else {"variant": variant, "state_dict": state}
    temporary = path.with_suffix(".pt.tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def read_weights(path, expected_variant="full"):
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid Tokyo checkpoint: {path}")
    if "variant" in payload or "state_dict" in payload:
        variant, state = payload.get("variant"), payload.get("state_dict")
        if not isinstance(variant, str) or not isinstance(state, dict):
            raise ValueError(f"Invalid Tokyo checkpoint metadata: {path}")
    else:
        variant, state = "full", payload
    if variant != expected_variant:
        raise ValueError(f"Checkpoint variant is {variant!r}, requested {expected_variant!r}: {path}")
    return state
