from collections.abc import Mapping


def _candidate_keys(key):
    yield key
    parts = key.split(".")
    for index, part in enumerate(parts):
        if part == "linear":
            candidate = parts.copy()
            candidate[index] = "_flax_linear"
            yield ".".join(candidate)
        elif part == "embedding":
            candidate = parts.copy()
            candidate[index] = "_flax_embedding"
            yield ".".join(candidate)


def extract_official_imf_state(checkpoint, checkpoint_key="model", target_keys=None):
    """Return iMF weights in the namespace used by the Grounded wrapper."""
    if not isinstance(checkpoint, Mapping):
        raise TypeError(f"iMF checkpoint must be a mapping, got {type(checkpoint).__name__}")

    if checkpoint_key in checkpoint:
        state = checkpoint[checkpoint_key]
    elif "state_dict" in checkpoint:
        state = checkpoint["state_dict"]
    elif any(str(key).startswith(("net.", "module.net.", "model.net.")) for key in checkpoint):
        state = checkpoint
    else:
        available = ", ".join(sorted(map(str, checkpoint.keys()))[:12])
        raise KeyError(
            f"Cannot find iMF weights under '{checkpoint_key}' or 'state_dict'. "
            f"Available top-level keys: {available}"
        )

    if not isinstance(state, Mapping):
        raise TypeError(f"Checkpoint entry '{checkpoint_key}' must be a state dict")

    converted = {}
    for raw_key, value in state.items():
        key = str(raw_key)
        for prefix in ("module.", "_orig_mod."):
            if key.startswith(prefix):
                key = key[len(prefix) :]
        if key.startswith("model.net."):
            key = key[len("model.") :]

        candidates = list(_candidate_keys(key))
        if target_keys is not None:
            matches = [candidate for candidate in candidates if candidate in target_keys]
            if len(matches) > 1:
                raise RuntimeError(f"Ambiguous iMF checkpoint key '{key}': {matches}")
            if matches:
                key = matches[0]
        else:
            # TorchLinear/TorchEmbedding own the final nested field in official weights.
            parts = key.split(".")
            if len(parts) >= 2 and parts[-2] == "linear":
                parts[-2] = "_flax_linear"
            elif len(parts) >= 2 and parts[-2] == "embedding":
                parts[-2] = "_flax_embedding"
            key = ".".join(parts)
        converted[key] = value
    return converted


def validate_official_imf_load(missing, unexpected):
    """Allow only the unused v-head omitted by released inference checkpoints."""
    invalid_missing = [key for key in missing if not key.startswith("net.v_final_layer.")]
    if invalid_missing or unexpected:
        raise RuntimeError(
            "Official iMF checkpoint does not match the Grounded architecture: "
            f"missing={invalid_missing[:10]}, unexpected={list(unexpected)[:10]}"
        )
