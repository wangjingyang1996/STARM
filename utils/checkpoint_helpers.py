from __future__ import annotations

import logging
from pathlib import Path
from typing import Mapping

import torch

logger = logging.getLogger(__name__)


def clean_state_dict(state_dict: Mapping[str, object]) -> dict[str, object]:
    if not state_dict:
        return state_dict

    has_prefix = any(k.startswith("_orig_mod.") for k in state_dict.keys())
    if not has_prefix:
        return state_dict

    cleaned: dict[str, object] = {}
    for key, value in state_dict.items():
        if key.startswith("_orig_mod."):
            new_key = key[len("_orig_mod.") :]
            cleaned[new_key] = value
        else:
            cleaned[key] = value
    return cleaned


def load_checkpoint(path: str | Path, device: str = "cpu") -> dict[str, object]:
    checkpoint_path = Path(path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    if "model" not in checkpoint:
        if all(isinstance(v, torch.Tensor) for v in checkpoint.values()):
            logger.info(
                "Loaded raw state dict from %s, wrapping in 'model' key",
                checkpoint_path,
            )
            return {"model": clean_state_dict(checkpoint)}
        raise KeyError(
            "Checkpoint missing 'model' key and doesn't appear to be a raw state dict: "
            f"{checkpoint_path}"
        )

    checkpoint["model"] = clean_state_dict(checkpoint["model"])
    logger.info("Loaded checkpoint from %s", checkpoint_path)
    return checkpoint


def load_model_weights(
    model: torch.nn.Module,
    checkpoint_path: str | Path,
    device: str = "cpu",
    strict: bool = True,
) -> dict[str, object]:
    checkpoint = load_checkpoint(checkpoint_path, device=device)
    state_dict = checkpoint["model"]

    if not strict:
        model_state = model.state_dict()
        filtered_state: dict[str, torch.Tensor] = {}
        for k, v in state_dict.items():
            if k in model_state and isinstance(v, torch.Tensor):
                if model_state[k].shape == v.shape:
                    filtered_state[k] = v
        state_dict = filtered_state

    result = model.load_state_dict(state_dict, strict=False)
    missing_keys = result.missing_keys
    unexpected_keys = result.unexpected_keys

    if missing_keys:
        msg = f"Missing keys when loading {checkpoint_path}: {missing_keys}"
        if strict:
            raise RuntimeError(msg)
        logger.warning(msg)

    if unexpected_keys:
        msg = f"Unexpected keys when loading {checkpoint_path}: {unexpected_keys}"
        if strict:
            raise RuntimeError(msg)
        logger.warning(msg)

    if not missing_keys and not unexpected_keys:
        logger.info("Successfully loaded all weights from %s", checkpoint_path)

    return checkpoint


__all__ = [
    "load_checkpoint",
    "load_model_weights",
    "clean_state_dict",
]
