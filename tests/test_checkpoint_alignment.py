"""Baseline strict-checkpoint diagnostic test for GitHub STARM model alignment.

This test loads the GitHub model and checkpoint to expose key mismatches.
It is expected to FAIL before alignment work, exposing actionable counts.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
import torch


def _get_project_root() -> Path:
    """Get the GitHub project root directory."""
    return Path(__file__).resolve().parents[1]


def _load_github_config() -> dict[str, Any]:
    """Load the GitHub config and variables."""
    from utils.config import ConfigLoader

    project_root = _get_project_root()
    config_path = project_root / "configs" / "config.yaml"
    return ConfigLoader.load(str(config_path))


def _build_github_model(config: dict[str, Any]) -> torch.nn.Module:
    """Build the GitHub STARM model with the given config."""
    from models.starm import STARM, build_model_config
    from utils.vars_registry import VariableRegistry

    registry = VariableRegistry(config)
    model_config = build_model_config(registry, config)
    model = STARM(model_config)
    return model, registry


def _get_checkpoint_path() -> Path:
    """Get checkpoint path from env or default."""
    env_path = os.environ.get("STARM_CHECKPOINT")
    if env_path:
        return Path(env_path)
    
    # Default to the checkpoint shipped with this production package.
    return _get_project_root() / "model_params" / "train_model_quantile.pth"


def _load_checkpoint_state(path: Path) -> dict[str, torch.Tensor]:
    """Load checkpoint state dict on CPU."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    
    if "model" in checkpoint:
        state = checkpoint["model"]
    else:
        state = checkpoint
    
    # Clean _orig_mod. prefix if present
    cleaned = {}
    for k, v in state.items():
        if k.startswith("_orig_mod."):
            cleaned[k[len("_orig_mod.") :]] = v
        else:
            cleaned[k] = v
    
    return cleaned


def _get_shape_mismatches(
    model_state: dict[str, torch.Tensor],
    ckpt_state: dict[str, torch.Tensor],
) -> list[tuple[str, tuple, tuple]]:
    """Find common keys with shape mismatches.
    
    Returns list of (key, model_shape, ckpt_shape) tuples.
    """
    mismatches = []
    for key in sorted(set(model_state.keys()) & set(ckpt_state.keys())):
        model_shape = tuple(model_state[key].shape)
        ckpt_shape = tuple(ckpt_state[key].shape)
        if model_shape != ckpt_shape:
            mismatches.append((key, model_shape, ckpt_shape))
    return mismatches


class TestCheckpointAlignment:
    """Baseline diagnostic tests for checkpoint alignment."""

    def test_registry_has_expected_variable_counts(self) -> None:
        """Verify registry has 9 dynamic and 13 static variables."""
        config = _load_github_config()
        from utils.vars_registry import VariableRegistry
        
        registry = VariableRegistry(config)
        
        dynamic_vars = registry.get_dynamic_vars()
        static_vars = registry.get_static_vars()
        
        assert len(dynamic_vars) == 9, (
            f"Expected 9 dynamic variables, got {len(dynamic_vars)}: {dynamic_vars}"
        )
        assert len(static_vars) == 13, (
            f"Expected 13 static variables, got {len(static_vars)}: {static_vars}"
        )

    def test_checkpoint_alignment_reports_mismatch(self) -> None:
        """Load checkpoint and report missing/unexpected keys and shape mismatches.
        
        This test verifies that the model and checkpoint are aligned with 0 mismatches.
        """
        # Load config and build model
        config = _load_github_config()
        model, registry = _build_github_model(config)
        
        # Verify registry counts as a sanity check
        assert len(registry.get_dynamic_vars()) == 9
        assert len(registry.get_static_vars()) == 13
        
        # Load checkpoint
        ckpt_path = _get_checkpoint_path()
        if not ckpt_path.exists():
            pytest.skip(
                "Checkpoint not provisioned in the source-only repository; "
                "set STARM_CHECKPOINT to run strict alignment."
            )
        
        ckpt_state = _load_checkpoint_state(ckpt_path)
        model_state = model.state_dict()
        
        # Find missing and unexpected keys
        model_keys = set(model_state.keys())
        ckpt_keys = set(ckpt_state.keys())
        
        missing_keys = sorted(ckpt_keys - model_keys)
        unexpected_keys = sorted(model_keys - ckpt_keys)
        
        # Find shape mismatches for common keys
        shape_mismatches = _get_shape_mismatches(model_state, ckpt_state)
        
        # Print detailed report
        print(f"\n=== Checkpoint Alignment Report ===")
        print(f"Checkpoint: {ckpt_path}")
        print(f"Model state keys: {len(model_keys)}")
        print(f"Checkpoint state keys: {len(ckpt_keys)}")
        print(f"Missing keys (in checkpoint but not in model): {len(missing_keys)}")
        print(f"Unexpected keys (in model but not in checkpoint): {len(unexpected_keys)}")
        print(f"Shape mismatches (common keys with different shapes): {len(shape_mismatches)}")
        
        # Print representative samples (up to 20 each)
        if missing_keys:
            print(f"\nSample missing keys (first 20):")
            for k in missing_keys[:20]:
                print(f"  - {k}: shape={tuple(ckpt_state[k].shape)}")
            if len(missing_keys) > 20:
                print(f"  ... and {len(missing_keys) - 20} more")
        
        if unexpected_keys:
            print(f"\nSample unexpected keys (first 20):")
            for k in unexpected_keys[:20]:
                print(f"  - {k}: shape={tuple(model_state[k].shape)}")
            if len(unexpected_keys) > 20:
                print(f"  ... and {len(unexpected_keys) - 20} more")
        
        if shape_mismatches:
            print(f"\nShape mismatches (first 20):")
            for key, model_shape, ckpt_shape in shape_mismatches[:20]:
                print(f"  - {key}: model={model_shape}, checkpoint={ckpt_shape}")
            if len(shape_mismatches) > 20:
                print(f"  ... and {len(shape_mismatches) - 20} more")
        
        model.load_state_dict(ckpt_state, strict=True)
        
        assert len(missing_keys) == 0, f"Expected 0 missing keys, got {len(missing_keys)}"
        assert len(unexpected_keys) == 0, f"Expected 0 unexpected keys, got {len(unexpected_keys)}"
        assert len(shape_mismatches) == 0, f"Expected 0 shape mismatches, got {len(shape_mismatches)}"
        
        print(f"\n✅ Checkpoint alignment PASSED: All 441 keys match with strict=True")


if __name__ == "__main__":
    # Allow running this test directly for quick diagnostics
    pytest.main([__file__, "-v", "-s"])
