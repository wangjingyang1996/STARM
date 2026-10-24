from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


class ConfigLoader:
    REQUIRED_SECTIONS: list[str] = ["paths", "date"]

    @staticmethod
    def load(config_path: str) -> dict[str, Any]:
        config_path_obj = Path(config_path)
        if not config_path_obj.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")

        logger.info(f"Loading configuration from: {config_path}")
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

        if config is None:
            raise ValueError(f"Configuration file is empty: {config_path}")

        missing = [k for k in ConfigLoader.REQUIRED_SECTIONS if k not in config]
        if missing:
            raise ValueError(f"Missing required config sections: {missing}")

        candidates = [
            config_path_obj.parent / "configs" / "variables.yaml",
            config_path_obj.parent / "config" / "variables.yaml",
            config_path_obj.parent / "variables.yaml",
        ]
        variables_split_path = next((p for p in candidates if p.exists()), None)
        if variables_split_path is not None:
            logger.info(f"Loading split variables config: {variables_split_path}")
            with open(variables_split_path, "r", encoding="utf-8") as f:
                split_cfg = yaml.safe_load(f)

            if split_cfg is None:
                raise ValueError(f"variables.yaml is empty: {variables_split_path}")

            split_variables = split_cfg.get("variables")
            if split_variables is None:
                raise ValueError(
                    "variables.yaml must contain a top-level 'variables' key: "
                    f"{variables_split_path}"
                )
            if not isinstance(split_variables, dict):
                raise ValueError(
                    "variables.yaml['variables'] must be a mapping: "
                    f"{variables_split_path}"
                )

            existing_variables = config.get("variables", {})
            if existing_variables is None:
                existing_variables = {}
            if not isinstance(existing_variables, dict):
                raise ValueError("config['variables'] must be a mapping when present")

            config["variables"] = _deep_merge_dict(existing_variables, split_variables)

            for optional_key in ("preprocess", "cat_cardinalities"):
                if optional_key in split_cfg and split_cfg[optional_key] is not None:
                    existing_opt = config.get(optional_key, {})
                    if existing_opt is None:
                        existing_opt = {}
                    if isinstance(existing_opt, dict) and isinstance(
                        split_cfg[optional_key], dict
                    ):
                        config[optional_key] = _deep_merge_dict(
                            existing_opt, split_cfg[optional_key]
                        )
                    else:
                        config[optional_key] = split_cfg[optional_key]

        if "variables" not in config or config["variables"] is None:
            raise ValueError(
                "Missing config['variables']. Provide them in root config.yaml or "
                "config/variables.yaml"
            )
        if not isinstance(config["variables"], dict):
            raise ValueError("config['variables'] must be a mapping")

        logger.info(
            f"Configuration loaded successfully with sections: {list(config.keys())}"
        )
        return config


def _deep_merge_dict(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = dict(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge_dict(out[k], v)
        else:
            out[k] = v
    return out


def absolutize_paths_in_config(config: dict[str, Any], *, config_dir: Path) -> dict[str, Any]:
    paths_cfg = config.get("paths", {})
    if not isinstance(paths_cfg, dict):
        return config

    for k, v in list(paths_cfg.items()):
        if not v:
            continue
        v_path = Path(str(v))
        if not v_path.is_absolute():
            paths_cfg[k] = str((config_dir / v_path).resolve())

    config["paths"] = paths_cfg
    return config


def ensure_project_root_on_sys_path(file_path: str | Path) -> None:
    import sys

    p = Path(file_path).resolve()
    repo_root = p.parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))


__all__ = ["ConfigLoader", "absolutize_paths_in_config", "ensure_project_root_on_sys_path"]
