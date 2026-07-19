"""Configuration loading and management."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML config, resolving any 'defaults' references.

    Supports a minimal subset of Hydra-style composition:
        defaults:
          - default
    This will load default.yaml from the same directory (or parent), then
    deep-merge the current file on top.
    """
    config_path = Path(config_path)
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    if "defaults" in cfg:
        defaults = cfg.pop("defaults")
        base = {}
        for ref in defaults:
            # search same dir, then parent dir
            candidates = [
                config_path.parent / f"{ref}.yaml",
                config_path.parent.parent / f"{ref}.yaml",
            ]
            for cand in candidates:
                if cand.exists():
                    base = _deep_merge(base, load_config(cand))
                    break
            else:
                raise FileNotFoundError(f"Could not resolve default '{ref}' for {config_path}")
        cfg = _deep_merge(base, cfg)

    return cfg


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base. Override wins on leaf values."""
    out = dict(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def save_config(cfg: dict, path: str | Path) -> None:
    """Save a config dict to YAML."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=False)
