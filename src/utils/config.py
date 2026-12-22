from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import yaml


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge two dictionaries without mutating inputs."""
    result = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = deep_merge(result[k], v)
        else:
            result[k] = copy.deepcopy(v)
    return result


def load_yaml(path: str | Path) -> Dict[str, Any]:
    """Load a YAML file safely."""
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


def load_config(
    base_path: str | Path,
    dataset_path: Optional[str | Path] = None,
    method_path: Optional[str | Path] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Load base, dataset, and method YAML configs and apply CLI overrides."""
    cfg = load_yaml(base_path)
    if dataset_path is not None:
        cfg = deep_merge(cfg, load_yaml(dataset_path))
    if method_path is not None:
        cfg = deep_merge(cfg, load_yaml(method_path))
    if overrides:
        cfg = deep_merge(cfg, overrides)

    # Resolve relative paths in cfg["paths"] and cifar_c_dir relative to repo root
    repo_root = Path(__file__).resolve().parents[2]
    if "paths" in cfg and isinstance(cfg["paths"], dict):
        for k, v in cfg["paths"].items():
            p = Path(v)
            if not p.is_absolute():
                cfg["paths"][k] = str((repo_root / p).resolve())
    if "cifar_c_dir" in cfg:
        p = Path(cfg["cifar_c_dir"])
        if not p.is_absolute():
            cfg["cifar_c_dir"] = str((repo_root / p).resolve())
    return cfg


def resolve_device(device_str: str = "auto") -> torch.device:
    """Resolve torch device safely."""
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)
