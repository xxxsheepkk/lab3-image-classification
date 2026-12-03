"""YAML 配置的读取、覆盖与保存。"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"配置文件格式错误：{path}")
    return cfg


def save_config(cfg: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)


def apply_overrides(cfg: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """返回深拷贝后的配置，并按点号路径覆盖，例如 {'train': {'lr': 0.05}}。"""
    new_cfg = copy.deepcopy(cfg)
    for key, value in overrides.items():
        if value is None:
            continue
        if isinstance(value, dict) and isinstance(new_cfg.get(key), dict):
            new_cfg[key] = apply_overrides(new_cfg[key], value)
        else:
            new_cfg[key] = value
    return new_cfg
