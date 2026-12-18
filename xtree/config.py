"""Tiny YAML config loader with attribute access and dotted-key overrides."""

from __future__ import annotations

import copy
from typing import Any, Dict


class Config(dict):
    """dict that also supports attribute access and `cfg.get_path('a.b.c')`."""

    def __getattr__(self, name: str) -> Any:
        try:
            val = self[name]
        except KeyError as e:
            raise AttributeError(name) from e
        if isinstance(val, dict) and not isinstance(val, Config):
            val = Config(val)
            self[name] = val
        return val

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value

    def get_path(self, dotted: str, default: Any = None) -> Any:
        node: Any = self
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def set_path(self, dotted: str, value: Any) -> None:
        parts = dotted.split(".")
        node: Dict[str, Any] = self
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value


def load_config(path: str, overrides: Dict[str, Any] | None = None) -> Config:
    """Load a YAML config file. `overrides` is a dict of dotted-key -> value."""
    import yaml

    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    cfg = Config(copy.deepcopy(raw))
    for k, v in (overrides or {}).items():
        cfg.set_path(k, v)
    return cfg
