"""Tiny YAML config loader with attribute access."""

from __future__ import annotations

import copy
from typing import Any


class Config(dict):
    """dict that also supports attribute access."""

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


def load_config(path: str) -> Config:
    """Load a YAML config file."""
    import yaml

    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return Config(copy.deepcopy(raw))
