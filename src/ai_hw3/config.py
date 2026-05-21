"""Configuration loading helpers.

The experiment design is kept in YAML so that the report can show the exact
hyperparameters and ablation settings without requiring readers to inspect the
training loops first.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path("configs/experiments.yaml")


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the YAML experiment configuration from disk."""
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not config_path.exists():
        raise FileNotFoundError(
            f"Could not find config file at {config_path}. Run from the project root or pass --config."
        )
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    return config


def copy_config(config: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy so commands can apply temporary overrides safely."""
    return deepcopy(config)
