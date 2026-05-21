"""Small shared helpers used across training, evaluation, and plotting."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def ensure_dir(path: str | Path) -> Path:
    """Create a directory if needed and return it as a `Path`."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def timestamp() -> str:
    """Return a UTC timestamp suitable for stable run and CSV filenames."""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def make_run_id(suite: str, algo: str, variant: str, seed: int) -> str:
    """Build a unique run id that records the experimental condition."""
    return f"{suite}_{algo}_{variant}_seed{seed}_{timestamp()}"


def slugify(value: str) -> str:
    """Convert run ids and labels into filesystem-safe folder names."""
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")
    return slug or "run"


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    """Write metadata in a stable, human-readable JSON format."""
    output = Path(path)
    ensure_dir(output.parent)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def read_json(path: str | Path) -> dict[str, Any]:
    """Read a metadata JSON file produced by `write_json`."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def resolve_device(device: str) -> str:
    """Resolve `auto` to CUDA when available, otherwise CPU."""
    if device != "auto":
        return device
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"
