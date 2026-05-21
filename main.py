"""Repository-local entry point for running the experiment CLI.

This small wrapper lets `python main.py ...` work before the package is installed.
The real command implementation lives in `src/ai_hw3/cli.py`.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Add the source tree to the import path for direct execution from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from ai_hw3.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
