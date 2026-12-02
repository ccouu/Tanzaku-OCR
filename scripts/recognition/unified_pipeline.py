#!/usr/bin/env python3
"""Thin script entrypoint delegating directly to `src.recognition.pipeline.main`."""
from __future__ import annotations

from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.recognition.pipeline import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
