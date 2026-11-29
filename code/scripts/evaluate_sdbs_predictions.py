#!/usr/bin/env python3
"""CLI wrapper for final SDBS candidate verification and evaluation."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from specrag.workflows.sdbs_evaluation import main  # noqa: E402


if __name__ == "__main__":
    main()
