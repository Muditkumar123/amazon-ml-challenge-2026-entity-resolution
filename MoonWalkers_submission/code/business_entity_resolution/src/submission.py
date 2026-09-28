"""Submission file generation and validation."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from .config import Paths


def run_validator(paths: Paths, matching: Path, candidate: Path, check_ids: bool = False) -> int:
    """Run the organizer-supplied validator; returns its exit code (0 = PASS)."""

    command = [
        sys.executable,
        str(paths.root / "utils" / "validate_submission.py"),
        "--matching", str(matching),
        "--candidate", str(candidate),
        "--test-dir", str(paths.dataset / "test"),
    ]
    if check_ids:
        command.append("--check-ids")
    # The validator prints non-ASCII characters; force UTF-8 so Windows consoles
    # (cp1252) do not break decoding of its report.
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    completed = subprocess.run(
        command, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env
    )
    print(completed.stdout)
    if completed.stderr:
        print(completed.stderr, file=sys.stderr)
    return completed.returncode
