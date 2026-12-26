"""Folders and small helpers shared by every step."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS = PROJECT_ROOT / "reports"  # the reports; figures/ and details/ (raw results) are inside


def sha256_of(path: Path) -> str:
    """Fingerprint of a file: it changes if even one byte of the file changes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit() -> str:
    """The version of the code, marked "-dirty" when src/ has changes not yet committed."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        return git("rev-parse", "--short", "HEAD") + (
            "-dirty" if git("status", "--porcelain", "src") else ""
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"
