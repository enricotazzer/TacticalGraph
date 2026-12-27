"""Provenance recorded next to every generated artefact.

Ask git, and degrade to an explicit "unknown" rather than fail. A report that cannot name its revision is still worth writing; a pipeline
stage that dies because it runs from a zip download is not.
"""

from __future__ import annotations

import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from tacticalgraph.config import REPO_ROOT

UNKNOWN = "unknown"

# For runs from a copy without `.git` (a frozen snapshot, a Kaggle notebook): name the revision
# the copy was taken from.
REVISION_VARIABLE = "TACTICALGRAPH_REVISION"


def git_revision(repo: Path = REPO_ROOT) -> str:
    """Short commit hash, suffixed "-dirty" when tracked files have uncommitted changes.

    Untracked files are ignored, so scratch outputs do not mark every run dirty.
    """

    if override := os.environ.get(REVISION_VARIABLE):
        return override

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=repo, capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        commit = git("rev-parse", "--short", "HEAD")
        dirty = git("status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.CalledProcessError):
        return UNKNOWN  # not a repository, no commits yet, or no git
    return f"{commit}-dirty" if dirty else commit


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def stamp() -> dict[str, str]:
    """The keys the bundle manifest already uses, so readers of old manifests keep working."""
    return {"generated_at": utc_timestamp(), "git_sha": git_revision()}
