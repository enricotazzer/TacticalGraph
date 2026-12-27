"""Provenance stamps must be informative in a repository and harmless outside one."""

from __future__ import annotations

import subprocess
from datetime import datetime

from tacticalgraph.provenance import git_revision, stamp, utc_timestamp


def test_outside_a_repository_is_unknown_not_an_error(tmp_path, monkeypatch):
    monkeypatch.delenv("TACTICALGRAPH_REVISION", raising=False)
    # Stops git climbing into whatever repository happens to contain the temp directory.
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    assert git_revision(tmp_path) == "unknown"


def test_revision_is_marked_dirty_only_by_tracked_changes(tmp_path, monkeypatch):
    monkeypatch.delenv("TACTICALGRAPH_REVISION", raising=False)
    def git(*args: str) -> str:
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
        return subprocess.run(
            ["git", *identity, "-c", "commit.gpgsign=false", *args],
            cwd=tmp_path, capture_output=True, text=True, check=True,
        ).stdout.strip()

    git("init", "-q")
    (tmp_path / "tracked.txt").write_text("a")
    git("add", "tracked.txt")
    git("commit", "-qm", "one")
    clean = git_revision(tmp_path)
    assert clean == git("rev-parse", "--short", "HEAD")

    (tmp_path / "scratch.txt").write_text("untracked")
    assert git_revision(tmp_path) == clean

    (tmp_path / "tracked.txt").write_text("b")
    assert git_revision(tmp_path) == f"{clean}-dirty"


def test_stamp_uses_the_manifest_keys():
    assert set(stamp()) == {"generated_at", "git_sha"}
    assert datetime.fromisoformat(utc_timestamp()).utcoffset().total_seconds() == 0

def test_a_copy_without_git_can_name_its_revision(tmp_path, monkeypatch):
    monkeypatch.setenv("TACTICALGRAPH_REVISION", "abc1234")
    assert git_revision(tmp_path) == "abc1234"
