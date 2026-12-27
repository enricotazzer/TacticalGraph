"""`scripts/build_tracking.py`: what counts as built, what is skipped, what fails."""

from __future__ import annotations

import importlib.util
import json
import sys

import pytest

from tacticalgraph.config import REPO_ROOT
from tacticalgraph.tracking import catalog
from tacticalgraph.tracking.schema import load, validate
from tests.test_tracking_skillcorner import write_match


def _script():
    path = REPO_ROOT / "scripts" / "build_tracking.py"
    spec = importlib.util.spec_from_file_location("build_tracking", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _match(match_id):
    return catalog.TrackingMatch("skillcorner", match_id, "2025-01-01", "A", "B", ())


@pytest.fixture
def root(tmp_path, monkeypatch):
    """Two synthetic matches under a temporary DATA_ROOT."""
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(catalog, "matches", lambda source=None: (_match("1"), _match("2")))
    for match_id in ("1", "2"):
        write_match(tmp_path / "raw" / "tracking" / "skillcorner", match_id=match_id)
    return tmp_path


def _run(monkeypatch, *arguments) -> int:
    monkeypatch.setattr(sys, "argv", ["build_tracking.py", "--source", "skillcorner", *arguments])
    return _script().main()


def _built(root, match_id="1"):
    return root / "tracking" / "skillcorner" / match_id


def test_builds_every_match_and_prints_the_peak_memory(root, monkeypatch, capsys):
    assert _run(monkeypatch) == 0
    for match_id in ("1", "2"):
        assert validate(load(_built(root, match_id))).match_id == match_id
    last = capsys.readouterr().out.splitlines()[-1]
    assert last.startswith("peak memory: ") and last.endswith(" MB")


def test_a_folder_without_meta_is_built_again(root, monkeypatch):
    assert _run(monkeypatch) == 0
    (_built(root) / "meta.json").unlink()
    (_built(root) / "frames.parquet").write_bytes(b"half written")

    assert _run(monkeypatch) == 0
    assert len(load(_built(root)).frames) == 4


def test_a_folder_with_meta_is_skipped(root, monkeypatch, capsys):
    assert _run(monkeypatch) == 0
    (_built(root) / "frames.parquet").write_bytes(b"untouched")
    capsys.readouterr()

    assert _run(monkeypatch) == 0
    assert (_built(root) / "frames.parquet").read_bytes() == b"untouched"
    assert "already built" in capsys.readouterr().out


def test_force_builds_again(root, monkeypatch):
    assert _run(monkeypatch) == 0
    (_built(root) / "frames.parquet").write_bytes(b"old")

    assert _run(monkeypatch, "--force") == 0
    assert len(load(_built(root)).frames) == 4


def test_a_forced_build_that_fails_does_not_leave_the_old_one_as_built(root, monkeypatch):
    assert _run(monkeypatch) == 0
    (root / "raw/tracking/skillcorner/1_match.json").write_text("{")

    assert _run(monkeypatch, "--force") == 1
    assert not (_built(root) / "meta.json").exists()


def test_a_failing_match_is_named_and_the_others_go_on(root, monkeypatch, capsys):
    (root / "raw/tracking/skillcorner/1_match.json").write_text("{")

    assert _run(monkeypatch) == 1
    lines = capsys.readouterr().out.splitlines()
    assert "skillcorner 1: FAILED" in lines[0]
    assert "skillcorner 2: built" in lines[1]
    assert json.loads((_built(root, "2") / "meta.json").read_text())["match_id"] == "2"


def test_an_excluded_match_is_skipped_with_its_reason(root, monkeypatch, capsys):
    monkeypatch.setitem(catalog.EXCLUDED_MATCHES, ("skillcorner", "1"), "truncated file")

    assert _run(monkeypatch) == 0
    assert "skillcorner 1: excluded (truncated file)" in capsys.readouterr().out
    assert not _built(root).exists()


def test_match_limits_the_build(root, monkeypatch):
    assert _run(monkeypatch, "--match", "2") == 0
    assert not _built(root, "1").exists()
    assert _built(root, "2").exists()


def test_an_unknown_match_is_rejected(root, monkeypatch):
    with pytest.raises(SystemExit) as stop:
        _run(monkeypatch, "--match", "nope")
    assert stop.value.code == 2
