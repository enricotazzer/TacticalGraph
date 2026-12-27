"""`data_root()` reads `.env` only when the `DATA_ROOT` variable does not answer."""

from __future__ import annotations

import os

import pytest

from tacticalgraph import config


@pytest.fixture(autouse=True)
def repo(tmp_path, monkeypatch):
    """Point the repo at tmp_path and restore os.environ, which `_load_dotenv` mutates."""
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    saved = os.environ.copy()
    os.environ.pop("DATA_ROOT", None)
    yield tmp_path
    os.environ.clear()
    os.environ.update(saved)


def test_the_variable_wins_without_touching_dotenv(tmp_path, monkeypatch):
    def forbidden():
        raise AssertionError("_load_dotenv must not be called")

    monkeypatch.setattr(config, "_load_dotenv", forbidden)
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "from_variable"))

    assert config.data_root() == tmp_path / "from_variable"


def test_dotenv_is_still_used_when_the_variable_is_missing(tmp_path):
    (tmp_path / ".env").write_text(f"DATA_ROOT={tmp_path / 'data'}\n")

    assert config.data_root() == tmp_path / "data"


def test_missing_everywhere_is_a_clear_error():
    with pytest.raises(RuntimeError, match="DATA_ROOT"):
        config.data_root()
