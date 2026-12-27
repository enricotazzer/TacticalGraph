"""Data-layer entry points: partial failures must survive into the exit code and the store."""

from __future__ import annotations

import importlib.util
import sys

import pandas as pd
import pytest

from tacticalgraph.config import REPO_ROOT, Paths
from tacticalgraph.data import adapters
from tacticalgraph.data.roles import (
    UnknownPositionError,
    statsbomb_to_coarse,
    verify_mapping_coverage,
    wyscout_to_coarse,
)
from tacticalgraph.data.spadl_store import read_teams, write_teams


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def data_root(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    return tmp_path


@pytest.mark.parametrize("n_failed,code", [(0, 0), (2, 1)])
def test_ingest_exit_code_reflects_failed_matches(data_root, monkeypatch, n_failed, code):
    ingest = _script("ingest")
    monkeypatch.setattr(
        ingest, "download_statsbomb_season",
        lambda *a, **k: {"downloaded": 3, "skipped": 0, "failed": n_failed},
    )
    monkeypatch.setattr(sys, "argv", ["ingest.py", "--statsbomb", "--corpus", "premier_league"])
    assert ingest.main() == code


@pytest.mark.parametrize("n_failed,code", [(0, 0), (1, 1)])
def test_single_provider_rebuild_keeps_other_teams_and_reports_failures(
    data_root, monkeypatch, n_failed, code
):
    build = _script("build_spadl")
    paths = Paths.load("serie_a").ensure()
    write_teams(paths, pd.DataFrame({
        "team_id": [1, 2], "team_name": ["Old SB", "Wy"],
        "provider": ["statsbomb", "wyscout"], "season": ["a", "b"],
    }))
    actions = pd.DataFrame({"game_id": [10]})
    games = pd.DataFrame({"game_id": [10], "season": ["a"], "provider": ["statsbomb"]})
    monkeypatch.setattr(build, "build_provider", lambda *a, **k: (actions, games, n_failed))
    monkeypatch.setattr(build, "team_names", lambda *a: pd.DataFrame({
        "team_id": [1], "team_name": ["New SB"], "provider": ["statsbomb"], "season": ["a"],
    }))
    monkeypatch.setattr(build, "write_actions", lambda *a, **k: None)
    monkeypatch.setattr(build, "store_summary", lambda *a: pd.DataFrame({"n": [1]}))
    monkeypatch.setattr(
        sys, "argv", ["build_spadl.py", "--provider", "statsbomb", "--skip-enrichment"]
    )

    assert build.main() == code
    assert sorted(read_teams(paths)["team_name"]) == ["New SB", "Wy"]


def test_tuning_baseline_is_not_the_tuned_default():
    from tacticalgraph.data.possession import DEFAULT_MAX_CONTEST_RUN, DEFAULT_MIN_HOLD

    tune = _script("tune_possession")
    assert tune.SHIPPED == (2, 2)
    assert tune.SHIPPED != (DEFAULT_MIN_HOLD, DEFAULT_MAX_CONTEST_RUN)


def test_shipped_and_validation_preferred_capacity_are_reported_separately():
    choose = _script("build_team_roles").choose_capacity
    rows = [{"capacity": "medium", "val_acc": 0.88}, {"capacity": "small", "val_acc": 0.89}]

    default = choose(rows, "medium", swept=True, use_validation=False)
    assert default["shipped_capacity"] == "medium"
    assert default["validation_preferred_capacity"] == "small"
    assert default["validation_preferred_val_acc"] == 0.89
    assert choose(rows, "medium", True, True)["shipped_capacity"] == "small"
    assert choose(rows[:1], "medium", False, False)["validation_preferred_capacity"] is None


def test_convert_game_adds_partition_keys_and_reconstructions(data_root, monkeypatch):
    """Round trip on a synthetic game, with the provider converter stubbed out."""
    actions = pd.DataFrame({
        "game_id": 1, "period_id": 1, "time_seconds": [1.0, 2.0, 3.0],
        "team_id": 7, "player_id": [1, 2, 3], "type_id": 0, "result_id": 1, "bodypart_id": 0,
        "start_x": [10.0, 20.0, 30.0], "start_y": 34.0,
        "end_x": [20.0, 30.0, 40.0], "end_y": 34.0,
    })

    class Loader:
        def events(self, game_id):
            return None

    real = adapters.get_binding("statsbomb", "serie_a")
    stub = adapters.ProviderBinding(
        spec=real.spec, competition_id=0, season_id=0,
        make_loader=lambda paths: Loader(), convert=lambda events, home: actions.copy(),
    )
    monkeypatch.setattr(adapters, "get_binding", lambda *a: stub)
    out = adapters.convert_game(
        Paths.load("serie_a"), "statsbomb", pd.Series({"game_id": 1, "home_team_id": 7})
    )
    assert out["provider"].eq("statsbomb").all() and out["season"].eq(real.spec.key).all()
    assert out["type_name"].eq("pass").all()
    assert out["recipient_id"].iloc[0] == 2
    assert out["possession_id"].nunique() == 1


def test_position_mappings_never_bucket_unknowns_silently():
    assert statsbomb_to_coarse("Left Wing Back") == "DEF"
    assert wyscout_to_coarse("MD") == "MID"
    assert statsbomb_to_coarse(None) is None
    with pytest.raises(UnknownPositionError):
        statsbomb_to_coarse("Libero")
    assert verify_mapping_coverage({"Libero", "Center Back"}, "statsbomb") == ["Libero"]
