"""Tests for temporal splitting and the leakage guards.

The most valuable test in the suite is `test_random_split_is_rejected`: a random split over
per-player rows is the single failure that would silently inflate every metric in the
project, and the guard exists specifically to make it loud.
"""

from __future__ import annotations

import pandas as pd
import pytest

from tacticalgraph.config import SERIE_A_STATSBOMB, SERIE_A_WYSCOUT
from tacticalgraph.data.schema import LeakageError as SchemaLeakageError
from tacticalgraph.data.schema import assert_no_enrichment_leakage
from tacticalgraph.eval.splits import (
    LeakageError,
    Split,
    assert_no_overlap,
    reject_random_split,
    temporal_split,
)


def make_games() -> pd.DataFrame:
    """38 matchweeks x 10 games for both seasons."""
    rows = []
    game_id = 1000
    for season in (SERIE_A_STATSBOMB.key, SERIE_A_WYSCOUT.key):
        provider = "statsbomb" if season == SERIE_A_STATSBOMB.key else "wyscout"
        for week in range(1, 39):
            for _ in range(10):
                rows.append(
                    {"game_id": game_id, "season": season, "provider": provider, "game_day": week}
                )
                game_id += 1
    return pd.DataFrame(rows)


def test_cross_season_split_puts_second_season_in_test():
    split = temporal_split(make_games(), kind="cross_season")
    assert len(split.train) == 300  # weeks 1-30
    assert len(split.val) == 80  # weeks 31-38
    assert len(split.test) == 380  # all of 2017/18
    assert not split.train & split.test


def test_within_season_split_is_single_provider_and_ordered():
    games = make_games()
    split = temporal_split(games, kind="within_season")
    weeks = games.set_index("game_id")["game_day"]
    seasons = games.set_index("game_id")["season"]

    # Test fold must be strictly later than train, and stay inside 2015/16.
    assert max(weeks[list(split.train)]) < min(weeks[list(split.test)])
    assert set(seasons[list(split.test)]) == {SERIE_A_STATSBOMB.key}


def test_overlapping_folds_are_rejected():
    bad = Split(name="bad", train={1, 2}, val={2, 3}, test={4}, description="")
    with pytest.raises(LeakageError, match="both train and val"):
        assert_no_overlap(bad)


def test_random_split_is_rejected():
    """The core guard: a match must never straddle two folds.

    Simulates the classic mistake -- shuffling per-player rows instead of per-match ones.
    """
    game_ids = pd.Series([1, 1, 1, 2, 2, 2])
    fold = pd.Series(["train", "test", "train", "test", "train", "test"])
    with pytest.raises(LeakageError, match="more than one fold"):
        reject_random_split(fold, game_ids)


def test_clean_split_passes_the_guard():
    game_ids = pd.Series([1, 1, 1, 2, 2, 2])
    fold = pd.Series(["train", "train", "train", "test", "test", "test"])
    reject_random_split(fold, game_ids)  # must not raise


def test_unused_rows_do_not_trigger_the_guard():
    game_ids = pd.Series([1, 1, 2, 2])
    fold = pd.Series(["train", "unused", "test", "unused"])
    reject_random_split(fold, game_ids)


def test_missing_matchweek_column_is_a_clear_error():
    games = make_games().drop(columns=["game_day"])
    with pytest.raises(KeyError, match="no matchweek column"):
        temporal_split(games)


def test_enrichment_columns_are_blocked_from_model_inputs():
    """StatsBomb-only fields must not reach a feature matrix."""
    frame = pd.DataFrame({"mean_x": [1.0], "statsbomb_xg": [0.2]})
    with pytest.raises(SchemaLeakageError, match="statsbomb_xg"):
        assert_no_enrichment_leakage(frame, context="test features")


def test_clean_feature_frame_passes_leakage_check():
    assert_no_enrichment_leakage(pd.DataFrame({"mean_x": [1.0], "touches": [3]}))


# --------------------------------------------------------------------------------------
# Tournament splits (World Cup 2022, Module 5)
# --------------------------------------------------------------------------------------


def _tournament_games() -> pd.DataFrame:
    """A miniature tournament: three group matchdays plus two knockout rounds."""
    rows = []
    game_id = 1
    for matchday in (1, 2, 3):
        for _ in range(4):
            rows.append((game_id, matchday, "Group Stage"))
            game_id += 1
    for matchday, stage in ((4, "Round of 16"), (5, "Final")):
        for _ in range(2):
            rows.append((game_id, matchday, stage))
            game_id += 1
    return pd.DataFrame(rows, columns=["game_id", "game_day", "competition_stage"]).assign(
        season="2022", provider="statsbomb"
    )


def test_tournament_stage_puts_the_knockouts_in_test():
    from tacticalgraph.eval.splits import temporal_split

    split = temporal_split(_tournament_games(), kind="tournament_stage", corpus="world_cup_2022")
    assert split.train == {1, 2, 3, 4, 5, 6, 7, 8}
    assert split.val == {9, 10, 11, 12}
    assert split.test == {13, 14, 15, 16}


def test_group_stage_control_keeps_every_fold_inside_the_group_stage():
    """The unconfounded control: knockout football differs from group football, so the headline
    `tournament_stage` split confounds model quality with a change in how the game is played."""
    from tacticalgraph.eval.splits import temporal_split

    split = temporal_split(_tournament_games(), kind="group_stage", corpus="world_cup_2022")
    assert split.test == {9, 10, 11, 12}
    assert not (split.train | split.val | split.test) & {13, 14, 15, 16}


def test_tournament_split_rejects_a_league_corpus():
    from tacticalgraph.eval.splits import temporal_split

    with pytest.raises(ValueError, match="does not support split kind"):
        temporal_split(_tournament_games(), kind="tournament_stage", corpus="premier_league")


def test_world_cup_rejects_a_matchweek_split():
    """A tournament has no matchweeks; asking for one must fail rather than return empty folds."""
    from tacticalgraph.eval.splits import temporal_split

    with pytest.raises(ValueError, match="does not support split kind"):
        temporal_split(_tournament_games(), kind="matchweek", corpus="world_cup_2022")


def test_tournament_split_without_a_stage_column_raises():
    from tacticalgraph.eval.splits import temporal_split

    games = _tournament_games().drop(columns=["competition_stage"])
    with pytest.raises(KeyError, match="competition_stage"):
        temporal_split(games, kind="tournament_stage", corpus="world_cup_2022")


def test_group_only_frame_cannot_form_a_tournament_split():
    """An empty test fold reads as a successful run that scored nothing."""
    from tacticalgraph.eval.splits import temporal_split

    games = _tournament_games()
    groups_only = games[games["competition_stage"] == "Group Stage"]
    with pytest.raises(ValueError, match="no knockout matches"):
        temporal_split(groups_only, kind="tournament_stage", corpus="world_cup_2022")
