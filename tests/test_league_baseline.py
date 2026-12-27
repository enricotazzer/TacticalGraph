"""Module 0's metric definitions, and the one that was wrong.

`set_piece_shot_share` first reported that **64%** of Premier League shots came from set pieces.
The real figure is about a third. The cause was reusing `possession.SET_PIECE_TYPES`, which is the
correct definition for *cutting possession chains* -- every dead ball ends the previous possession,
so throw-ins and goal kicks belong in it -- and the wrong one for *attacking contribution*.
Throw-ins alone start 20.3% of shot-ending chains, goal kicks another 6.1%.

Nothing would have raised. The number was plausible enough to publish and wrong by a factor of two.
These tests pin the distinction, and the orientation assumption PPDA rests on.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tacticalgraph.analysis import league_baseline as lb


def test_the_two_set_piece_definitions_are_deliberately_different() -> None:
    from tacticalgraph.data.possession import SET_PIECE_TYPES

    assert lb.ATTACKING_SET_PIECE_TYPES < SET_PIECE_TYPES, "attacking set pieces must be a subset"
    assert "throw_in" in SET_PIECE_TYPES
    assert "throw_in" not in lb.ATTACKING_SET_PIECE_TYPES, "a throw-in is not an attacking set piece"
    assert "goalkick" not in lb.ATTACKING_SET_PIECE_TYPES
    assert {"corner_crossed", "freekick_crossed"} <= lb.ATTACKING_SET_PIECE_TYPES


def test_press_zone_bounds_mirror_each_other() -> None:
    """Every team attacks +x, so the presser's zone and the opponent's are mirror images.

    If these stopped summing to the pitch length, PPDA would count passes from one part of the
    pitch against presses in another and still return a plausible number.
    """
    from tacticalgraph.config import PITCH_LENGTH

    assert lb.PRESS_ZONE_FROM + lb.PRESS_ZONE_TO == pytest.approx(PITCH_LENGTH)
    assert lb.PRESS_ZONE_FROM < lb.PRESS_ZONE_TO


def test_entropy_is_one_for_even_circulation_and_falls_as_it_concentrates() -> None:
    assert lb._normalised_entropy(np.array([5.0, 5.0, 5.0, 5.0])) == pytest.approx(1.0)
    even = lb._normalised_entropy(np.array([4.0, 4.0, 4.0]))
    skewed = lb._normalised_entropy(np.array([10.0, 1.0, 1.0]))
    assert skewed < even
    # A single connection has no distribution to describe, and 1.0 would be actively misleading.
    assert np.isnan(lb._normalised_entropy(np.array([7.0])))


def test_an_unused_connection_does_not_poison_the_whole_team_match() -> None:
    """`0 * log(0)` is 0 by convention and nan in numpy.

    A single zero count used to turn the entire team-match's entropy into a missing value, which
    would have silently dropped those rows out of every aggregate that reads it.
    """
    with_zero = lb._normalised_entropy(np.array([5.0, 5.0, 0.0]))
    without = lb._normalised_entropy(np.array([5.0, 5.0]))
    assert not np.isnan(with_zero)
    assert with_zero == pytest.approx(without)


def test_entropy_is_scale_free() -> None:
    """Doubling every count must not change the shape it describes."""
    counts = np.array([4.0, 2.0, 1.0, 1.0])
    assert lb._normalised_entropy(counts) == pytest.approx(lb._normalised_entropy(counts * 7))


def _team_match_frame(
    n_games: int = 200, match_effect_sd: float = 4.0, noise_sd: float = 0.5, seed: int = 0
) -> pd.DataFrame:
    """Two rows per match sharing a match-level effect.

    The correlation is the whole point. Both teams in a game face the same opponent quality,
    referee and game state, so their PPDA moves together -- and it is precisely that shared
    component that resampling rows would throw away.
    """
    rng = np.random.default_rng(seed)
    shared = rng.normal(12, match_effect_sd, n_games)
    return pd.DataFrame({
        "game_id": np.repeat(np.arange(n_games), 2),
        "team_id": np.tile([1, 2], n_games),
        "ppda": np.repeat(shared, 2) + rng.normal(0, noise_sd, n_games * 2),
    })


def test_the_bootstrap_resamples_matches_not_rows() -> None:
    """Resampling rows would report an interval the data does not support.

    An earlier version of this test generated i.i.d. rows and asserted the grouped interval was
    the wider one. It is not: with independent rows, resampling 200 pairs and resampling 400 rows
    both give variance sigma^2/400, and the test was checking nothing. The property only exists
    when rows within a match are correlated, which is the real-data case.
    """
    frame = _team_match_frame()
    point, low, high = lb.bootstrap_by_match(frame, "ppda", n_boot=400, seed=0)
    assert low < point < high

    # Same values, every row relabelled as its own match -- the error being guarded against.
    as_rows = frame.copy()
    as_rows["game_id"] = np.arange(len(as_rows))
    _, low_rows, high_rows = lb.bootstrap_by_match(as_rows, "ppda", n_boot=400, seed=0)

    assert (high - low) > 1.25 * (high_rows - low_rows), (
        "with a strong shared match effect, resampling by match must give a materially wider "
        f"interval than resampling rows: got {high - low:.4f} vs {high_rows - low_rows:.4f}"
    )


def test_the_bootstrap_survives_an_all_missing_metric() -> None:
    frame = _team_match_frame()
    frame["ppda"] = np.nan
    point, low, high = lb.bootstrap_by_match(frame, "ppda", n_boot=10)
    assert all(np.isnan(v) for v in (point, low, high))


def test_separable_requires_non_overlapping_intervals() -> None:
    summary = pd.DataFrame([
        {"corpus": "a", "metric": "ppda", "mean": 10.0, "ci_low": 9.0, "ci_high": 11.0},
        {"corpus": "b", "metric": "ppda", "mean": 14.0, "ci_low": 13.0, "ci_high": 15.0},
        {"corpus": "c", "metric": "ppda", "mean": 11.5, "ci_low": 10.5, "ci_high": 12.5},
    ])
    assert lb.separable(summary, "ppda", "a", "b")
    assert not lb.separable(summary, "ppda", "a", "c"), "overlapping intervals are not separable"
    assert not lb.separable(summary, "ppda", "a", "missing")


def test_shootout_kicks_are_not_counted_as_shots() -> None:
    actions = pd.DataFrame({"period_id": [1, 4, 5], "type_name": ["shot", "shot", "shot_penalty"]})
    assert lb._without_shootouts(actions)["period_id"].tolist() == [1, 4]


def test_per_team_match_ignores_the_shootout(monkeypatch) -> None:
    def row(i, team, period, type_name):
        return {
            "game_id": 1, "team_id": team, "player_id": 10 * team + i % 2,
            "recipient_id": 10 * team + (i + 1) % 2, "period_id": period,
            "type_name": type_name, "possession_id": i, "action_id": i,
            "start_x": 80.0, "start_y": 30.0 + i, "end_x": 90.0, "end_y": 34.0,
        }

    actions = pd.DataFrame([
        row(0, 1, 1, "pass"), row(1, 2, 1, "pass"), row(2, 1, 1, "shot"),
        row(3, 2, 1, "shot"), row(4, 1, 5, "shot_penalty"), row(5, 2, 5, "shot_penalty"),
    ])
    spec = SimpleNamespace(
        slug="x", label="X", gender="male", competition_format="cup", coverage="complete",
        seasons=(SimpleNamespace(key="2022", provider="statsbomb"),),
    )
    monkeypatch.setattr(lb, "read_actions", lambda *a, **k: actions)
    monkeypatch.setattr(lb, "read_games", lambda *a, **k: pd.DataFrame({"game_id": [1]}))
    frame = lb.per_team_match(SimpleNamespace(spec=spec))
    assert frame["shots"].tolist() == [1, 1]
