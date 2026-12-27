"""Regressions for defects that produced plausible numbers rather than errors."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tacticalgraph.eval.off_policy import evaluate_policy
from tacticalgraph.features.chains import build_chain_table, chain_sequences
from tacticalgraph.features.match_state import _rolling_form, match_outcomes


def _actions(opponent_shot: bool = False) -> pd.DataFrame:
    """Team 1 moves the ball from x=20 to x=80; team 2 plays the last ball, in its own frame."""
    rows = [(1, "pass", 20, 40), (1, "pass", 40, 60), (1, "pass", 60, 80),
            (2, "shot" if opponent_shot else "pass", 25, 5)]
    return pd.DataFrame([
        {"game_id": 1, "possession_id": 0, "possession_team_id": 1, "team_id": team,
         "season": "s", "provider": "statsbomb", "period_id": 1, "time_seconds": 10.0 * i,
         "action_id": i, "type_name": kind, "result_name": "success",
         "start_x": float(x0), "end_x": float(x1), "start_y": 34.0, "end_y": 34.0}
        for i, (team, kind, x0, x1) in enumerate(rows)
    ])


def test_opponent_touch_does_not_set_the_end_of_a_chain():
    chain = build_chain_table(_actions()).iloc[0]
    assert chain["end_x"] == 80.0
    assert chain["net_dx"] == 60.0
    assert chain["n_actions"] == 3


def test_opponent_shot_does_not_make_the_chain_shot_ending():
    assert not build_chain_table(_actions(opponent_shot=True)).iloc[0]["ends_in_shot"]


def test_sequences_and_table_describe_the_same_actions():
    actions = _actions()
    table = build_chain_table(actions)
    _, lengths, _ = chain_sequences(actions, table)
    assert lengths.tolist() == table["n_actions"].tolist()


def test_form_follows_kickoff_order_not_matchweek():
    """Matchweek 2 was postponed until after matchweek 3; its result must not reach week 3."""
    games = pd.DataFrame({
        "game_id": [1, 2, 3], "season": "s", "provider": "p", "game_day": [1, 2, 3],
        "game_date": ["2015-08-01", "2015-12-01", "2015-08-15"],
        "home_team_id": [10, 10, 10], "away_team_id": [20, 30, 40],
        "home_score": [0, 5, 1], "away_score": [1, 0, 1],
    })
    form = _rolling_form(match_outcomes(games))
    home = form[form["is_home"]].set_index("game_id")["form_ppg"]
    assert home[3] == 0.0  # only the week-1 defeat had been played
    assert home[2] == 0.5  # defeat, then draw


def test_unidentifiable_decisions_do_not_dilute_the_played_policy():
    codes = np.array([0, 0, 1, 1])
    rewards = np.array([1.0, 0.0, 1.0, 0.0])
    played = np.array([1.0, 0.0, 0.0, 0.0])  # decision 1 has no identifiable choice
    uniform = np.full(4, 0.5)
    out = evaluate_policy("played", played, uniform, rewards, codes, played == 1)
    assert out["dm_value"] == 0.5
    assert out["dm_value_identifiable"] == 1.0
