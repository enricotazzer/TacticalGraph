"""Tests for Module 4 (brief numbering): result prediction on the four-league pool.

Every test here is negative-controlled -- sabotage the rule it guards and the test must die.
The two that matter most are the permutation granularity and the rolling-form separation:
both are silent failures that would produce a plausible number rather than an error.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tacticalgraph.analysis import outcome_pool as op
from tacticalgraph.features.match_state import OUTCOME_TO_INDEX, checkpoints

LEAGUE_A, LEAGUE_B = "la_liga_2015_2016", "ligue_1_2015_2016"


def make_actions(game_id: int, home: int, away: int, home_goals: int, away_goals: int):
    """One game's actions with a known scoreline, dense enough to move cumulative stats."""
    rows: list[dict] = []

    def add(minute: float, team: int, type_name: str, result: str = "success", x: float = 50.0):
        period = 1 if minute <= 45 else 2
        rows.append(
            {
                "period_id": period,
                "time_seconds": (minute if period == 1 else minute - 45) * 60,
                "team_id": team,
                "player_id": 100 + team,
                "type_name": type_name,
                "result_name": result,
                "start_x": x,
                "start_y": 34.0,
                "end_x": x + 5,
                "end_y": 34.0,
                "game_id": game_id,
            }
        )

    for minute in range(1, 90, 2):
        add(float(minute), home if minute % 4 else away, "pass", x=40.0 + minute / 3)
    for i in range(home_goals):
        add(8.0 + 9 * i, home, "shot", "success", x=95.0)
    for i in range(away_goals):
        add(12.0 + 9 * i, away, "shot", "success", x=95.0)

    frame = pd.DataFrame(rows)
    frame["action_id"] = range(len(frame))
    frame["season"] = "2015-2016"
    frame["provider"] = "statsbomb"
    return frame.sort_values(["period_id", "time_seconds"]).reset_index(drop=True)


def make_pool(n_games_per_league: int = 4):
    """Two leagues with disjoint team ids, each with its own scorelines."""
    action_frames, game_rows = [], []
    for league_index, (slug, base_team) in enumerate(((LEAGUE_A, 10), (LEAGUE_B, 50))):
        for g in range(n_games_per_league):
            game_id = 1000 * (league_index + 1) + g
            home, away = base_team + 2 * g, base_team + 2 * g + 1
            # Vary the scoreline so the pooled label set is not degenerate.
            home_goals, away_goals = (g % 3), ((g + league_index) % 2)
            action_frames.append(
                make_actions(game_id, home, away, home_goals, away_goals).assign(corpus=slug)
            )
            game_rows.append(
                {
                    "game_id": game_id,
                    "season": "2015-2016",
                    "provider": "statsbomb",
                    "game_day": g + 1,
                    "home_team_id": home,
                    "away_team_id": away,
                    "home_score": home_goals,
                    "away_score": away_goals,
                    "corpus": slug,
                }
            )
    return pd.concat(action_frames, ignore_index=True), pd.DataFrame(game_rows)


def make_state(n_games_per_league: int = 4) -> pd.DataFrame:
    """A minimal state table of the shape the permutation control operates on."""
    _, games = make_pool(n_games_per_league)
    rows = []
    for game in games.itertuples(index=False):
        difference = game.home_score - game.away_score
        outcome = "home_win" if difference > 0 else "draw" if difference == 0 else "away_win"
        for window_index in range(len(checkpoints())):
            rows.append(
                {
                    "game_id": game.game_id,
                    "corpus": game.corpus,
                    "window_index": window_index,
                    "outcome_index": OUTCOME_TO_INDEX[outcome],
                }
            )
    return pd.DataFrame(rows)


# ------------------------------------------------------- the permutation control


def test_permutation_keeps_all_sixteen_rows_of_a_match_in_agreement():
    """The granularity IS the control.

    A match carries one label broadcast across its 16 checkpoints. Shuffling rows independently
    would break that invariant and collapse every model for a reason unrelated to the
    hypothesis. Negative control: replace the game-level mapping in `permute_match_labels`
    with a row-wise `rng.permutation` and this assertion fails.
    """
    permuted = op.permute_match_labels(make_state(), seed=0)
    per_match = permuted.groupby("game_id")["outcome_index"].nunique()
    assert (per_match == 1).all(), "a match ended up with more than one label across its rows"


def test_permutation_preserves_each_leagues_outcome_multiset():
    """A permutation relabels; it must not invent or destroy outcomes within a league."""
    state = make_state()
    permuted = op.permute_match_labels(state, seed=0)
    for slug in (LEAGUE_A, LEAGUE_B):
        before = state[state["corpus"] == slug].drop_duplicates("game_id")["outcome_index"]
        after = permuted[permuted["corpus"] == slug].drop_duplicates("game_id")["outcome_index"]
        assert sorted(before) == sorted(after)


def test_permutation_is_confined_within_one_league():
    """Home advantage differs between leagues, so a cross-league shuffle would manufacture it.

    Comparing the `corpus` column before and after would be vacuous -- the permutation copies
    that column either way. The two leagues are instead given disjoint label sets, so a label
    crossing the boundary is directly visible. Negative control: drop the `groupby("corpus")`
    in `permute_match_labels` and shuffle the pool as one, and this fails for every seed.
    """
    state = make_state(n_games_per_league=6)
    state.loc[state["corpus"] == LEAGUE_A, "outcome_index"] = OUTCOME_TO_INDEX["home_win"]
    state.loc[state["corpus"] == LEAGUE_B, "outcome_index"] = OUTCOME_TO_INDEX["away_win"]

    for seed in range(5):
        permuted = op.permute_match_labels(state, seed=seed)
        in_a = permuted[permuted["corpus"] == LEAGUE_A]["outcome_index"].unique()
        in_b = permuted[permuted["corpus"] == LEAGUE_B]["outcome_index"].unique()
        assert set(in_a) == {OUTCOME_TO_INDEX["home_win"]}
        assert set(in_b) == {OUTCOME_TO_INDEX["away_win"]}


def test_permutation_actually_changes_the_labels():
    """The playbook's lesson: a control that reproduces the real result is not a control.

    A season-level bijection there was a mathematical no-op across all 30 draws. This asserts
    the mirror-image property directly -- at least one seed must move at least one label.
    """
    state = make_state(n_games_per_league=8)
    moved = [
        not op.permute_match_labels(state, seed=s)["outcome_index"].equals(state["outcome_index"])
        for s in range(5)
    ]
    assert any(moved), "no seed changed any label; the permutation is a no-op"


def test_permutation_rejects_rows_without_provenance():
    state = make_state().drop(columns=["corpus"])
    with pytest.raises(ValueError, match="corpus"):
        op.permute_match_labels(state)


# ------------------------------------------------------- minimum detectable effect


def test_mde_matches_the_closed_form():
    """(z_{1-alpha/2} + z_{power}) * se, with se the standard error of the paired mean."""
    from scipy.stats import norm

    rng = np.random.default_rng(0)
    deltas = rng.normal(loc=0.0, scale=0.2, size=200)
    se = float(np.std(deltas, ddof=1) / np.sqrt(deltas.size))
    expected = (norm.ppf(0.975) + norm.ppf(0.80)) * se
    assert op.minimum_detectable_delta(deltas) == pytest.approx(expected, abs=1e-5)


def test_mde_shrinks_with_the_square_root_of_the_sample():
    """The whole reason this module pools: a 4x test fold halves the detectable effect."""
    rng = np.random.default_rng(1)
    small = rng.normal(scale=0.2, size=50)
    large = np.concatenate([small] * 4)
    ratio = op.minimum_detectable_delta(small) / op.minimum_detectable_delta(large)
    assert ratio == pytest.approx(2.0, rel=0.05)


def test_mde_is_nan_rather_than_a_number_when_there_is_nothing_to_bound():
    assert np.isnan(op.minimum_detectable_delta(np.array([0.3])))


# ------------------------------------------------------- per-match delta


def test_identical_models_give_a_zero_delta_on_every_match():
    state = make_state(n_games_per_league=2)
    probabilities = np.full((len(state), 3), 1 / 3)
    deltas = op.per_match_delta(state, probabilities, probabilities)
    assert (deltas.abs() < 1e-12).all()


def test_per_match_delta_collapses_sixteen_rows_to_one_number():
    """The match is the independent unit; 16 checkpoints of one game are the same game."""
    state = make_state(n_games_per_league=3)
    rng = np.random.default_rng(0)
    a = rng.dirichlet(np.ones(3), size=len(state))
    b = rng.dirichlet(np.ones(3), size=len(state))
    deltas = op.per_match_delta(state, a, b)
    assert len(deltas) == state["game_id"].nunique()
    assert len(deltas) * len(checkpoints()) == len(state)


def test_a_confidently_wrong_model_scores_worse_than_a_uniform_one():
    state = make_state(n_games_per_league=2)
    labels = state["outcome_index"].to_numpy()
    uniform = np.full((len(state), 3), 1 / 3)
    wrong = np.full((len(state), 3), 0.495)
    wrong[np.arange(len(labels)), labels] = 0.01
    assert (op.per_match_delta(state, wrong, uniform) > 0).all()


# ------------------------------------------------------- the pre-flight gate


def test_goal_derivation_gate_passes_on_a_consistent_pool():
    actions, games = make_pool()
    verdicts = op.goal_derivation_gate(actions, games)
    assert set(verdicts) == {LEAGUE_A, LEAGUE_B}
    assert all(v["match_rate"] == 1.0 for v in verdicts.values())
    assert all(v["passes_floor"] for v in verdicts.values())


def test_goal_derivation_gate_raises_rather_than_pooling_a_broken_corpus():
    """`ligue_1_2015_2016` once ingested 107 of 377 matches and reported success."""
    actions, games = make_pool()
    broken = games["corpus"] == LEAGUE_B
    games.loc[broken, "home_score"] = games.loc[broken, "home_score"] + 3
    with pytest.raises(RuntimeError, match=LEAGUE_B):
        op.goal_derivation_gate(actions, games)


def test_goal_derivation_gate_reports_per_corpus_not_pooled():
    """A pooled 99% hides one league at 96%, which is exactly what this gate exists to catch."""
    actions, games = make_pool(n_games_per_league=8)
    one_game = games.index[games["corpus"] == LEAGUE_B][0]
    games.loc[one_game, "home_score"] = games.loc[one_game, "home_score"] + 5
    verdicts = op.goal_derivation_gate(actions, games, floor=0.0)
    assert verdicts[LEAGUE_A]["match_rate"] == 1.0
    assert verdicts[LEAGUE_B]["match_rate"] < 1.0


# ------------------------------------------------------- reporting helpers


def test_per_league_breakdown_separates_the_leagues():
    state = make_state(n_games_per_league=3)
    labels = state["outcome_index"].to_numpy()
    good = np.full((len(state), 3), 0.005)
    good[np.arange(len(labels)), labels] = 0.99
    uniform = np.full((len(state), 3), 1 / 3)
    table = op.per_league_breakdown(state, {"good": good, "uniform": uniform})
    assert set(table["corpus"]) == {LEAGUE_A, LEAGUE_B}
    for slug in (LEAGUE_A, LEAGUE_B):
        rows = table[table["corpus"] == slug].set_index("model")["log_loss"]
        assert rows["good"] < rows["uniform"]


def test_outcome_balance_is_reported_per_corpus():
    state = make_state(n_games_per_league=6)
    balance = op.outcome_balance(state)
    assert set(balance["corpus"]) == {LEAGUE_A, LEAGUE_B}
    shares = balance.drop(columns=["corpus"]).sum(axis=1)
    assert np.allclose(shares.to_numpy(), 1.0, atol=1e-6)


# ------------------------------------------------------- the pooled state table


def test_pooling_is_a_concatenation_not_a_recomputation():
    """Each corpus's features must be identical whether built alone or inside the pool.

    All four leagues share `season` AND `provider`, and `match_state._rolling_form` groups on
    `(season, provider, team_id)` -- so pooling in one pass would make every feature depend on
    team ids being disjoint, an invariant enforced in a different module. Building per corpus
    makes the separation structural. Negative control: build the pooled table in one pass over
    the concatenated frames and re-point this test at a fixture where the two leagues reuse a
    team id; the form columns diverge.
    """
    from tacticalgraph.features.match_state import build_state_table, match_outcomes

    actions, games = make_pool(n_games_per_league=4)
    pooled = op.build_pooled_state_table(actions, games)

    feature_columns = [c for c in pooled.columns if c not in ("corpus",)]
    for slug in (LEAGUE_A, LEAGUE_B):
        alone = build_state_table(
            actions[actions["corpus"] == slug].reset_index(drop=True),
            match_outcomes(games[games["corpus"] == slug]),
        )
        from_pool = pooled[pooled["corpus"] == slug][feature_columns].reset_index(drop=True)
        pd.testing.assert_frame_equal(
            from_pool.sort_values(["game_id", "window_index"]).reset_index(drop=True),
            alone[feature_columns].sort_values(["game_id", "window_index"]).reset_index(drop=True),
        )


def test_pooled_state_table_carries_provenance_on_every_row():
    actions, games = make_pool(n_games_per_league=3)
    pooled = op.build_pooled_state_table(actions, games)
    assert pooled["corpus"].notna().all()
    assert set(pooled["corpus"]) == {LEAGUE_A, LEAGUE_B}
    assert len(pooled) == games["game_id"].nunique() * len(checkpoints())


# --------------------------------------------------------------------------------------
# Completeness and aggregation
# --------------------------------------------------------------------------------------


def test_a_partially_ingested_corpus_is_refused():
    paths = SimpleNamespace(
        spec=SimpleNamespace(seasons=(SimpleNamespace(key="2015-2016", n_matches_expected=3),))
    )
    op.assert_corpus_complete("x", paths, pd.DataFrame({"game_id": [1, 2, 3]}))
    with pytest.raises(RuntimeError, match="registry expects 3"):
        op.assert_corpus_complete("x", paths, pd.DataFrame({"game_id": [1, 2]}))


def _aggregator():
    path = Path(__file__).resolve().parents[1] / "scripts" / "aggregate_outcome_pool.py"
    spec = importlib.util.spec_from_file_location("aggregate_outcome_pool", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(seed: int, test_confidence: tuple[float, float], val=(0.5, 0.9)) -> dict:
    """Two configurations on six matches; `test_confidence` is each one's mass on the truth."""
    games = np.repeat(np.arange(6), 2)
    labels = games % 3

    def probabilities(confidence):
        out = np.full((len(labels), 3), (1 - confidence) / 2)
        out[np.arange(len(labels)), labels] = confidence
        return out

    return {
        "game_id": games, "window_index": np.tile([0, 1], 6), "outcome_index": labels,
        "configs": np.array(['{"c": "a"}', '{"c": "b"}']),
        "val_loss": np.array(val) + 0.001 * seed,
        "test": np.stack([probabilities(c) for c in test_confidence]),
        "ladder_prior": probabilities(1 / 3), "ladder_B1": probabilities(0.5),
    }


def test_the_configuration_is_chosen_on_validation_whatever_test_says():
    agg = _aggregator()
    for test_confidence in ((0.9, 0.1), (0.1, 0.9)):
        runs = {s: _run(s, test_confidence) for s in range(3)}
        summary, _ = agg.score_arm(runs, n_boot=50)
        assert summary["config"] == {"c": "a"}


def test_h2_promotion_needs_both_a_lower_mean_and_significance():
    agg = _aggregator()

    def arm(confidences):
        return agg.score_arm(
            {s: _run(s, (c, c)) for s, c in enumerate(confidences)}, n_boot=50
        )

    base, base_losses = arm([0.5] * 8)
    better, better_losses = arm([0.6 + 0.01 * s for s in range(8)])
    assert agg.compare_arms(base, better, base_losses, better_losses, n_boot=50)["promote"]
    two, two_losses = arm([0.6, 0.61])
    assert not agg.compare_arms(base, two, base_losses, two_losses, n_boot=50)["promote"]


def test_a_control_that_beats_the_prior_fails_loudly():
    agg = _aggregator()
    leaking, _ = agg.score_arm({0: _run(0, (0.8, 0.8))}, n_boot=50)
    with pytest.raises(RuntimeError, match="NEGATIVE CONTROL FAILED"):
        agg.check_control(leaking)
    honest, _ = agg.score_arm({0: _run(0, (0.3, 0.3))}, n_boot=50)
    agg.check_control(honest)
