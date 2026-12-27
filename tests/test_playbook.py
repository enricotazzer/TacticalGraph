"""Module 3 (brief numbering)'s pre-registered family, and the permutation that was a no-op.

One thing went wrong while this module was built, and it is the module's central lesson:

**The first version of `permute_team_labels` relabeled whole seasons.** A bijection on team
identity -- team 24's entire 38-game season swapped with team 31's -- is a statistical no-op:
it produces the exact same multiset of p-values across the family, just attached to different
team_id values, so the surviving count after correction is IDENTICAL to the unpermuted run.
It reproduced the real result (290 of 5,760 surviving) across every one of 30 draws, which is
the clearest possible sign the permutation was not permuting the thing being tested. The fix
shuffles at team-match granularity instead -- one game's worth of one team's chains -- which
destroys the within-team, across-games consistency a genuine signature depends on while leaving
every cell-size guarantee intact.

Each test below is negative-controlled: it is verified to die when the implementation is
sabotaged, because a test that starts downstream of a bug cannot see it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tacticalgraph.analysis import playbook as pb
from tacticalgraph.graphs.passing_network import CLOCK_EPSILON


# ---------------------------------------------------------------------------- the family size


def test_family_size_matches_the_pre_registered_count() -> None:
    """5,760 = 80 teams x 8 clusters (signature) + 80 x 8 x 7 (conditional) + 80 x 8 (success).

    Fixed in the module docstring before any result existed. A change to the team count, the
    cluster count or the condition levels must change this number, not silently drift it.
    """
    teams = np.arange(80)
    rng = np.random.default_rng(0)
    chains = pd.DataFrame({
        "game_id": rng.integers(0, 1500, size=20000),
        "team_id": rng.choice(teams, size=20000),
        "cluster": rng.integers(0, pb.K_CLUSTERS, size=20000),
        "ends_in_shot": rng.random(20000) < 0.15,
        "game_state": rng.choice(pb.GAME_STATE_LEVELS, size=20000),
        "venue": rng.choice(pb.VENUE_LEVELS, size=20000),
        "substitution": rng.choice(pb.SUBSTITUTION_LEVELS, size=20000),
    })
    family = pb.build_family(chains, k=pb.K_CLUSTERS, min_cell=1)
    assert len(family) == 80 * pb.K_CLUSTERS + 80 * pb.K_CLUSTERS * 7 + 80 * pb.K_CLUSTERS
    assert len(family) == 5760
    assert (family["block"] == "signature").sum() == 640
    assert (family["block"] == "conditional").sum() == 4480
    assert (family["block"] == "success").sum() == 640


def test_undersized_cells_are_marked_not_tested_and_excluded_from_correction() -> None:
    """A cell under the minimum stays in the family count but never enters BH."""
    chains = pd.DataFrame({
        "game_id": np.arange(45) // 5,
        "team_id": [0] * 40 + [1] * 5,  # team 1 has far too few chains
        "cluster": [0] * 20 + [1] * 20 + [0] * 5,
        "ends_in_shot": [False] * 45,
        "game_state": ["drawing"] * 45,
        "venue": ["home"] * 45,
        "substitution": ["before"] * 45,
    })
    family = pb.build_family(chains, k=2, min_cell=30)
    assert len(family) == 2 * 2 + 2 * 2 * 7 + 2 * 2  # still the full declared count
    team1_rows = family[family["team_id"] == 1]
    assert not team1_rows["tested"].any(), "team 1's 5-chain cells must all fail the size bar"

    corrected = pb.correct_family(family)
    assert corrected.loc[~corrected["tested"], "q_value"].isna().all()
    assert not corrected.loc[~corrected["tested"], "surviving"].any()


# ---------------------------------------------------------------------------- the statistics


def test_two_proportion_p_is_near_one_for_identical_rates() -> None:
    p = pb.two_proportion_p(np.array([50]), np.array([100]), np.array([500]), np.array([1000]))
    assert p[0] > 0.9


def test_two_proportion_p_is_near_zero_for_a_large_clear_difference() -> None:
    p = pb.two_proportion_p(np.array([800]), np.array([1000]), np.array([200]), np.array([1000]))
    assert p[0] < 1e-10


def test_two_proportion_p_handles_a_zero_variance_cell_without_producing_nan() -> None:
    """Every chain landing the same way on both sides gives se=0; must return 1.0, not NaN.

    A NaN here would silently corrupt the BH sort -- np.argsort places NaN at the end
    regardless of magnitude, which would misrank every real p-value below it.
    """
    p = pb.two_proportion_p(np.array([0]), np.array([50]), np.array([0]), np.array([80]))
    assert p[0] == 1.0
    assert np.isfinite(p).all()


def test_benjamini_hochberg_is_monotone_non_decreasing_in_the_raw_p_value() -> None:
    rng = np.random.default_rng(0)
    p_values = rng.uniform(0, 1, 500)
    q_values = pb.benjamini_hochberg(p_values)
    order = np.argsort(p_values)
    assert np.all(np.diff(q_values[order]) >= -1e-12)


def test_benjamini_hochberg_rejects_nothing_when_every_p_value_is_one() -> None:
    q_values = pb.benjamini_hochberg(np.ones(200))
    assert np.allclose(q_values, 1.0)


def test_benjamini_hochberg_accepts_an_obviously_real_signal() -> None:
    """A handful of tiny p-values among noise must survive at q=0.05."""
    rng = np.random.default_rng(0)
    p_values = np.concatenate([np.full(10, 1e-8), rng.uniform(0.3, 1.0, 990)])
    q_values = pb.benjamini_hochberg(p_values)
    assert (q_values[:10] <= 0.05).all()


# --------------------------------------------------------------- the permutation that was a no-op


def test_team_match_permutation_changes_the_family_result() -> None:
    """The regression test for the bug this module's docstring documents.

    A season-level relabeling reproduces the exact same surviving count every time (it is a
    bijection on labels, so the multiset of p-values never changes). The fix must not.

    Condition levels are drawn independently at random (not held constant) so every cell in
    the family is populated -- a degenerate fixture where e.g. every chain is "home" leaves
    every "away" cell at n=0, which is correctly marked `not_tested` but still carries a NaN
    raw p-value, and NaN-vs-NaN is exactly the kind of noise this comparison should not have
    to reason about.
    """
    rng = np.random.default_rng(0)
    n_games = 60
    chains = pd.DataFrame({
        "corpus": "x",
        "game_id": np.repeat(np.arange(n_games), 20),
        "team_id": np.tile(np.repeat([0, 1], 10), n_games),
    })
    n = len(chains)
    # Team 0 always draws cluster 0; team 1 is uniform -- a real, detectable signature.
    cluster = np.where(
        chains["team_id"] == 0,
        rng.choice([0, 1], size=n, p=[0.9, 0.1]),
        rng.integers(0, 2, size=n),
    )
    chains = chains.assign(
        cluster=cluster, ends_in_shot=False,
        game_state=rng.choice(["winning", "drawing", "losing"], size=n),
        venue=rng.choice(["home", "away"], size=n),
        substitution=rng.choice(["before", "after"], size=n),
    )

    permuted = pb.permute_team_labels(chains, seed=1)
    # Season-level bijection sabotage, mirroring the bug: collapse to one map per corpus.
    real_teams = np.sort(chains["team_id"].unique())
    bijection = dict(zip(real_teams, real_teams[::-1]))
    bijected = chains.assign(team_id=chains["team_id"].map(bijection))

    family_real = pb.build_family(chains, k=2, min_cell=1)
    family_permuted = pb.build_family(permuted, k=2, min_cell=1)
    family_bijected = pb.build_family(bijected, k=2, min_cell=1)

    # The bijection must reproduce the exact multiset of p-values (the bug, confirmed present).
    assert np.allclose(
        np.sort(family_real["p_value"].to_numpy()),
        np.sort(family_bijected["p_value"].to_numpy()),
        equal_nan=True,
    )
    # The team-match permutation must NOT: team 0's real signature is gone once its games are
    # scattered across random other teams' chains.
    assert not np.allclose(
        np.sort(family_real["p_value"].to_numpy()),
        np.sort(family_permuted["p_value"].to_numpy()),
        equal_nan=True,
    )


def test_team_match_permutation_preserves_each_teams_total_chain_count() -> None:
    """Every real team_id's TOTAL chain count is exactly preserved -- the same 760 team-match
    slots, only reordered, so the multiset of totals cannot change.

    Not tested here: preservation *per individual team-match*. A uniform permutation can
    occasionally send both of one game's two slots to the same new label (documented in
    `permute_team_labels`), merging two team-matches into one roughly-double-sized group --
    harmless for MIN_CELL_CHAINS (verified separately on the real pool: 0 cells excluded under
    30 permutation draws, same as the unpermuted run) but real, so it is not asserted away here.
    """
    chains = pd.DataFrame({
        "corpus": "x",
        "game_id": np.repeat(np.arange(30), 15),
        "team_id": np.tile(np.repeat([0, 1, 2], 5), 30),
    })
    real_totals = chains.groupby("team_id").size().sort_index()
    permuted = pb.permute_team_labels(chains, seed=0)
    permuted_totals = permuted.groupby("team_id").size().sort_index()
    pd.testing.assert_series_equal(real_totals, permuted_totals, check_names=False)


def test_permutation_is_confined_within_one_corpus() -> None:
    """Cross-league shuffling would manufacture a spurious league-identity signal."""
    chains = pd.DataFrame({
        "corpus": ["a"] * 20 + ["b"] * 20,
        "game_id": list(range(10)) * 2 + list(range(10, 20)) * 2,
        "team_id": [0, 1] * 20,
    })
    permuted = pb.permute_team_labels(chains, seed=0)
    assert (permuted["corpus"] == chains["corpus"]).all(), "corpus membership must never move"


# --------------------------------------------------------------------------- game state timing


def test_game_state_never_reads_a_goal_at_or_after_the_chains_own_start_minute() -> None:
    """A chain that itself produces the goal must not be labelled by that goal.

    Sabotage target: swapping `allow_exact_matches=False` to `True` in `add_game_state` would
    let a chain ending in a 40th-minute goal see itself as already 1-0 up at minute 40 -- this
    test is written to fail under exactly that change.
    """
    actions = pd.DataFrame({
        "game_id": [1, 1], "team_id": [10, 10], "player_id": [1, 1],
        "type_name": ["shot", "shot"], "result_name": ["success", "success"],
        "period_id": [1, 1], "time_seconds": [40 * 60.0, 40 * 60.0],
    })
    games = pd.DataFrame({"game_id": [1], "home_team_id": [10], "away_team_id": [20]})
    chains = pd.DataFrame({
        "game_id": [1], "team_id": [10], "start_minute": [40.0],
    })
    out = pb.add_game_state(chains, actions, games)
    assert out["game_state"].iloc[0] == "drawing", (
        "the chain that scores the goal must see the pre-goal state, not the post-goal one"
    )


def test_game_state_reads_a_goal_strictly_before_the_next_chain() -> None:
    actions = pd.DataFrame({
        "game_id": [1], "team_id": [10], "player_id": [1],
        "type_name": ["shot"], "result_name": ["success"],
        "period_id": [1], "time_seconds": [40 * 60.0],
    })
    games = pd.DataFrame({"game_id": [1], "home_team_id": [10], "away_team_id": [20]})
    chains = pd.DataFrame({"game_id": [1], "team_id": [10], "start_minute": [41.0]})
    out = pb.add_game_state(chains, actions, games)
    assert out["game_state"].iloc[0] == "winning"


def test_game_state_credits_an_opponent_goal_as_losing() -> None:
    actions = pd.DataFrame({
        "game_id": [1], "team_id": [20], "player_id": [1],
        "type_name": ["shot"], "result_name": ["success"],
        "period_id": [1], "time_seconds": [10 * 60.0],
    })
    games = pd.DataFrame({"game_id": [1], "home_team_id": [10], "away_team_id": [20]})
    chains = pd.DataFrame({"game_id": [1], "team_id": [10], "start_minute": [11.0]})
    out = pb.add_game_state(chains, actions, games)
    assert out["game_state"].iloc[0] == "losing"


# --------------------------------------------------------------------------------- coherence


def test_bigram_profiles_drop_the_first_token() -> None:
    """`started_with_set_piece` is a function of exactly the token being dropped here.

    Sabotage target: removing the `valid[:, 0] = False` line would let a chain's very first
    action type leak into its bigram profile, reintroducing the clustering feature the
    coherence check exists to be independent of.
    """
    from tacticalgraph.data.schema import PROVIDER_COMPARABLE_TYPES

    vocabulary = sorted(PROVIDER_COMPARABLE_TYPES)
    a, b, c = vocabulary[0], vocabulary[1], vocabulary[2]
    actions = pd.DataFrame({
        "game_id": [1, 1, 1], "possession_id": [0, 0, 0], "team_id": [10, 10, 10],
        "player_id": [1, 1, 1], "period_id": [1, 1, 1],
        "time_seconds": [0.0, 1.0, 2.0],
        "type_name": [a, b, c], "result_name": ["success"] * 3,
        "start_x": [10.0, 20.0, 30.0], "start_y": [10.0, 10.0, 10.0],
        "end_x": [20.0, 30.0, 40.0], "end_y": [10.0, 10.0, 10.0],
    })
    chains = pd.DataFrame({"game_id": [1], "possession_id": [0], "n_actions": [3]})
    profiles, vocab = pb._bigram_profiles(actions, chains)
    n = len(vocab)
    # Only the (b, c) bigram should be present -- (a, b) used the dropped first token.
    a_idx, b_idx, c_idx = vocab.index(a), vocab.index(b), vocab.index(c)
    assert profiles[0, b_idx * n + c_idx] == pytest.approx(1.0)
    assert profiles[0, a_idx * n + b_idx] == pytest.approx(0.0)


def test_coherence_lift_is_large_for_clusters_with_genuinely_different_grammar() -> None:
    """Positive control: clusters that truly differ in action grammar must show a real lift."""
    from tacticalgraph.data.schema import PROVIDER_COMPARABLE_TYPES

    vocabulary = sorted(PROVIDER_COMPARABLE_TYPES)
    a, b = vocabulary[0], vocabulary[1]
    n_per_cluster = 300
    rows, chain_rows = [], []
    for chain_id in range(2 * n_per_cluster):
        cluster = chain_id // n_per_cluster
        type_a, type_b = (a, a) if cluster == 0 else (b, b)
        for step, t in enumerate([type_a, type_a, type_b]):
            rows.append({
                "game_id": chain_id, "possession_id": 0, "team_id": 10, "player_id": 1,
                "period_id": 1, "time_seconds": float(step),
                "type_name": t, "result_name": "success",
                "start_x": 10.0, "start_y": 10.0, "end_x": 20.0, "end_y": 10.0,
            })
        chain_rows.append({"game_id": chain_id, "possession_id": 0, "n_actions": 3})
    actions = pd.DataFrame(rows)
    chains = pd.DataFrame(chain_rows)
    labels = np.repeat([0, 1], n_per_cluster)

    result = pb.sequence_coherence(actions, chains, labels, k=2, n_permutations=20, seed=0)
    assert result["lift"] > 0.5
    assert result["p_value"] < 0.1


# ---------------------------------------------------------------------------- the deliverable


def test_playbook_table_contains_only_surviving_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """`team_names` reads every pool corpus's teams table, which needs DATA_ROOT -- mocked out
    here so this test exercises `build_playbook_table`'s own logic, not the data layer under it.
    """
    monkeypatch.setattr(pb, "team_names", lambda *a, **k: {1: "Team A", 2: "Team B"})

    family = pd.DataFrame({
        "team_id": [1, 1, 2], "cluster": [0, 1, 0],
        "block": ["signature", "signature", "signature"],
        "condition": [None, None, None], "level": [None, None, None],
        "x_focal": [10, 5, 3], "n_focal": [20, 20, 20],
        "x_rest": [5, 15, 10], "n_rest": [80, 80, 80],
        "p_value": [0.001, 0.9, 0.5], "tested": [True, True, True],
        "q_value": [0.01, 0.9, 0.5], "surviving": [True, False, False],
    })
    chains = pd.DataFrame({
        "game_id": [1, 2, 3], "possession_id": [0, 0, 0], "team_id": [1, 1, 2],
        "ends_in_shot": [True, False, False], "n_actions": [3, 3, 3],
        "duration_seconds": [5.0, 5.0, 5.0], "start_x": [10.0] * 3, "end_x": [20.0] * 3,
        "net_dx": [10.0] * 3, "directness": [0.5] * 3, "xt_gain": [0.1] * 3,
        "started_with_set_piece": [0.0] * 3, "width_used": [5.0] * 3,
    })
    labels = np.array([0, 0, 0])
    out = pb.build_playbook_table(family, chains, labels)
    assert len(out) == 1
    assert out["team_id"].iloc[0] == 1 and out["cluster"].iloc[0] == 0


# ------------------------------------------------------------- correlated chains within a match


def _simulate(
    seed: int, team_boost: float = 0.0, winning_boost: float = 0.0,
    n_teams: int = 20, n_matches: int = 30, per_match: int = 40,
) -> pd.DataFrame:
    """Chains whose cluster mix varies strongly from match to match.

    Each team-match draws its own cluster-0 probability, so chains within it are correlated.
    `team_boost` is a real signature of team 0; `winning_boost` is a shift EVERY team makes.
    """
    rng = np.random.default_rng(seed)
    n_groups = n_teams * n_matches
    size = n_groups * per_match
    group = np.repeat(np.arange(n_groups), per_match)
    team = group // n_matches
    state = rng.choice(pb.GAME_STATE_LEVELS, size=size)
    probability = rng.beta(2, 6, size=n_groups)[group]
    probability = probability + team_boost * (team == 0) + winning_boost * (state == "winning")
    cluster = np.where(rng.random(size) < probability, 0, rng.integers(1, 4, size=size))
    return pd.DataFrame({
        "game_id": group, "team_id": team, "cluster": cluster,
        "ends_in_shot": rng.random(size) < 0.15, "game_state": state,
        "venue": rng.choice(pb.VENUE_LEVELS, size=size),
        "substitution": rng.choice(pb.SUBSTITUTION_LEVELS, size=size),
    })


def test_cluster_robust_p_holds_its_level_where_the_pooled_z_test_does_not() -> None:
    """No team effect at all, only match-to-match variation."""
    robust, naive = [], []
    for seed in range(5):
        family = pb.build_family(_simulate(seed), k=4)
        rows = family[(family["block"] == "signature") & (family["cluster"] == 0)]
        robust.extend(rows["p_value"] < 0.05)
        naive.extend(rows["p_value_naive"] < 0.05)
    assert np.mean(naive) > 0.25
    assert 0.0 < np.mean(robust) < 0.11


def test_an_injected_signature_is_still_found() -> None:
    corrected = pb.correct_family(pb.build_family(_simulate(0, team_boost=0.3), k=4))
    row = corrected[
        (corrected["block"] == "signature") & (corrected["team_id"] == 0)
        & (corrected["cluster"] == 0)
    ]
    assert row["surviving"].all()


def test_a_league_wide_condition_effect_survives_but_is_not_team_specific() -> None:
    corrected = pb.correct_family(pb.build_family(_simulate(0, winning_boost=0.25), k=4))
    rows = corrected[(corrected["level"] == "winning") & (corrected["cluster"] == 0)]
    assert len(rows) == 20 and rows["surviving"].all()
    assert not rows["team_specific"].any()
    assert corrected.loc[corrected["block"] != "conditional", "q_team_specific"].isna().all()


def test_a_condition_effect_only_one_team_has_is_team_specific() -> None:
    chains = _simulate(0)
    boosted = (chains["team_id"] == 0) & (chains["game_state"] == "winning")
    chains.loc[boosted & (np.arange(len(chains)) % 2 == 0), "cluster"] = 0
    corrected = pb.correct_family(pb.build_family(chains, k=4))
    row = corrected[
        (corrected["level"] == "winning") & (corrected["cluster"] == 0)
        & (corrected["team_id"] == 0)
    ]
    assert row["team_specific"].all()


def test_permutation_control_reports_every_block() -> None:
    chains = _simulate(0, n_teams=4, n_matches=6).assign(corpus="x")
    control = pb.permutation_control(chains, k=4, n_permutations=2)
    assert set(control["per_block"]) == {"signature", "conditional", "success", "team_specific"}
    for block in control["per_block"].values():
        assert len(block["counts"]) == 2 and block["max"] >= block["mean"]
    verdicts = pb.block_verdicts(pb.correct_family(pb.build_family(chains, k=4)), control)
    assert set(verdicts) == set(control["per_block"])


def test_game_state_orders_stoppage_time_by_period_not_elapsed_minutes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 45+2' goal precedes a 45:30 second-half chain; a 46' goal follows a 45+3' chain."""
    actions = pd.DataFrame({
        "game_id": [1, 2], "team_id": [10, 10], "player_id": [1, 1],
        "type_name": ["shot", "shot"], "result_name": ["success", "success"],
        "period_id": [1, 2], "time_seconds": [47 * 60.0, 60.0],
    })
    games = pd.DataFrame({
        "game_id": [1, 2], "home_team_id": [10, 10], "away_team_id": [20, 20],
    })
    pinned = 45.0 - CLOCK_EPSILON  # what `match_clock` gives any first-half stoppage action
    chains = pd.DataFrame({
        "game_id": [1, 1, 1, 2], "team_id": [10, 10, 10, 10],
        # second half; same stoppage after the goal; the goal's own instant; first-half stoppage
        "start_minute": [45.5, 48.0, 47.0, 48.0],
        "start_clock": [45.5, pinned, pinned, pinned],
    })
    chains["tag"] = range(4)  # the merge does not keep the input order
    out = pb.add_game_state(chains, actions, games).sort_values("tag")
    assert list(out["game_state"]) == ["winning", "winning", "drawing", "drawing"]

    monkeypatch.setattr(pb, "substitution_events", lambda _c: pd.DataFrame({
        "corpus": ["x"], "game_id": [1], "team_id": [10], "minute": [46.0],
    }))
    subs = pb.add_substitution_state(chains.assign(corpus="x"))
    assert list(subs["substitution"]) == ["before"] * 4
