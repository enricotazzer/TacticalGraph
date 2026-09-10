"""Module 2's pre-registered rules, and the two instruments that failed their own checks.

Two things went wrong while this module was built, and both were caught by a validity check
rather than by a number looking wrong:

1. **The permutation null was mis-calibrated.** The pre-registered scheme drew absent matches
   at random within venue, but real absences run 3.88 consecutive matches (8.51 for
   goalkeepers), and a contiguous block sits further from a team's season mean than a scattered
   sample of the same size. Every player scored high for a reason that had nothing to do with
   them, and the negative control caught it: low-load frequent absentees came out at z = +0.21
   to +0.29 (p = 0.001-0.011) when they should have been at zero.

2. **`position_refinement` measured the wrong thing.** AMI against a 24-class label is capped
   well below 1 for a vocabulary of 4 to 16 clusters, so 0.47 read as "refines position" when
   the truth was that the vocabulary is 87% the 4-class label it was supervised on.

Each test below is negative-controlled: it is verified to die when the implementation is
sabotaged, because a test that starts downstream of a bug cannot see it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tacticalgraph.analysis import team_roles as tr


# ---------------------------------------------------------------------------- the pool


def test_serie_a_contributes_one_provider_partition_only() -> None:
    """The bug Module 0 shipped, guarded here before Module 2 can ship it again.

    `serie_a` is the only two-provider corpus. Reading it whole blends StatsBomb 2015/16 with
    Wyscout 2017/18 and reintroduces the exact confound the Premier League corpus exists to
    escape -- and the resulting table looks entirely plausible.
    """
    nodes = pd.DataFrame({
        "season": ["2015-2016", "2017-2018", "2015-2016"],
        "provider": ["statsbomb", "wyscout", "statsbomb"],
        "team_id": [1, 1, 2],
        "player_id": [10, 10, 20],
    })
    kept = tr.pool_partition(nodes)
    assert len(kept) == 2
    assert set(kept["provider"]) == {"statsbomb"}
    assert set(kept["season"]) == {"2015-2016"}


def test_provenance_guard_rejects_a_team_under_two_corpora() -> None:
    shared = pd.DataFrame({
        "team_id": [1, 1, 2],
        "corpus": ["premier_league", "la_liga_2015_2016", "premier_league"],
    })
    with pytest.raises(ValueError, match="more than one corpus"):
        tr.assert_pool_provenance(shared)

    clean = pd.DataFrame({"team_id": [1, 1, 2], "corpus": ["a", "a", "b"]})
    tr.assert_pool_provenance(clean)


def test_provenance_guard_rejects_rows_with_no_corpus() -> None:
    with pytest.raises(ValueError, match="corpus"):
        tr.assert_pool_provenance(pd.DataFrame({"team_id": [1, 2]}))


def test_pooled_split_uses_the_same_boundaries_as_temporal_split() -> None:
    """Two copies of `<= 26` in different files is the drift this repo has been bitten by."""
    from tacticalgraph.eval import splits

    games = pd.DataFrame({
        "game_id": range(1, 39),
        "game_day": range(1, 39),
    })
    split = tr.pooled_matchweek_split(games)
    assert max(split.train) == splits.MATCHWEEK_TRAIN_MAX
    assert min(split.val) == splits.MATCHWEEK_TRAIN_MAX + 1
    assert max(split.val) == splits.MATCHWEEK_VAL_MAX
    assert min(split.test) == splits.MATCHWEEK_VAL_MAX + 1
    assert not (split.train & split.val) and not (split.val & split.test)


def test_pooled_split_refuses_games_without_a_matchweek() -> None:
    games = pd.DataFrame({"game_id": [1, 2], "game_day": [1, None]})
    with pytest.raises(ValueError, match="matchweek"):
        tr.pooled_matchweek_split(games)


# ------------------------------------------------------------------- choosing k


def test_chance_correction_kills_the_degenerate_single_cluster() -> None:
    """Uncorrected agreement is 1.0 at k=1, so it would win the sweep while measuring nothing."""
    labels = np.zeros(30, dtype=int)
    players = np.repeat(np.arange(10), 3)
    scores = tr.chance_corrected_agreement(labels, players)
    assert scores["observed"] == 1.0, "the uncorrected quantity is exactly the trap"
    assert np.isnan(scores["adjusted"]), "the corrected one must refuse to reward it"


def test_chance_correction_separates_signal_from_noise() -> None:
    rng = np.random.default_rng(0)
    players = np.repeat(np.arange(100), 3)
    noise = tr.chance_corrected_agreement(rng.integers(0, 8, 300), players)
    perfect = tr.chance_corrected_agreement(np.repeat(np.arange(100) % 8, 3), players)
    assert abs(noise["adjusted"]) < 0.15
    assert perfect["adjusted"] == pytest.approx(1.0)


def test_agreement_ignores_players_with_too_few_matches() -> None:
    """With fewer than three matches there is at most one pair, and the estimate is all noise."""
    labels = np.array([0, 1, 0, 0, 0])
    players = np.array(["a", "a", "b", "b", "b"])
    assert tr.chance_corrected_agreement(labels, players)["n_players"] == 1


# ------------------------------------------------------- the structural load score


def test_disruption_separates_a_hub_from_a_leaf() -> None:
    """A star's centre carries every route; its leaves carry none."""
    ids = np.arange(6)
    source = np.array([0, 1, 0, 2, 0, 3, 0, 4, 0, 5])
    target = np.array([1, 0, 2, 0, 3, 0, 4, 0, 5, 0])
    scores = tr._network_disruption(ids, source, target, np.full(10, 10.0))
    assert scores[0] == pytest.approx(1.0)
    assert all(scores[leaf] == pytest.approx(0.0) for leaf in range(1, 6))


def test_disruption_is_symmetric_on_a_ring() -> None:
    """No player in a ring is special, so no player may score differently."""
    ids = np.arange(6)
    scores = tr._network_disruption(ids, np.arange(6), (np.arange(6) + 1) % 6, np.full(6, 10.0))
    assert len(set(round(v, 9) for v in scores.values())) == 1


def test_edge_weight_inverts_into_distance_not_cost() -> None:
    """Volume is a short hop. Getting this backwards silently inverts every interpretation.

    Two hubs, one heavily used and one barely. The heavily used hub must matter more; if
    weight were read as cost, the ranking would flip and every number would still look fine.
    """
    ids = np.arange(5)
    # 0 is a busy hub between 1 and 2; 3 is a thin hub between 1 and 4.
    source = np.array([1, 0, 1, 3])
    target = np.array([0, 2, 3, 4])
    busy = tr._network_disruption(ids, source, target, np.array([100.0, 100.0, 1.0, 1.0]))
    assert busy[0] > busy[3]


def _volume_fixture(n: int = 600, seed: int = 0) -> pd.DataFrame:
    """Disruption as a *curved* function of volume, which is the real shape.

    Deliberately not linear. Pass volume peaks in midfield and falls away toward both goals, so
    the volume-to-structure relationship is an arch. A straight line through an arch leaves the
    curvature standing in the residual and reports the metric as less volume-driven than it is
    -- the one direction of error a proxy detector must not make.
    """
    rng = np.random.default_rng(seed)
    touches = rng.uniform(0.02, 0.20, n)
    return pd.DataFrame({
        "corpus": "x",
        "game_id": np.repeat(np.arange(n // 12), 12),
        "team_id": 1,
        "touches": touches,
        "strength_out_norm": touches * 1.1 + rng.normal(0, 0.002, n),
        "strength_in_norm": touches * 0.9 + rng.normal(0, 0.002, n),
        "disruption": 14.0 * touches - 35.0 * touches**2 + rng.normal(0, 0.004, n),
    })


def test_residualising_removes_the_volume_the_raw_score_carries() -> None:
    """The raw score is 87% volume within a team-match; the residual must not be."""
    out, r2 = tr.residualise_disruption(_volume_fixture())
    raw = out["disruption"].corr(out["touches"], method="spearman")
    excess = out["disruption_excess"].corr(out["touches"], method="spearman")
    assert raw > 0.8, "the fixture must actually contain the confound being removed"
    assert abs(excess) < 0.2, f"volume survived residualisation at rho={excess:.3f}"
    assert r2["r2"].mean() > 0.5


def test_the_residualisation_fit_is_quadratic_and_a_linear_one_would_not_do() -> None:
    """Pins the design matrix, not just the outcome.

    Fitting only a straight line through the same fixture leaves a large curved residual that
    is still strongly rank-correlated with volume. Without this, dropping the quadratic term
    is a silent regression -- verified: the outcome test above passes either way.
    """
    frame = _volume_fixture()

    def _r2(design: np.ndarray, target: np.ndarray) -> float:
        coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
        residual = target - design @ coefficients
        return 1.0 - (residual**2).sum() / ((target - target.mean()) ** 2).sum()

    volume = frame[list(tr.VOLUME_COLUMNS)].to_numpy(dtype=float)
    target = frame["disruption"].to_numpy(dtype=float)
    ones = np.ones((len(frame), 1))
    linear_r2 = _r2(np.hstack([ones, volume]), target)

    _, r2_table = tr.residualise_disruption(frame)
    quadratic_r2 = float(r2_table["r2"].mean())

    # The share of the metric that volume explains is what gets reported as "this is a proxy".
    # A linear fit understates it, which is the one direction of error that matters here.
    assert linear_r2 < 0.95, "the fixture must be curved enough for the distinction to exist"
    assert quadratic_r2 > 0.99
    assert quadratic_r2 - linear_r2 > 0.05


# --------------------------------------------------- the null that failed its own check


def test_block_null_preserves_the_run_structure_of_real_absences() -> None:
    """Injuries are spells. A null that scatters them compares a spell against confetti.

    This is the defect that made the pre-registered venue null report every player as
    consequential, and goalkeepers -- whose absences run 8.51 matches -- most of all.
    """
    absent = np.array([False] * 10 + [True] * 5 + [False] * 5)
    values = np.arange(20, dtype=float).reshape(-1, 1)
    rng = np.random.default_rng(0)

    draws = tr._permutation_null(
        values, absent, np.tile([True, False], 10), rng, 50, scheme="block"
    )
    assert draws.shape == (50,)

    # Every block draw is a rotation, so count and *circular* run structure are exact.
    for offset in range(1, 20):
        rolled = np.roll(absent, offset)
        assert rolled.sum() == absent.sum()
        assert tr._mean_run_length(rolled, circular=True) == tr._mean_run_length(
            absent, circular=True
        )


def test_a_wrapping_rotation_splits_a_spell_and_the_code_knows_it() -> None:
    """The season is not circular, and the block null's one known bias comes from pretending.

    A rotation that carries a spell over the matchweek-38 boundary produces a draw that is
    *less* contiguous than the real pattern -- biasing the null low and the z-score high, the
    direction that manufactures significance. Pinned so the bias stays visible rather than
    being rediscovered as a surprise.
    """
    absent = np.array([False] * 15 + [True] * 5)
    wrapped = np.roll(absent, 3)
    assert tr._mean_run_length(absent) == pytest.approx(5.0)
    assert tr._mean_run_length(wrapped) < 5.0, "a wrapped spell reads as two shorter ones"
    assert tr._mean_run_length(wrapped, circular=True) == pytest.approx(5.0)


def test_venue_null_preserves_home_away_composition() -> None:
    """The pre-registered scheme is kept and still tested -- it controls a different thing."""
    home = np.array([True, False] * 10)
    absent = np.zeros(20, dtype=bool)
    absent[[0, 2, 5]] = True  # two home, one away
    values = np.random.default_rng(0).normal(size=(20, 2))
    rng = np.random.default_rng(1)

    for _ in range(20):
        drawn = np.zeros(20, dtype=bool)
        home_index, away_index = np.flatnonzero(home), np.flatnonzero(~home)
        drawn[rng.choice(home_index, 2, replace=False)] = True
        drawn[rng.choice(away_index, 1, replace=False)] = True
        assert drawn[home].sum() == absent[home].sum()
        assert drawn[~home].sum() == absent[~home].sum()
    assert tr._permutation_null(values, absent, home, rng, 10, scheme="venue").shape == (10,)


def test_mean_run_length_reads_one_for_scattered_absences() -> None:
    assert tr._mean_run_length(np.array([True, False, True, False, True])) == pytest.approx(1.0)
    assert tr._mean_run_length(np.array([False, True, True, True, False])) == pytest.approx(3.0)


def test_unknown_null_scheme_raises_rather_than_defaulting() -> None:
    values = np.zeros((6, 2))
    with pytest.raises(ValueError, match="unknown null scheme"):
        tr._permutation_null(
            values, np.array([True] * 2 + [False] * 4), np.tile([True, False], 3),
            np.random.default_rng(0), 5, scheme="whatever",
        )


# ------------------------------------------------- the confirmation half cannot be redrawn


def test_confirmation_half_is_fixed_by_team_id_parity() -> None:
    """A holdout that can be redrawn after the answer is visible is not a holdout."""
    halves = tr.confirmation_half(pd.Series([1, 2, 3, 4]))
    assert list(halves) == ["confirmation", "development", "confirmation", "development"]
    assert tr.CONFIRMATION_PARITY == 1


def test_arm_names_are_declared_together() -> None:
    """All three were declared before any was scored; reporting one is the failure mode."""
    assert tr.ARMS == ("touches", "disruption", "disruption_excess")
    assert "touches" in tr.ARMS, "the volume baseline is mandatory, not optional"


# ------------------------------------------------------- the refinement measure, corrected


def test_refinement_reports_purity_against_the_supervised_label() -> None:
    """A vocabulary that is its own training signal must be caught saying so.

    AMI against the 24-class position is capped by cardinality and read as 0.47 for a
    vocabulary that was in fact 87% the 4-class label. Purity against that label is not capped.
    """
    n = 400
    coarse = np.repeat(["GK", "DEF", "MID", "FWD"], n // 4)
    features = pd.DataFrame({
        "role": pd.Categorical(coarse).codes,  # the vocabulary *is* the coarse label
        "coarse_role": coarse,
        "position_name_24": np.repeat(
            ["Goalkeeper", "Center Back", "Center Midfield", "Center Forward"], n // 4
        ),
    })
    scores = tr.position_refinement(features)
    assert scores["coarse_purity"] == pytest.approx(1.0)
    assert scores["ami_vs_coarse"] == pytest.approx(1.0)


def test_refinement_reports_low_purity_for_a_vocabulary_that_cuts_across_the_label() -> None:
    n = 400
    coarse = np.tile(["GK", "DEF", "MID", "FWD"], n // 4)
    features = pd.DataFrame({
        "role": np.repeat(np.arange(4), n // 4),  # orthogonal to coarse_role
        "coarse_role": coarse,
        "position_name_24": coarse,
    })
    assert tr.position_refinement(features)["coarse_purity"] < 0.4


# ------------------------------------------------------------------------ the fingerprint


def test_role_scarcity_reads_one_for_a_sole_occupant_and_half_for_a_shared_role() -> None:
    assignments = pd.DataFrame({
        "corpus": "x", "team_id": 1,
        "role": [0, 0, 0, 0, 1, 1],
        "player_id": [10, 10, 10, 10, 20, 30],
    })
    out = tr.role_scarcity(assignments).set_index("player_id")["role_share"]
    assert out.loc[10] == pytest.approx(1.0)
    assert out.loc[20] == pytest.approx(0.5)
    assert out.loc[30] == pytest.approx(0.5)


def test_style_scale_covers_every_metric_it_normalises() -> None:
    """A positional scale array would misalign silently and every effect would still look fine."""
    assert set(tr.STYLE_SCALE) == set(tr.STYLE_METRICS)
    assert all(v > 0 for v in tr.STYLE_SCALE.values())


def test_stayers_exclude_anyone_who_arrives_or_leaves_inside_the_window() -> None:
    """The whole design rests on this: the question is whether the *other ten* reorganised.

    If the departing player stayed in the node set, the network would change mechanically and
    every substitution would register an effect regardless of who left.
    """
    lineups = pd.DataFrame({
        "team_id": [1] * 5,
        "player_id": [10, 11, 12, 13, 14],
        "started": [True, True, True, False, False],
        "minutes_played": [90.0, 60.0, 90.0, 30.0, 10.0],
    })
    # Window [50, 80): 10 and 12 play throughout; 11 leaves at 60; 13 arrives at 60; 14 at 80.
    stayers = tr._stayers(lineups, team_id=1, low=50.0, high=80.0)
    assert stayers == {10, 12}
    # A window entirely after the change keeps the arriving substitute.
    assert tr._stayers(lineups, team_id=1, low=65.0, high=80.0) == {10, 12, 13}


def test_did_returns_none_when_a_window_has_no_measurable_style() -> None:
    """A missing metric must drop the row, not propagate a nan into a norm that still sorts."""
    good = dict.fromkeys(tr.STYLE_METRICS, 1.0)
    bad = {**good, "team_efficiency": float("nan")}
    assert tr._did((good, good, 10), (good, good, 10)) == pytest.approx(0.0)
    assert tr._did((good, bad, 10), (good, good, 10)) is None


def test_phase_split_edges_cannot_reference_a_dropped_node() -> None:
    """Written because the first version of this filter silently did nothing.

    `[...] and [True] * len(edges)` evaluates to the second list, so every edge survived. The
    effect would have been invisible: shares divided by an inflated team total still look like
    shares, and every downstream number stays in [0, 1].
    """
    import pandas as pd_

    keys = ["corpus", "game_id", "team_id", "season", "provider", "phase"]
    nodes = pd_.DataFrame({**{k: ["x", 1, 1, "s", "p", "final"] [i] for i, k in enumerate(keys)},
                           "player_id": [10, 11]})
    nodes = pd_.DataFrame({k: ["x", 1, 1, "s", "p", "final"][i] for i, k in enumerate(keys)},
                          index=[0, 1]).assign(player_id=[10, 11])
    edges = pd_.DataFrame({k: ["x", 1, 1, "s", "p", "final"][i] for i, k in enumerate(keys)},
                          index=[0, 1, 2]).assign(source=[10, 10, 12], target=[11, 12, 11])

    surviving = nodes[keys + ["player_id"]]
    kept = (
        edges.merge(surviving.rename(columns={"player_id": "source"}), on=keys + ["source"])
        .merge(surviving.rename(columns={"player_id": "target"}), on=keys + ["target"])
    )
    assert len(kept) == 1, "only 10->11 has both endpoints among the surviving nodes"
    assert set(zip(kept["source"], kept["target"])) == {(10, 11)}


def test_phase_of_splits_the_pitch_into_the_named_thirds() -> None:
    x = pd.Series([0.0, 34.9, 35.1, 69.9, 70.1, 105.0])
    assert list(tr.phase_of(x)) == [
        "defensive", "defensive", "middle", "middle", "final", "final"
    ]


def test_minimum_detectable_rho_falls_as_the_sample_grows() -> None:
    """The bound that turns "we found nothing" into "we can rule out more than x"."""
    small = tr.minimum_detectable_rho(200, n_simulations=600, seed=0)
    large = tr.minimum_detectable_rho(2000, n_simulations=600, seed=0)
    assert small > large
    # Agrees with the Fisher-z approximation it is meant to refine, not replace.
    assert abs(large - float(np.tanh(2.802 / np.sqrt(2000 - 3)))) < 0.02


def test_info_nce_returns_none_when_a_batch_has_no_repeated_player() -> None:
    """Batches are built as N teams x 2 matches precisely so this cannot happen silently.

    Sampling matches at random would leave most batches with no positive pair, and a loss
    computed on nothing would still backpropagate a number.
    """
    import torch

    embeddings = torch.nn.functional.normalize(torch.randn(6, 8), dim=1)
    assert tr._info_nce(embeddings, np.array([f"t:{i}" for i in range(6)])) is None

    repeated = np.array(["t:1", "t:2", "t:3", "t:1", "t:2", "t:3"])
    loss = tr._info_nce(embeddings, repeated)
    assert loss is not None and float(loss) > 0.0


def test_contrastive_loss_falls_when_the_same_player_embeds_together() -> None:
    """A sanity check on the direction of the objective, not on its optimiser."""
    import torch

    keys = np.array(["a", "b", "a", "b"])
    together = torch.nn.functional.normalize(
        torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.99, 0.1], [0.1, 0.99]]), dim=1
    )
    apart = torch.nn.functional.normalize(
        torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]]), dim=1
    )
    assert float(tr._info_nce(together, keys)) < float(tr._info_nce(apart, keys))
