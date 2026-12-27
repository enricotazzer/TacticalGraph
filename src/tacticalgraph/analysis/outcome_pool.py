"""Module 4 (brief numbering) -- in-match result prediction at pool scale.

This repository numbers result prediction Module 3; the brief numbers it M4. The mapping table
in the README records that, and nothing is renamed here.

The module already exists and its evaluation methodology is the strongest in the project: a
leak rule enforced by truncation tests, Transformer causality verified empirically, uncertainty
resampled by match rather than by row, validation-only sweeps, and `reject_random_split`. What
it does not have is a denominator. Every published number comes from one corpus with a
**50-match test fold**, and the standing conclusion is a null -- the graph model is
"indistinguishable from B1", delta +0.0076, 0 of 10 seeds significant.

A null measured on 50 matches cannot tell *no effect* apart from *no power*, and this module has
never reported a bound either way. That is the gap this file closes, and the ROADMAP already
asked for it in general terms: "minimum detectable effect. Do this for every null, not just
this one."

=======================================================================================
PRE-REGISTRATION. Every rule in this block was fixed before any pooled result existed.
=======================================================================================

**Corpus.** The four complete 2015/16 leagues -- the same pool `analysis.team_roles` and
`analysis.playbook` use. 1,517 matches, 80 teams, one season, one provider, the only
unconfounded panel Module 0 found. `serie_a` contributes its StatsBomb 2015/16 partition only;
`team_roles.pool_partition` and `assert_pool_provenance` are reused rather than re-implemented,
because Module 0 and Module 2 each shipped a version of the bug where reading `serie_a` whole
silently blends two providers.

**Networks.** The `*_openplay` windowed tables, which drop the two pass types that fail Module
0's cross-league comparability gate. The pool's whole axis *is* cross-league, so carrying an
annotation difference into it would be pooling nuisance variation on purpose. The published
single-corpus Module 3 numbers were measured without the exclusion and stay exactly reproducible,
because the open-play variant is written under a different filename rather than over the top of
them.

**What pooling is expected to buy, stated before it is measured.** Not accuracy. The ceiling
estimate in `module3_ceiling.json` already measured that B0 plateaus by roughly 280 training
matches and that the total headroom beneath it is about 0.037 log-loss, so a 4x larger training
set is not expected to move the point estimate much. What a 4x larger *test fold* buys is
precision: roughly half the interval width on the same comparison. **The deliverable of this
module is the interval, and any point-estimate movement is secondary and reported as such.**
Writing that down first is the point -- otherwise a lucky point estimate becomes the headline
after the fact.

**Seeds: 10 per arm**, not 3. Three seeds is this module's own documented mistake: a headline
was published on three and withdrawn when ten showed the spread had been understated tenfold.

**Capacity is pinned**, and validation is pooled across seeds to choose one configuration per
arm rather than re-picking inside each seed. Across the 20 runs behind the existing report the
configuration that wins on validation is *negatively* correlated with test performance
(rho = -0.359), so per-seed selection is measuring selection noise.

**The three hypotheses, fixed before any model is fitted:**

  H1 (scale).       delta log-loss (graph - B1) on the pooled test fold, 10 seeds, significance
                    by paired bootstrap resampled BY MATCH. Reported with its interval whichever
                    way it points.

  H2 (confirmation). `volume+direction` against `volume`. The README owes this run: the pooled
                    selection result (0.7790, spread down 3.4x) was designed after the test
                    numbers of the first phase were known, and is recorded there as "a mechanism
                    and a hypothesis, not a promotion". It is carried here on La Liga + Ligue 1
                    -- 757 matches never used by any result-prediction run in this repository,
                    in any form. 757 is training + validation + test: H2 is *scored* on the
                    test fold alone, which is 99 matches. The README named Serie A's within-season
                    control instead; that corpus is 380 matches with the same low-power problem H3
                    exists to expose (which a 99-match test fold does not escape either), and the
                    deviation is stated in the write-up rather than quietly taken.
                    DECISION RULE, copied verbatim from `compare_node_features.py`: promotion
                    requires BOTH a lower mean AND a significant paired difference. Neither is
                    relaxed after seeing the result.

  H3 (power).       Whatever H1 and H2 return, report the MINIMUM DETECTABLE EFFECT at 80%
                    power from the by-match paired standard error. "We can rule out |delta| > x"
                    is falsifiable; "we found nothing" is not.

**The pre-flight gate, run before anything is fitted.** `validate_goal_derivation` is run per
corpus and reported per corpus. It has never been run on `la_liga_2015_2016` or
`ligue_1_2015_2016` on this path, and the last time an unexercised corpus was trusted here,
`ligue_1_2015_2016` turned out to have ingested 107 of its 377 matches. A corpus that fails the
gate is excluded loudly, not patched into shape.

**The negative control: label permutation at MATCH granularity.** Outcomes are shuffled across
matches and the whole pipeline re-run; every model must collapse to the pooled prior. The
granularity is the entire content of this control, and it is the direct lesson of the playbook's
permutation bug -- there, a season-level bijection turned out to be a mathematical no-op that
reproduced the real result on all 30 draws. Here the failure mode is the mirror image: shuffling
the 16 checkpoint ROWS of a match independently would destroy the within-match label consistency
that every model depends on, and produce a clean-looking collapse for a reason that has nothing
to do with the hypothesis. A match and all 16 of its rows move together, or the control is
measuring its own shuffling.

=======================================================================================
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from tacticalgraph.analysis.team_roles import (
    POOL_SEASON,
    ROLE_POOL_CORPORA,
    assert_pool_provenance,
    pool_partition,
    pooled_matchweek_split,
)
from tacticalgraph.config import Paths
from tacticalgraph.features.match_state import (
    OUTCOME_LABELS,
    build_state_table,
    derive_goals,
    match_outcomes,
)

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------
# Pre-registered constants
# --------------------------------------------------------------------------------------

#: The full four-league pool, shared with `team_roles` and `playbook`.
OUTCOME_POOL_CORPORA: tuple[str, ...] = ROLE_POOL_CORPORA

#: H2's confirmation corpus: never used by any result-prediction run in this repository.
CONFIRMATION_CORPORA: tuple[str, ...] = ("la_liga_2015_2016", "ligue_1_2015_2016")

#: Seeds per arm. Three is this module's documented mistake; see the pre-registration.
N_SEEDS = 10

#: Minimum detectable effect is reported at this power and two-sided level.
MDE_POWER = 0.80
MDE_ALPHA = 0.05

#: A corpus whose derived scoreline reproduces the recorded one below this rate is excluded
#: rather than patched. Set before any corpus was checked.
GOAL_DERIVATION_FLOOR = 0.98


# --------------------------------------------------------------------------------------
# Pool
# --------------------------------------------------------------------------------------


def load_outcome_pool(
    corpora: tuple[str, ...] = OUTCOME_POOL_CORPORA, open_play: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Actions, games and the windowed networks for every corpus in the pool.

    Returns `(actions, games, window_nodes, window_edges)`, each carrying `corpus` on every
    row. Mirrors `team_roles.load_pool` -- same partition rule, same provenance guard -- so
    that "this team's prediction" and "this team's fingerprint" describe the same population.

    `open_play=True` reads the `*_openplay.parquet` windowed tables. See the pre-registration:
    the pool's axis is cross-league, and the two excluded pass types are the sole reason Module
    0's gate flags every pass metric on exactly that axis.
    """
    from tacticalgraph.data.spadl_store import read_actions, read_games

    suffix = "_openplay" if open_play else ""
    action_frames, game_frames, node_frames, edge_frames = [], [], [], []

    for slug in corpora:
        paths = Paths.load(slug)
        node_path = paths.networks / f"windowed_nodes{suffix}.parquet"
        edge_path = paths.networks / f"windowed_edges{suffix}.parquet"
        if not node_path.exists():
            raise FileNotFoundError(
                f"{node_path} is missing. Run `python scripts/build_networks.py "
                f"--corpus {slug} --windowed-only{' --open-play' if open_play else ''}`."
            )

        actions = pool_partition(read_actions(paths).assign(corpus=slug))
        games = read_games(paths)
        games = games[games["season"] == POOL_SEASON].assign(corpus=slug)
        assert_corpus_complete(slug, paths, games)
        nodes = pool_partition(pd.read_parquet(node_path)).assign(corpus=slug)
        edges = pool_partition(pd.read_parquet(edge_path)).assign(corpus=slug)

        action_frames.append(actions)
        game_frames.append(games)
        node_frames.append(nodes)
        edge_frames.append(edges)
        log.info(
            "%-22s %4d games, %7d actions, %6d window nodes",
            slug, games["game_id"].nunique(), len(actions), len(nodes),
        )

    actions = pd.concat(action_frames, ignore_index=True)
    games = pd.concat(game_frames, ignore_index=True)
    window_nodes = pd.concat(node_frames, ignore_index=True)
    window_edges = pd.concat(edge_frames, ignore_index=True)
    assert_pool_provenance(window_nodes)
    return actions, games, window_nodes, window_edges


def assert_corpus_complete(slug: str, paths: Paths, games: pd.DataFrame) -> None:
    """Refuse a partially ingested corpus.

    A truncated season loads and scores without complaint -- Ligue 1 once sat at 107 of 377
    matches. The expected count is the corpus registry's (380, 380, 380, and 377 for Ligue 1,
    which StatsBomb released three matches short).
    """
    expected = sum(s.n_matches_expected for s in paths.spec.seasons if s.key == POOL_SEASON)
    found = games["game_id"].nunique()
    if found != expected:
        raise RuntimeError(
            f"{slug}: {found} matches in the {POOL_SEASON} store, the registry expects "
            f"{expected}. Re-run ingest.py and build_spadl.py for this corpus."
        )


def pooled_split(games: pd.DataFrame):
    """The same matchweek folds Modules 2 and 3 use, so the pool cannot drift between them."""
    return pooled_matchweek_split(games)


# --------------------------------------------------------------------------------------
# Pre-flight gate
# --------------------------------------------------------------------------------------


def goal_derivation_gate(
    actions: pd.DataFrame, games: pd.DataFrame, floor: float = GOAL_DERIVATION_FLOOR
) -> dict[str, dict]:
    """Per-corpus check that the derived running scoreline reproduces the recorded final score.

    B0's dominant feature is the running scoreline, so a corpus whose goals do not reconstruct
    poisons every rung above it. Reported per corpus rather than pooled: a pooled 99% hides one
    league at 96%, and two of these four corpora have never been exercised on this path.

    Raises rather than returning a verdict when a corpus falls below `floor`. Excluding it is a
    decision for the caller to make explicitly, with the number in front of them.
    """
    verdicts: dict[str, dict] = {}
    for slug, corpus_games in games.groupby("corpus", sort=True):
        corpus_actions = actions[actions["corpus"] == slug]
        outcomes = match_outcomes(corpus_games)
        goals = derive_goals(corpus_actions)
        counts = goals.groupby(["game_id", "scoring_team_id"]).size()

        checked = mismatched = 0
        examples: list[dict] = []
        for row in outcomes.itertuples(index=False):
            home = int(counts.get((row.game_id, int(row.home_team_id)), 0))
            away = int(counts.get((row.game_id, int(row.away_team_id)), 0))
            checked += 1
            if (home, away) != (int(row.home_score), int(row.away_score)):
                mismatched += 1
                if len(examples) < 5:
                    examples.append(
                        {
                            "game_id": int(row.game_id),
                            "derived": [home, away],
                            "recorded": [int(row.home_score), int(row.away_score)],
                        }
                    )

        rate = (checked - mismatched) / max(checked, 1)
        verdicts[slug] = {
            "games_checked": checked,
            "exact_match": checked - mismatched,
            "match_rate": round(rate, 4),
            "examples": examples,
            "passes_floor": bool(rate >= floor),
        }
        log.info("%-22s scoreline reproduces %d/%d (%.2f%%)", slug, checked - mismatched,
                 checked, 100 * rate)

    failed = {slug: v for slug, v in verdicts.items() if not v["passes_floor"]}
    if failed:
        raise RuntimeError(
            f"goal derivation below the pre-registered floor of {floor:.0%} for "
            f"{sorted(failed)}: {[failed[s]['match_rate'] for s in sorted(failed)]}. "
            "Exclude the corpus explicitly rather than pooling it."
        )
    return verdicts


# --------------------------------------------------------------------------------------
# State table
# --------------------------------------------------------------------------------------


def build_pooled_state_table(
    actions: pd.DataFrame,
    games: pd.DataFrame,
    window_nodes: pd.DataFrame | None = None,
    window_edges: pd.DataFrame | None = None,
    xt_values: pd.Series | None = None,
) -> pd.DataFrame:
    """One state table per corpus, concatenated with `corpus` carried on every row.

    Built per corpus rather than in one pass because `match_state._rolling_form` groups on
    `(season, provider, team_id)`, and all four leagues share season *and* provider. Only the
    disjointness of team ids keeps them apart, which `assert_pool_provenance` checks -- but
    relying on that here would make a correct result depend on an invariant enforced somewhere
    else. Per-corpus construction makes the separation structural instead.
    """
    frames = []
    for slug, corpus_games in games.groupby("corpus", sort=True):
        corpus_actions = actions[actions["corpus"] == slug]
        corpus_nodes = None if window_nodes is None else window_nodes[
            window_nodes["corpus"] == slug
        ]
        corpus_edges = None if window_edges is None else window_edges[
            window_edges["corpus"] == slug
        ]
        corpus_xt = None
        if xt_values is not None:
            corpus_xt = pd.Series(xt_values, index=actions.index).loc[corpus_actions.index]

        state = build_state_table(
            corpus_actions.reset_index(drop=True),
            match_outcomes(corpus_games),
            window_nodes=corpus_nodes,
            window_edges=corpus_edges,
            xt_values=None if corpus_xt is None else corpus_xt.reset_index(drop=True),
        )
        frames.append(state.assign(corpus=slug))
        log.info("%-22s state rows %6d", slug, len(state))

    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------------------
# Negative control
# --------------------------------------------------------------------------------------


def permute_match_labels(state: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Shuffle outcomes across matches, keeping each match's 16 checkpoint rows together.

    The granularity is the whole control. A match carries one label broadcast across its 16
    checkpoints; shuffling the rows independently would break that invariant and collapse every
    model for a reason unrelated to the hypothesis -- a clean-looking pass that proves nothing.
    This is the same failure the playbook's permutation control had in mirror image, where a
    season-level bijection was a statistical no-op.

    Permutation is confined within a corpus, so a league's outcome balance (home advantage
    differs between them) cannot leak into another league's labels and manufacture a signal the
    unpermuted run does not have.
    """
    if "corpus" not in state.columns:
        raise ValueError("state rows must carry `corpus`; the permutation is confined within one")

    rng = np.random.default_rng(seed)
    permuted = state.copy()

    for slug, corpus_state in state.groupby("corpus", sort=True):
        matches = corpus_state[["game_id", "outcome_index"]].drop_duplicates("game_id")
        if matches["game_id"].duplicated().any():
            raise ValueError(f"{slug}: a game carries more than one outcome across its rows")
        shuffled = rng.permutation(matches["outcome_index"].to_numpy())
        mapping = dict(zip(matches["game_id"].to_numpy(), shuffled, strict=True))
        rows = permuted["corpus"] == slug
        permuted.loc[rows, "outcome_index"] = permuted.loc[rows, "game_id"].map(mapping)

    return permuted


# --------------------------------------------------------------------------------------
# Power
# --------------------------------------------------------------------------------------


def per_match_delta(
    frame: pd.DataFrame, probabilities_a: np.ndarray, probabilities_b: np.ndarray
) -> pd.Series:
    """Mean per-row log-loss difference (A - B), collapsed to one number per match.

    The match is the independent unit -- 16 checkpoints of one game are the same game -- which
    is why `outcome_metrics` resamples by match and why the power bound below must too.
    """
    labels = frame["outcome_index"].to_numpy()
    rows = np.arange(len(labels))
    eps = 1e-15
    loss_a = -np.log(np.clip(probabilities_a[rows, labels], eps, 1.0))
    loss_b = -np.log(np.clip(probabilities_b[rows, labels], eps, 1.0))
    deltas = pd.Series(loss_a - loss_b, index=frame.index)
    return deltas.groupby(frame["game_id"].to_numpy()).mean()


def minimum_detectable_delta(
    deltas: pd.Series | np.ndarray, power: float = MDE_POWER, alpha: float = MDE_ALPHA
) -> float:
    """The smallest paired log-loss difference this many matches would have caught.

    Analytic rather than simulated, unlike `team_roles.minimum_detectable_rho`: the estimator
    here is a mean of per-match differences, so the central limit theorem applies directly and
    the normal approximation is the right tool rather than an approximation worth checking.

    `mde = (z(1 - alpha/2) + z(power)) * se`, with `se` the standard error of the paired mean.
    """
    from scipy.stats import norm

    values = np.asarray(deltas, dtype=float)
    values = values[np.isfinite(values)]
    n = values.size
    if n < 2:
        return float("nan")
    se = float(np.std(values, ddof=1) / np.sqrt(n))
    return float(round((norm.ppf(1 - alpha / 2) + norm.ppf(power)) * se, 5))


# --------------------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------------------


def per_league_breakdown(
    frame: pd.DataFrame, predictions: dict[str, np.ndarray]
) -> pd.DataFrame:
    """Test-fold log-loss per corpus per model.

    A question only the pool can ask: does one pooled model serve all four leagues, or is it
    fitting the largest one and carrying the rest? Free from a groupby, and it would be a
    conspicuous omission to pool four leagues and never look.
    """
    labels = frame["outcome_index"].to_numpy()
    rows = np.arange(len(labels))
    eps = 1e-15

    records = []
    for model, probabilities in predictions.items():
        losses = -np.log(np.clip(probabilities[rows, labels], eps, 1.0))
        per_corpus = pd.Series(losses, index=frame.index).groupby(
            frame["corpus"].to_numpy()
        )
        counts = frame.groupby("corpus")["game_id"].nunique()
        for corpus, value in per_corpus.mean().items():
            records.append(
                {
                    "corpus": corpus,
                    "model": model,
                    "log_loss": round(float(value), 4),
                    "n_matches": int(counts.get(corpus, 0)),
                }
            )
    return pd.DataFrame(records).sort_values(["corpus", "log_loss"]).reset_index(drop=True)


def outcome_balance(frame: pd.DataFrame) -> pd.DataFrame:
    """Class shares per corpus. Home advantage is not identical across these four leagues."""
    shares = (
        frame.drop_duplicates("game_id")
        .groupby("corpus")["outcome_index"]
        .value_counts(normalize=True)
        .unstack(fill_value=0.0)
    )
    shares.columns = [OUTCOME_LABELS[int(c)] for c in shares.columns]
    return shares.round(4).reset_index()
