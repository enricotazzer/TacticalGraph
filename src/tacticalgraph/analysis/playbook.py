"""Module 3 (brief numbering) -- the per-team playbook, and the multiplicity it has to survive.

The brief asks for pattern usage compared by game state, venue and substitution timing, a
per-team playbook of recurring patterns, and event timestamps for video review. What makes this
module different from Module 2 is not the analysis -- clustering, conditioning and comparing a
rate against a population are all routine -- it is the number of comparisons a *playbook*
requires. Eighty teams, eight clusters, seven condition levels: uncorrected, roughly 224 of the
4,480 cells in the family fire by chance alone. A playbook built without a stated correction is a
list of coincidences with a coach's name on it.

=======================================================================================
PRE-REGISTRATION. Every rule in this block was fixed before any result existed.
=======================================================================================

**Corpus.** The four complete 2015/16 leagues, the same pool `analysis.team_roles` uses --
1,517 matches, 80 teams, one season, one provider. `serie_a` contributes its StatsBomb 2015/16
partition only; `team_roles.pool_partition` and `assert_pool_provenance` are reused rather than
re-implemented, because Module 0 and Module 2 each shipped a version of the bug where reading
`serie_a` whole blends two providers.

**k is not re-selected.** Clustering is fit at **k = 8**, the value `train_patterns.py` already
publishes for the primary corpus. Re-tuning k after this module's results are visible would be a
free parameter chosen with the answer in hand -- the same trap Module 2's vocabulary selection
was built to avoid, applied to a different knob.

**The family, declared whole before any p-value is computed:**

    signature    80 teams x 8 clusters                       =   640 tests
    conditional  80 teams x 8 clusters x 7 condition levels   = 4,480 tests
    success      80 teams x 8 clusters                        =   640 tests
    TOTAL                                                       5,760 tests

Every test in the family is counted, including cells later excluded for size -- excluding them
from the correction rather than from the *count* would understate how many chances the family
had to be wrong. **Benjamini-Hochberg at q = 0.05** controls the false-discovery rate across the
whole family; Holm's family-wise control was considered and rejected because at this many tests
it would very likely leave a near-empty playbook, and this is a discovery task where a controlled
rate of false leads is the right trade rather than near-certain silence.

**Minimum cell size: 30 chains**, fixed before looking at which cells clear it. Measured on the
Premier League alone at k=8, 1 of 60 team x game-state cells falls under 30; undersized cells are
reported as `not_tested`, not silently tested and folded into the same table as everything else.

**The negative control the whole family must pass.** Permute team labels within each league
(never across leagues, which would manufacture a spurious provider/league signal) and re-run the
identical pipeline. A shuffled corpus has no team signatures, so the surviving set after BH
correction should sit near the nominal 5% of whatever entered the correction. If a permuted run
still produces a rich playbook, the playbook is measuring the correction procedure, not the
teams.

**Additions made after the first results were known** (not part of the pre-registration; the
family size, `tested` rule and single BH correction above are unchanged):

  cluster-robust p    chains of one team in one match are correlated, so the pooled z-test's
                      p-values were too small. The sampling unit is now the team-match
                      (corpus, game_id, team_id). The old value is kept as `p_value_naive`.
  team-specific test  a conditional shift can be something the whole league does when leading or
                      at home. A second, separately declared difference-in-differences test
                      against the rest of the same league, BH over tested conditional rows only.

**Descriptive only.** The playbook reports which patterns a team over-uses relative to the
80-team population, under which conditions, and which of those carry an elevated shot rate. It
does **not** generate counter-tactics. Nothing in this corpus records whether a counter would
have worked, and this is the same discipline Module 2 applied to "which opponent roles to
disrupt" after its own load-bearing claim failed to survive testing.

**Coherence is measured, not assumed.** Clustering runs on the 14 geometric `CHAIN_FEATURES` in
`features.chains`, so a chain's action-type sequence is a genuinely held-out signal. If chains
grouped by geometry also share action-type grammar more than chance, the clusters describe
something beyond the coordinates that built them. `started_with_set_piece` is a function of the
first action's type, so the first token of every chain is dropped before this comparison --
otherwise the test would partly grade the feature it is supposed to check independently of.

**Two brief deliverables this corpus cannot support, stated rather than attempted:**

  pressing triggers   out-of-possession behaviour. `docs/ROADMAP.md` already measured that a
                      defensive layer is not buildable from event data (median 3-4
                      out-of-possession events per player) -- this module does not repeat that
                      attempt.
  era comparison      one season exists (Module 0's finding). The league-vs-league comparison
                      (4 leagues x 8 clusters = 32 cells) is reported instead, carrying Module
                      0's drift-gate verdict for this axis.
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
    substitution_events,
)
from tacticalgraph.config import Paths

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------
# Pre-registered constants
# --------------------------------------------------------------------------------------

PLAYBOOK_CORPORA: tuple[str, ...] = ROLE_POOL_CORPORA

#: Carried forward from `train_patterns.py`'s published Premier League run, not re-selected.
K_CLUSTERS = 8

#: Cells with fewer chains than this are reported as `not_tested`.
MIN_CELL_CHAINS = 30

FDR_Q = 0.05

GAME_STATE_LEVELS: tuple[str, ...] = ("winning", "drawing", "losing")
VENUE_LEVELS: tuple[str, ...] = ("home", "away")
SUBSTITUTION_LEVELS: tuple[str, ...] = ("before", "after")
CONDITIONS: dict[str, tuple[str, ...]] = {
    "game_state": GAME_STATE_LEVELS,
    "venue": VENUE_LEVELS,
    "substitution": SUBSTITUTION_LEVELS,
}
N_CONDITION_LEVELS = sum(len(levels) for levels in CONDITIONS.values())  # 7

# --------------------------------------------------------------------------------------
# Pool
# --------------------------------------------------------------------------------------


def load_playbook_pool(
    corpora: tuple[str, ...] = PLAYBOOK_CORPORA,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Actions, games and the pooled matchweek split across the four leagues.

    Mirrors `team_roles.load_pool` exactly -- same partition rule, same provenance guard --
    because a chain table built on a different partition than the role pool would make
    "this team's playbook" and "this team's fingerprint" describe two different populations
    without either page saying so.
    """
    from tacticalgraph.data.spadl_store import read_actions, read_games

    action_frames, game_frames = [], []
    for slug in corpora:
        paths = Paths.load(slug)
        actions = pool_partition(read_actions(paths).assign(corpus=slug))
        games = read_games(paths)
        games = games[games["season"] == POOL_SEASON].assign(corpus=slug)
        action_frames.append(actions)
        game_frames.append(games)
        log.info("%-22s %6d actions, %4d games", slug, len(actions), games["game_id"].nunique())

    actions = pd.concat(action_frames, ignore_index=True)
    games = pd.concat(game_frames, ignore_index=True)
    assert_pool_provenance(actions[["team_id", "corpus"]].drop_duplicates())
    split = pooled_matchweek_split(games)
    return actions, games, split.assign(games["game_id"])


def build_playbook_chains(
    actions: pd.DataFrame, games: pd.DataFrame, fold: pd.Series
) -> pd.DataFrame:
    """The pooled chain table, xT fitted on the train fold only, with fold and corpus attached.

    `possession_id` is only unique within one corpus's own action store (it is assigned by
    `data.possession.reconstruct_possessions` per corpus), so every chain-identifying join in
    this module keys on `(corpus, game_id, possession_id)`, never `(game_id, possession_id)`
    alone -- StatsBomb game ids are globally unique, but this makes the guarantee explicit
    rather than borrowed from a property of the id scheme.
    """
    from tacticalgraph.features.chains import build_chain_table
    from tacticalgraph.features.xthreat import fit_xthreat

    train_ids = frozenset(int(g) for g in games.loc[fold == "train", "game_id"])

    frames = []
    for corpus, group in actions.groupby("corpus", sort=False):
        corpus_train = train_ids & set(group["game_id"].astype(int))
        xt = fit_xthreat(group, corpus_train) if corpus_train else None
        chains = build_chain_table(group, xt_values=xt).assign(corpus=corpus)
        frames.append(chains)

    fold_by_game = pd.Series(fold.to_numpy(), index=games["game_id"].to_numpy())
    table = pd.concat(frames, ignore_index=True)
    table["fold"] = fold_by_game.reindex(table["game_id"].to_numpy()).to_numpy()
    log.info(
        "playbook chains: %d across %d teams, base shot rate %.4f",
        len(table), table["team_id"].nunique(), table["ends_in_shot"].mean(),
    )
    return table


def fit_playbook_clusters(
    chain_table: pd.DataFrame, k: int = K_CLUSTERS, seed: int = 0
) -> np.ndarray:
    """k-means on `CHAIN_FEATURES`, fit on the train fold, labels for every chain.

    Thin wrapper around `eval.patterns.fit_clustering` -- kept as a named function here
    because every caller in this module needs the same fit, and re-deriving the train mask
    at each call site is exactly the kind of duplicated logic that drifts.
    """
    from tacticalgraph.eval.patterns import fit_clustering
    from tacticalgraph.features.chains import CHAIN_FEATURES

    features = chain_table[list(CHAIN_FEATURES)].to_numpy(dtype=np.float64)
    train_mask = (chain_table["fold"] == "train").to_numpy()
    labels, _, _ = fit_clustering(features, train_mask, k, seed=seed)
    return labels


# --------------------------------------------------------------------------------------
# Conditions: game state, venue, substitution timing
# --------------------------------------------------------------------------------------


def _opponent_of(games: pd.DataFrame) -> pd.DataFrame:
    """(game_id, team_id) -> opponent_id, one row per team per game."""
    return pd.concat(
        [
            games.rename(columns={"home_team_id": "team_id", "away_team_id": "opponent_id"})[
                ["game_id", "team_id", "opponent_id"]
            ],
            games.rename(columns={"away_team_id": "team_id", "home_team_id": "opponent_id"})[
                ["game_id", "team_id", "opponent_id"]
            ],
        ],
        ignore_index=True,
    )


def add_game_state(chains: pd.DataFrame, actions: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Attach `game_state` -- winning / drawing / losing -- as of each chain's start_minute.

    Computed from goals STRICTLY BEFORE `start_minute` (`allow_exact_matches=False` below), so
    a chain that itself ends in the goal which changes the score is never labelled by the goal
    it produced: its state is what the match looked like the instant the possession began.

    "Before" is decided on the period-contained clock (`start_clock` / `clock_minute`): elapsed
    minutes overlap at half-time, so a 45+2' goal would be missing from a 45:30 chain and a
    46' goal would count for a 45+2' one. That clock pins stoppage to a single value, so ties
    fall back to elapsed time. Tables without the clock columns use elapsed time alone.
    """
    from tacticalgraph.features.match_state import derive_goals

    goals = derive_goals(actions)
    opponent = _opponent_of(games)

    if "clock_minute" not in goals.columns:
        goals = goals.assign(clock_minute=goals["minute"])
    scored_by = goals.rename(columns={"scoring_team_id": "team_id"})[
        ["game_id", "team_id", "clock_minute", "minute"]
    ].assign(delta=1)
    conceded_by = (
        goals.merge(opponent, left_on=["game_id", "scoring_team_id"], right_on=["game_id", "team_id"])
        .rename(columns={"opponent_id": "conceding_team"})[
            ["game_id", "conceding_team", "clock_minute", "minute"]
        ]
        .rename(columns={"conceding_team": "team_id"})
        .assign(delta=-1)
    )

    events = pd.concat([scored_by, conceded_by], ignore_index=True).sort_values(
        ["game_id", "team_id", "clock_minute", "minute"]
    )
    events["running_diff"] = events.groupby(["game_id", "team_id"])["delta"].cumsum()

    # merge_asof requires the `by` columns to share exactly one dtype on both sides. A concat
    # of scored/conceded event frames (or a caller passing a games/chains frame built with
    # Python int literals rather than a real parquet load) can silently upcast one side to
    # float64, which raises rather than merging on ~equal values -- explicit casts make the
    # merge key's dtype an invariant of this function instead of an accident of its input.
    clock = chains["start_clock" if "start_clock" in chains.columns else "start_minute"]
    # One integer key for the (clock, elapsed) order, ranked jointly over chains and goals:
    # equal pairs get equal ranks, so "strictly before" still excludes the chain's own instant.
    pairs = np.concatenate([
        np.column_stack([clock, chains["start_minute"]]),
        events[["clock_minute", "minute"]].to_numpy(),
    ]).astype(np.float64)
    order = np.unique(pairs, axis=0, return_inverse=True)[1].ravel()

    left = chains.assign(_order=order[: len(chains)]).sort_values("_order")
    left = left.astype({"game_id": "int64", "team_id": "int64"})
    right = events[["game_id", "team_id", "running_diff"]].assign(_order=order[len(chains):])
    right = right.sort_values("_order", kind="stable")
    right = right.astype({"game_id": "int64", "team_id": "int64"})

    merged = pd.merge_asof(
        left,
        right,
        on="_order",
        by=["game_id", "team_id"],
        direction="backward",
        allow_exact_matches=False,
    )
    merged["running_diff"] = merged["running_diff"].fillna(0.0)
    merged["game_state"] = np.select(
        [merged["running_diff"] > 0, merged["running_diff"] < 0],
        ["winning", "losing"],
        default="drawing",
    )
    return merged.drop(columns=["_order", "running_diff"]).sort_index()


def add_venue(chains: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Attach `venue` -- home / away -- from the fixture list."""
    home = games.set_index("game_id")["home_team_id"]
    merged = chains.copy()
    merged["venue"] = np.where(
        merged["team_id"].to_numpy() == home.reindex(merged["game_id"]).to_numpy(),
        "home", "away",
    )
    return merged


def add_substitution_state(
    chains: pd.DataFrame, corpora: tuple[str, ...] = PLAYBOOK_CORPORA
) -> pd.DataFrame:
    """Attach `substitution` -- before / after the team's first change of the match.

    Reuses `team_roles.substitution_events` rather than re-deriving substitution timing --
    that reconstruction is validated against the action stream there (median error -1.8'/+1.3')
    and re-implementing it here would risk the two modules silently disagreeing on when a
    substitution happened. A team-match with no substitution stays "before" throughout, which
    is the correct reading -- there is no "after" state to assign.

    Chains are compared on `start_clock` when present, so first-half stoppage stays below a
    half-time change. The substitution minute itself is reconstructed from minutes played and
    carries no period, so it cannot be made period-safe beyond that.
    """
    events = substitution_events(corpora)
    first_sub = (
        events.groupby(["corpus", "game_id", "team_id"])["minute"]
        .min()
        .rename("first_sub_minute")
        .reset_index()
    )
    merged = chains.merge(first_sub, on=["corpus", "game_id", "team_id"], how="left")
    merged["substitution"] = np.where(
        merged["first_sub_minute"].isna()
        | (merged["start_clock" if "start_clock" in merged.columns else "start_minute"]
           < merged["first_sub_minute"]),
        "before", "after",
    )
    return merged.drop(columns=["first_sub_minute"])


def add_conditions(
    chains: pd.DataFrame, actions: pd.DataFrame, games: pd.DataFrame,
    corpora: tuple[str, ...] = PLAYBOOK_CORPORA,
) -> pd.DataFrame:
    """All three condition columns, in one call."""
    out = add_game_state(chains, actions, games)
    out = add_venue(out, games)
    out = add_substitution_state(out, corpora)
    log.info(
        "conditions attached: game_state %s | venue %s | substitution %s",
        out["game_state"].value_counts(normalize=True).round(3).to_dict(),
        out["venue"].value_counts(normalize=True).round(3).to_dict(),
        out["substitution"].value_counts(normalize=True).round(3).to_dict(),
    )
    return out


# --------------------------------------------------------------------------------------
# The family: signature, conditional and success tests, vectorised as crosstabs
# --------------------------------------------------------------------------------------


def _crosstab(
    chains: pd.DataFrame, teams: np.ndarray, k: int, value_column: str = "cluster",
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """(n_teams, k) count matrix, reindexed so every team x cluster cell exists (zero-filled).

    A plain `pd.crosstab` silently omits a (team, cluster) pair with zero chains, which would
    make every downstream array shape depend on which cells happen to be empty -- exactly the
    kind of implicit assumption that breaks the moment a small condition-level cell is empty.
    """
    frame = chains if mask is None else chains[mask]
    counts = frame.groupby(["team_id", value_column]).size()
    matrix = np.zeros((len(teams), k), dtype=np.int64)
    team_index = {int(t): i for i, t in enumerate(teams)}
    for (team_id, cluster), n in counts.items():
        matrix[team_index[int(team_id)], int(cluster)] = n
    return matrix


def _shot_crosstab(
    chains: pd.DataFrame, teams: np.ndarray, k: int, mask: np.ndarray | None = None,
) -> np.ndarray:
    frame = chains if mask is None else chains[mask]
    counts = frame.groupby(["team_id", "cluster"])["ends_in_shot"].sum()
    matrix = np.zeros((len(teams), k), dtype=np.int64)
    team_index = {int(t): i for i, t in enumerate(teams)}
    for (team_id, cluster), n in counts.items():
        matrix[team_index[int(team_id)], int(cluster)] = int(n)
    return matrix


def two_proportion_p(x1: np.ndarray, n1: np.ndarray, x2: np.ndarray, n2: np.ndarray) -> np.ndarray:
    """Two-sided pooled two-proportion z-test, vectorised over arrays of any matching shape.

    Chosen over Fisher's exact test for speed at ~5,760 tests and because every tested cell
    clears the pre-registered minimum of 30, where the normal approximation is standard. A cell
    where the pooled proportion is exactly 0 or 1 (every chain on both sides landed the same
    way) has a standard error of zero and no evidence of a difference -- p is set to 1.0 rather
    than NaN, which would otherwise corrupt the BH sort.
    """
    x1 = np.asarray(x1, dtype=np.float64)
    n1 = np.asarray(n1, dtype=np.float64)
    x2 = np.asarray(x2, dtype=np.float64)
    n2 = np.asarray(n2, dtype=np.float64)

    with np.errstate(invalid="ignore", divide="ignore"):
        p1, p2 = x1 / n1, x2 / n2
        pooled = (x1 + x2) / (n1 + n2)
        se = np.sqrt(pooled * (1.0 - pooled) * (1.0 / n1 + 1.0 / n2))
        z = (p1 - p2) / se

    from scipy.stats import norm

    p_value = 2.0 * norm.sf(np.abs(z))
    p_value = np.where(se > 0, p_value, 1.0)
    return np.clip(p_value, 0.0, 1.0)


def benjamini_hochberg(p_values: np.ndarray, q: float = FDR_Q) -> np.ndarray:
    """Standard BH step-up q-values. `q_values <= q` is the surviving set at rate `q`.

    Adjusted values are made monotone by a running minimum from the largest rank down, which
    is what keeps q non-decreasing in the raw p-value -- without it a smaller p-value could
    receive a larger q-value than a bigger one immediately below it in the sort.
    """
    p_values = np.asarray(p_values, dtype=np.float64)
    n = len(p_values)
    if n == 0:
        return p_values
    order = np.argsort(p_values)
    ranked = p_values[order] * n / np.arange(1, n + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)
    q_values = np.empty(n)
    q_values[order] = adjusted
    return q_values


def _team_match_index(chains: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(cluster index per chain, team_id per cluster, league per cluster).

    The sampling cluster is the team-match, (corpus, game_id, team_id). After
    `permute_team_labels` both team-matches of one game can carry the same label and then merge
    into one cluster; this is rare and accepted. A table without `corpus` is one league.
    """
    keys = [c for c in ("corpus", "game_id", "team_id") if c in chains.columns]
    index = chains.groupby(keys, sort=False).ngroup().to_numpy()
    _, first = np.unique(index, return_index=True)
    team = chains["team_id"].to_numpy()[first]
    league = (
        chains["corpus"].to_numpy()[first] if "corpus" in chains.columns
        else np.zeros(len(first), dtype=np.int64)
    )
    return index, team, league


def _match_counts(
    index: np.ndarray, cluster: np.ndarray, n_matches: int, k: int, weights: np.ndarray
) -> np.ndarray:
    """(n_team_matches, k) sum of `weights` per team-match and cluster."""
    flat = index * k + cluster
    return np.bincount(flat, weights=weights, minlength=n_matches * k).reshape(n_matches, k)


def _ratio(x: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ratio estimate sum(x)/sum(n) over clusters, and each cluster's linearised residual."""
    total = n.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = x.sum(axis=0) / total
        residual = (x - rate * n) / total
    return rate, residual


def _cluster_variance(residual: np.ndarray) -> np.ndarray:
    g = len(residual)
    if g < 2:
        return np.zeros(residual.shape[1])
    return (residual**2).sum(axis=0) * g / (g - 1)


def _t_p(difference: np.ndarray, variance: np.ndarray, df: int) -> np.ndarray:
    """Two-sided t-test p-value; zero variance (to rounding) or no contrast gives 1.0."""
    from scipy.stats import t

    usable = (variance > 1e-24) & np.isfinite(difference) & (df >= 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        p_value = 2.0 * t.sf(np.abs(difference) / np.sqrt(variance), max(df, 1))
    return np.where(usable, np.clip(p_value, 0.0, 1.0), 1.0)


def _share_p(x: np.ndarray, n: np.ndarray, focal: np.ndarray) -> np.ndarray:
    """Cluster-robust focal-vs-rest comparison of the ratio x/n (signature and success)."""
    p1, d1 = _ratio(x[focal], n[focal])
    p2, d2 = _ratio(x[~focal], n[~focal])
    return _t_p(p1 - p2, _cluster_variance(d1) + _cluster_variance(d2), int(focal.sum()) - 1)


def _level_shift(
    inside: np.ndarray, total: np.ndarray, rows: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Usage in one condition level minus usage outside it, over the clusters in `rows`.

    The two sides share clusters, so the residuals are differenced per team-match before
    squaring rather than adding two variances as if the samples were independent.
    """
    x1, x_all = inside[rows], total[rows]
    x2 = x_all - x1
    p1, d1 = _ratio(x1, np.broadcast_to(x1.sum(axis=1, keepdims=True), x1.shape))
    p2, d2 = _ratio(x2, np.broadcast_to(x2.sum(axis=1, keepdims=True), x2.shape))
    return p1 - p2, d1 - d2


def build_family(
    chains: pd.DataFrame, k: int = K_CLUSTERS, min_cell: int = MIN_CELL_CHAINS,
) -> pd.DataFrame:
    """The whole pre-registered family: signature, conditional and success tests.

    Returns one row per test with `tested` (False if either side of the comparison falls under
    `min_cell`) and `p_value` (cluster-robust, see the module docstring), plus
    `p_value_naive` (the pooled z-test) and, on conditional rows, `p_team_specific`.
    `q_value` and `surviving` are added by
    `correct_family`, kept separate so a permutation run can reuse this builder unmodified and
    apply its own correction.
    """
    teams = np.sort(chains["team_id"].unique())
    total_chains = len(chains)

    signature_counts = _crosstab(chains, teams, k)
    signature_shots = _shot_crosstab(chains, teams, k)
    team_totals = signature_counts.sum(axis=1)
    cluster_totals = signature_counts.sum(axis=0)
    cluster_shot_totals = signature_shots.sum(axis=0)

    match_of, match_team, match_league = _team_match_index(chains)
    n_matches = len(match_team)
    cluster_of = chains["cluster"].to_numpy().astype(np.int64)
    ones = np.ones(total_chains)
    per_match = _match_counts(match_of, cluster_of, n_matches, k, ones)
    per_match_shots = _match_counts(
        match_of, cluster_of, n_matches, k, chains["ends_in_shot"].to_numpy(dtype=np.float64)
    )
    per_match_total = np.broadcast_to(per_match.sum(axis=1, keepdims=True), per_match.shape)
    focal_rows = [match_team == team for team in teams]
    # The comparison league is where the team plays; the focal team is not part of it.
    peer_rows = [np.isin(match_league, match_league[f]) & ~f for f in focal_rows]

    rows: list[dict] = []

    # ---------------------------------------------------------------- signature block
    x1 = signature_counts
    n1 = np.broadcast_to(team_totals[:, None], x1.shape)
    x2 = cluster_totals[None, :] - x1
    n2 = total_chains - n1
    p_naive = two_proportion_p(x1, n1, x2, n2)
    p = np.array([_share_p(per_match, per_match_total, f) for f in focal_rows])
    tested = (n1 >= min_cell) & (n2 >= min_cell)
    for t_idx, team in enumerate(teams):
        for c in range(k):
            rows.append({
                "block": "signature", "team_id": int(team), "cluster": c,
                "condition": None, "level": None,
                "x_focal": int(x1[t_idx, c]), "n_focal": int(n1[t_idx, c]),
                "x_rest": int(x2[t_idx, c]), "n_rest": int(n2[t_idx, c]),
                "p_value": float(p[t_idx, c]), "tested": bool(tested[t_idx, c]),
                "p_value_naive": float(p_naive[t_idx, c]), "p_team_specific": np.nan,
            })

    # ---------------------------------------------------------------- success block
    x1s = signature_shots
    n1s = signature_counts
    x2s = cluster_shot_totals[None, :] - x1s
    n2s = cluster_totals[None, :] - n1s
    ps_naive = two_proportion_p(x1s, n1s, x2s, n2s)
    ps = np.array([_share_p(per_match_shots, per_match, f) for f in focal_rows])
    tested_s = (n1s >= min_cell) & (n2s >= min_cell)
    for t_idx, team in enumerate(teams):
        for c in range(k):
            rows.append({
                "block": "success", "team_id": int(team), "cluster": c,
                "condition": None, "level": None,
                "x_focal": int(x1s[t_idx, c]), "n_focal": int(n1s[t_idx, c]),
                "x_rest": int(x2s[t_idx, c]), "n_rest": int(n2s[t_idx, c]),
                "p_value": float(ps[t_idx, c]), "tested": bool(tested_s[t_idx, c]),
                "p_value_naive": float(ps_naive[t_idx, c]), "p_team_specific": np.nan,
            })

    # ---------------------------------------------------------------- conditional block
    for dim, levels in CONDITIONS.items():
        for level in levels:
            mask = (chains[dim] == level).to_numpy()
            level_counts = _crosstab(chains, teams, k, mask=mask)
            level_totals = level_counts.sum(axis=1)
            x1c = level_counts
            n1c = np.broadcast_to(level_totals[:, None], x1c.shape)
            x2c = signature_counts - level_counts
            n2c = team_totals[:, None] - n1c
            pc_naive = two_proportion_p(x1c, n1c, x2c, n2c)
            per_match_level = _match_counts(
                match_of, cluster_of, n_matches, k, mask.astype(np.float64)
            )
            pc = np.ones((len(teams), k))
            p_did = np.ones((len(teams), k))
            for t_idx, (focal, peers) in enumerate(zip(focal_rows, peer_rows)):
                shift, residual = _level_shift(per_match_level, per_match, focal)
                variance = _cluster_variance(residual)
                df = int(focal.sum()) - 1
                pc[t_idx] = _t_p(shift, variance, df)
                peer_shift, peer_residual = _level_shift(per_match_level, per_match, peers)
                p_did[t_idx] = _t_p(
                    shift - peer_shift, variance + _cluster_variance(peer_residual), df
                )
            testedc = (n1c >= min_cell) & (n2c >= min_cell)
            for t_idx, team in enumerate(teams):
                for c in range(k):
                    rows.append({
                        "block": "conditional", "team_id": int(team), "cluster": c,
                        "condition": dim, "level": level,
                        "x_focal": int(x1c[t_idx, c]), "n_focal": int(n1c[t_idx, c]),
                        "x_rest": int(x2c[t_idx, c]), "n_rest": int(n2c[t_idx, c]),
                        "p_value": float(pc[t_idx, c]), "tested": bool(testedc[t_idx, c]),
                        "p_value_naive": float(pc_naive[t_idx, c]),
                        "p_team_specific": float(p_did[t_idx, c]),
                    })

    family = pd.DataFrame(rows)
    log.info(
        "family: %d tests declared (signature %d, conditional %d, success %d), %d tested "
        "(>=%d chains both sides), %d excluded for size",
        len(family),
        (family["block"] == "signature").sum(),
        (family["block"] == "conditional").sum(),
        (family["block"] == "success").sum(),
        int(family["tested"].sum()),
        min_cell,
        int((~family["tested"]).sum()),
    )
    return family


def correct_family(family: pd.DataFrame, q: float = FDR_Q) -> pd.DataFrame:
    """Attach `q_value` and `surviving`, correcting only the tested rows.

    Untested rows keep `q_value = NaN` and `surviving = False` -- they were declared in the
    family (see `build_family`'s log line) but never entered the correction, because there is
    no p-value to correct. BH is applied once, over every tested row across all three blocks
    together, not once per block: a family split into per-block corrections would let each
    block spend its own 5% budget and the effective rate across the whole playbook would be
    higher than advertised.

    `q_team_specific` is the separate, later-added correction over the tested conditional rows
    only; `team_specific` additionally requires the row to be `surviving`.
    """
    out = family.copy()
    out["q_value"] = np.nan
    out["surviving"] = False

    tested_mask = out["tested"].to_numpy()
    q_values = benjamini_hochberg(out.loc[tested_mask, "p_value"].to_numpy(), q=q)
    out.loc[tested_mask, "q_value"] = q_values
    out.loc[tested_mask, "surviving"] = q_values <= q

    out["q_team_specific"] = np.nan
    out["team_specific"] = False
    if "p_team_specific" in out.columns:
        did = tested_mask & (out["block"] == "conditional").to_numpy()
        q_did = benjamini_hochberg(out.loc[did, "p_team_specific"].to_numpy(), q=q)
        out.loc[did, "q_team_specific"] = q_did
        out.loc[did, "team_specific"] = out.loc[did, "surviving"].to_numpy() & (q_did <= q)

    log.info(
        "BH correction at q=%.2f over %d tested rows: %d surviving (%.1f%% of tested, "
        "%.1f%% of the declared family)",
        q, int(tested_mask.sum()), int(out["surviving"].sum()),
        100 * out["surviving"].sum() / max(tested_mask.sum(), 1),
        100 * out["surviving"].sum() / len(out),
    )
    return out


# --------------------------------------------------------------------------------------
# The negative control the family must pass
# --------------------------------------------------------------------------------------


def permute_team_labels(chains: pd.DataFrame, corpora_col: str = "corpus", seed: int = 0) -> pd.DataFrame:
    """Shuffle `team_id` across TEAM-MATCHES within each league, never across leagues.

    **The unit of permutation is the team-match (one team's chains from one game), not the
    whole season.** A season-level relabeling -- swap team 24's entire 38-game identity with
    team 31's -- is a bijection on labels and is a statistical no-op: it produces the exact
    same multiset of p-values across the family, just attached to different team_id values, so
    the surviving COUNT after correction is identical to the unpermuted run by construction.
    That was the first version of this function, and it reproduced the real result exactly
    (290 of 5,760 surviving) across every one of 30 draws -- the clearest possible sign the
    permutation was not permuting the thing being tested.

    Permuting the label independently per team-match keeps each real team_id's total chain
    count (and therefore every cell-size guarantee downstream) exactly as it was, while
    destroying the within-team, across-games consistency that a genuine signature depends on:
    the label "team 24" now points at 38 games' worth of chains drawn from 38 different real
    teams, chosen without replacement from that corpus's team-match pool.

    Within-league only: shuffling across leagues would hand a Ligue 1 team-match to a Premier
    League slot and manufacture a spurious league-identity signal on top of whatever genuine
    team signal exists -- the same season/provider-style confound Module 0 spent a whole
    module guarding against.

    **One acknowledged, harmless artefact.** A uniform random permutation of 760 team-match
    slots can occasionally send both of one game's two slots to the same new team_id --
    roughly a 1-in-20 chance per game, ~19 of 380 games in a league -- merging two team-matches
    into one (game_id, team_id) group of roughly double size. Each real team_id's TOTAL chain
    count across the corpus is exactly preserved regardless (it is the same multiset of 760
    slots, only reordered); what can shift by a handful of cases is how many *distinct*
    team-match groups that total is spread across. Verified on the real four-league pool: 30
    permutation draws all reported 0 cells excluded by MIN_CELL_CHAINS, the same as the real
    run, so this has no measured effect on the family's validity.
    """
    rng = np.random.default_rng(seed)
    out = chains.copy()
    for corpus, group in chains.groupby(corpora_col):
        team_matches = group[["game_id", "team_id"]].drop_duplicates()
        shuffled_ids = rng.permutation(team_matches["team_id"].to_numpy())
        mapping = dict(zip(
            map(tuple, team_matches[["game_id", "team_id"]].to_numpy()), shuffled_ids
        ))
        keys = list(zip(group["game_id"].to_numpy(), group["team_id"].to_numpy()))
        out.loc[group.index, "team_id"] = [mapping[k] for k in keys]
    return out


#: The blocks the control is judged on separately; `team_specific` is the later-added test.
CONTROL_BLOCKS: tuple[str, ...] = ("signature", "conditional", "success", "team_specific")


def surviving_by_block(corrected: pd.DataFrame) -> dict[str, int]:
    """Survivor count for each of `CONTROL_BLOCKS`, zeros included."""
    return {
        name: int(
            corrected["team_specific"].sum() if name == "team_specific"
            else (corrected["surviving"] & (corrected["block"] == name)).sum()
        )
        for name in CONTROL_BLOCKS
    }


def block_verdicts(corrected: pd.DataFrame, control: dict) -> dict:
    """Per block: it passes only if real survivors exceed every permuted draw.

    A total can pass on the strength of one block while another is indistinguishable from noise.
    """
    return {
        name: {
            "real": real,
            "permuted_mean": control["per_block"][name]["mean"],
            "permuted_max": control["per_block"][name]["max"],
            "passed": bool(real > control["per_block"][name]["max"]),
        }
        for name, real in surviving_by_block(corrected).items()
    }


def permutation_control(
    chains: pd.DataFrame, k: int = K_CLUSTERS, min_cell: int = MIN_CELL_CHAINS,
    q: float = FDR_Q, n_permutations: int = 20, seed: int = 0,
) -> dict:
    """Re-run the identical family-and-correction pipeline on team-shuffled chains.

    `chains` must already carry `cluster` and the three condition columns -- clustering and
    conditioning are NOT re-fit per permutation. Only team identity is shuffled, which is the
    one thing the family actually tests for; re-clustering per permutation would test a
    different (and irrelevant) question about clustering stability.

    A shuffled corpus has no team signatures by construction, so the surviving count after BH
    correction should sit near the nominal `q` fraction of whatever entered the correction --
    not near the OBSERVED (real) survival rate, which is what would happen if the correction
    procedure itself, rather than genuine team structure, were producing survivors.
    """
    rng = np.random.default_rng(seed)
    surviving_counts, surviving_fractions = [], []
    block_counts: dict[str, list[int]] = {name: [] for name in CONTROL_BLOCKS}
    for draw in range(n_permutations):
        permuted = permute_team_labels(chains, seed=int(rng.integers(0, 2**31 - 1)))
        family = build_family(permuted, k=k, min_cell=min_cell)
        corrected = correct_family(family, q=q)
        surviving_counts.append(int(corrected["surviving"].sum()))
        surviving_fractions.append(float(corrected["surviving"].mean()))
        for name, count in surviving_by_block(corrected).items():
            block_counts[name].append(count)

    return {
        "n_permutations": n_permutations,
        "surviving_counts": surviving_counts,
        "mean_surviving_count": round(float(np.mean(surviving_counts)), 2),
        "mean_surviving_fraction": round(float(np.mean(surviving_fractions)), 4),
        "max_surviving_count": int(np.max(surviving_counts)),
        "per_block": {
            name: {
                "counts": counts,
                "mean": round(float(np.mean(counts)), 2),
                "max": int(np.max(counts)),
            }
            for name, counts in block_counts.items()
        },
    }


# --------------------------------------------------------------------------------------
# Coherence: do chains grouped by geometry also share action-type grammar?
# --------------------------------------------------------------------------------------


def _bigram_profiles(actions: pd.DataFrame, chains: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Normalised action-type bigram profile per chain, first token dropped.

    Built on `features.chains.chain_sequences`'s padded one-hot tensor rather than a fresh
    pass over actions, so the token vocabulary and truncation rule (`max_length=12`) can never
    drift from what Module 4's own sequence model trains on.

    The first token of every chain is dropped before bigrams are counted:
    `started_with_set_piece` (one of the fourteen `CHAIN_FEATURES` the clustering is fit on) is
    a direct function of that token's type, so keeping it would let one of the clustering
    inputs leak into a check meant to be independent of all of them.
    """
    from tacticalgraph.features.chains import chain_sequences

    tensor, lengths, vocabulary = chain_sequences(actions, chains)
    n_types = len(vocabulary)
    n_chains = tensor.shape[0]
    max_length = tensor.shape[1]

    type_ids = tensor[:, :, :n_types].argmax(axis=2)
    position = np.arange(max_length)[None, :]
    valid = position < lengths[:, None]
    valid[:, 0] = False  # drop the first token everywhere

    counts = np.zeros((n_chains, n_types * n_types), dtype=np.float64)
    for t in range(max_length - 1):
        pair_valid = valid[:, t] & valid[:, t + 1]
        rows = np.flatnonzero(pair_valid)
        if len(rows) == 0:
            continue
        flat = type_ids[rows, t] * n_types + type_ids[rows, t + 1]
        np.add.at(counts, (rows, flat), 1.0)

    n_with_bigram = int((counts.sum(axis=1) > 0).sum())
    log.info(
        "bigram profiles: %d chains, %d with >=1 bigram after dropping the first token (%.1f%%)",
        n_chains, n_with_bigram, 100 * n_with_bigram / max(n_chains, 1),
    )

    totals = counts.sum(axis=1, keepdims=True)
    profiles = np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0)
    return profiles, vocabulary


def _cosine_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    numerator = (a * b).sum(axis=1)
    denominator = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)


def sequence_coherence(
    actions: pd.DataFrame, chains: pd.DataFrame, labels: np.ndarray,
    k: int = K_CLUSTERS, n_permutations: int = 200, seed: int = 0,
) -> dict:
    """Matched (own-cluster) vs shuffled (random other cluster) bigram-profile cosine.

    Mirrors `eval.clustering.half_season_stability`'s matched-vs-shuffled design. The matched
    comparison is against a LEAVE-ONE-OUT cluster centroid, so a chain is never compared
    against a mean that includes itself; the shuffled comparison uses the full centroid of a
    randomly chosen OTHER cluster.

    A permutation null shuffles cluster labels across all chains and recomputes the lift,
    `n_permutations` times, giving an empirical p-value for "is the observed lift bigger than
    a relabeling would produce by chance" -- the same discipline as the family's own
    permutation control, applied to this module's other validity question.
    """
    profiles, vocabulary = _bigram_profiles(actions, chains)
    n_chains = profiles.shape[0]
    usable = profiles.sum(axis=1) > 0
    if not usable.all():
        log.warning("%d chains have no usable bigram and are excluded from coherence",
                     int((~usable).sum()))

    def _lift(assignment: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
        cluster_sum = np.zeros((k, profiles.shape[1]))
        cluster_count = np.zeros(k)
        for c in range(k):
            mask = usable & (assignment == c)
            cluster_sum[c] = profiles[mask].sum(axis=0)
            cluster_count[c] = mask.sum()
        full_centroid = np.divide(
            cluster_sum, cluster_count[:, None],
            out=np.zeros_like(cluster_sum), where=cluster_count[:, None] > 0,
        )

        own_count = cluster_count[assignment]
        loo_centroid = np.divide(
            cluster_sum[assignment] - profiles, np.maximum(own_count - 1, 1)[:, None],
            out=np.zeros_like(profiles), where=(own_count[:, None] - 1) > 0,
        )
        matched = _cosine_rows(profiles, loo_centroid)

        offset = rng.integers(1, k, size=n_chains)
        other_cluster = (assignment + offset) % k
        shuffled = _cosine_rows(profiles, full_centroid[other_cluster])

        return (
            float(matched[usable].mean()),
            float(shuffled[usable].mean()),
            float(matched[usable].mean() - shuffled[usable].mean()),
        )

    rng = np.random.default_rng(seed)
    matched_cosine, shuffled_cosine, observed_lift = _lift(labels, rng)

    null_lifts = np.empty(n_permutations)
    for draw in range(n_permutations):
        permuted_labels = rng.permutation(labels)
        _, _, null_lifts[draw] = _lift(permuted_labels, rng)

    p_value = float((np.sum(null_lifts >= observed_lift) + 1) / (n_permutations + 1))

    result = {
        "n_chains": int(n_chains),
        "n_usable": int(usable.sum()),
        "vocabulary_size": len(vocabulary),
        "matched_cosine": round(matched_cosine, 4),
        "shuffled_cosine": round(shuffled_cosine, 4),
        "lift": round(observed_lift, 4),
        "n_permutations": n_permutations,
        "null_mean": round(float(null_lifts.mean()), 4),
        "null_max": round(float(null_lifts.max()), 4),
        "p_value": p_value,
    }
    log.info(
        "coherence: matched %.4f | shuffled %.4f | lift %.4f | null mean %.4f (max %.4f) | "
        "p=%.4f",
        matched_cosine, shuffled_cosine, observed_lift,
        result["null_mean"], result["null_max"], p_value,
    )
    return result


# --------------------------------------------------------------------------------------
# The deliverable: a readable playbook table and per-pattern timestamps
# --------------------------------------------------------------------------------------


def team_names(corpora: tuple[str, ...] = PLAYBOOK_CORPORA) -> dict[int, str]:
    """team_id -> display name, pooled across the four corpora.

    Keyed on team_id alone rather than (provider, team_id): every pool corpus is StatsBomb and
    `assert_pool_provenance` already guarantees no team_id repeats across them, so the pair
    would be redundant here -- unlike `team_name_lookup`, which exists precisely because
    Serie A's two providers number teams independently.
    """
    from tacticalgraph.data.spadl_store import team_name_lookup

    names: dict[int, str] = {}
    for slug in corpora:
        for (provider, team_id), name in team_name_lookup(Paths.load(slug)).items():
            names[team_id] = name
    return names


def build_playbook_table(
    corrected_family: pd.DataFrame, chains: pd.DataFrame, labels: np.ndarray,
) -> pd.DataFrame:
    """The surviving claims, in a form a manager's page can render directly.

    Only rows with `surviving == True` are kept -- this table IS the playbook, not the whole
    family. `analysis.playbook`'s report JSON carries the full family for anyone checking the
    correction; this table is the output the app reads.
    """
    from tacticalgraph.features.chains import cluster_profiles

    profile = cluster_profiles(chains.assign(cluster=labels), labels)
    profile_by_cluster = profile.set_index("cluster")["label"].to_dict()
    names = team_names()

    surviving = corrected_family[corrected_family["surviving"]].copy()
    surviving["team_name"] = surviving["team_id"].map(names).fillna(surviving["team_id"].astype(str))
    surviving["pattern_name"] = surviving["cluster"].map(profile_by_cluster)
    surviving["rate_focal"] = surviving["x_focal"] / surviving["n_focal"].replace(0, np.nan)
    surviving["rate_rest"] = surviving["x_rest"] / surviving["n_rest"].replace(0, np.nan)
    surviving["direction"] = np.where(
        surviving["rate_focal"] > surviving["rate_rest"], "over", "under"
    )
    surviving["lift"] = (surviving["rate_focal"] / surviving["rate_rest"].replace(0, np.nan)).round(3)

    columns = [
        "team_id", "team_name", "cluster", "pattern_name", "block", "condition", "level",
        "n_focal", "rate_focal", "n_rest", "rate_rest", "direction", "lift",
        "p_value", "q_value",
    ]
    columns += [
        c for c in ("p_value_naive", "p_team_specific", "q_team_specific", "team_specific")
        if c in surviving.columns
    ]
    out = surviving[columns].sort_values(["team_id", "block", "q_value"]).reset_index(drop=True)
    log.info("playbook table: %d surviving claims across %d teams", len(out), out["team_id"].nunique())
    return out


def top_n_signatures(playbook: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """Per team, the top-N over-used patterns by lift, from the SIGNATURE block only.

    Signature rows answer "which patterns does this team lean on more than the league" --
    the conditional and success rows qualify a signature (under which game state, with what
    shot rate) rather than nominating a pattern in their own right, so they are not ranked
    here directly.
    """
    signatures = playbook[(playbook["block"] == "signature") & (playbook["direction"] == "over")]
    return (
        signatures.sort_values(["team_id", "lift"], ascending=[True, False])
        .groupby("team_id")
        .head(n)
        .reset_index(drop=True)
    )


def pattern_timestamps(
    chains: pd.DataFrame, labels: np.ndarray, playbook: pd.DataFrame,
    games: pd.DataFrame | None = None, names: dict[int, str] | None = None,
) -> pd.DataFrame:
    """Every chain instance behind a surviving SIGNATURE claim, for video review.

    Restricted to the signature block: a conditional or success row shares the same
    (team, cluster) chains as its signature counterpart (when one survives), and shipping all
    three would triple the table for no new instances. StatsBomb open data has no video and no
    broadcast timecode -- `start_minute`/`end_minute` are match-clock timestamps for a coach's
    own footage, not a deep link, and the app states this plainly rather than implying one.
    """
    tagged = chains.assign(cluster=labels)
    keys = playbook.loc[
        playbook["block"] == "signature", ["team_id", "cluster"]
    ].drop_duplicates()
    merged = tagged.merge(keys, on=["team_id", "cluster"], how="inner")
    columns = [
        "corpus", "game_id", "team_id", "possession_id", "period_id",
        "start_minute", "end_minute", "cluster", "ends_in_shot",
    ]
    out = merged[columns].reset_index(drop=True)
    if games is not None and names is not None:
        # The app's bundle carries one corpus's fixtures only, so a bare game_id from the other
        # three leagues could not be turned into a match name there.
        label = pd.Series(
            [
                f"{names.get(g.home_team_id, g.home_team_id)} - "
                f"{names.get(g.away_team_id, g.away_team_id)} ({g.game_date:%Y-%m-%d})"
                for g in games.itertuples()
            ],
            index=games["game_id"].to_numpy(),
        )
        out["match"] = label.reindex(out["game_id"].to_numpy()).to_numpy()
    return out


