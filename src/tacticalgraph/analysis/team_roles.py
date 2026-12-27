"""Module 2 -- team tactical roles, and the fingerprint built on them.

The brief calls this "the module to hold to the highest bar", and the reason is that its
central claim -- *this player is structurally load-bearing, that one is replaceable* -- is the
easiest thing in the project to assert and never test. Everything below is arranged so that
claim is a prediction with an out-of-sample check rather than a plausible-looking label.

=======================================================================================
PRE-REGISTRATION. Every rule in this block was fixed before any result existed.
=======================================================================================

**What "team-specific role" means here.** One role vocabulary is learned across all teams;
what is team-specific is *which players occupy which roles, and in what proportion*. This is a
trade-off, and the brief asks for it to be stated rather than made silently. Per-team private
labels would be more literally "specific to that team's system" and would block every
downstream question: a team cannot be placed against the Module 0 population norm, a player
cannot be compared across teams, and "which opponent role to disrupt" has no shared axis to
name a role on.

**Corpus.** The four complete men's league seasons, all 2015/16, all StatsBomb -- the only
unconfounded panel Module 0 found. `serie_a` contributes its StatsBomb 2015/16 partition only;
reading the whole corpus blends in Wyscout 2017/18 and silently reintroduces the exact
season/provider confound the Premier League corpus was added to escape.

**Choosing k.** Selected from K_GRID on the VALIDATION matchweeks only, by chance-corrected
role agreement (below). Picking k by which cluster names read nicely is the obvious trap, so
the criterion is fixed here and the test fold is never consulted.

**Chance correction is not optional.** The naive "how often does a player get their modal
role" rises monotonically as k falls and is 1.0 at k=1, so it would select the smallest grid
point every time while measuring nothing. `chance_corrected_agreement` subtracts the agreement
expected from the marginal role distribution alone.

**The load-bearing claim, and how it can fail.**

  observed side  How differently the team plays in matches the player missed, standardised by
                 that team's own match-to-match spread.

  the test       Spearman correlation against the observed absence effect, reported on a
                 CONFIRMATION half of the teams. Teams are split by `team_id % 2`, fixed here
                 so the headline cannot be re-drawn after it is seen.

**Three arms, declared together, all reported.** The graph score turned out to be a volume
proxy on first measurement -- `disruption` correlates **+0.805** with `touches`, failing the
bar of 0.70 this project already set for `shot_chain_involvement`. That is the fifth time a
graph metric here has collapsed into "how much did this player have the ball", so a volume
baseline is mandatory rather than optional:

  `touches`             the volume baseline. If this predicts absence as well as the graph
                        scores, the graph adds nothing and that is the finding.
  `disruption`          the drop in the team's passing-network global efficiency when a
                        player's node is removed, over the remaining players only.
  `disruption_excess`   the same, with volume fitted out inside each team-match.

All three are declared here, before any of them is scored, and all three are reported
whatever the ordering. Reporting the winner of an undeclared search is the exact failure this
block exists to prevent.

**Two controls, because this test is easy to fool.** With 38 matches a naive present/absent
contrast produces large-looking effects by chance, so every observed effect is standardised
against a PERMUTATION NULL -- permute which matches the player missed within their own team,
preserving the count. And a NEGATIVE CONTROL: players with many absences but low predicted
disruption should show no effect.

**The confound, stated up front.** Absence is not random. Players miss matches through injury,
suspension and rotation, and rotation correlates with opponent strength and fixture
congestion. Venue is controlled by construction (the permutation null is within-team, and the
effect is reported against venue-balanced draws). The rest is not controllable here: the
absence effect BOUNDS a player's importance, it does not identify it.

**And the admission rule selects against the players the claim is about.** Requiring >=5
absences excludes 265 players who have >=10 appearances, and they are not a random 265: they
average 35.5 appearances against 21.8 for the admitted, and score *highest* of all groups on
the model-side load measure (0.0154 against 0.0126). Managers do not rest load-bearing players,
so the rule selects for rotatability -- close to the inverse of the property being tested. The
null below is well powered on the population it can see, and that population is the wrong one.
`substitution_effects` exists because of this.

=======================================================================================
SECOND PRE-REGISTRATION -- the within-match substitution test.
Fixed before it ran, and after the absence test's null was known.
=======================================================================================

The absence test compares a team to itself across *matches*, so a season's drift, the fixture
list and the reason for the absence all sit inside the contrast. This one compares a team to
itself *inside one match*, against the opponent as a simultaneous control.

**Unit.** One substitution: (team, match, player_off, player_on, minute t). Timing is
reconstructed from lineup spell totals and validated against the action stream -- median error
-1.8' for exits and +1.3' for entries, ~90% inside 5 minutes. That error is noise in the anchor,
which attenuates an effect rather than inventing one.

**Node set: the STAYERS.** Style is computed only over players on the pitch for the whole of
both windows. The departing and arriving players are excluded by construction, so the question
is precisely "when X leaves, do the other ten play differently" rather than the mechanical fact
that a node was swapped. This is the formulation the absence test could not express.

**The estimator is a difference-in-differences.** The team's change across the substitution
minus the *opponent's* change over the same two windows of the same match. Fatigue, game state,
referee, weather and opponent quality are common to both sides and difference out. This is what
makes the block-preserving null unnecessary here rather than merely repaired.

**Window: W = 15 minutes**, requiring t in [W, 90-W]. W = 10 is declared here as a robustness
check and is not the headline. The cost of W = 15 is stated rather than hidden: it keeps 63% of
substitutions and drops the latest ones, which skews the sample toward earlier and more often
injury-forced changes.

**Same three arms, same halves.** `touches`, `disruption`, `disruption_excess`, scored against
the DiD, reported on the development and confirmation halves fixed by `team_id` parity above.

**The sharper test is the interaction.** A substitution should matter more when the replacement
occupies a *different* role than the player who left. A raw correlation can be passed by a
confound; a signed interaction with a like-for-like control group is much harder to pass by
accident. Predicted sign: positive.

**Negative control.** A pseudo-substitution at a minute when the team made no change within
+/-5' must give a DiD of zero on average. It calibrates the estimator the way the permutation
null calibrated the absence effect, and it is what the earlier venue null failed.

**Multiplicity, declared because the sequence was requested in advance.** Up to four repairs
will be attempted in a fixed order -- this substitution test, then a minimum-detectable-effect
bound on the existing null, then phase-split networks, then a contrastive encoder -- stopping
at the first that produces a result. That is a family of tests, so raw and Holm-adjusted
p-values are reported together and the attempt number is reported with the finding. A hit on
the third attempt is legible as the third attempt.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from tacticalgraph.config import Paths
from tacticalgraph.data.spadl_store import read_games
from tacticalgraph.eval.splits import MATCHWEEK_TRAIN_MAX, MATCHWEEK_VAL_MAX, reject_random_split

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------
# Pre-registered constants
# --------------------------------------------------------------------------------------

ROLE_POOL_CORPORA: tuple[str, ...] = (
    "premier_league",
    "serie_a",
    "la_liga_2015_2016",
    "ligue_1_2015_2016",
)

#: The season every pool corpus must contribute, and the only provider that annotated it.
POOL_SEASON = "2015-2016"
POOL_PROVIDER = "statsbomb"

K_GRID: tuple[int, ...] = (4, 6, 8, 10, 12, 14, 16)

#: A player needs this many matches in a fold before their role agreement is measurable.
#: Below three there is at most one pair to agree, and the estimate is all noise.
MIN_FOLD_MATCHES = 3

#: Absence-test admission. Measured before the rule was written: 1,372 (team, player) pairs
#: clear it across the four leagues, a median of 17 per team, every team at least five.
MIN_APPEARANCES = 10
MIN_ABSENCES = 5

N_PERMUTATIONS = 1000

#: Teams whose `team_id` is odd form the confirmation half. Fixed here so the headline
#: correlation cannot be re-drawn after it is seen.
CONFIRMATION_PARITY = 1

#: Network summary the absence effect is measured on. Structural rather than outcome-based:
#: the question is whether the team's *shape* changes, not whether it won. Every one is
#: derivable from the persisted node/edge tables alone, so the observed side of the absence
#: test never touches the action store and cannot drift from the graphs the model side used.
STYLE_METRICS: tuple[str, ...] = (
    "team_density",
    "team_centralization",
    "team_efficiency",
    "team_mean_pass_length",
    "team_progressive_share",
    "team_mean_x",
)


@dataclass(frozen=True)
class PooledSplit:
    """Matchweek folds over several corpora at once.

    `temporal_split` validates the split kind against a single `CorpusSpec`, and `serie_a`
    does not declare a "matchweek" kind, so the pooled split is built here -- from the same
    named boundaries `temporal_split` uses, imported rather than re-typed.
    """

    train: set[int]
    val: set[int]
    test: set[int]

    def assign(self, game_ids: pd.Series) -> pd.Series:
        def _fold(game_id: int) -> str:
            if game_id in self.train:
                return "train"
            if game_id in self.val:
                return "val"
            if game_id in self.test:
                return "test"
            return "unused"

        return game_ids.astype("int64").map(_fold)

    def summary(self) -> str:
        return (
            f"pooled matchweek: {len(self.train)} train / {len(self.val)} val / "
            f"{len(self.test)} test games "
            f"(wk<={MATCHWEEK_TRAIN_MAX} / {MATCHWEEK_TRAIN_MAX + 1}-{MATCHWEEK_VAL_MAX} / "
            f">{MATCHWEEK_VAL_MAX})"
        )


# --------------------------------------------------------------------------------------
# The pool
# --------------------------------------------------------------------------------------


def pool_partition(nodes: pd.DataFrame) -> pd.DataFrame:
    """Keep only the season and provider every pool corpus shares.

    This exists because `serie_a` spans two of each. Module 0 shipped a bug of exactly this
    shape -- reading the whole corpus blended 761,745 StatsBomb actions with Wyscout's, and
    the resulting table looked entirely plausible.
    """
    return nodes[
        (nodes["season"] == POOL_SEASON) & (nodes["provider"] == POOL_PROVIDER)
    ].reset_index(drop=True)


def load_pool(
    corpora: tuple[str, ...] = ROLE_POOL_CORPORA, open_play: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The four leagues' full-match networks and games, as three tables carrying `corpus`.

    Never merged blindly: `corpus` is attached to every row before concatenation, and
    `assert_pool_provenance` checks afterwards that no team appears under two of them.

    `open_play=True` reads the `*_openplay.parquet` tables, which exclude the two pass types
    that fail Module 0's cross-league gate (see `passing_network.GATE_FLAGGED_PASS_TYPES`).
    """
    suffix = "_openplay" if open_play else ""
    node_frames, edge_frames, game_frames = [], [], []

    for slug in corpora:
        paths = Paths.load(slug)
        node_path = paths.networks / f"full_nodes{suffix}.parquet"
        edge_path = paths.networks / f"full_edges{suffix}.parquet"
        if not node_path.exists():
            raise FileNotFoundError(
                f"{node_path} is missing. Run "
                f"`python scripts/build_networks.py --corpus {slug} --full-only"
                f"{' --open-play' if open_play else ''}`."
            )
        nodes = pool_partition(pd.read_parquet(node_path)).assign(corpus=slug)
        edges = pool_partition(pd.read_parquet(edge_path)).assign(corpus=slug)
        games = read_games(paths)
        games = games[games["season"] == POOL_SEASON].assign(corpus=slug)

        node_frames.append(nodes)
        edge_frames.append(edges)
        game_frames.append(games)
        log.info(
            "%-22s %4d games, %5d nodes, %6d edges",
            slug, games["game_id"].nunique(), len(nodes), len(edges),
        )

    nodes = pd.concat(node_frames, ignore_index=True)
    edges = pd.concat(edge_frames, ignore_index=True)
    games = pd.concat(game_frames, ignore_index=True)
    assert_pool_provenance(nodes)
    return nodes, edges, games


def assert_pool_provenance(nodes: pd.DataFrame) -> None:
    """Every team belongs to exactly one corpus, and every row says which.

    StatsBomb team ids are globally unique, so this holds today (verified: 80 teams, zero
    collisions). It is asserted rather than assumed because the whole pool rests on it -- a
    shared id would silently merge two clubs' networks into one team's fingerprint.
    """
    if "corpus" not in nodes.columns:
        raise ValueError("pool rows must carry `corpus`; provenance cannot be recovered later")
    if nodes["corpus"].isna().any():
        raise ValueError("pool rows with a null `corpus`")
    per_team = nodes.groupby("team_id")["corpus"].nunique()
    clashing = per_team[per_team > 1]
    if not clashing.empty:
        raise ValueError(
            f"team ids appear under more than one corpus: {sorted(clashing.index)}. "
            "Merging them would blend two clubs into one fingerprint."
        )


def pooled_matchweek_split(games: pd.DataFrame) -> PooledSplit:
    """Matchweek folds applied identically to every corpus in the pool."""
    week = pd.to_numeric(games["game_day"], errors="coerce")
    if week.isna().any():
        raise ValueError(
            f"{int(week.isna().sum())} pooled games have no matchweek; a chronological split "
            "cannot be built without one"
        )
    game_id = games["game_id"].astype(int)
    split = PooledSplit(
        train=set(game_id[week <= MATCHWEEK_TRAIN_MAX]),
        val=set(game_id[week.between(MATCHWEEK_TRAIN_MAX + 1, MATCHWEEK_VAL_MAX)]),
        test=set(game_id[week > MATCHWEEK_VAL_MAX]),
    )
    # The project's standing guarantee: there is no sanctioned random-split code path.
    reject_random_split(split.assign(game_id), game_id)
    log.info(split.summary())
    return split


# --------------------------------------------------------------------------------------
# Labels and features
# --------------------------------------------------------------------------------------


def load_pool_labels(corpora: tuple[str, ...] = ROLE_POOL_CORPORA) -> pd.DataFrame:
    """Coarse role (the GNN's training signal) and the 24-class position (validation only).

    The two are kept in one frame but have opposite standing. `coarse_role` supervises the
    encoder. `position_name_24` is enrichment -- `schema.ENRICHMENT_ONLY_COLUMNS` names it, and
    `assert_no_enrichment_leakage` refuses to let it reach a feature matrix. That quarantine is
    what makes it a usable yardstick: the vocabulary is measured against a label it provably
    never saw.
    """
    from tacticalgraph.data.enrichment import load_enrichment
    from tacticalgraph.data.players import load_player_directory

    directory_frames, lineup_frames = [], []
    for slug in corpora:
        paths = Paths.load(slug)
        directory = load_player_directory(paths)
        directory = directory[
            (directory["season"] == POOL_SEASON) & (directory["provider"] == POOL_PROVIDER)
        ]
        directory_frames.append(
            directory[["season", "provider", "player_id", "player_name", "coarse_role"]]
            .assign(corpus=slug)
        )
        lineups = load_enrichment(paths, "statsbomb_lineup_positions")
        lineup_frames.append(
            lineups[["game_id", "player_id", "position_name_24", "minutes_played", "started"]]
        )

    return pd.concat(directory_frames, ignore_index=True), pd.concat(
        lineup_frames, ignore_index=True
    )


def build_pool_features(
    nodes: pd.DataFrame, edges: pd.DataFrame, corpora: tuple[str, ...] = ROLE_POOL_CORPORA
) -> pd.DataFrame:
    """Node features for the pooled four-league graph set, with labels attached.

    `corpus` joins the grouping keys so that every within-network share is computed inside one
    league's team-match and nothing can leak sideways. StatsBomb game ids are globally unique,
    so this is belt and braces -- which is the point: the guarantee should not rest on a
    property of the provider's id scheme that nothing checks.
    """
    from tacticalgraph.data.roles import ROLE_TO_INDEX
    from tacticalgraph.models.role_gnn import NETWORK_KEYS, engineer_node_features

    features = engineer_node_features(nodes, edges, group_keys=("corpus", *NETWORK_KEYS))

    directory, lineups = load_pool_labels(corpora)
    features = features.merge(
        directory, on=["corpus", "season", "provider", "player_id"], how="left"
    )
    features["role_index"] = features["coarse_role"].map(ROLE_TO_INDEX).astype("Int64")
    features = features.merge(
        lineups[["game_id", "player_id", "position_name_24"]],
        on=["game_id", "player_id"],
        how="left",
    )

    before = len(features)
    features = features[features["role_index"].notna()].reset_index(drop=True)
    log.info(
        "pool features: %d nodes (%d dropped for no coarse role), %d graphs, roles %s",
        len(features),
        before - len(features),
        features.groupby(["corpus", "game_id", "team_id"]).ngroups,
        features["coarse_role"].value_counts().to_dict(),
    )
    return features


# --------------------------------------------------------------------------------------
# Choosing k
# --------------------------------------------------------------------------------------


def chance_corrected_agreement(
    labels: np.ndarray, player_keys: np.ndarray, min_matches: int = MIN_FOLD_MATCHES
) -> dict[str, float]:
    """How consistently a player gets the same role, above what the marginals already give.

    The uncorrected version -- "what share of a player's matches carry their modal role" --
    rises monotonically as k falls and is exactly 1.0 at k=1. Selecting k on it would pick the
    smallest grid point every time while measuring nothing about the vocabulary.

    Observed agreement is the probability that two distinct matches of the same player carry
    the same role, `sum_r n_r (n_r - 1) / n (n - 1)`, averaged unweighted over players so that
    an ever-present regular does not outvote a squad player. Expected agreement is `sum_r p_r^2`
    on the marginal distribution *of the same rows*, so the correction is on-distribution.
    """
    frame = pd.DataFrame({"label": labels, "player": player_keys})
    counts = frame.groupby("player")["label"].size()
    eligible = counts[counts >= min_matches].index
    frame = frame[frame["player"].isin(eligible)]
    if frame.empty:
        return {"observed": float("nan"), "expected": float("nan"),
                "adjusted": float("nan"), "n_players": 0}

    per_player = []
    for _, group in frame.groupby("player"):
        n = len(group)
        n_r = group["label"].value_counts().to_numpy(dtype=float)
        per_player.append(float((n_r * (n_r - 1)).sum() / (n * (n - 1))))
    observed = float(np.mean(per_player))

    shares = frame["label"].value_counts(normalize=True).to_numpy(dtype=float)
    expected = float((shares**2).sum())

    adjusted = (observed - expected) / (1.0 - expected) if expected < 1.0 else float("nan")
    return {
        "observed": round(observed, 4),
        "expected": round(expected, 4),
        "adjusted": round(adjusted, 4),
        "n_players": int(len(eligible)),
    }


def player_key(frame: pd.DataFrame) -> pd.Series:
    """A player is identified by (team, player), not by player alone.

    The same footballer at two clubs is two subjects for every question this module asks --
    role is defined relative to a team's structure, so pooling them would average two systems
    together. Within one season this is almost always one-to-one; it is written this way so it
    stays correct the moment a second season is added.
    """
    return frame["team_id"].astype("int64").astype(str) + ":" + frame[
        "player_id"
    ].astype("int64").astype(str)


def select_k(
    embedding: np.ndarray,
    features: pd.DataFrame,
    fold: pd.Series,
    k_grid: tuple[int, ...] = K_GRID,
    seed: int = 0,
) -> tuple[int, pd.DataFrame]:
    """Fit k-means on train, score chance-corrected agreement on validation, pick the best.

    Test is never touched. The clusterer is fit on the training fold rather than on everything
    so that the validation score measures a vocabulary being *applied* to unseen matches,
    which is the property the fingerprint needs.
    """
    from sklearn.cluster import KMeans

    train_mask = (fold == "train").to_numpy()
    val_mask = (fold == "val").to_numpy()
    keys = player_key(features).to_numpy()

    rows = []
    for k in k_grid:
        model = KMeans(n_clusters=k, n_init=10, random_state=seed)
        model.fit(embedding[train_mask])
        val_labels = model.predict(embedding[val_mask])
        scores = chance_corrected_agreement(val_labels, keys[val_mask])
        rows.append({"k": k, **scores})
        log.info(
            "k=%2d  val agreement observed %.4f  expected %.4f  adjusted %.4f  (%d players)",
            k, scores["observed"], scores["expected"], scores["adjusted"], scores["n_players"],
        )

    table = pd.DataFrame(rows)
    best = int(table.loc[table["adjusted"].idxmax(), "k"])
    log.info("selected k=%d on validation (test never consulted)", best)
    return best, table


# --------------------------------------------------------------------------------------
# The model side: how much does the team's circulation depend on this player?
# --------------------------------------------------------------------------------------


def _efficiency(distances: np.ndarray) -> float:
    """Global efficiency: the mean of 1/d over ordered pairs, with unreachable pairs at 0.

    Efficiency rather than mean path length, because removing a node routinely disconnects
    somebody and a mean over infinities is undefined. `1/inf = 0` is the honest reading -- an
    unreachable team-mate contributes nothing to circulation -- and it keeps the statistic
    finite without dropping the pairs that the removal actually broke, which is exactly the
    evidence being measured.
    """
    n = distances.shape[0]
    if n < 2:
        return float("nan")
    with np.errstate(divide="ignore"):
        inverse = np.where(np.isfinite(distances) & (distances > 0), 1.0 / distances, 0.0)
    np.fill_diagonal(inverse, 0.0)
    return float(inverse.sum() / (n * (n - 1)))


def _network_disruption(
    player_ids: np.ndarray, sources: np.ndarray, targets: np.ndarray, weights: np.ndarray
) -> dict[int, float]:
    """Per player, the share of the team's passing efficiency that leaves with them.

    The graph is **directed**: a pass goes one way, so "can the ball reach this team-mate"
    is a directed question. Edge cost is 1/weight -- volume is a short hop, not an expensive
    one -- which is the same inversion `features/centrality.to_networkx` already applies, and
    getting it backwards silently inverts every interpretation.

    For each player p the comparison is like-for-like on the *same* remaining node set: the
    efficiency among V\\{p} in the full graph, where routes may still pass through p, against
    the efficiency among V\\{p} once p is gone. The difference is therefore the value of p as
    a *route*, not the volume p handled. A player who touches the ball constantly but whose
    team-mates can all still reach each other without them scores near zero, which is the
    entire point of preferring this to a centrality metric.
    """
    from scipy.sparse.csgraph import shortest_path

    n = len(player_ids)
    if n < 3:
        return dict.fromkeys(player_ids.tolist(), float("nan"))

    index = {int(p): i for i, p in enumerate(player_ids)}
    cost = np.full((n, n), np.inf)
    np.fill_diagonal(cost, 0.0)
    for source, target, weight in zip(sources, targets, weights):
        s, t = index.get(int(source)), index.get(int(target))
        if s is None or t is None or weight <= 0:
            continue
        cost[s, t] = min(cost[s, t], 1.0 / float(weight))

    full = shortest_path(cost, method="D", directed=True)

    out: dict[int, float] = {}
    for player, i in index.items():
        keep = np.array([j for j in range(n) if j != i])
        base = _efficiency(full[np.ix_(keep, keep)])
        without = _efficiency(shortest_path(cost[np.ix_(keep, keep)], method="D", directed=True))
        if not np.isfinite(base) or base <= 0.0:
            out[player] = float("nan")
        else:
            out[player] = float(1.0 - without / base)
    return out


def disruption_scores(nodes: pd.DataFrame, edges: pd.DataFrame) -> pd.DataFrame:
    """`disruption` per (corpus, game, team, player), one row per node in the pool."""
    keys = ["corpus", "game_id", "team_id"]
    edge_groups = {k: g for k, g in edges.groupby(keys, sort=False)}

    rows = []
    for key, group in nodes.groupby(keys, sort=False):
        edge_group = edge_groups.get(key)
        players = group["player_id"].to_numpy(dtype="int64")
        if edge_group is None or edge_group.empty:
            scores = dict.fromkeys(players.tolist(), float("nan"))
        else:
            scores = _network_disruption(
                players,
                edge_group["source"].to_numpy(dtype="int64"),
                edge_group["target"].to_numpy(dtype="int64"),
                edge_group["weight"].to_numpy(dtype=float),
            )
        corpus, game_id, team_id = key
        rows.extend(
            {
                "corpus": corpus,
                "game_id": int(game_id),
                "team_id": int(team_id),
                "player_id": int(player),
                "disruption": scores.get(int(player), float("nan")),
            }
            for player in players
        )
    frame = pd.DataFrame(rows)
    log.info(
        "disruption: %d player-matches, mean %.4f, %d undefined",
        len(frame), frame["disruption"].mean(), int(frame["disruption"].isna().sum()),
    )
    return frame


def role_scarcity(assignments: pd.DataFrame) -> pd.DataFrame:
    """What share of their team's occupancy of their own role does this player hold?

    1.0 means nobody else in the squad plays that role all season; 0.5 means it is shared
    evenly with one team-mate. This is the *replaceability* half of the brief's question, and
    it is deliberately reported beside `disruption` rather than blended into it. Combining two
    quantities before either has been tested is how a composite becomes untestable -- so the
    absence test below scores `disruption` alone, and this is reported next to it.
    """
    counts = (
        assignments.groupby(["corpus", "team_id", "role", "player_id"])
        .size()
        .rename("player_matches")
        .reset_index()
    )
    totals = (
        counts.groupby(["corpus", "team_id", "role"])["player_matches"]
        .sum()
        .rename("role_matches")
        .reset_index()
    )
    merged = counts.merge(totals, on=["corpus", "team_id", "role"])
    merged["role_share"] = merged["player_matches"] / merged["role_matches"]
    return merged


#: The volume features `disruption_excess` fits out. Every one is a count or a share of the
#: team's passing -- the family the project has repeatedly caught masquerading as structure.
VOLUME_COLUMNS: tuple[str, ...] = ("touches", "strength_out_norm", "strength_in_norm")


def residualise_disruption(
    frame: pd.DataFrame,
    volume_columns: tuple[str, ...] = VOLUME_COLUMNS,
    group_columns: tuple[str, ...] = ("corpus", "game_id", "team_id"),
) -> pd.DataFrame:
    """Fit `disruption` on volume inside each team-match and keep what the fit misses.

    Same shape as `features/centrality.residualise_against_position`, and quadratic for the
    same reason: the relationship is not a straight line, and a linear fit would leave the
    curvature standing in the residual and understate how much of the metric volume explains
    -- the one direction of error a proxy detector must not make.

    The fit is *within team-match* rather than pooled. Volume is bounded by a team's total
    passing in that game, so a pooled fit would charge the difference between a 600-pass match
    and a 300-pass match to the player.

    A group too small to identify the design (or with no variance to explain) keeps a residual
    of 0.0 and an R^2 of 0.0 -- "no evidence", the convention `role_relative_metrics` uses.
    A NaN would silently drop those players out of every downstream sort.
    """
    present = [c for c in volume_columns if c in frame.columns]
    if not present:
        raise KeyError(
            f"none of {list(volume_columns)} are in the frame; disruption cannot be "
            f"residualised against a volume the table does not carry (have {list(frame.columns)})"
        )

    out = frame.copy()
    out["disruption_excess"] = 0.0
    r2_rows = []

    for key, group in out.groupby(list(group_columns), sort=False):
        volume = group[present].to_numpy(dtype=float)
        target = group["disruption"].to_numpy(dtype=float)
        usable = np.isfinite(target) & np.isfinite(volume).all(axis=1)
        design = np.column_stack([np.ones(usable.sum()), volume[usable], volume[usable] ** 2])

        r2 = 0.0
        if usable.sum() > design.shape[1] and np.ptp(target[usable]) > 0:
            coefficients, *_ = np.linalg.lstsq(design, target[usable], rcond=None)
            fitted = design @ coefficients
            residual = target[usable] - fitted
            out.loc[group.index[usable], "disruption_excess"] = residual
            total = float(((target[usable] - target[usable].mean()) ** 2).sum())
            r2 = float(1.0 - (residual**2).sum() / total) if total > 0 else 0.0
        r2_rows.append({
            **dict(zip(group_columns, key if isinstance(key, tuple) else (key,))),
            "r2": r2,
            "n": int(usable.sum()),
        })

    r2_table = pd.DataFrame(r2_rows)
    log.info(
        "disruption residualised on %s: mean within-team-match R^2 %.3f over %d groups",
        list(present), r2_table["r2"].mean(), len(r2_table),
    )
    return out, r2_table


# --------------------------------------------------------------------------------------
# The observed side: does the team look different without them?
# --------------------------------------------------------------------------------------


def style_row(nodes: pd.DataFrame, edges: pd.DataFrame) -> dict[str, float]:
    """STYLE_METRICS for one network, given its node and edge rows.

    One definition, shared by the per-match table and by the substitution windows, so the two
    tests cannot silently measure different things.
    """
    from scipy.sparse.csgraph import shortest_path

    n = len(nodes)
    row: dict[str, float] = {"team_mean_x": float(nodes["mean_x"].mean()) if n else float("nan")}
    blank = dict.fromkeys(
        ("team_density", "team_centralization", "team_efficiency",
         "team_mean_pass_length", "team_progressive_share"), float("nan")
    )
    if edges is None or edges.empty or n < 3:
        return {**row, **blank}

    weight = edges["weight"].to_numpy(dtype=float)
    index = {int(player): i for i, player in enumerate(nodes["player_id"])}
    cost = np.full((n, n), np.inf)
    np.fill_diagonal(cost, 0.0)
    degree = np.zeros(n)
    kept = 0
    for source, target, w in zip(edges["source"], edges["target"], weight):
        src, tgt = index.get(int(source)), index.get(int(target))
        if src is None or tgt is None or w <= 0:
            continue
        cost[src, tgt] = min(cost[src, tgt], 1.0 / float(w))
        degree[src] += 1
        degree[tgt] += 1
        kept += 1
    if kept == 0:
        return {**row, **blank}

    # Freeman centralisation on total degree: 0 = every player equally connected, 1 = one
    # player is the sole hub. The degree is in + out, so a star reaches 2(n-1)(n-2), not
    # (n-1)(n-2). Matches `centrality.team_metrics`.
    denominator = 2 * (n - 1) * (n - 2)
    inside = edges["source"].isin(index) & edges["target"].isin(index)
    return {
        **row,
        "team_density": float(kept / (n * (n - 1))),
        "team_centralization": (
            float((degree.max() - degree).sum() / denominator) if denominator > 0
            else float("nan")
        ),
        "team_efficiency": _efficiency(shortest_path(cost, method="D", directed=True)),
        "team_mean_pass_length": float(
            np.average(edges.loc[inside, "mean_length"], weights=weight[inside.to_numpy()])
        ),
        "team_progressive_share": float(
            np.average(edges.loc[inside, "mean_dx"] > 5.0, weights=weight[inside.to_numpy()])
        ),
    }


def team_style(nodes: pd.DataFrame, edges: pd.DataFrame) -> pd.DataFrame:
    """One row of STYLE_METRICS per team-match, from the network tables only."""
    keys = ["corpus", "game_id", "team_id"]
    edge_groups = {k: g for k, g in edges.groupby(keys, sort=False)}
    rows = []
    for key, group in nodes.groupby(keys, sort=False):
        corpus, game_id, team_id = key
        rows.append({
            "corpus": corpus, "game_id": int(game_id), "team_id": int(team_id),
            **style_row(group, edge_groups.get(key)),
        })
    return pd.DataFrame(rows)


def availability(corpora: tuple[str, ...] = ROLE_POOL_CORPORA) -> pd.DataFrame:
    """Who was on the pitch, per team-match, from the StatsBomb lineups.

    One row per (corpus, team, game, player) the squad could have fielded -- that is, every
    player who appeared for the team at any point in the season, crossed with every match the
    team played. `present` is True when they actually played a minute.

    Absence is inferred from the lineup file rather than from the action stream, because a
    player can be on the pitch and never touch the ball; treating that as absence would put a
    fringe centre-back's quiet afternoon in the same bucket as a torn hamstring.
    """
    from tacticalgraph.data.enrichment import load_enrichment

    frames = []
    for slug in corpora:
        lineups = load_enrichment(Paths.load(slug), "statsbomb_lineup_positions")
        played = lineups[lineups["minutes_played"] > 0]
        fixtures = played[["team_id", "game_id"]].drop_duplicates()
        squad = played[["team_id", "player_id"]].drop_duplicates()
        grid = squad.merge(fixtures, on="team_id", how="inner")
        grid = grid.merge(
            played[["team_id", "game_id", "player_id"]].assign(_played=1),
            on=["team_id", "game_id", "player_id"], how="left",
        )
        grid["present"] = grid.pop("_played").notna()
        frames.append(grid.assign(corpus=slug))

    out = pd.concat(frames, ignore_index=True)
    log.info(
        "availability: %d team-player-match rows, %d (team, player) pairs, %.1f%% present",
        len(out),
        out.groupby(["team_id", "player_id"]).ngroups,
        100.0 * out["present"].mean(),
    )
    return out


def eligible_pairs(
    avail: pd.DataFrame,
    min_appearances: int = MIN_APPEARANCES,
    min_absences: int = MIN_ABSENCES,
) -> pd.DataFrame:
    """(team, player) pairs with enough of both sides to compare."""
    counts = (
        avail.groupby(["corpus", "team_id", "player_id"])["present"]
        .agg(appearances="sum", fixtures="size")
        .reset_index()
    )
    counts["absences"] = counts["fixtures"] - counts["appearances"]
    keep = counts[
        (counts["appearances"] >= min_appearances) & (counts["absences"] >= min_absences)
    ].reset_index(drop=True)
    log.info(
        "eligible pairs: %d of %d (>=%d apps and >=%d absences), median %d per team",
        len(keep), len(counts), min_appearances, min_absences,
        int(keep.groupby("team_id").size().median()),
    )
    return keep


def _standardise_within_team(style: pd.DataFrame, metrics: tuple[str, ...]) -> pd.DataFrame:
    """z-score each style metric inside its own team.

    Within-team rather than pooled: the question is whether a team looks different from
    *itself*, and pooling would let a structurally unusual club look like every one of its
    players mattered.
    """
    out = style.copy()
    grouped = out.groupby(["corpus", "team_id"])[list(metrics)]
    out[list(metrics)] = (out[list(metrics)] - grouped.transform("mean")) / grouped.transform(
        "std"
    ).replace(0.0, np.nan)
    return out


def absence_effects(
    pairs: pd.DataFrame,
    avail: pd.DataFrame,
    style: pd.DataFrame,
    games: pd.DataFrame,
    metrics: tuple[str, ...] = STYLE_METRICS,
    n_permutations: int = N_PERMUTATIONS,
    seed: int = 0,
) -> pd.DataFrame:
    """How differently each team played without each player, against a permutation null.

    The raw effect is the Euclidean distance between the team's mean style vector in matches
    the player missed and in matches they played, in units of that team's own match-to-match
    spread. On its own that number is close to uninterpretable: it grows as absences get
    scarcer, so a player who missed five games always looks more consequential than one who
    missed fifteen.

    **The permutation null fixes that, and it is venue-stratified.** Draws preserve both the
    number of absences and their home/away composition, so a player who happened to miss four
    away trips is compared against other four-away-trip draws rather than against the season.
    Venue is thereby controlled by construction rather than by regression. What comes back is
    a z-score: how extreme the real absence pattern is among draws that look like it.

    **What is not controlled**, and cannot be here: why the player was absent. Injury,
    suspension and rotation select different fixtures, and rotation in particular correlates
    with opponent strength. `opponent_strength_gap` is returned as a diagnostic beside every
    row so the size of that residual selection is visible rather than assumed away.
    """
    standardised = _standardise_within_team(style, metrics)
    style_index = (
        standardised.set_index(["corpus", "team_id", "game_id"])[list(metrics)].sort_index()
    )

    venue = pd.concat([
        games[["corpus", "game_id", "home_team_id"]].rename(columns={"home_team_id": "team_id"})
        .assign(home=True),
        games[["corpus", "game_id", "away_team_id"]].rename(columns={"away_team_id": "team_id"})
        .assign(home=False),
    ], ignore_index=True)
    # Season goal difference as the crudest available proxy for opponent quality. Reported,
    # never adjusted for -- adjusting on a proxy this coarse would trade a visible confound
    # for an invisible one.
    strength = _team_strength(games)
    opponent = _opponent_lookup(games).merge(
        strength.rename(columns={"team_id": "opponent_id", "goal_difference": "opponent_gd"}),
        on=["corpus", "opponent_id"], how="left",
    )

    avail = avail.merge(venue, on=["corpus", "game_id", "team_id"], how="left")
    avail = avail.merge(
        games[["corpus", "game_id", "game_day"]].drop_duplicates(),
        on=["corpus", "game_id"], how="left",
    )
    avail = avail.merge(
        opponent[["corpus", "game_id", "team_id", "opponent_gd"]],
        on=["corpus", "game_id", "team_id"], how="left",
    )

    rng = np.random.default_rng(seed)
    rows = []
    for row in pairs.itertuples(index=False):
        key = (row.corpus, row.team_id)
        squad = avail[
            (avail["corpus"] == row.corpus)
            & (avail["team_id"] == row.team_id)
            & (avail["player_id"] == row.player_id)
        ]
        # Chronological order is load-bearing: the block null rotates this vector, and a
        # rotation of an arbitrarily ordered fixture list preserves nothing.
        squad = squad.sort_values("game_day")
        try:
            matrix = style_index.loc[key].reindex(squad["game_id"].to_numpy())
        except KeyError:
            continue
        values = matrix.to_numpy(dtype=float)
        present = squad["present"].to_numpy()
        home = squad["home"].to_numpy(dtype=bool)
        usable = np.isfinite(values).all(axis=1)
        if usable.sum() < MIN_APPEARANCES + MIN_ABSENCES:
            continue
        values, present, home = values[usable], present[usable], home[usable]
        gd = squad["opponent_gd"].to_numpy(dtype=float)[usable]

        observed = _effect(values, ~present)
        record = {
            "corpus": row.corpus,
            "team_id": int(row.team_id),
            "player_id": int(row.player_id),
            "appearances": int(present.sum()),
            "absences": int((~present).sum()),
            "effect": observed,
            "absence_run_mean": _mean_run_length(~present),
        }
        for scheme in NULL_SCHEMES:
            null = _permutation_null(values, ~present, home, rng, n_permutations, scheme=scheme)
            spread = float(np.std(null))
            suffix = "" if scheme == "block" else f"_{scheme}"
            record[f"null_mean{suffix}"] = float(np.mean(null))
            record[f"null_sd{suffix}"] = spread
            record[f"effect_z{suffix}"] = (
                float((observed - np.mean(null)) / spread) if spread > 0 else np.nan
            )
        rows.append({
            **record,
            # Positive = the player missed the harder fixtures. A large value on many rows
            # means rotation, not importance, is driving the contrast.
            "opponent_strength_gap": float(
                np.nanmean(gd[~present]) - np.nanmean(gd[present])
            ),
        })

    frame = pd.DataFrame(rows)
    for scheme in NULL_SCHEMES:
        column = "effect_z" if scheme == "block" else f"effect_z_{scheme}"
        log.info(
            "absence effects (%s null): %d pairs, mean z %+.3f, %d significant at |z|>1.96 "
            "(%.1f%%)",
            scheme, len(frame), frame[column].mean(),
            int((frame[column].abs() > 1.96).sum()),
            100.0 * float((frame[column].abs() > 1.96).mean()),
        )
    return frame


def _mean_run_length(absent: np.ndarray, circular: bool = False) -> float:
    """Mean length of a consecutive absence spell. 1.0 would mean absences never cluster.

    Linear by default, because a season has a first match and a last one: a spell ending on
    matchweek 38 is not continuous with one starting on matchweek 1, and reporting it as such
    would overstate how clustered real absences are.

    `circular=True` is the invariant the block null actually preserves, and the two differ --
    which is the point of being able to ask for either. See `_permutation_null`.
    """
    total = int(absent.sum())
    if total == 0:
        return float("nan")
    if circular and total < len(absent):
        starts = int(np.sum((absent.astype(int) - np.roll(absent, 1).astype(int)) == 1))
    else:
        starts = int(np.sum(np.diff(np.concatenate([[0], absent.astype(int)])) == 1))
    return float(total / max(starts, 1))


def _effect(values: np.ndarray, absent: np.ndarray) -> float:
    """Distance between the team's mean style with and without the player."""
    if absent.sum() == 0 or (~absent).sum() == 0:
        return float("nan")
    return float(np.linalg.norm(values[absent].mean(axis=0) - values[~absent].mean(axis=0)))


NULL_SCHEMES: tuple[str, ...] = ("block", "venue")


def _permutation_null(
    values: np.ndarray,
    absent: np.ndarray,
    home: np.ndarray,
    rng: np.random.Generator,
    n_permutations: int,
    scheme: str = "block",
) -> np.ndarray:
    """Effects from draws matching the real absence pattern, under one of two schemes.

    **`venue` was pre-registered, and its validity check failed.** It draws the absent set at
    random within home and within away matches, so venue composition is controlled exactly.
    But it scatters the draw across the season, and real absences do not scatter -- measured on
    these 1,372 pairs, absence runs average **3.88 consecutive matches**, because injuries and
    suspensions are spells. A team's style drifts over a season, so any contiguous block sits
    further from the season mean than a scattered sample of the same size, and every player
    scores high for a reason that has nothing to do with them. That is exactly what the
    negative control caught: players with low predicted load but many absences came out at
    z = +0.21 to +0.29 (p = 0.001 to 0.011) when they should have sat at zero.

    **`block` fixes it by rotating** the real absence pattern around the team's chronological
    fixture list. Count is preserved exactly and run structure is preserved *circularly*, so a
    four-match injury spell is compared against other four-match spells. Venue composition is
    no longer pinned, but a league fixture list alternates home and away often enough that
    rotations balance it in aggregate, and the offset being corrected here is an order of
    magnitude larger.

    **The known residual, stated because it points the wrong way.** A season is not circular:
    the handful of rotations that carry a spell across the matchweek-38 boundary split it in
    two, so those draws are *less* contiguous than the real pattern. That biases the null low
    and the z-score high -- the direction that manufactures significance rather than hiding it.
    With a 38-match season the affected share is roughly (spell length - 1) / 38 per spell, and
    it is the most likely explanation for the +0.193 mean z that survives this correction, down
    from +0.318 under the venue scheme. It is reported rather than patched: excluding wrapping
    offsets would shrink an already small draw pool and trade a bounded bias for an unbounded
    one.

    Both are computed and both are reported. Swapping a null after seeing a *diagnostic* fail
    is repairing the instrument; swapping one after seeing the *headline* would not be, which
    is why the pre-registered scheme keeps its column in the report rather than being dropped.
    """
    if scheme not in NULL_SCHEMES:
        raise ValueError(f"unknown null scheme {scheme!r}; known: {list(NULL_SCHEMES)}")

    draws = np.empty(n_permutations)

    if scheme == "block":
        n = len(values)
        # Every non-trivial rotation, sampled when there are more than requested. Rotation 0
        # is the observed pattern itself and is excluded -- including it would drag the null
        # toward the very value being tested.
        offsets = rng.choice(np.arange(1, n), size=min(n_permutations, n - 1), replace=False)
        if n_permutations > len(offsets):
            offsets = np.concatenate([
                offsets, rng.integers(1, n, size=n_permutations - len(offsets))
            ])
        for i, offset in enumerate(offsets):
            draws[i] = _effect(values, np.roll(absent, int(offset)))
        return draws

    home_index = np.flatnonzero(home)
    away_index = np.flatnonzero(~home)
    n_home = int(absent[home_index].sum())
    n_away = int(absent[away_index].sum())
    for i in range(n_permutations):
        mask = np.zeros(len(values), dtype=bool)
        if n_home:
            mask[rng.choice(home_index, size=n_home, replace=False)] = True
        if n_away:
            mask[rng.choice(away_index, size=n_away, replace=False)] = True
        draws[i] = _effect(values, mask)
    return draws


def _team_strength(games: pd.DataFrame) -> pd.DataFrame:
    """Season goal difference per team, as a coarse opponent-quality proxy."""
    home = games.rename(
        columns={"home_team_id": "team_id", "home_score": "for", "away_score": "against"}
    )[["corpus", "team_id", "for", "against"]]
    away = games.rename(
        columns={"away_team_id": "team_id", "away_score": "for", "home_score": "against"}
    )[["corpus", "team_id", "for", "against"]]
    both = pd.concat([home, away], ignore_index=True)
    both["goal_difference"] = both["for"] - both["against"]
    return both.groupby(["corpus", "team_id"], as_index=False)["goal_difference"].sum()


def _opponent_lookup(games: pd.DataFrame) -> pd.DataFrame:
    """Who each team faced in each game."""
    return pd.concat([
        games.rename(columns={"home_team_id": "team_id", "away_team_id": "opponent_id"})[
            ["corpus", "game_id", "team_id", "opponent_id"]
        ],
        games.rename(columns={"away_team_id": "team_id", "home_team_id": "opponent_id"})[
            ["corpus", "game_id", "team_id", "opponent_id"]
        ],
    ], ignore_index=True)


# --------------------------------------------------------------------------------------
# The test: do any of the three arms predict the observed absence effect?
# --------------------------------------------------------------------------------------

#: Declared together in the module docstring, scored together, reported together.
ARMS: tuple[str, ...] = ("touches", "disruption", "disruption_excess")


def confirmation_half(team_ids: pd.Series) -> pd.Series:
    """Split teams into a development and a confirmation half by `team_id` parity.

    Fixed in `CONFIRMATION_PARITY` rather than drawn at random so that it cannot be redrawn
    once the answer is visible. The score definitions were inspected on the development half;
    the headline is the confirmation half, which they were not.
    """
    return np.where(
        team_ids.astype("int64") % 2 == CONFIRMATION_PARITY, "confirmation", "development"
    )


def arm_scores(features: pd.DataFrame, avail: pd.DataFrame) -> pd.DataFrame:
    """Each arm, averaged over the matches a player actually played.

    Restricted to present matches for a reason that is easy to get wrong: a player's rows only
    exist for matches they played, so an unrestricted mean is already conditioned on presence.
    Joining explicitly makes that visible instead of implicit.
    """
    present = avail[avail["present"]][["corpus", "team_id", "game_id", "player_id"]]
    joined = features.merge(present, on=["corpus", "team_id", "game_id", "player_id"], how="inner")
    return (
        joined.groupby(["corpus", "team_id", "player_id"])[list(ARMS)]
        .mean()
        .reset_index()
    )


def absence_correlation(
    arms: pd.DataFrame, effects: pd.DataFrame, arm_names: tuple[str, ...] = ARMS
) -> pd.DataFrame:
    """Spearman of each arm against the observed absence z, per half.

    The confirmation column is the headline. The development column is shown beside it because
    a large gap between them is itself informative -- it is what overfitting a score definition
    to a visible sample looks like.
    """
    from scipy.stats import spearmanr

    merged = effects.merge(arms, on=["corpus", "team_id", "player_id"], how="inner")
    merged["half"] = confirmation_half(merged["team_id"])

    rows = []
    for arm in arm_names:
        for half in ("development", "confirmation"):
            subset = merged[(merged["half"] == half)].dropna(subset=[arm, "effect_z"])
            rho, p = spearmanr(subset[arm], subset["effect_z"])
            rows.append({
                "arm": arm, "half": half, "n": int(len(subset)),
                "spearman": round(float(rho), 4), "p_value": float(p),
            })
    table = pd.DataFrame(rows)
    for row in table.itertuples(index=False):
        log.info(
            "%-18s %-12s rho %+.4f  p %.4f  (n=%d)",
            row.arm, row.half, row.spearman, row.p_value, row.n,
        )
    return table


def negative_control(
    arms: pd.DataFrame,
    effects: pd.DataFrame,
    arm: str = "disruption",
    quantile: float = 0.25,
) -> dict[str, float]:
    """Players with many absences but a low predicted score should show no effect.

    A test that fires on everybody is measuring the test, not the players. This isolates the
    bottom quartile of the arm among pairs with above-median absences: if their mean absence z
    is also elevated, the headline correlation is picking up something common to all frequently
    absent players rather than anything about structure.
    """
    from scipy.stats import ttest_1samp

    merged = effects.merge(arms, on=["corpus", "team_id", "player_id"], how="inner").dropna(
        subset=[arm, "effect_z"]
    )
    frequent = merged[merged["absences"] >= merged["absences"].median()]
    low = frequent[frequent[arm] <= frequent[arm].quantile(quantile)]
    statistic, p = ttest_1samp(low["effect_z"], 0.0)
    return {
        "arm": arm,
        "n": int(len(low)),
        "mean_effect_z": round(float(low["effect_z"].mean()), 4),
        "t": round(float(statistic), 4),
        "p_value": float(p),
    }


# --------------------------------------------------------------------------------------
# The vocabulary: profiles, naming, and the two validations that are not the absence test
# --------------------------------------------------------------------------------------

#: What each role is described by. All are within-network shares or metres, so a profile
#: reads the same whichever league the team plays in.
PROFILE_COLUMNS: tuple[str, ...] = (
    "mean_x",
    "mean_y",
    "touches",
    "degree_out_norm",
    "strength_out_norm",
    "strength_in_norm",
    "progression_made",
    "progression_received",
    "pass_length_made",
    "progressive_share",
    "pass_completion_rate",
)


def role_profiles(features: pd.DataFrame, role_column: str = "role") -> pd.DataFrame:
    """Mean profile per role, with a generated name.

    Names describe, they do not validate. They are derived from the same profile numbers
    printed beside them, so a name agreeing with its profile is arithmetic rather than
    evidence -- the same caveat `train_patterns.py` prints for its cluster labels.
    """
    present = [c for c in PROFILE_COLUMNS if c in features.columns]
    profile = (
        features.groupby(role_column)[present]
        .mean()
        .reset_index()
        .merge(
            features.groupby(role_column).size().rename("n_player_matches").reset_index(),
            on=role_column,
        )
    )
    profile["share"] = profile["n_player_matches"] / profile["n_player_matches"].sum()
    profile["name"] = _name_roles(profile)
    return profile.sort_values("mean_x").reset_index(drop=True)


def _name_roles(profile: pd.DataFrame) -> list[str]:
    """A short label per role from its position and its passing direction."""
    thirds = profile["mean_x"].to_numpy()
    names = []
    for row in profile.itertuples(index=False):
        band = (
            "deep" if row.mean_x < 35.0 else "middle" if row.mean_x < 60.0 else "advanced"
        )
        wide = "wide" if abs(row.mean_y - 34.0) > 12.0 else "central"
        if row.progression_made > np.median(profile["progression_made"]):
            verb = "progressor"
        elif row.progression_received > np.median(profile["progression_received"]):
            verb = "outlet"
        else:
            verb = "circulator"
        names.append(f"{band} {wide} {verb}")
    del thirds
    return names


def position_refinement(
    features: pd.DataFrame,
    role_column: str = "role",
    position_column: str = "position_name_24",
    fold: pd.Series | None = None,
) -> dict[str, float]:
    """Does the vocabulary refine nominal position, or re-derive it?

    The 24-class StatsBomb position is validation-only enrichment, so the vocabulary provably
    never saw it. Three numbers, and the third is the one that matters:

      `ami`                  adjusted mutual information between role and position. High means
                             the vocabulary is largely position under another name.
      `mean_roles_per_position`  how many roles a single nominal position splits into.
      `split_reproducibility`    of the positions that split, the share whose *majority* role
                             is the same on train and on the held-out test matchweeks. A split
                             that does not reproduce out of fold is noise wearing a label.

    A vocabulary can score well on the first two by chopping positions at random. Only the
    third distinguishes a refinement from a shuffle.

    **`coarse_purity` is the measure that actually decided this module, and it was added after
    the other three misled me.** AMI against a 24-class label is capped well below 1 whenever
    the vocabulary has 4 to 16 clusters, so a moderate 0.47 reads as "refines position" when it
    may mean "cannot represent position at this cardinality". Purity against the *4-class label
    the encoder was supervised on* has no such cap and answers the question directly: what share
    of the vocabulary is its own training signal, re-partitioned? Measured here it is 0.87 at
    every k from 4 to 16, and `ami_vs_coarse` sits beside it for the same reason.
    """
    from sklearn.metrics import adjusted_mutual_info_score

    frame = features.dropna(subset=[position_column, role_column])
    if frame.empty:
        return {"ami": float("nan"), "n": 0}

    ami = float(adjusted_mutual_info_score(frame[position_column], frame[role_column]))
    per_position = frame.groupby(position_column)[role_column].nunique()

    purity, ami_coarse = float("nan"), float("nan")
    if "coarse_role" in frame.columns:
        labelled = frame.dropna(subset=["coarse_role"])
        if not labelled.empty:
            shares = pd.crosstab(
                labelled[role_column], labelled["coarse_role"], normalize="index"
            )
            sizes = labelled.groupby(role_column).size()
            purity = float((shares.max(axis=1) * sizes / sizes.sum()).sum())
            ami_coarse = float(
                adjusted_mutual_info_score(labelled["coarse_role"], labelled[role_column])
            )

    reproducibility = float("nan")
    if fold is not None:
        folded = frame.assign(_fold=fold.reindex(frame.index))
        train = folded[folded["_fold"] == "train"]
        test = folded[folded["_fold"] == "test"]
        agreed, considered = 0, 0
        for position, group in train.groupby(position_column):
            held = test[test[position_column] == position]
            if len(group) < MIN_FOLD_MATCHES or len(held) < MIN_FOLD_MATCHES:
                continue
            considered += 1
            if group[role_column].mode().iat[0] == held[role_column].mode().iat[0]:
                agreed += 1
        reproducibility = agreed / considered if considered else float("nan")

    return {
        "coarse_purity": round(purity, 4) if np.isfinite(purity) else None,
        "ami_vs_coarse": round(ami_coarse, 4) if np.isfinite(ami_coarse) else None,
        "ami_vs_position": round(ami, 4),
        "n": int(len(frame)),
        "n_positions": int(per_position.size),
        "mean_roles_per_position": round(float(per_position.mean()), 3),
        "split_reproducibility": (
            round(reproducibility, 4) if np.isfinite(reproducibility) else None
        ),
    }


# --------------------------------------------------------------------------------------
# The fingerprint
# --------------------------------------------------------------------------------------


def team_fingerprint(
    features: pd.DataFrame,
    scarcity: pd.DataFrame,
    role_column: str = "role",
    n_boot: int = 400,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per team: its role mix against the 80-team norm, and how concentrated each role is.

    Two tables. `mix` is one row per (team, role) carrying the team's share of player-matches
    in that role, a 95% interval resampled **by match**, and the population share to read it
    against -- so "this team plays a deep progressor more than the league does" is a claim with
    an interval rather than a ranking.

    `concentration` is one row per (team, role): the Herfindahl index of how that role's
    minutes are divided among the squad. 1.0 means one player owns it outright, 0.25 means four
    players share it evenly. This is the brief's "where is the structure fragile" question, and
    it is the part of the load-bearing deliverable that survives -- it describes how the squad
    is arranged, and makes no claim about what happens when a player is missing. The claim that
    *did* make that prediction is the absence test, and it returns a null.
    """
    from tacticalgraph.analysis.league_baseline import bootstrap_by_match

    population = features[role_column].value_counts(normalize=True).rename("population_share")

    mix_rows = []
    for (corpus, team_id), group in features.groupby(["corpus", "team_id"]):
        for role in sorted(features[role_column].dropna().unique()):
            indicator = group.assign(_in_role=(group[role_column] == role).astype(float))
            point, low, high = bootstrap_by_match(
                indicator, "_in_role", n_boot=n_boot, seed=seed
            )
            mix_rows.append({
                "corpus": corpus,
                "team_id": int(team_id),
                "role": role,
                "share": point,
                "ci_low": low,
                "ci_high": high,
                "population_share": float(population.get(role, np.nan)),
            })
    mix = pd.DataFrame(mix_rows)
    mix["above_population"] = mix["ci_low"] > mix["population_share"]
    mix["below_population"] = mix["ci_high"] < mix["population_share"]

    concentration = (
        scarcity.groupby(["corpus", "team_id", "role"])["role_share"]
        .apply(lambda shares: float((shares**2).sum()))
        .rename("herfindahl")
        .reset_index()
    )
    concentration["effective_players"] = 1.0 / concentration["herfindahl"].replace(0.0, np.nan)

    log.info(
        "fingerprint: %d teams x %d roles; %d team-roles above and %d below the population "
        "share by non-overlapping interval",
        mix.groupby(["corpus", "team_id"]).ngroups,
        mix["role"].nunique(),
        int(mix["above_population"].sum()),
        int(mix["below_population"].sum()),
    )
    return mix, concentration


# --------------------------------------------------------------------------------------
# Fix 1: the within-match substitution test
# --------------------------------------------------------------------------------------

#: Half-width of the before/after windows, in minutes. 15 keeps 63% of substitutions and gives
#: ~75 passes a side; 10 keeps 78% on thinner networks and is the declared robustness check.
SUBSTITUTION_WINDOW = 15.0
SUBSTITUTION_WINDOW_ROBUSTNESS = 10.0

#: A starter with at least this many minutes is treated as having finished the match rather
#: than been substituted. Added time inflates the spell sum past 90 for 1.3% of rows.
FULL_MATCH_MINUTES = 88.0

#: Minimum stayers on each side for a window's style to be computed at all.
MIN_STAYERS = 6


def substitution_events(corpora: tuple[str, ...] = ROLE_POOL_CORPORA) -> pd.DataFrame:
    """One row per substitution: who left, who arrived, and when.

    StatsBomb's enrichment keeps the *total* of a player's position spells, not their stamps,
    so the minute is reconstructed: a starter who played `m` minutes left at `m`; a substitute
    who played `m` arrived at `90 - m`. Validated against the action stream on the Premier
    League -- median error -1.8' for exits, +1.3' for entries, ~90% inside five minutes. The
    residual is noise in the anchor, which attenuates an effect rather than inventing one.

    Exits and entries are paired within a team-match by sorted minute. A team making three
    changes has three of each, and pairing them in time order is right whenever substitutions
    are made one at a time -- which is the overwhelming majority. A double change swaps two
    pairings, and since the estimator is symmetric in the pair it costs only the role of the
    replacement, never the identity of who left.
    """
    from tacticalgraph.data.enrichment import load_enrichment

    frames = []
    for slug in corpora:
        lineups = load_enrichment(Paths.load(slug), "statsbomb_lineup_positions")
        lineups = lineups[lineups["minutes_played"] > 0].copy()
        lineups["started"] = lineups["started"].astype(bool)

        out = lineups[
            lineups["started"] & (lineups["minutes_played"] < FULL_MATCH_MINUTES)
        ].assign(minute=lambda f: f["minutes_played"])
        into = lineups[~lineups["started"]].assign(
            minute=lambda f: 90.0 - f["minutes_played"]
        )

        for (game_id, team_id), leaving in out.groupby(["game_id", "team_id"], sort=False):
            arriving = into[
                (into["game_id"] == game_id) & (into["team_id"] == team_id)
            ].sort_values("minute")
            leaving = leaving.sort_values("minute")
            for (_, off), (_, on) in zip(leaving.iterrows(), arriving.iterrows()):
                frames.append({
                    "corpus": slug,
                    "game_id": int(game_id),
                    "team_id": int(team_id),
                    "player_off": int(off["player_id"]),
                    "player_on": int(on["player_id"]),
                    "minute": float(off["minute"]),
                })

    events = pd.DataFrame(frames)
    log.info(
        "substitutions: %d events over %d team-matches (median minute %.1f)",
        len(events), events.groupby(["corpus", "game_id", "team_id"]).ngroups,
        events["minute"].median(),
    )
    return events


def _window_style(
    actions: pd.DataFrame, team_id: int, low: float, high: float, stayers: set[int]
) -> dict[str, float]:
    """Style of one team's network over [low, high), restricted to the stayers."""
    from tacticalgraph.data.recipient import PASS_LIKE_TYPES
    from tacticalgraph.graphs.passing_network import _minutes

    minute = _minutes(actions)
    window = actions[
        (actions["team_id"] == team_id)
        & (minute >= low).to_numpy()
        & (minute < high).to_numpy()
    ]
    window = window[window["player_id"].isin(stayers)]
    if window.empty:
        return dict.fromkeys(STYLE_METRICS, float("nan"))

    nodes = (
        window.groupby("player_id")
        .agg(mean_x=("start_x", "mean"))
        .reset_index()
    )
    passes = window[
        window["type_name"].isin(PASS_LIKE_TYPES)
        & (window["result_name"] == "success")
        & window["recipient_confident"].fillna(False)
        & window["recipient_id"].isin(stayers)
    ].copy()
    if passes.empty:
        return {**dict.fromkeys(STYLE_METRICS, float("nan")),
                "team_mean_x": float(nodes["mean_x"].mean())}

    passes["_len"] = np.hypot(
        passes["end_x"] - passes["start_x"], passes["end_y"] - passes["start_y"]
    )
    passes["_dx"] = passes["end_x"] - passes["start_x"]
    edges = (
        passes.groupby(["player_id", "recipient_id"])
        .agg(weight=("action_id", "count"), mean_length=("_len", "mean"), mean_dx=("_dx", "mean"))
        .reset_index()
        .rename(columns={"player_id": "source", "recipient_id": "target"})
    )
    edges = edges[edges["source"] != edges["target"]]
    return style_row(nodes, edges)


def _stayers(lineups: pd.DataFrame, team_id: int, low: float, high: float) -> set[int]:
    """Players on the pitch for the whole of [low, high) for one team.

    Reconstructed from the same spell totals `substitution_events` uses: a starter is present
    from 0 to their minutes played, a substitute from 90 minus theirs to 90.
    """
    team = lineups[lineups["team_id"] == team_id]
    starters = team[team["started"]]
    subs = team[~team["started"]]
    on = set(
        starters.loc[starters["minutes_played"] >= high, "player_id"].astype(int)
    ) | set(
        subs.loc[(90.0 - subs["minutes_played"]) <= low, "player_id"].astype(int)
    )
    return on


def substitution_effects(
    events: pd.DataFrame,
    corpora: tuple[str, ...] = ROLE_POOL_CORPORA,
    window: float = SUBSTITUTION_WINDOW,
    placebo_gap: float = 5.0,
    seed: int = 0,
) -> pd.DataFrame:
    """Difference-in-differences style change across each substitution.

    For every event, four networks: the team's and the opponent's, before and after, each
    restricted to that side's **stayers** -- the players on the pitch for the whole of both
    windows. The departing and arriving players are therefore absent from every one of the four,
    so the estimator asks whether *the other ten reorganised*, not whether a node was swapped.

        effect = || (team_after - team_before) - (opponent_after - opponent_before) ||

    The opponent term is what makes this different from the absence test. Both sides played the
    same fifteen minutes of the same match, so fatigue, game state, referee and opponent quality
    enter both differences and cancel. Nothing here needs a permutation null.

    Each row also carries a **placebo**: the same quantity computed at a minute when this team
    made no change within `placebo_gap`. If substitutions do not move the estimator above its
    own placebo, no correlation with any player score is worth interpreting.
    """
    from tacticalgraph.data.enrichment import load_enrichment
    from tacticalgraph.data.spadl_store import read_actions, read_games

    rng = np.random.default_rng(seed)
    usable = events[
        (events["minute"] >= window) & (events["minute"] <= 90.0 - window)
    ].reset_index(drop=True)

    rows = []
    for slug in corpora:
        paths = Paths.load(slug)
        actions = read_actions(paths)
        actions = actions[actions["season"] == POOL_SEASON]
        games = read_games(paths)
        games = games[games["season"] == POOL_SEASON]
        opponent = _opponent_lookup(games.assign(corpus=slug)).set_index(
            ["game_id", "team_id"]
        )["opponent_id"]
        lineups = load_enrichment(paths, "statsbomb_lineup_positions")
        lineups = lineups[lineups["minutes_played"] > 0].copy()
        lineups["started"] = lineups["started"].astype(bool)

        action_groups = {int(g): f for g, f in actions.groupby("game_id", sort=False)}
        lineup_groups = {int(g): f for g, f in lineups.groupby("game_id", sort=False)}
        subject = usable[usable["corpus"] == slug]

        for event in subject.itertuples(index=False):
            game = action_groups.get(event.game_id)
            squad = lineup_groups.get(event.game_id)
            if game is None or squad is None:
                continue
            try:
                other = int(opponent.loc[(event.game_id, event.team_id)])
            except KeyError:
                continue

            for label, minute in (
                ("effect", event.minute),
                ("placebo", _placebo_minute(subject, event, window, placebo_gap, rng)),
            ):
                if minute is None:
                    rows.append({"_skip": True})
                    continue
                low, mid, high = minute - window, minute, minute + window
                measured = {}
                for side, side_id in (("team", event.team_id), ("opponent", other)):
                    stay = _stayers(squad, side_id, low, high)
                    if len(stay) < MIN_STAYERS:
                        measured = {}
                        break
                    before = _window_style(game, side_id, low, mid, stay)
                    after = _window_style(game, side_id, mid, high, stay)
                    measured[side] = (before, after, len(stay))
                if not measured:
                    continue
                delta = _did(measured["team"], measured["opponent"])
                if delta is None:
                    continue
                rows.append({
                    "corpus": event.corpus,
                    "game_id": event.game_id,
                    "team_id": event.team_id,
                    "player_off": event.player_off,
                    "player_on": event.player_on,
                    "minute": event.minute,
                    "kind": label,
                    "effect": delta,
                    "n_stayers": measured["team"][2],
                })

    frame = pd.DataFrame([r for r in rows if not r.get("_skip")])
    real = frame[frame["kind"] == "effect"]
    placebo = frame[frame["kind"] == "placebo"]
    log.info(
        "substitution effects: %d real (mean %.4f), %d placebo (mean %.4f)",
        len(real), real["effect"].mean(), len(placebo), placebo["effect"].mean(),
    )
    return frame


def _placebo_minute(
    subject: pd.DataFrame, event, window: float, gap: float, rng: np.random.Generator
) -> float | None:
    """A minute in the same team-match with no substitution within `gap`."""
    same = subject[
        (subject["game_id"] == event.game_id) & (subject["team_id"] == event.team_id)
    ]["minute"].to_numpy()
    candidates = np.arange(window, 90.0 - window + 1e-9, 1.0)
    free = candidates[np.min(np.abs(candidates[:, None] - same[None, :]), axis=1) > gap]
    return float(rng.choice(free)) if len(free) else None


def _did(team: tuple, opponent: tuple) -> float | None:
    """Norm of the team's style change net of the opponent's, over the same two windows."""
    metrics = list(STYLE_METRICS)
    team_delta = np.array([team[1][m] - team[0][m] for m in metrics], dtype=float)
    opponent_delta = np.array([opponent[1][m] - opponent[0][m] for m in metrics], dtype=float)
    difference = team_delta - opponent_delta
    if not np.isfinite(difference).all():
        return None
    scale = np.array([STYLE_SCALE[m] for m in metrics], dtype=float)
    return float(np.linalg.norm(difference / scale))


#: Per-metric scale, so the norm is not dominated by whichever metric carries the largest
#: units -- `team_mean_x` is in metres and `team_density` is a fraction. Taken from the pooled
#: per-team-match spread over all 3,034 networks, fixed rather than fitted per window: a scale
#: refitted on the windows would absorb the very differences being measured.
#:
#: Keyed by name, not positional. A positional array would misalign silently the moment
#: STYLE_METRICS gained a member, and every effect would still look plausible.
STYLE_SCALE: dict[str, float] = {
    "team_density": 0.076,
    "team_centralization": 0.062,
    "team_efficiency": 1.126,
    "team_mean_pass_length": 1.265,
    "team_progressive_share": 0.060,
    "team_mean_x": 3.740,
}


# --------------------------------------------------------------------------------------
# Fix 2: bound the nulls rather than merely reporting them
# --------------------------------------------------------------------------------------


def minimum_detectable_rho(
    n: int, power: float = 0.80, alpha: float = 0.05, n_simulations: int = 4000, seed: int = 0
) -> float:
    """The smallest Spearman correlation this sample size would have caught.

    "We found nothing" and "we can rule out anything above rho = x" are different claims, and
    only the second is falsifiable. Without it a null is indistinguishable from an underpowered
    study, which is the most common way a negative result misleads.

    Simulated rather than taken from the Fisher-z approximation, because the arms are heavily
    skewed shares rather than normal deviates and Spearman is computed on ranks -- close enough
    that the analytic value is a good check, not close enough to quote.
    """
    from scipy.stats import spearmanr

    rng = np.random.default_rng(seed)
    lower, upper = 0.0, 0.9
    for _ in range(30):
        rho = 0.5 * (lower + upper)
        hits = 0
        for _ in range(n_simulations // 20):
            base = rng.normal(size=n)
            paired = rho * base + np.sqrt(max(1.0 - rho**2, 0.0)) * rng.normal(size=n)
            hits += spearmanr(base, paired)[1] < alpha
        if hits / (n_simulations // 20) < power:
            lower = rho
        else:
            upper = rho
    return round(0.5 * (lower + upper), 4)


# --------------------------------------------------------------------------------------
# Fix 3: phase-split networks
# --------------------------------------------------------------------------------------
#
# PRE-REGISTRATION, fixed before this ran.
#
# A full-match network gives a player one mean position and one passing profile, which averages
# away the thing a role is. A centre-back is central in build-up and peripheral in attack; a
# striker is the reverse. "Deep progression node" and "out-ball target" are phase-specific by
# nature, and one match-long average cannot express either.
#
# So: build three networks per team-match, split by the pitch third the action started in, and
# give each player a profile in each. Their role is then the *pattern across phases* rather than
# a single average.
#
# **Tested unsupervised, and that choice is forced by the diagnosis.** Coarse purity was 0.87
# supervised and 0.54 on the same features unsupervised, so supervision is what makes the
# vocabulary position-shaped. Keeping it here would test the representation through the very
# thing that broke the last one. Fix 3 therefore changes the representation only, and is scored
# against the *unsupervised full-match* baseline -- the like-for-like comparison.
#
# SUCCESS CRITERION, both halves required:
#   1. coarse purity materially below the unsupervised full-match baseline (0.5401 at k=4), and
#   2. reliability (chance-corrected agreement) no worse than that baseline's.
# Purity falling while reliability collapses is noise, not structure, and does not count.

PHASE_EDGES: tuple[float, float] = (35.0, 70.0)
PHASE_NAMES: tuple[str, ...] = ("defensive", "middle", "final")


def phase_of(x: pd.Series) -> pd.Series:
    """Which third of the pitch an action started in. Every team attacks +x."""
    return pd.cut(
        x, bins=[-np.inf, PHASE_EDGES[0], PHASE_EDGES[1], np.inf], labels=list(PHASE_NAMES)
    ).astype(str)


def phase_split_features(
    corpora: tuple[str, ...] = ROLE_POOL_CORPORA, min_actions: int = 5
) -> pd.DataFrame:
    """One row per player-match, with the node features computed inside each pitch third.

    `min_actions` guards the obvious failure: a centre-back with two touches in the final third
    has a "final-third profile" that is two data points. Below the bar the phase's columns are
    left at zero, which reads as "no evidence" -- the convention `role_relative_metrics` and
    `residualise_disruption` already use, and unlike a NaN it does not silently drop the player
    out of every downstream sort.
    """
    from tacticalgraph.data.recipient import PASS_LIKE_TYPES
    from tacticalgraph.data.spadl_store import read_actions
    from tacticalgraph.graphs.passing_network import GATE_FLAGGED_PASS_TYPES
    from tacticalgraph.models.role_gnn import DIRECTION_FEATURES, TOPOLOGY_FEATURES

    wanted = ("mean_x", "mean_y", *TOPOLOGY_FEATURES, *DIRECTION_FEATURES)
    keys = ["corpus", "game_id", "team_id", "season", "provider", "phase"]
    frames = []

    for slug in corpora:
        actions = read_actions(Paths.load(slug))
        actions = actions[
            (actions["season"] == POOL_SEASON)
            & (actions["provider"] == POOL_PROVIDER)
            & ~actions["type_name"].isin(GATE_FLAGGED_PASS_TYPES)
            & actions["player_id"].notna()
        ].assign(corpus=slug)
        actions["phase"] = phase_of(actions["start_x"])

        is_pass = actions["type_name"].isin(PASS_LIKE_TYPES)
        nodes = (
            actions.assign(
                _pass=is_pass, _done=is_pass & (actions["result_name"] == "success")
            )
            .groupby(keys + ["player_id"])
            .agg(
                mean_x=("start_x", "mean"), mean_y=("start_y", "mean"),
                spread_x=("start_x", "std"), spread_y=("start_y", "std"),
                touches=("action_id", "count"),
                passes_attempted=("_pass", "sum"), passes_completed=("_done", "sum"),
            )
            .reset_index()
        )
        nodes[["spread_x", "spread_y"]] = nodes[["spread_x", "spread_y"]].fillna(0.0)
        nodes = nodes[nodes["touches"] >= min_actions]

        passes = actions[
            is_pass
            & (actions["result_name"] == "success")
            & actions["recipient_confident"].fillna(False)
            & actions["recipient_id"].notna()
        ].copy()
        passes["_len"] = np.hypot(
            passes["end_x"] - passes["start_x"], passes["end_y"] - passes["start_y"]
        )
        passes["_dx"] = passes["end_x"] - passes["start_x"]
        edges = (
            passes.groupby(keys + ["player_id", "recipient_id"])
            .agg(weight=("action_id", "count"), mean_length=("_len", "mean"),
                 mean_dx=("_dx", "mean"))
            .reset_index()
            .rename(columns={"player_id": "source", "recipient_id": "target"})
        )
        edges = edges[edges["source"] != edges["target"]]
        edges["source"] = edges["source"].astype("int64")
        edges["target"] = edges["target"].astype("int64")

        # An edge may only reference players who survived the min_actions bar, on both ends.
        # Leaving them in would let a dropped node's passes inflate the team totals every
        # within-network share is divided by -- a quiet bias toward whoever remained.
        surviving = nodes[keys + ["player_id"]]
        edges = (
            edges.merge(
                surviving.rename(columns={"player_id": "source"}), on=keys + ["source"]
            ).merge(
                surviving.rename(columns={"player_id": "target"}), on=keys + ["target"]
            )
        )
        frames.append((nodes, edges))

    from tacticalgraph.models.role_gnn import engineer_node_features

    wide_frames = []
    for nodes, edges in frames:
        engineered = engineer_node_features(nodes, edges, group_keys=tuple(keys))
        wide = engineered.pivot_table(
            index=["corpus", "game_id", "team_id", "season", "provider", "player_id"],
            columns="phase", values=list(wanted), fill_value=0.0,
        )
        wide.columns = [f"{metric}__{phase}" for metric, phase in wide.columns]
        wide_frames.append(wide.reset_index())

    out = pd.concat(wide_frames, ignore_index=True).fillna(0.0)
    log.info(
        "phase-split features: %d player-matches x %d columns (%d phases)",
        len(out), len([c for c in out.columns if "__" in c]), len(PHASE_NAMES),
    )
    return out


# --------------------------------------------------------------------------------------
# Fix 4: a contrastive encoder, trained on player identity rather than on position
# --------------------------------------------------------------------------------------
#
# PRE-REGISTRATION, fixed before this ran.
#
# The diagnosis points here and not at the representation. Coarse purity is 0.87 when the
# encoder is supervised on GK/DEF/MID/FWD and 0.54 on the same features unsupervised, so the
# training signal is what makes the vocabulary position-shaped. Fix 3 changed the features and
# purity went *up*, which leaves the objective as the remaining candidate.
#
# The objective becomes the one property that did validate. Module 2's surviving positive result
# is that a player's embedding is stable across matches (half-season lift 0.823). Train for that
# directly -- same player in two different matches is a positive pair, everyone else in the
# batch is a negative -- instead of training for a position label and hoping role falls out.
#
# **The circularity, and how it is handled.** Training for stability means stability can no
# longer validate the result: it is now the loss. Purity against the supervised label is the
# test instead, and it is untouched by this objective -- no position label enters the loss at
# any point.
#
# Batches are built as N teams x 2 matches so positives exist by construction. Sampling matches
# at random would leave most batches with no repeated player and a loss computed on nothing.
#
# SUCCESS CRITERION: coarse purity materially below the 0.87 the supervised encoder gives, at
# reliability no worse than the unsupervised full-match baseline (0.3682 at k=4). Purity falling
# because the embedding has become noise does not count, which is what the reliability floor is
# for.

CONTRASTIVE_TEMPERATURE = 0.15
CONTRASTIVE_TEAMS_PER_BATCH = 24


def train_contrastive_encoder(
    features: pd.DataFrame,
    edges: pd.DataFrame,
    feature_set: str = "all",
    embedding_dim: int = 32,
    hidden_channels: int = 64,
    epochs: int = 30,
    lr: float = 3e-3,
    seed: int = 0,
    device: str = "cpu",
):
    """GraphSAGE trained so a player's embedding matches their own in another match.

    No label of any kind enters the loss -- not the coarse role, not position. The only signal
    is "these two nodes are the same footballer in a different game", which is available from
    the data itself.
    """
    import torch
    import torch.nn.functional as F
    from torch_geometric.nn import SAGEConv

    from tacticalgraph.models.role_gnn import FEATURE_SETS

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    names = list(FEATURE_SETS[feature_set])
    train = features[features["fold"] == "train"].copy()
    matrix = train[names].to_numpy(dtype=np.float32)
    mean, std = matrix.mean(axis=0), matrix.std(axis=0)
    std[std < 1e-6] = 1.0

    # One tensor per team-match, plus the player key each node belongs to.
    graphs: dict[tuple, dict] = {}
    edge_groups = {
        k: g for k, g in edges.groupby(["corpus", "game_id", "team_id"], sort=False)
    }
    for key, group in train.groupby(["corpus", "game_id", "team_id"], sort=False):
        group = group.reset_index(drop=True)
        index = {int(p): i for i, p in enumerate(group["player_id"])}
        pairs = []
        edge_group = edge_groups.get(key)
        if edge_group is not None:
            pairs = [
                (index[int(s)], index[int(t)])
                for s, t in zip(edge_group["source"], edge_group["target"])
                if int(s) in index and int(t) in index
            ]
        graphs[key] = {
            "x": torch.tensor((group[names].to_numpy(np.float32) - mean) / std),
            "edge_index": (
                torch.tensor(pairs, dtype=torch.long).t().contiguous()
                if pairs else torch.zeros((2, 0), dtype=torch.long)
            ),
            "players": (
                group["team_id"].astype(str) + ":" + group["player_id"].astype(str)
            ).to_numpy(),
        }

    by_team: dict[tuple, list] = {}
    for (corpus, game_id, team_id) in graphs:
        by_team.setdefault((corpus, team_id), []).append((corpus, game_id, team_id))
    eligible = [t for t, g in by_team.items() if len(g) >= 2]

    class Encoder(torch.nn.Module):
        def __init__(self, in_channels: int) -> None:
            super().__init__()
            self.conv1 = SAGEConv(in_channels, hidden_channels, aggr="mean")
            self.conv2 = SAGEConv(hidden_channels, embedding_dim, aggr="mean")

        def forward(self, x, edge_index):
            return F.normalize(self.conv2(F.relu(self.conv1(x, edge_index)), edge_index), dim=1)

    model = Encoder(len(names)).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    history: list[float] = []

    for epoch in range(epochs):
        model.train()
        rng.shuffle(eligible)
        total, batches = 0.0, 0
        for start in range(0, len(eligible), CONTRASTIVE_TEAMS_PER_BATCH):
            chosen = eligible[start : start + CONTRASTIVE_TEAMS_PER_BATCH]
            if len(chosen) < 2:
                continue
            embeddings, labels = [], []
            for team in chosen:
                for key in rng.choice(len(by_team[team]), size=2, replace=False):
                    graph = graphs[by_team[team][key]]
                    embeddings.append(model(graph["x"], graph["edge_index"]))
                    labels.append(graph["players"])
            matrix_all = torch.cat(embeddings, dim=0)
            keys_all = np.concatenate(labels)
            loss = _info_nce(matrix_all, keys_all)
            if loss is None:
                continue
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += float(loss)
            batches += 1
        history.append(total / max(batches, 1))
        if epoch % 10 == 0:
            log.info("contrastive epoch %2d  loss %.4f", epoch, history[-1])

    return model, {"loss": history, "scaler_mean": mean, "scaler_std": std, "names": names}


def _info_nce(embeddings, player_keys, temperature: float = CONTRASTIVE_TEMPERATURE):
    """NT-Xent over player identity: a node's positives are its own other appearances."""
    import torch

    unique, inverse = np.unique(player_keys, return_inverse=True)
    counts = np.bincount(inverse)
    if not (counts >= 2).any():
        return None

    labels = torch.tensor(inverse, dtype=torch.long)
    similarity = embeddings @ embeddings.t() / temperature
    similarity.fill_diagonal_(-1e9)

    positive = (labels[:, None] == labels[None, :])
    positive.fill_diagonal_(False)
    has_positive = positive.any(dim=1)
    if not bool(has_positive.any()):
        return None

    log_probability = similarity - torch.logsumexp(similarity, dim=1, keepdim=True)
    per_node = -(log_probability * positive).sum(dim=1) / positive.sum(dim=1).clamp(min=1)
    return per_node[has_positive].mean()
