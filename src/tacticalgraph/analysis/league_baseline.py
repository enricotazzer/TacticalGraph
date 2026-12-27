"""Module 0: what modern football looks like, measured across every complete competition-season.

The unit is the **team-match**: one row per team per game, so a competition's figure is a mean over
matches and an interval can be resampled over them. Aggregating actions straight to a competition
total would throw away the between-match variance that decides whether two leagues actually differ.

Three constraints shape what is measured here, and all three come from the data rather than taste:

* **Every metric is a direct count or distance, never a model output.** No xG, no xThreat. StatsBomb
  xG lives in the enrichment quarantine and has no Wyscout counterpart; a fitted xThreat surface
  would have to be fitted *somewhere*, and fitting it on one competition then scoring others makes
  the comparison partly a statement about the fitting corpus. Shot distance and box share answer the
  same question without that circularity.
* **Coordinates are per-team attacking direction.** `spadl.play_left_to_right` normalises so every
  team attacks +x -- verified on the Premier League corpus, where per-team mean shot x is 89.6-92.9
  and goal kicks sit at 5.6. PPDA depends on this: the pressing team's zone and the opponent's zone
  are mirror images, not the same x range.
* **`PROVIDER_COMPARABLE_TYPES` does not apply.** That 14-type intersection exists because Serie A
  spans two providers. Module 0 is single-provider throughout, so the full StatsBomb vocabulary is
  available and used -- but only *within* a comparison the annotation-drift gate has cleared.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from tacticalgraph.config import PITCH_LENGTH, PITCH_WIDTH, Paths
from tacticalgraph.data.spadl_store import read_actions, read_games

PASS_TYPES: frozenset[str] = frozenset(
    {"pass", "cross", "throw_in", "corner_crossed", "corner_short", "freekick_short", "goalkick"}
)
SHOT_TYPES: frozenset[str] = frozenset({"shot", "shot_freekick", "shot_penalty"})

# "Set-piece contribution" means attacking dead balls, and that is a *narrower* set than the one
# `possession.SET_PIECE_TYPES` uses to cut chains. Every dead ball ends the previous possession, so
# throw-ins and goal kicks belong there -- but counting them here put this metric at 64% of shots
# when the real figure is a third: throw-ins alone start 20.3% of shot-ending chains in the
# Premier League, and goal kicks another 6.1%. Two correct definitions of "set piece", for two
# different questions.
ATTACKING_SET_PIECE_TYPES: frozenset[str] = frozenset(
    {
        "corner_crossed",
        "corner_short",
        "freekick_crossed",
        "freekick_short",
        "shot_freekick",
        "shot_penalty",
    }
)

# The actions a pressing team takes to win the ball back. SPADL's vocabulary, so this is one code
# path for every provider -- StatsBomb's `pressure` event has no SPADL action type and is not needed.
DEFENSIVE_TYPES: frozenset[str] = frozenset({"tackle", "interception", "foul"})

# PPDA's zone: the pressing team's attacking 60% of the pitch, the standard definition. Because
# every team attacks +x, the *same physical area* is `start_x > 42` for the presser and
# `start_x < 63` for the team in possession.
PRESS_ZONE_FROM = 0.40 * PITCH_LENGTH
PRESS_ZONE_TO = PITCH_LENGTH - PRESS_ZONE_FROM

# A pass that advances the ball at least this far is "progressive". A round number, chosen once.
PROGRESSIVE_METRES = 10.0

# Penalty area: 16.5 m deep. Shots are measured from the goal centre.
BOX_FROM_X = PITCH_LENGTH - 16.5
GOAL_Y = PITCH_WIDTH / 2


def _normalised_entropy(counts: np.ndarray) -> float:
    """Shannon entropy of a pass distribution over (passer, receiver) pairs, scaled to [0, 1].

    1.0 is a team circulating evenly across every connection it actually used; 0.0 one funnelling
    every pass down a single link. Dividing by log(k) is what makes two teams comparable when they
    used different numbers of connections at all -- without it the metric mostly counts links.
    """
    # Drop unused connections before the log: `0 * log(0)` is 0 by convention but nan in numpy,
    # and one zero count would turn the whole team-match into a missing value.
    counts = counts[counts > 0]
    total = counts.sum()
    if total <= 0 or len(counts) < 2:
        return float("nan")
    p = counts / total
    return float(-(p * np.log(p)).sum() / np.log(len(counts)))


def module0_partition(paths: Paths) -> tuple[str, str]:
    """The single (season, provider) partition a corpus contributes to Module 0.

    Serie A carries two: StatsBomb 2015/16 and Wyscout 2017/18. Reading the whole corpus would
    average those into one "Serie A" row and reintroduce the exact season/provider confound the
    Premier League corpus was added to escape -- silently, because the result is a plausible
    number. Every Module 0 corpus contributes its first declared season, which is StatsBomb
    throughout.
    """
    season = paths.spec.seasons[0]
    return season.key, season.provider


def _without_shootouts(actions: pd.DataFrame) -> pd.DataFrame:
    """Drop period 5. Shootout kicks are stored as shots and are not part of the match played;
    leaving them in inflates shots, box share and set-piece share in knockout tournaments only.
    """
    return actions[actions["period_id"] != 5]


def per_team_match(paths: Paths) -> pd.DataFrame:
    """One row per team-match, with every Module 0 metric on it.

    Vectorised by group rather than looped per team-match: at ~3,200 matches a per-row scan of the
    action table for each of 6,400 team-matches is quadratic and takes hours.
    """
    season, provider = module0_partition(paths)
    actions = read_actions(paths, season=season, provider=provider)
    if actions.empty:
        raise AssertionError(f"{paths.spec.slug}: empty action store; run build_spadl first")
    actions = _without_shootouts(actions)
    games = read_games(paths, season=season)

    key = ["game_id", "team_id"]
    is_pass = actions["type_name"].isin(PASS_TYPES)
    is_shot = actions["type_name"].isin(SHOT_TYPES)
    is_defensive = actions["type_name"].isin(DEFENSIVE_TYPES)

    frame = pd.DataFrame(index=pd.MultiIndex.from_frame(actions[key].drop_duplicates()))

    # -- passing volume, length, directness
    passes = actions[is_pass].copy()
    passes["length"] = np.hypot(
        passes["end_x"] - passes["start_x"], passes["end_y"] - passes["start_y"]
    )
    passes["progressive"] = (passes["end_x"] - passes["start_x"]) >= PROGRESSIVE_METRES
    grouped = passes.groupby(key)
    frame["passes"] = grouped.size()
    frame["pass_length_mean"] = grouped["length"].mean()
    frame["progressive_pass_share"] = grouped["progressive"].mean()

    # -- shooting. Distance from the goal centre, not from the byline.
    shots = actions[is_shot].copy()
    shots["distance"] = np.hypot(PITCH_LENGTH - shots["start_x"], shots["start_y"] - GOAL_Y)
    shots["in_box"] = shots["start_x"] >= BOX_FROM_X
    grouped = shots.groupby(key)
    frame["shots"] = grouped.size().reindex(frame.index, fill_value=0)
    frame["shot_distance_mean"] = grouped["distance"].mean()
    frame["box_shot_share"] = grouped["in_box"].mean()

    # -- set-piece origin, from the possession chains already stored by build_spadl. Those were
    # segmented with the rule tuned against StatsBomb's own counter (adjusted Rand 0.907), so
    # recomputing them here would be both slower and a second, unvalidated definition.
    chain_start = (
        actions.sort_values(["game_id", "possession_id", "action_id"])
        .groupby(["game_id", "possession_id"])["type_name"]
        .first()
        .isin(ATTACKING_SET_PIECE_TYPES)
        .rename("set_piece_origin")
    )
    shot_chains = actions[is_shot].join(chain_start, on=["game_id", "possession_id"])
    frame["set_piece_shot_share"] = shot_chains.groupby(key)["set_piece_origin"].mean()

    # -- structure: entropy over (passer, receiver) pairs
    linked = passes.dropna(subset=["player_id", "recipient_id"])
    pair_counts = linked.groupby(key + ["player_id", "recipient_id"]).size()
    frame["pass_entropy"] = (
        pair_counts.groupby(key).apply(lambda s: _normalised_entropy(s.to_numpy(dtype=float)))
    )

    # -- shape: how spread out the players' average positions are
    positions = actions.dropna(subset=["player_id"]).groupby(key + ["player_id"])[
        ["start_x", "start_y"]
    ].mean()
    spread = positions.groupby(key).std()
    frame["positional_spread_x"] = spread["start_x"]
    frame["positional_spread_y"] = spread["start_y"]

    # -- PPDA. The pressing team's zone is start_x > 42 in its own frame; the same physical area
    # is start_x < 63 for the team in possession, because every team attacks +x.
    press = actions[is_defensive & (actions["start_x"] > PRESS_ZONE_FROM)].groupby(key).size()
    pressed = actions[is_pass & (actions["start_x"] < PRESS_ZONE_TO)].groupby(key).size()
    press = press.reindex(frame.index, fill_value=0)
    pressed = pressed.reindex(frame.index, fill_value=0)

    # The passes a team's press is applied to are the *opponent's*, so swap sides within each game.
    sides = pressed.rename("pressed").reset_index()
    opponent = sides.merge(sides, on="game_id", suffixes=("", "_opp"))
    opponent = opponent[opponent["team_id"] != opponent["team_id_opp"]]
    opponent_passes = opponent.set_index(key)["pressed_opp"].reindex(frame.index)
    frame["ppda"] = (opponent_passes / press.replace(0, np.nan)).astype(float)
    frame["press_actions"] = press

    frame = frame.reset_index()
    frame["corpus"] = paths.spec.slug
    frame["competition"] = paths.spec.label
    frame["gender"] = paths.spec.gender
    frame["format"] = paths.spec.competition_format
    frame["coverage"] = paths.spec.coverage
    frame["season"] = season
    frame["provider"] = provider
    frame["n_games_in_corpus"] = games["game_id"].nunique()
    return frame


METRICS: tuple[str, ...] = (
    "ppda",
    "passes",
    "pass_length_mean",
    "progressive_pass_share",
    "shots",
    "shot_distance_mean",
    "box_shot_share",
    "set_piece_shot_share",
    "pass_entropy",
    "positional_spread_x",
    "positional_spread_y",
)


# Which action types each metric is computed from, **by component**. Components matter because
# PPDA is a ratio: `interception` sits in its denominator, roughly a third of the ~90 defensive
# actions in a match, while its numerator is ~880 passes. Pooling the two made a flagged
# denominator look like 4.8% of the metric when the denominator itself is a third affected.
METRIC_DEPENDENCIES: dict[str, dict[str, frozenset[str]]] = {
    "ppda": {"opponent_passes": PASS_TYPES, "defensive_actions": DEFENSIVE_TYPES},
    "passes": {"passes": PASS_TYPES},
    "pass_length_mean": {"passes": PASS_TYPES},
    "progressive_pass_share": {"passes": PASS_TYPES},
    "pass_entropy": {"passes": PASS_TYPES},
    "shots": {"shots": SHOT_TYPES},
    "shot_distance_mean": {"shots": SHOT_TYPES},
    "box_shot_share": {"shots": SHOT_TYPES},
    "set_piece_shot_share": {"shots": SHOT_TYPES, "chain_origins": ATTACKING_SET_PIECE_TYPES},
    # Every action contributes a position, so these depend on the whole vocabulary. An empty
    # component means "all types", not "no types".
    "positional_spread_x": {"all_actions": frozenset()},
    "positional_spread_y": {"all_actions": frozenset()},
}


# The band a per-match action rate may move across an axis before the comparison is unsafe. This
# is the same 0.75-1.33 window `validate_harmonization.py` applies to the two Serie A providers,
# reused rather than reinvented: if a type varies by more than a third it is not comparable, and
# it makes no difference whether the cause is two providers or one provider changing over time.
COMPARABLE_BAND = 1.33


def action_rates(paths: Paths) -> pd.Series:
    """Per-match rate of every action type in one corpus's Module 0 partition."""
    season, provider = module0_partition(paths)
    actions = _without_shootouts(read_actions(paths, season=season, provider=provider))
    n_games = read_games(paths, season=season)["game_id"].nunique()
    if not n_games:
        raise AssertionError(f"{paths.spec.slug}: no games in the store; run build_spadl first")
    return actions.groupby("type_name").size() / n_games


def drift_table(slugs: tuple[str, ...]) -> pd.DataFrame:
    """Per-match action rates across an axis, with the comparability verdict per type.

    Keyed by corpus slug, not season: the cross-league axis compares four competitions that
    deliberately share 2015/16, and keying by season collapsed all four into one column.
    """
    rates = pd.DataFrame({s: action_rates(Paths.load(s)) for s in slugs}).fillna(0.0).sort_index()
    ordered = list(rates.columns)

    lo = rates.replace(0.0, np.nan).min(axis=1)
    hi = rates.max(axis=1)
    out = rates.round(2).copy()
    out["max_over_min"] = (hi / lo).round(2)

    # Only meaningful for an ordered panel. A cross-sectional axis of four leagues in the same
    # season has no ordering, so this column stays absent there.
    adjacent = [
        (rates[b].replace(0.0, np.nan) / rates[a].replace(0.0, np.nan)).abs()
        for a, b in zip(ordered, ordered[1:])
    ]
    if adjacent:
        jumps = pd.concat(adjacent, axis=1)
        jumps = jumps.map(lambda v: max(v, 1 / v) if v and v == v and v > 0 else np.nan)
        out["largest_adjacent_jump"] = jumps.max(axis=1).round(2)

    out["comparable"] = out["max_over_min"] <= COMPARABLE_BAND
    return out.sort_values("max_over_min", ascending=False)


def gate(slugs: tuple[str, ...]) -> dict:
    """Run the drift gate on one axis and classify every metric against it."""
    table = drift_table(slugs)
    flagged = set(table.index[~table["comparable"]])
    rate_columns = [c for c in table.columns
                    if c not in ("max_over_min", "largest_adjacent_jump", "comparable")]
    return {
        "members": list(slugs),
        "comparable_band": COMPARABLE_BAND,
        "flagged_types": sorted(flagged),
        "comparable_types": sorted(table.index[table["comparable"]]),
        "metric_verdicts": metric_verdicts(flagged),
        "metric_materiality": metric_materiality(table[rate_columns], flagged),
        "rates": json.loads(table.reset_index().to_json(orient="records")),
    }


def metric_verdicts(flagged_types: set[str]) -> dict[str, dict]:
    """Classify each metric against a drift gate's flagged action types.

    Two tiers, and the distinction is the pre-registered rule rather than a judgement made after
    seeing which types flagged:

      comparable   no flagged type feeds any component of this metric
      flagged      at least one does. The number is still reported -- hiding it would be its own
                   distortion -- but it is not drawn as a trend and not used to rank competitions.
    """
    out = {}
    for metric, components in METRIC_DEPENDENCIES.items():
        hits: dict[str, list[str]] = {}
        for name, types in components.items():
            matched = sorted(flagged_types) if not types else sorted(types & set(flagged_types))
            if matched:
                hits[name] = matched
        out[metric] = {
            "flagged_by_component": hits,
            "depends_on_all_types": any(not v for v in components.values()),
            "verdict": "flagged" if hits else "comparable",
        }
    return out


def metric_materiality(rates: pd.DataFrame, flagged_types: set[str]) -> dict[str, float]:
    """What share of each metric's constituent actions comes from a flagged type.

    Reported **beside** the binary verdict, never instead of it. The rule was pre-registered as
    all-or-nothing and stays that way; swapping to a materiality threshold after seeing which
    types flagged would be the post-hoc move the pre-registration exists to prevent.

    It is worth reporting because the binary verdict cannot distinguish a metric that is ruined
    from one that is barely touched. `freekick_short` flags `passes` on every axis, and it is
    about 1% of them; `interception` flags `ppda`, and it is a large share of the defensive
    actions in its denominator. Those are not the same situation.

    Reported as the **worst affected component**, not a pooled average: a ratio whose denominator
    is a third flagged is a third compromised, however large its numerator happens to be.

    `rates` is the per-type, per-corpus table the drift gate produces: index of action types,
    one column per corpus.
    """
    mean_rate = rates.mean(axis=1)
    out = {}
    for metric, components in METRIC_DEPENDENCIES.items():
        worst = 0.0
        for types in components.values():
            universe = mean_rate if not types else mean_rate.reindex(sorted(types)).dropna()
            total = float(universe.sum())
            if not total:
                continue
            hit = float(universe.reindex(sorted(set(universe.index) & flagged_types)).sum())
            worst = max(worst, hit / total)
        out[metric] = round(worst, 4)
    return out


def bootstrap_by_match(
    frame: pd.DataFrame, metric: str, n_boot: int = 400, seed: int = 0
) -> tuple[float, float, float]:
    """Mean of a per-team-match metric, with a 95% interval resampled over **matches**.

    The two rows of a match share a pitch, a referee and an opponent, so resampling rows would
    treat them as independent and narrow every interval. Same discipline as
    `eval.outcome_metrics.bootstrap_by_match`, applied to a descriptive statistic rather than a
    model score.
    """
    values = frame[[metric, "game_id"]].dropna()
    if values.empty:
        return float("nan"), float("nan"), float("nan")
    games = values["game_id"].to_numpy()
    metric_values = values[metric].to_numpy(dtype=float)
    unique = np.unique(games)
    rows_by_game = {game: np.flatnonzero(games == game) for game in unique}

    rng = np.random.default_rng(seed)
    samples = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        drawn = rng.choice(unique, size=len(unique), replace=True)
        rows = np.concatenate([rows_by_game[g] for g in drawn])
        samples[i] = metric_values[rows].mean()
    low, high = np.percentile(samples, [2.5, 97.5])
    return float(metric_values.mean()), float(low), float(high)


def summarise(frame: pd.DataFrame, n_boot: int = 400, seed: int = 0) -> pd.DataFrame:
    """Per-corpus mean and interval for every metric."""
    out = []
    for corpus, part in frame.groupby("corpus", sort=False):
        spec = part.iloc[0]
        for metric in METRICS:
            point, low, high = bootstrap_by_match(part, metric, n_boot=n_boot, seed=seed)
            out.append({
                "corpus": corpus,
                "competition": spec["competition"],
                "season": spec["season"],
                "gender": spec["gender"],
                "format": spec["format"],
                "coverage": spec["coverage"],
                "metric": metric,
                "mean": point,
                "ci_low": low,
                "ci_high": high,
                "n_team_matches": int(part[metric].notna().sum()),
            })
    return pd.DataFrame(out)


def separable(summary: pd.DataFrame, metric: str, a: str, b: str) -> bool:
    """Do two corpora's intervals for one metric fail to overlap?

    Reported beside every pairwise claim. Non-overlapping intervals are a conservative test --
    they imply significance but are not implied by it -- which is the right direction for a
    descriptive comparison nobody pre-registered a hypothesis for.
    """
    rows = summary[summary["metric"] == metric].set_index("corpus")
    if a not in rows.index or b not in rows.index:
        return False
    left, right = rows.loc[a], rows.loc[b]
    return bool(left["ci_high"] < right["ci_low"] or right["ci_high"] < left["ci_low"])
