"""Pass features from 360 freeze frames: what an event stream cannot see.

Module 5's question is what makes a pass succeed, and the honest version of it needs the thing
only 360 supplies -- where everyone else was standing. An event stream gives the ball's start and
end and nothing about the eleven opponents between them, so an event-only model can learn that
long passes fail more often and essentially nothing else.

Two products, because Module 5 has two layers with very different evidential status:

* `pass_completion_features` -- one row per pass, with a **real observed label**: did it complete?
  This is the layer that can be scored against baselines the way every other module in this
  project is, and it is why the 360 ablation is the module's headline rather than a footnote.
* `pass_candidates` -- one row per (pass, visible team-mate), the action space for the
  exploratory policy layer. Deliberately separate, because its label is *not* observed: which
  team-mate a player "should" have picked is unknowable, and only the option actually taken has
  an outcome.

**The completion layer sidesteps the coverage problem that the policy layer cannot.**
`scripts/measure_360_coverage.py` established that only 53% of played passes end within 5 m of a
visible team-mate, because the frame is taken at ball release and the receiver moves during
flight. That bounds any action-space formulation. It does not touch the completion model, which
asks "will a pass to *this location* succeed" and never needs to identify the recipient at all --
so it uses every pass, including the incomplete ones that have no recipient by definition.

**But "this location" is not known before the pass when it fails.** For a failed pass the recorded
end point is where the ball was stopped, often on an opponent, so every feature computed there
contains part of the outcome. `FEATURE_SETS` (end-point features) therefore gives an upper bound on
what can be predicted, and `PRE_PASS_FEATURE_SETS` (nothing read from the end point) a lower one.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from tacticalgraph.config import PITCH_LENGTH, PITCH_WIDTH
from tacticalgraph.data.recipient import PASS_LIKE_TYPES

log = logging.getLogger(__name__)

# Half-width of the corridor a pass is considered to travel down. 2 m each side is roughly a
# player's reach plus a stride: close enough to the line to contest the ball, rather than merely
# being somewhere between the two players.
LANE_HALF_WIDTH_M: float = 2.0

# "Under pressure" radius around the passer. 5 m is the distance an opponent can close during the
# time it takes to receive and release, and matches StatsBomb's own pressure event convention.
PRESSURE_RADIUS_M: float = 5.0

# Features an event stream alone can produce. The control arm of the ablation.
EVENT_FEATURES: tuple[str, ...] = (
    "pass_length",
    "pass_dx",
    "pass_dy",
    "pass_angle",
    "start_x",
    "start_y",
    "end_x",
    "end_y",
    "start_dist_to_goal",
    "end_dist_to_goal",
    "is_forward",
)

# Features that require knowing where the other twenty players were.
FRAME_FEATURES: tuple[str, ...] = (
    "opponents_in_lane",
    "teammates_in_lane",
    "passer_pressure",
    "target_pressure",
    "nearest_opponent_to_passer",
    "nearest_opponent_to_target",
    "opponents_behind_target",
    "n_visible_opponents",
    "n_visible_teammates",
)

FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "event_only": EVENT_FEATURES,
    "event+360": EVENT_FEATURES + FRAME_FEATURES,
    "frame_only": FRAME_FEATURES,
}

# The same comparison using only what exists before the ball is struck. A lower bound: it also
# throws away the intended target, which the passer knows and the data does not record for a
# failed pass.
PRE_PASS_EVENT_FEATURES: tuple[str, ...] = ("start_x", "start_y", "start_dist_to_goal")
PRE_PASS_FRAME_FEATURES: tuple[str, ...] = (
    "passer_pressure",
    "nearest_opponent_to_passer",
    "n_visible_opponents",
    "n_visible_teammates",
)

PRE_PASS_FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "pre_pass_event": PRE_PASS_EVENT_FEATURES,
    "pre_pass_event+360": PRE_PASS_EVENT_FEATURES + PRE_PASS_FRAME_FEATURES,
    # Sensitivity only. Direction is largely chosen before the outcome, but an interception also
    # bends the recorded angle somewhat, so these two are not strictly pre-pass.
    "pre_pass+angle_event": PRE_PASS_EVENT_FEATURES + ("pass_angle",),
    "pre_pass+angle_event+360": (
        PRE_PASS_EVENT_FEATURES + ("pass_angle",) + PRE_PASS_FRAME_FEATURES
    ),
}

GOAL = np.array([PITCH_LENGTH, PITCH_WIDTH / 2.0])


def _distance_to_segment(
    points: np.ndarray, start: np.ndarray, end: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Perpendicular distance from each point to the segment, and its position along it.

    Returns `(distance, t)` where `t` is the projection clamped to [0, 1]. The clamp is what makes
    "in the lane" mean *between* the two players: an opponent standing behind the passer projects
    to t=0 and is measured from the passer, not from an imaginary extension of the pass line.
    """
    span = end - start
    length_squared = float(span @ span)
    if length_squared <= 1e-9:
        return np.hypot(points[:, 0] - start[0], points[:, 1] - start[1]), np.zeros(len(points))
    t = np.clip((points - start) @ span / length_squared, 0.0, 1.0)
    closest = start + t[:, None] * span
    return np.hypot(points[:, 0] - closest[:, 0], points[:, 1] - closest[:, 1]), t


def _frame_features_for_pass(
    mates: np.ndarray,
    opponents: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
) -> dict[str, float]:
    """The nine 360 features for one pass."""
    out: dict[str, float] = {
        "n_visible_teammates": float(len(mates)),
        "n_visible_opponents": float(len(opponents)),
    }

    if len(opponents):
        lane_distance, along = _distance_to_segment(opponents, start, end)
        # Only bodies strictly between the two players block the ball; the t bounds exclude
        # someone standing behind the passer or beyond the target.
        out["opponents_in_lane"] = float(
            np.sum((lane_distance <= LANE_HALF_WIDTH_M) & (along > 0.0) & (along < 1.0))
        )
        to_passer = np.hypot(opponents[:, 0] - start[0], opponents[:, 1] - start[1])
        to_target = np.hypot(opponents[:, 0] - end[0], opponents[:, 1] - end[1])
        out["passer_pressure"] = float(np.sum(to_passer <= PRESSURE_RADIUS_M))
        out["target_pressure"] = float(np.sum(to_target <= PRESSURE_RADIUS_M))
        out["nearest_opponent_to_passer"] = float(to_passer.min())
        out["nearest_opponent_to_target"] = float(to_target.min())
        # Opponents already goal-side of the target are beaten by the pass, which is the thing a
        # line-breaking ball is worth something for.
        out["opponents_behind_target"] = float(np.sum(opponents[:, 0] > end[0]))
    else:
        # No visible opponent is not the same as no opponent, but it is what the frame says, and
        # inventing a plausible number would be worse. Distances get the pitch diagonal, which is
        # the largest honest value rather than a sentinel that reads as "very close".
        diagonal = float(np.hypot(PITCH_LENGTH, PITCH_WIDTH))
        out.update(
            opponents_in_lane=0.0,
            passer_pressure=0.0,
            target_pressure=0.0,
            nearest_opponent_to_passer=diagonal,
            nearest_opponent_to_target=diagonal,
            opponents_behind_target=0.0,
        )

    if len(mates):
        mate_lane, mate_along = _distance_to_segment(mates, start, end)
        out["teammates_in_lane"] = float(
            np.sum((mate_lane <= LANE_HALF_WIDTH_M) & (mate_along > 0.0) & (mate_along < 1.0))
        )
    else:
        out["teammates_in_lane"] = 0.0
    return out


def _event_features(passes: pd.DataFrame) -> pd.DataFrame:
    """Geometry available from the event stream alone, vectorised."""
    dx = passes["end_x"].to_numpy() - passes["start_x"].to_numpy()
    dy = passes["end_y"].to_numpy() - passes["start_y"].to_numpy()
    out = pd.DataFrame(index=passes.index)
    out["pass_dx"] = dx
    out["pass_dy"] = dy
    out["pass_length"] = np.hypot(dx, dy)
    out["pass_angle"] = np.arctan2(dy, dx)
    out["start_x"] = passes["start_x"].to_numpy()
    out["start_y"] = passes["start_y"].to_numpy()
    out["end_x"] = passes["end_x"].to_numpy()
    out["end_y"] = passes["end_y"].to_numpy()
    out["start_dist_to_goal"] = np.hypot(
        GOAL[0] - passes["start_x"].to_numpy(), GOAL[1] - passes["start_y"].to_numpy()
    )
    out["end_dist_to_goal"] = np.hypot(
        GOAL[0] - passes["end_x"].to_numpy(), GOAL[1] - passes["end_y"].to_numpy()
    )
    out["is_forward"] = (dx > 0).astype(float)
    return out


def pass_completion_features(actions: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
    """One row per pass, with the observed completion label.

    **Incomplete passes are included, and that is the point.** A completion model trained only on
    successful passes has no negative class. SPADL records an end location for a failed pass --
    where the ball actually went — so the geometry is defined for both outcomes without needing a
    recipient, which is what lets this layer avoid the recipient-identification problem entirely.

    Returns the feature columns plus `completed`, the split keys, and `original_event_id`.
    """
    passes = actions[
        actions["type_name"].isin(PASS_LIKE_TYPES)
        & actions["original_event_id"].notna()
        & actions["player_id"].notna()
        & actions["start_x"].notna()
        & actions["end_x"].notna()
    ].copy()

    with_frame = set(frames["original_event_id"])
    passes = passes[passes["original_event_id"].isin(with_frame)].reset_index(drop=True)
    if passes.empty:
        return pd.DataFrame(
            columns=[
                "game_id",
                "original_event_id",
                "team_id",
                "player_id",
                *FEATURE_SETS["event+360"],
                "completed",
            ]
        )

    mates_by_event = {
        key: group[["x", "y"]].to_numpy()
        for key, group in frames[frames["teammate"] & ~frames["actor"]].groupby(
            "original_event_id"
        )
    }
    opponents_by_event = {
        key: group[["x", "y"]].to_numpy()
        for key, group in frames[~frames["teammate"]].groupby("original_event_id")
    }

    empty = np.zeros((0, 2))
    rows = [
        _frame_features_for_pass(
            mates_by_event.get(event_id, empty),
            opponents_by_event.get(event_id, empty),
            np.array([sx, sy]),
            np.array([ex, ey]),
        )
        for event_id, sx, sy, ex, ey in zip(
            passes["original_event_id"],
            passes["start_x"],
            passes["start_y"],
            passes["end_x"],
            passes["end_y"],
        )
    ]

    features = pd.concat(
        [_event_features(passes), pd.DataFrame(rows, index=passes.index)], axis=1
    )
    features["completed"] = (passes["result_name"] == "success").astype(int).to_numpy()
    for key in ("game_id", "original_event_id", "team_id", "player_id", "period_id"):
        if key in passes.columns:
            features[key] = passes[key].to_numpy()

    log.info(
        "pass completion set: %d passes over %d matches | completion rate %.3f",
        len(features),
        features["game_id"].nunique(),
        features["completed"].mean(),
    )
    return features


def sample_decision_ids(
    frame: pd.DataFrame,
    fold_column: str,
    fold: str = "test",
    n: int = 150,
) -> pd.DataFrame:
    """A deterministic, evenly-spread sample of decisions, for the app's decision inspector.

    Two properties matter and neither is free:

    * **Deterministic without a seed.** The extraction step and the training step each write half
      of the inspector's data and never talk to each other, so they must land on the same
      decisions from the same rule. Sorting the fold's decision ids and taking `n` evenly spaced
      indices does that; an RNG would need a shared seed *and* a shared draw order.
    * **Spread across matches.** Taking the first `n` ids would return one or two games, and an
      inspector that only ever shows Qatar v Ecuador is a screenshot, not a tool.

    Returns the `(game_id, original_event_id)` pairs, so callers join rather than re-derive.
    """
    keys = ["game_id", "original_event_id"]
    decisions = (
        frame.loc[frame[fold_column] == fold, keys]
        .drop_duplicates()
        .sort_values(keys)
        .reset_index(drop=True)
    )
    if decisions.empty:
        return decisions
    if len(decisions) <= n:
        return decisions
    picked = np.linspace(0, len(decisions) - 1, num=n).round().astype(int)
    return decisions.iloc[np.unique(picked)].reset_index(drop=True)


def pass_candidates(
    actions: pd.DataFrame,
    frames: pd.DataFrame,
    radius: float = 20.0,
    match_tolerance: float = 5.0,
) -> pd.DataFrame:
    """One row per (pass, visible team-mate within `radius`) -- the exploratory policy's actions.

    `chosen` marks the candidate nearest the pass's end point, within `match_tolerance`. It is a
    *label of convenience*, not an observation: the frame is captured at ball release and the
    receiver moves during flight, so it is right for short passes and wrong for balls into space.
    `measure_360_coverage.py` puts the rate at 53% overall and 84% under 10 m. Any evaluation
    built on this column inherits that, which is why the completion layer above is kept separate.
    """
    passes = actions[
        actions["type_name"].isin(PASS_LIKE_TYPES)
        & (actions["result_name"] == "success")
        & actions["original_event_id"].notna()
        & actions["player_id"].notna()
    ]
    mates_by_event = {
        key: group[["x", "y"]].to_numpy()
        for key, group in frames[frames["teammate"] & ~frames["actor"]].groupby(
            "original_event_id"
        )
    }
    opponents_by_event = {
        key: group[["x", "y"]].to_numpy()
        for key, group in frames[~frames["teammate"]].groupby("original_event_id")
    }

    out = []
    empty = np.zeros((0, 2))
    for event_id, game_id, team_id, sx, sy, ex, ey in zip(
        passes["original_event_id"],
        passes["game_id"],
        passes["team_id"],
        passes["start_x"],
        passes["start_y"],
        passes["end_x"],
        passes["end_y"],
    ):
        mates = mates_by_event.get(event_id, empty)
        if not len(mates):
            continue
        start = np.array([sx, sy])
        near = mates[np.hypot(mates[:, 0] - sx, mates[:, 1] - sy) <= radius]
        if not len(near):
            continue
        opponents = opponents_by_event.get(event_id, empty)
        to_end = np.hypot(near[:, 0] - ex, near[:, 1] - ey)
        chosen = int(np.argmin(to_end)) if to_end.min() <= match_tolerance else -1

        for index, (cx, cy) in enumerate(near):
            # All visible mates, as in training: `near` only bounds who counts as a candidate.
            row = _frame_features_for_pass(mates, opponents, start, np.array([cx, cy]))
            row.update(
                game_id=game_id,
                original_event_id=event_id,
                team_id=team_id,
                candidate_index=index,
                start_x=sx,
                start_y=sy,
                end_x=cx,
                end_y=cy,
                pass_dx=cx - sx,
                pass_dy=cy - sy,
                pass_length=float(np.hypot(cx - sx, cy - sy)),
                pass_angle=float(np.arctan2(cy - sy, cx - sx)),
                start_dist_to_goal=float(np.hypot(GOAL[0] - sx, GOAL[1] - sy)),
                end_dist_to_goal=float(np.hypot(GOAL[0] - cx, GOAL[1] - cy)),
                is_forward=float(cx > sx),
                chosen=int(index == chosen),
                chosen_known=int(chosen >= 0),
            )
            out.append(row)

    if not out:
        return pd.DataFrame(columns=["game_id", "original_event_id", "candidate_index", "chosen"])
    table = pd.DataFrame(out)
    log.info(
        "pass candidates: %d options over %d decisions | %.1f%% have an identifiable choice",
        len(table),
        table["original_event_id"].nunique(),
        100.0 * table.groupby("original_event_id")["chosen_known"].first().mean(),
    )
    return table
