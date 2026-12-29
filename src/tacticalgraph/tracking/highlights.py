"""Highlights: the actions around the shots, goals and dangerous set pieces of a match.

Stretches of play, the last known possession and "usable for `distances`" are the definitions
of `quality`. A possession of a team goes on through opposing possessions shorter than
`SHORT_LOSS_S` between two of its own, inside one stretch of play.

* A **shot** or a goal starts when the team won the ball, between `SHOT_MIN_BEFORE_S` and
  `SHOT_MAX_BEFORE_S` before it, and ends `SHOT_AFTER_S` after it. Without the possession of
  the team at that instant, or with the ball out of play, it starts `SHOT_UNHELD_BEFORE_S`
  before it.
* A **set piece** starts `SET_PIECE_BEFORE_S` before the kick and ends `SET_PIECE_TAIL_S`
  after the possession, between `SET_PIECE_MIN_AFTER_S` and `SET_PIECE_MAX_AFTER_S` after it.
* A free kick counts if it is taken within `DANGER_DISTANCE_M` of the goal, or if the same
  team shoots within `DANGER_SHOT_S`.
* A set piece taken less than `LATE_SET_PIECE_S` before the last frame of the period is left
  out, unless the same team shoots or scores from that instant on.
* Overlapping actions of one team become one, up to `MAX_MERGED_S`.

Times are in seconds from the start of the period, and no action leaves its period.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tacticalgraph.tracking.events import KINDS
from tacticalgraph.tracking.quality import _frame_table
from tacticalgraph.tracking.schema import TEAMS, TrackingData

SHORT_LOSS_S = 3
SHOT_MIN_BEFORE_S = 5
SHOT_MAX_BEFORE_S = 20
SHOT_UNHELD_BEFORE_S = 10
SHOT_AFTER_S = 5
SET_PIECE_BEFORE_S = 2
SET_PIECE_TAIL_S = 2
SET_PIECE_MIN_AFTER_S = 8
SET_PIECE_MAX_AFTER_S = 20
DANGER_DISTANCE_M = 35
DANGER_SHOT_S = 10
LATE_SET_PIECE_S = 3
MAX_MERGED_S = 40

_SHOTS = ("goal", "shot")
_SET_PIECES = ("penalty", "corner", "free_kick")
_COLUMNS = (
    "period",
    "start_s",
    "event_s",
    "end_s",
    "team",
    "kind",
    "kinds",
    "approximate",
    "xg",
    "usable_share",
)


def _held(frames: pd.DataFrame, team: str, rate: float) -> np.ndarray:
    """Whether `team` has the ball in each frame, short opposing possessions filled in."""
    held = (frames["possession"] == team).to_numpy(dtype=bool).copy()
    for _, stretch in frames[frames["in_play"]].groupby("stretch"):
        rows = stretch.index.to_numpy()
        owned = rows[held[rows]]
        for before, after in zip(owned[:-1], owned[1:]):
            lost = frames["tick"].iat[after] - frames["tick"].iat[before] - 1
            if after > before + 1 and lost < SHORT_LOSS_S * rate:
                held[before:after] = True
    return held


def _runs(frames: pd.DataFrame, held: np.ndarray) -> list[tuple[int, int]]:
    """First tick and end tick (excluded) of each possession of a team in one period."""
    ticks = frames["tick"].to_numpy()[held]
    stretch = frames["stretch"].to_numpy()[held]
    rows = np.flatnonzero(held)
    if not len(rows):
        return []
    new = (np.diff(rows) != 1) | (np.diff(stretch) != 0)
    first = np.flatnonzero(np.concatenate([[True], new]))
    last = np.concatenate([first[1:] - 1, [len(rows) - 1]])
    return [(int(ticks[a]), int(ticks[b]) + 1) for a, b in zip(first, last)]


def _span(kind: str, tick: int, runs: list[tuple[int, int]], rate: float) -> tuple[int, int]:
    """Start and end tick of the action of one event."""

    def ticks(seconds: float) -> int:
        return round(seconds * rate)

    if kind in _SHOTS:
        won = next((a for a, b in runs if a <= tick < b), None)
        if won is None:
            # no run of the team here: the ball is not its own, or is out of play
            start = tick - ticks(SHOT_UNHELD_BEFORE_S)
        else:
            start = max(
                min(won, tick - ticks(SHOT_MIN_BEFORE_S)), tick - ticks(SHOT_MAX_BEFORE_S)
            )
        return start, tick + ticks(SHOT_AFTER_S)

    earliest, latest = tick + ticks(SET_PIECE_MIN_AFTER_S), tick + ticks(SET_PIECE_MAX_AFTER_S)
    # The possession at the kick, or the first one that begins soon after it.
    lost = next((b for a, b in runs if b > tick and a <= earliest), None)
    end = earliest if lost is None else min(max(lost + ticks(SET_PIECE_TAIL_S), earliest), latest)
    return tick - ticks(SET_PIECE_BEFORE_S), end


def _dangerous(events: pd.DataFrame, rate: float) -> pd.Series:
    """Every event but the free kicks far from goal that lead to no shot."""
    keep = events["kind"] != "free_kick"
    keep |= events["goal_distance"] <= DANGER_DISTANCE_M  # False for an unknown point
    shots = events[events["kind"].isin(_SHOTS)]
    for i, kick in events[~keep].iterrows():
        keep[i] = (
            (shots["team"] == kick["team"])
            & (shots["period"] == kick["period"])
            & shots["frame"].between(kick["frame"], kick["frame"] + round(DANGER_SHOT_S * rate))
        ).any()
    return keep


def _merge(spans: list[dict], rate: float) -> list[list[dict]]:
    """Group the events of one team and period, in time order, into actions."""
    groups: list[list[dict]] = []
    start = end = 0
    for item in spans:
        first, last = min(start, item["start"]), max(end, item["end"])
        overlap = item["start"] < end and item["end"] > start
        if groups and overlap and last - first <= round(MAX_MERGED_S * rate):
            groups[-1].append(item)
            start, end = first, last
        else:
            groups.append([item])
            start, end = item["start"], item["end"]
    return groups


def highlights(data: TrackingData, events: pd.DataFrame) -> pd.DataFrame:
    """The actions of the match, by period and then by the time of their main event.

    `events` is the table of `read_events`. `kind` is the most important of the events of an
    action and `kinds` lists them all in time order; `event_s` and `approximate` belong to the
    first event of that kind, `xg` is the highest. `usable_share` is the share of the in-play
    frames of the action that are usable for `distances`, nan without any.
    """
    rate = data.frame_rate
    table = _frame_table(data)
    events = events.reset_index(drop=True)
    events = events[_dangerous(events, rate)]
    # At the same instant the set piece comes before the shot it produces.
    events = events.assign(order=(~events["kind"].isin(_SET_PIECES)).astype(int))
    events = events.sort_values(["period", "frame", "order"], kind="stable")

    actions = []
    for period, of_period in events.groupby("period"):
        frames = table[table["period"] == period].reset_index(drop=True)
        numbers, ticks = frames["frame"].to_numpy(), frames["tick"].to_numpy()
        for team in TEAMS:
            of_team = of_period[of_period["team"] == team]
            if of_team.empty:
                continue
            runs = _runs(frames, _held(frames, team, rate))
            shots = of_team.loc[of_team["kind"].isin(_SHOTS), "frame"]
            spans = []
            for event in of_team.to_dict("records"):
                tick = int(ticks[np.searchsorted(numbers, event["frame"])])
                late = ticks[-1] - tick < round(LATE_SET_PIECE_S * rate)
                if event["kind"] in _SET_PIECES and late and not (shots >= event["frame"]).any():
                    continue
                start, end = _span(event["kind"], tick, runs, rate)
                event["tick"] = tick
                event["start"] = max(start, int(ticks[0]))
                event["end"] = min(end, int(ticks[-1]))
                spans.append(event)

            for group in _merge(spans, rate):
                main = min(group, key=lambda e: KINDS.index(e["kind"]))
                start, end = min(e["start"] for e in group), max(e["end"] for e in group)
                during = (ticks >= start) & (ticks <= end) & frames["in_play"].to_numpy()
                xg = [e["xg"] for e in group if not np.isnan(e["xg"])]
                actions.append(
                    (
                        period,
                        start / rate,
                        main["tick"] / rate,
                        end / rate,
                        team,
                        main["kind"],
                        [e["kind"] for e in group],
                        main["approximate"],
                        max(xg) if xg else np.nan,
                        float(frames["distances"][during].mean()) if during.any() else np.nan,
                    )
                )

    found = pd.DataFrame(actions, columns=list(_COLUMNS))
    return found.sort_values(["period", "event_s"], kind="stable", ignore_index=True)
