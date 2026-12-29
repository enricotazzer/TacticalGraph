"""Shots, goals and set pieces of a match, in the frame numbers of the tracking.

* **IDSSE** (DFL event XML): a shot is at its `CalculatedFrame`, otherwise at the manual
  `EventTime` (approximate). A corner, a free kick and a penalty are at the restart of play
  closest to `EventTime`; so is a shot inside a penalty or a free kick without a
  `CalculatedFrame`.
* **SkillCorner**: a shot is at the end of the player possession that ends with it. Goals come
  from the interruption after a possession and from the phases that lead to a goal. Set
  pieces are rebuilt from the interruptions: they are at the start of the phase that restarts
  play, and some may be missing.

`events` has one row per event, in time order. `goal_distance` is set for free kicks only, in
metres from the centre of the goal under attack, nan when the point is not known. An event is
`approximate` when its instant is a fallback.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from lxml import etree

from tacticalgraph.config import clean_glob
from tacticalgraph.tracking.schema import TEAMS, TrackingData

KINDS = ("goal", "penalty", "shot", "corner", "free_kick")  # most to least important

RESTART_WINDOW_S = 5  # IDSSE: how far a restart of play may be from EventTime
SAME_STOPPAGE_S = 10  # SkillCorner: equal stoppages (or goals) closer than this are one

_DTYPES = {
    "kind": "object",
    "team": "object",
    "period": "int8",
    "frame": "int32",
    "approximate": "bool",
    "xg": "float64",
    "goal_distance": "float64",
}

_IDSSE_SIDES = {"home": "home", "guest": "away"}
_IDSSE_SET_PIECES = {"CornerKick": "corner", "FreeKick": "free_kick", "Penalty": "penalty"}


@dataclass(frozen=True)
class MatchEvents:
    events: pd.DataFrame  # kind, team, period, frame, approximate, xg, goal_distance
    score: tuple[int, int]  # official result, home and away


class _Frames:
    """The frames of each period, to place a frame number on the tracking."""

    def __init__(self, data: TrackingData):
        self.numbers = {
            int(period): np.sort(rows["frame"].to_numpy())
            for period, rows in data.frames.groupby("period")
        }

    def nearest(self, frame: float) -> tuple[int, int, bool]:
        """Period and frame of the tracking closest to `frame`, and whether it had to move."""
        candidates = []
        for period, numbers in self.numbers.items():
            at = int(np.argmin(np.abs(numbers - frame)))
            candidates.append((abs(numbers[at] - frame), period, int(numbers[at])))
        distance, period, found = min(candidates)
        return period, found, bool(distance >= 1)


def _event(kind, team, period, frame, approximate, xg=np.nan, goal_distance=np.nan) -> dict:
    return dict(zip(_DTYPES, (kind, team, period, frame, approximate, xg, goal_distance)))


def _table(rows: list[dict]) -> pd.DataFrame:
    events = pd.DataFrame(rows, columns=list(_DTYPES)).astype(_DTYPES)
    return events.sort_values(["period", "frame"], kind="stable", ignore_index=True)


# --------------------------------------------------------------------------------------
# IDSSE
# --------------------------------------------------------------------------------------


def _xml(directory: Path, kind: str, match_id: str):
    pattern = f"DFL_{kind}_*_DFL-MAT-{match_id}.xml"
    paths = clean_glob(directory, pattern)
    if len(paths) != 1:
        raise FileNotFoundError(f"expected one {pattern} in {directory}, found {len(paths)}")
    return etree.parse(str(paths[0])).getroot()


def _seconds(timestamp: str) -> float:
    return datetime.fromisoformat(timestamp).timestamp()


class _Clock:
    """Turns an `EventTime` into a frame, from the events that have both."""

    def __init__(self, events: list, data: TrackingData, frames: _Frames):
        pairs = [
            (int(e.get("CalculatedFrame")), _seconds(e.get("CalculatedTimestamp")))
            for e in events
            if e.get("CalculatedFrame") and e.get("CalculatedTimestamp")
        ]
        self.periods = {}  # period -> (frame at time 0, first frame, last frame)
        self.rate = data.frame_rate
        for period, numbers in frames.numbers.items():
            offsets = [f - t * self.rate for f, t in pairs if numbers[0] <= f <= numbers[-1]]
            if not offsets:
                raise ValueError(
                    f"{data.match_id}: no event has a CalculatedFrame in period {period}, "
                    "EventTime cannot be turned into a frame"
                )
            self.periods[period] = (float(np.median(offsets)), numbers[0], numbers[-1])

    def frame(self, event_time: str) -> tuple[int, float]:
        """Period and (not rounded, not clipped) frame number of a time."""
        seconds = _seconds(event_time)
        candidates = []
        for period, (offset, first, last) in self.periods.items():
            frame = seconds * self.rate + offset
            candidates.append((max(first - frame, frame - last, 0), period, frame))
        _, period, frame = min(candidates)
        return period, frame


def _restarts(data: TrackingData) -> dict[int, np.ndarray]:
    """For each period, the frames where play goes from stopped to running."""
    frames = data.frames.sort_values(["period", "frame"])
    found = {}
    for period, rows in frames.groupby("period"):
        in_play = rows["in_play"].fillna(False).to_numpy(dtype=bool)
        found[int(period)] = rows["frame"].to_numpy()[1:][in_play[1:] & ~in_play[:-1]]
    return found


def _keeper_side(data: TrackingData) -> dict[tuple[int, str], float]:
    """(period, team) -> -1 or 1, the half where its goalkeeper is on average."""
    goalkeepers = data.players[data.players["role"] == "GK"]
    rows = data.positions.merge(goalkeepers[["team", "player_id"]], on=["team", "player_id"])
    mean = rows.groupby(["period", "team"])["x"].mean().dropna()
    return {(int(period), team): float(np.sign(x)) for (period, team), x in mean.items()}


def _read_idsse(directory: Path, data: TrackingData) -> MatchEvents:
    information = _xml(directory, "02_01_matchinformation", data.match_id)
    events = _xml(directory, "03_02_events_raw", data.match_id).findall(".//Event")
    sides = {
        team.get("TeamId"): _IDSSE_SIDES[team.get("Role")]
        for team in information.iterfind(".//Teams/Team")
    }
    home, away = information.find(".//General").get("Result").split(":")

    frames = _Frames(data)
    clock = _Clock(events, data, frames)
    restarts = _restarts(data)
    keepers = _keeper_side(data)

    def manual(event) -> tuple[int, int, bool]:
        _, number = clock.frame(event.get("EventTime"))
        period, frame, _ = frames.nearest(round(number))
        return period, frame, True

    def restart(event) -> tuple[int, int, bool]:
        period, number = clock.frame(event.get("EventTime"))
        found = restarts[period]
        if len(found):
            closest = int(found[np.argmin(np.abs(found - number))])
            if abs(closest - number) <= RESTART_WINDOW_S * data.frame_rate:
                return period, closest, False
        return manual(event)

    def goal_distance(event, period: int, team: str) -> float:
        opponent = TEAMS[1 - TEAMS.index(team)]
        side = keepers.get((period, opponent))
        x, y = event.get("X-Position"), event.get("Y-Position")
        if side is None or x is None or y is None:
            return np.nan
        # Event coordinates start at a corner of the pitch, with the axes of the tracking.
        dx = float(x) - data.pitch_length / 2 - side * data.pitch_length / 2
        return float(np.hypot(dx, float(y) - data.pitch_width / 2))

    rows = []
    for event in events:
        in_set_piece = False
        for child in event:
            kind = _IDSSE_SET_PIECES.get(child.tag)
            if kind is None:
                continue
            in_set_piece = True
            team = sides[child.get("Team")]
            period, frame, approximate = restart(event)
            distance = goal_distance(event, period, team) if kind == "free_kick" else np.nan
            rows.append(_event(kind, team, period, frame, approximate, goal_distance=distance))

        for shot in event.iter("ShotAtGoal"):
            kind = "goal" if shot.find("SuccessfulShot") is not None else "shot"
            calculated = event.get("CalculatedFrame")
            if calculated is not None:
                period, frame, approximate = frames.nearest(int(calculated))
            else:
                period, frame, approximate = restart(event) if in_set_piece else manual(event)
            xg = float(shot.get("xG", "nan"))
            rows.append(_event(kind, sides[shot.get("Team")], period, frame, approximate, xg))

    return MatchEvents(_table(rows), (int(home), int(away)))


# --------------------------------------------------------------------------------------
# SkillCorner
# --------------------------------------------------------------------------------------


def _shots_and_goals(
    possessions: pd.DataFrame, phases: pd.DataFrame, sides: dict, rate: float
) -> list[tuple[str, str, int, bool]]:
    """(kind, team, frame, approximate). `frame` is the provider's, not yet on the tracking."""
    shots = [
        ["shot", sides[row.team_id], int(row.frame_end), False]
        for row in possessions[possessions["end_type"] == "shot"].itertuples()
    ]

    goals: list[list] = []  # direct: the possession is followed by a goal
    after = possessions["game_interruption_after"].isin(["goal_for", "goal_against"])
    for row in possessions[after].sort_values("frame_end").itertuples():
        frame = int(row.frame_end)
        if goals and frame - goals[-1][2] < SAME_STOPPAGE_S * rate:
            continue
        team = sides[row.team_id]
        # A shot followed by "goal_against" is still the shooter's goal (match 2016236); on any
        # other action it is an own goal.
        if row.game_interruption_after == "goal_against" and row.end_type != "shot":
            team = TEAMS[1 - TEAMS.index(team)]
        shot = next((s for s in shots if s[1] == team and s[2] == frame), None)
        if shot is None:
            shot = ["goal", team, frame, False]
            shots.append(shot)
        shot[0] = "goal"
        goals.append(shot)

    # Consecutive phases of one team that lead to a goal are one attack.
    attacks: list[list] = []
    previous = None
    for phase in phases.itertuples():
        if phase.team_possession_lead_to_goal:
            if (
                previous is not None
                and previous.team_possession_lead_to_goal
                and previous.team_in_possession_id == phase.team_in_possession_id
                and previous.frame_end >= phase.frame_start
            ):
                attacks[-1].append(phase)
            else:
                attacks.append([phase])
        previous = phase

    for attack in attacks:
        first, last = attack[0].frame_start, attack[-1]
        if any(first <= goal[2] <= last.frame_end for goal in goals):
            continue
        team = sides[last.team_in_possession_id]
        inside = [
            s for s in shots if s[1] == team and last.frame_start <= s[2] <= last.frame_end
        ]
        if inside:
            max(inside, key=lambda s: s[2])[0] = "goal"
        else:
            shots.append(["goal", team, int(last.frame_end), True])
    return [tuple(s) for s in shots]


def _set_pieces(
    possessions: pd.DataFrame, phases: pd.DataFrame, sides: dict, rate: float
) -> list[tuple]:
    """(kind, team, phase) of each stoppage, with the phase that restarts play."""
    teams = {side: team_id for team_id, side in sides.items()}
    starts = phases["frame_start"].to_numpy()
    found = []
    for row in possessions.itertuples():
        for order, column in enumerate(("game_interruption_after", "game_interruption_before")):
            value = getattr(row, column)
            if not isinstance(value, str):
                continue
            kind, who = value.rsplit("_", 1)
            if kind not in ("corner", "free_kick", "penalty"):
                continue
            team = sides[row.team_id]
            if who == "against":
                team = TEAMS[1 - TEAMS.index(team)]
            # "after": the next phase restarts play; "before": the current one did.
            if order == 0:
                at = int(np.searchsorted(starts, row.frame_end))
            else:
                at = int(np.searchsorted(starts, row.frame_start, side="right")) - 1
            if 0 <= at < len(starts):
                found.append((int(starts[at]), order, kind, teams[team], at))

    kept = []
    last: dict = {}  # (kind, team) -> frame of the last mention of that stoppage
    # Not split by period: a second half may list again, at its kickoff, the last stoppage of
    # the first one.
    for frame, _, kind, team_id, at in sorted(found):
        key = (kind, team_id)
        if key not in last or frame - last[key] >= SAME_STOPPAGE_S * rate:
            kept.append((kind, sides[team_id], phases.iloc[at]))
        last[key] = frame
    return kept


def _read_skillcorner(directory: Path, data: TrackingData) -> MatchEvents:
    meta = json.loads((directory / f"{data.match_id}_match.json").read_text())
    sides = {meta["home_team"]["id"]: "home", meta["away_team"]["id"]: "away"}
    events = pd.read_csv(
        directory / f"{data.match_id}_dynamic_events.csv",
        usecols=[
            "event_type",
            "frame_start",
            "frame_end",
            "team_id",
            "end_type",
            "game_interruption_before",
            "game_interruption_after",
        ],
        low_memory=False,  # columns we do not read have mixed types
    )
    possessions = events[events["event_type"] == "player_possession"]
    phases = pd.read_csv(directory / f"{data.match_id}_phases_of_play.csv").sort_values(
        "frame_start", ignore_index=True
    )
    frames = _Frames(data)

    rows = []
    for kind, team, number, approximate in _shots_and_goals(
        possessions, phases, sides, data.frame_rate
    ):
        period, frame, moved = frames.nearest(number)
        rows.append(_event(kind, team, period, frame, approximate or moved))

    for kind, team, phase in _set_pieces(possessions, phases, sides, data.frame_rate):
        period, frame, moved = frames.nearest(int(phase["frame_start"]))
        distance = np.nan
        if kind == "free_kick":
            # Phase coordinates point the team of the phase towards positive x.
            turn = 1 if sides[phase["team_in_possession_id"]] == team else -1
            distance = float(
                np.hypot(data.pitch_length / 2 - turn * phase["x_start"], phase["y_start"])
            )
        rows.append(_event(kind, team, period, frame, moved, goal_distance=distance))

    score = (int(meta["home_team_score"]), int(meta["away_team_score"]))
    return MatchEvents(_table(rows), score)


_READERS = {"idsse": _read_idsse, "skillcorner": _read_skillcorner}


def read_events(directory: Path, data: TrackingData) -> MatchEvents:
    """The events of the match of `data`, from the provider files in `directory`."""
    if data.source not in _READERS:
        raise ValueError(f"{data.source}: the source has no events")
    return _READERS[data.source](directory, data)
