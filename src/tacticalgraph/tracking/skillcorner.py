"""Reader for SkillCorner open data: broadcast tracking of A-League matches.

Per match: `_match.json` (pitch, teams, squads, period boundaries), `_tracking_extrapolated.jsonl`
(one line per video frame) and `_phases_of_play.csv`. As found in the 20 open matches:

* Frames before kickoff, at half time and after the end have a null `period`: they belong to no
  period and are dropped. Every frame inside a period is kept.
* A frame with no detection (replay, close-up) has either an empty `player_data` or all players
  with `is_detected` false, and usually a polygon of nulls.
* The camera only sees part of the pitch, so the players out of view are estimated by the
  provider and marked `is_detected` false.
* A phase covers `frame_start <= frame < frame_end`: contiguous phases share the boundary
  number. The ball is in play inside a phase and out of play elsewhere.
"""

from __future__ import annotations

import json
from array import array
from pathlib import Path

import numpy as np
import pandas as pd

from tacticalgraph.tracking.schema import BALL, COLUMNS, TrackingData, validate

# Stated by the SkillCorner README; the match metadata does not carry it.
FRAME_RATE = 10.0

_POSSESSION = {"home team": "home", "away team": "away", None: None}

_CORNERS = tuple(
    f"{axis}_{corner}"
    for corner in ("top_left", "bottom_left", "bottom_right", "top_right")
    for axis in ("x", "y")
)

_ROLES = {
    "Central Defender": "DEF",
    "Full Back": "DEF",
    "Midfield": "MID",
    "Wide Attacker": "FWD",
    "Center Forward": "FWD",
}


def _role(player_role: dict) -> str | None:
    # Goalkeepers and unused substitutes share the position group "Other".
    if player_role["acronym"] == "GK":
        return "GK"
    return _ROLES.get(player_role["position_group"])


def _table(name: str, columns: dict) -> pd.DataFrame:
    series = {}
    for column, dtype in COLUMNS[name].items():
        series[column] = pd.Series(columns[column], dtype=dtype)
    return pd.DataFrame(series)


def _squads(meta: dict) -> pd.DataFrame:
    sides = {meta["home_team"]["id"]: "home", meta["away_team"]["id"]: "away"}
    rows = meta["players"]
    return _table(
        "players",
        {
            "team": [sides[p["team_id"]] for p in rows],
            "player_id": [str(p["id"]) for p in rows],
            "name": [p["short_name"] for p in rows],
            "shirt": [p["number"] for p in rows],
            "role": [_role(p["player_role"]) for p in rows],
        },
    )


def read_skillcorner(directory: Path, match_id: str) -> TrackingData:
    meta = json.loads((directory / f"{match_id}_match.json").read_text())
    players = _squads(meta)
    # provider id -> (our id, side); the strings are shared by the million rows that use them.
    squad = {int(i): (i, team) for i, team in zip(players["player_id"], players["team"])}
    starts = {p["period"]: p["start_frame"] for p in meta["match_periods"]}

    # Typed arrays: a match has about a million rows.
    period_of, frame_of, x, y, z = array("b"), array("i"), array("f"), array("f"), array("f")
    team_of: list[str] = []
    id_of: list[str] = []
    observed: list[bool | None] = []
    periods, numbers, times, possession, views = array("b"), array("i"), array("f"), [], []

    def add(period, frame, team, player_id, px, py, pz, seen):
        period_of.append(period)
        frame_of.append(frame)
        team_of.append(team)
        id_of.append(player_id)
        x.append(px)
        y.append(py)
        z.append(pz)
        observed.append(seen)

    with (directory / f"{match_id}_tracking_extrapolated.jsonl").open() as handle:
        for line in handle:
            record = json.loads(line)
            period, frame = record["period"], record["frame"]
            if period is None:
                continue
            periods.append(period)
            numbers.append(frame)
            times.append((frame - starts[period]) / FRAME_RATE)
            possession.append(_POSSESSION[record["possession"]["group"]])
            corners = [record["image_corners_projection"][key] for key in _CORNERS]
            views.append(None if None in corners else [float(v) for v in corners])

            for player in record["player_data"]:
                try:
                    player_id, team = squad[player["player_id"]]
                except KeyError:
                    raise ValueError(
                        f"frame {frame}: player {player['player_id']} is not in the match file"
                    ) from None
                add(period, frame, team, player_id, player["x"], player["y"], np.nan,
                    player["is_detected"])

            ball = record["ball_data"]
            if ball["x"] is not None and ball["y"] is not None:
                height = np.nan if ball["z"] is None else ball["z"]
                add(period, frame, BALL, BALL, ball["x"], ball["y"], height, ball["is_detected"])

    phases = pd.read_csv(directory / f"{match_id}_phases_of_play.csv")
    if phases.empty:  # every frame would silently count as out of play
        raise ValueError(f"{match_id}: the phases file has no phase")
    frame_numbers = np.asarray(numbers)
    in_play = np.zeros(len(frame_numbers), dtype=bool)
    for start, end in zip(phases["frame_start"], phases["frame_end"]):
        in_play |= (frame_numbers >= start) & (frame_numbers < end)

    return validate(
        TrackingData(
            source="skillcorner",
            match_id=match_id,
            frame_rate=FRAME_RATE,
            pitch_length=float(meta["pitch_length"]),
            pitch_width=float(meta["pitch_width"]),
            positions=_table(
                "positions",
                {
                    "period": np.asarray(period_of),
                    "frame": np.asarray(frame_of),
                    "team": team_of,
                    "player_id": id_of,
                    "x": np.asarray(x),
                    "y": np.asarray(y),
                    "z": np.asarray(z),
                    "observed": observed,
                },
            ),
            frames=_table(
                "frames",
                {
                    "period": np.asarray(periods),
                    "frame": frame_numbers,
                    "time_s": np.asarray(times),
                    "in_play": in_play,
                    "possession": possession,
                    "view": views,
                },
            ),
            players=players,
        )
    )
