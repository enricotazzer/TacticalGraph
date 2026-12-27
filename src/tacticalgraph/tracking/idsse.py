"""Reader for IDSSE: optical (TRACAB) tracking of seven German league matches, 2022/23.

Per match: the DFL "match information" XML (pitch, teams, squads) and the "positions" XML.
As found in the 7 open matches:

* The positions file holds one `FrameSet` per object and half, each with its `Frame`s: `N`
  (frame number), `T`, `X`, `Y`, `D`, `S`, `A`, `M`. The ball (`TeamId="BALL"`) also has `Z`,
  `BallPossession` (1 home, 2 guest) and `BallStatus` (1 in play, 0 stopped). The ball framesets
  come after the players of the same half. Some matches also track the referees
  (`TeamId="referee"`), who are left out.
* Coordinates are already metres from the centre of the pitch, x along its length.
* There is one ball frame per frame number with no gap, at 25 Hz: the first half starts at
  `N=10000` and the second at `N=100000`. A player has frames only while on the pitch, so a
  substitution or a sending off shows as a frameset that starts late or ends early.
* Nothing says whether a position was seen or estimated, so `observed` is null. There is no
  camera view either.
"""

from __future__ import annotations

from array import array
from pathlib import Path

import numpy as np
import pandas as pd
from lxml import etree

from tacticalgraph.config import clean_glob
from tacticalgraph.tracking.schema import BALL, COLUMNS, TrackingData, validate

# Fixed by the TRACAB system; neither file states it.
FRAME_RATE = 25.0

_PERIODS = {"firstHalf": 1, "secondHalf": 2, "firstHalfExtra": 3, "secondHalfExtra": 4}
_SIDES = {"home": "home", "guest": "away"}
_POSSESSION = {"1": "home", "2": "away"}
_IN_PLAY = {"1": True, "0": False}
_REFEREE_TEAM = "referee"

# German position codes. A player without one (most unused substitutes) has no role.
_ROLES = {
    "TW": "GK",
    **dict.fromkeys(("IVL", "IVR", "IVZ", "LV", "RV"), "DEF"),
    **dict.fromkeys(
        ("DML", "DMR", "DMZ", "DLM", "DRM", "OLM", "ORM", "ZO", "HL", "HR", "LM", "RM"), "MID"
    ),
    **dict.fromkeys(("STZ", "STL", "STR", "LA", "RA"), "FWD"),
}


def idsse_files(directory: Path, match_id: str) -> tuple[Path, Path]:
    """The match information and positions files of a match."""
    found = []
    for kind in ("02_01_matchinformation", "04_03_positions_raw_observed"):
        pattern = f"DFL_{kind}_*_DFL-MAT-{match_id}.xml"
        paths = clean_glob(directory, pattern)
        if len(paths) != 1:
            raise FileNotFoundError(f"expected one {pattern} in {directory}, found {len(paths)}")
        found.append(paths[0])
    return found[0], found[1]


def _table(name: str, columns: dict) -> pd.DataFrame:
    return pd.DataFrame(
        {column: pd.Series(columns[column], dtype=dtype) for column, dtype in COLUMNS[name].items()}
    )


def _match_information(path: Path) -> tuple[float, float, dict[str, str], pd.DataFrame]:
    """Pitch length and width, team id -> side, and the two squads."""
    root = etree.parse(str(path)).getroot()
    environment = root.find(".//Environment")
    sides = {}
    rows = []
    for team in root.iterfind(".//Teams/Team"):
        side = _SIDES[team.get("Role")]
        sides[team.get("TeamId")] = side
        rows += [(side, player) for player in team.iterfind("Players/Player")]
    players = _table(
        "players",
        {
            "team": [side for side, _ in rows],
            "player_id": [p.get("PersonId") for _, p in rows],
            "name": [p.get("Shortname") for _, p in rows],
            "shirt": [int(p.get("ShirtNumber")) for _, p in rows],
            "role": [_ROLES.get(p.get("PlayingPosition")) for _, p in rows],
        },
    )
    return float(environment.get("PitchX")), float(environment.get("PitchY")), sides, players


def read_idsse(directory: Path, match_id: str) -> TrackingData:
    information, positions_path = idsse_files(directory, match_id)
    pitch_length, pitch_width, sides, players = _match_information(information)

    # Typed arrays: a match has over three million rows. The strings are shared.
    period_of, frame_of, x, y, z = array("b"), array("i"), array("f"), array("f"), array("f")
    team_of: list[str] = []
    id_of: list[str] = []
    periods, numbers, in_play, possession = array("b"), array("i"), [], []

    period = team = player_id = None
    context = etree.iterparse(
        str(positions_path), events=("start", "end"), tag=("FrameSet", "Frame"), huge_tree=True
    )
    for event, element in context:
        if event == "start":
            if element.tag != "FrameSet":
                continue
            period = _PERIODS[element.get("GameSection")]
            team_id = element.get("TeamId")
            if team_id == "BALL":
                team, player_id = BALL, BALL
            elif team_id == _REFEREE_TEAM:
                team = None
            elif team_id in sides:
                team, player_id = sides[team_id], element.get("PersonId")
            else:
                raise ValueError(f"{match_id}: frames of an unknown team {team_id}")
            continue

        if element.tag == "Frame" and team is not None:
            number = int(element.get("N"))
            period_of.append(period)
            frame_of.append(number)
            team_of.append(team)
            id_of.append(player_id)
            x.append(float(element.get("X")))
            y.append(float(element.get("Y")))
            z.append(float(element.get("Z", "nan")))
            if team == BALL:  # one ball frame per frame of the match
                periods.append(period)
                numbers.append(number)
                in_play.append(_IN_PLAY.get(element.get("BallStatus")))
                possession.append(_POSSESSION.get(element.get("BallPossession")))
        # Drop what has been read, or the whole file ends up in memory.
        element.clear()
        while element.getprevious() is not None:
            del element.getparent()[0]

    frames = pd.DataFrame({"period": np.asarray(periods), "frame": np.asarray(numbers)})
    first_frame = frames.groupby("period")["frame"].transform("min")

    return validate(
        TrackingData(
            source="idsse",
            match_id=match_id,
            frame_rate=FRAME_RATE,
            pitch_length=pitch_length,
            pitch_width=pitch_width,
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
                    "observed": pd.array([None] * len(x), dtype="boolean"),
                },
            ),
            frames=_table(
                "frames",
                {
                    "period": frames["period"],
                    "frame": frames["frame"],
                    "time_s": (frames["frame"] - first_frame) / FRAME_RATE,
                    "in_play": in_play,
                    "possession": possession,
                    "view": [None] * len(frames),
                },
            ),
            players=players,
        )
    )
