"""The common tracking format every reader produces.

Coordinates are in metres with the origin at the centre of the pitch, x along its length and
y upwards. Nothing is mirrored or rescaled: the attacking direction and the real pitch size are
those of the provider.

* `positions`: one row per object with a position in a frame. `observed` is True if the
  provider saw it, False if the provider estimated it, null if the source does not say.
* `frames`: one row per frame of a period, including frames with no position at all.
  `time_s` counts from the start of the period. `view` is the area the camera covers, as
  four x, y corners in ring order.
* `players`: everyone in the two squads.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path

import pandas as pd

TEAMS = ("home", "away")
ROLES = ("GK", "DEF", "MID", "FWD")
BALL = "ball"

COLUMNS = {
    "positions": {
        "period": "int8",
        "frame": "int32",
        "team": "object",
        "player_id": "object",
        "x": "float32",
        "y": "float32",
        "z": "float32",
        "observed": "boolean",
    },
    "frames": {
        "period": "int8",
        "frame": "int32",
        "time_s": "float32",
        "in_play": "boolean",
        "possession": "object",
        "view": "object",
    },
    "players": {
        "team": "object",
        "player_id": "object",
        "name": "object",
        "shirt": "Int16",
        "role": "object",
    },
}


@dataclass(frozen=True)
class TrackingData:
    source: str
    match_id: str
    frame_rate: float
    pitch_length: float  # metres, from the match metadata
    pitch_width: float
    positions: pd.DataFrame
    frames: pd.DataFrame
    players: pd.DataFrame


_METADATA = tuple(f.name for f in fields(TrackingData) if f.name not in COLUMNS)


def _require_values(table: str, column: pd.Series, allowed: tuple, nullable: bool) -> None:
    values = column.dropna() if nullable else column
    unknown = values[~values.isin(allowed)]
    if len(unknown):
        raise ValueError(f"{table}: unknown {column.name} {unknown.iloc[0]!r}")


def validate(data: TrackingData) -> TrackingData:
    """Return `data` unchanged, or raise ValueError naming the broken rule."""
    for table, columns in COLUMNS.items():
        frame = getattr(data, table)
        if list(frame.columns) != list(columns):
            raise ValueError(f"{table}: columns must be {list(columns)}, got {list(frame.columns)}")
        for name, dtype in columns.items():
            if str(frame[name].dtype) != dtype:
                raise ValueError(f"{table}.{name}: dtype must be {dtype}, got {frame[name].dtype}")

    positions, frames, players = data.positions, data.frames, data.players
    if frames.empty:
        raise ValueError("frames: no frame")
    _require_values("positions", positions["team"], (*TEAMS, BALL), nullable=False)
    _require_values("players", players["team"], TEAMS, nullable=False)
    _require_values("players", players["role"], ROLES, nullable=True)
    _require_values("frames", frames["possession"], TEAMS, nullable=True)
    if any(view is not None and len(view) != 8 for view in frames["view"]):
        raise ValueError("frames: view must be 8 numbers or null")

    if positions.duplicated(["period", "frame", "player_id"]).any():
        raise ValueError("positions: duplicate (period, frame, player_id)")
    if frames.duplicated(["period", "frame"]).any():
        raise ValueError("frames: duplicate (period, frame)")

    index = pd.MultiIndex.from_frame(frames[["period", "frame"]])
    if not pd.MultiIndex.from_frame(positions[["period", "frame"]]).isin(index).all():
        raise ValueError("positions: a row has no frame in frames")

    on_pitch = positions[positions["team"] != BALL]
    squad = pd.MultiIndex.from_frame(players[["team", "player_id"]])
    if not pd.MultiIndex.from_frame(on_pitch[["team", "player_id"]]).isin(squad).all():
        raise ValueError("positions: a player is not listed in players")
    return data


def save(data: TrackingData, directory: Path) -> None:
    """Three parquet files, then `meta.json`: a folder that has it is complete."""
    directory.mkdir(parents=True, exist_ok=True)
    meta = directory / "meta.json"
    meta.unlink(missing_ok=True)
    for table in COLUMNS:
        getattr(data, table).to_parquet(directory / f"{table}.parquet", index=False)
    part = directory / "meta.json.part"
    part.write_text(json.dumps({name: getattr(data, name) for name in _METADATA}, indent=2))
    part.replace(meta)


def load(directory: Path) -> TrackingData:
    meta = json.loads((directory / "meta.json").read_text())
    tables = {table: pd.read_parquet(directory / f"{table}.parquet") for table in COLUMNS}
    # Parquet hands list values back as arrays.
    views = [None if view is None else view.tolist() for view in tables["frames"]["view"]]
    tables["frames"]["view"] = pd.Series(views, index=tables["frames"].index, dtype=object)
    return TrackingData(**meta, **tables)
