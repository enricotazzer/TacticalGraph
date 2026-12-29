"""What the camera framing leaves out: visible area, observed players and blackouts.

In play, stretches of play, possession and presence are the definitions of `quality`.

* Zones are fixed parts of the pitch, not mirrored by attacking direction: thirds along x
  ("left" is negative x), channels along y ("bottom" is negative y).
* Zones use the position of the row, **also when it is estimated**: an unobserved player is
  counted where the provider placed him.

The observed-player measures need the provider's flag and raise ValueError without it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.path import Path

from tacticalgraph.tracking.quality import _frame_table, _key, _present
from tacticalgraph.tracking.schema import BALL, ROLES, TrackingData

GRID_M = 1.0
THIRDS = ("left", "middle", "right")
CHANNELS = ("bottom", "centre", "top")
UNKNOWN_ROLE = "unknown"
MIN_BLACKOUT_S = 1


def _require_flag(data: TrackingData) -> None:
    if not data.positions["observed"].notna().any():
        raise ValueError(f"{data.source}: the source does not say which players were observed")


def visible_area_share(data: TrackingData) -> pd.Series:
    """Share of the pitch inside the camera polygon, on the in-play frames of each whole second.

    Indexed by (period, frame); nan where the frame has no polygon or a corner is missing.
    """
    frames = data.frames.sort_values(["period", "frame"])
    tick = np.rint(frames["time_s"].to_numpy(dtype=float) * data.frame_rate).astype(int)
    in_play = frames["in_play"].fillna(False).to_numpy(dtype=bool)
    sampled = frames[in_play & (tick % round(data.frame_rate) == 0)]

    # Centres of the grid cells, all inside the pitch.
    axes = []
    for size in (data.pitch_length, data.pitch_width):
        cells = round(size / GRID_M)
        axes.append((np.arange(cells) + 0.5) * size / cells - size / 2)
    grid = np.column_stack([axis.ravel() for axis in np.meshgrid(*axes)])

    shares = []
    for view in sampled["view"]:
        corners = None if view is None else np.reshape(np.asarray(view, dtype=float), (4, 2))
        if corners is None or not np.isfinite(corners).all():
            shares.append(np.nan)
            continue
        ring = Path(np.vstack([corners, corners[:1]]), closed=True)
        shares.append(float(ring.contains_points(grid).mean()))
    index = pd.MultiIndex.from_frame(sampled[["period", "frame"]])
    return pd.Series(shares, index=index, dtype=float, name="visible_area_share")


def _players_in_play(data: TrackingData) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Player rows of the in-play frames, and the frame row of each."""
    frames = _frame_table(data)
    rows = data.positions[(data.positions["team"] != BALL).to_numpy()]
    at = np.searchsorted(
        _key(frames["period"], frames["frame"]), _key(rows["period"], rows["frame"])
    )
    keep = frames["in_play"].to_numpy()[at]
    return rows[keep], frames.iloc[at[keep]]


def _observed_table(groups: pd.MultiIndex, keys: list, observed: pd.Series) -> pd.DataFrame:
    """One row per group of `groups`, empty ones included (n 0, share nan)."""
    flags = pd.Series(observed.to_numpy(dtype=float, na_value=np.nan))
    table = flags.groupby(keys).agg(["count", "mean"]).reindex(groups)
    table.columns = ["n", "observed_share"]
    table["n"] = table["n"].fillna(0).astype(int)
    return table.reset_index()


def observed_by_zone(data: TrackingData) -> pd.DataFrame:
    """Share of observed player rows in play, per third and channel of the pitch.

    A position off the pitch belongs to the nearest zone.
    """
    _require_flag(data)
    rows, _ = _players_in_play(data)
    rows = rows[np.isfinite(rows["x"].to_numpy()) & np.isfinite(rows["y"].to_numpy())]

    keys = []
    for column, size, names in (
        ("x", data.pitch_length, THIRDS),
        ("y", data.pitch_width, CHANNELS),
    ):
        part = np.floor((rows[column].to_numpy(dtype=float) + size / 2) / (size / len(names)))
        keys.append(np.array(names)[np.clip(part, 0, len(names) - 1).astype(int)])
    groups = pd.MultiIndex.from_product([THIRDS, CHANNELS], names=["third", "channel"])
    return _observed_table(groups, keys, rows["observed"])


def observed_by_role(data: TrackingData) -> pd.DataFrame:
    """Share of observed player rows in play, per role, with and without possession.

    Rows with unknown possession are on neither side. Players without a role are listed as
    "unknown", only when there are any.
    """
    _require_flag(data)
    rows, frames = _players_in_play(data)
    known = frames["possession"].notna().to_numpy()
    rows, possession = rows[known], frames["possession"].to_numpy()[known]

    role = data.players.set_index(["team", "player_id"])["role"]
    roles = role.loc[pd.MultiIndex.from_frame(rows[["team", "player_id"]])].fillna(UNKNOWN_ROLE)
    names = list(ROLES) + ([UNKNOWN_ROLE] if (roles == UNKNOWN_ROLE).any() else [])

    keys = [roles.to_numpy(), rows["team"].to_numpy() == possession]
    groups = pd.MultiIndex.from_product([names, [True, False]], names=["role", "in_possession"])
    return _observed_table(groups, keys, rows["observed"])


def blackouts(data: TrackingData) -> pd.DataFrame:
    """Runs of at least one second of play in which no player is observed.

    A run does not cross a stoppage or a period. The ball does not count.
    """
    _require_flag(data)
    frames = _frame_table(data)
    positions = data.positions
    players = positions[(positions["team"] != BALL).to_numpy() & _present(positions)]
    seen = np.isin(
        _key(frames["period"], frames["frame"]), _key(players["period"], players["frame"])
    )

    dark = frames["in_play"].to_numpy() & ~seen
    # A new run starts where darkness or the stretch of play changes.
    stretch = frames["stretch"].fillna(0).to_numpy()
    run = np.cumsum((np.diff(dark, prepend=False) != 0) | (np.diff(stretch, prepend=0) != 0))
    runs = (
        frames[dark]
        .groupby(run[dark])
        .agg(
            period=("period", "first"),
            start=("tick", "first"),
            first=("frame", "first"),
            last=("frame", "last"),
        )
    )
    duration = (runs["last"] - runs["first"] + 1) / data.frame_rate
    table = pd.DataFrame(
        {
            "period": runs["period"],
            "start_s": runs["start"] / data.frame_rate,
            "duration_s": duration,
        }
    )
    return table[table["duration_s"] >= MIN_BLACKOUT_S].reset_index(drop=True)
