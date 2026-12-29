"""Local HTML viewer of a tracking match: the page `tracking_viewer.html` and its data.

The page opens from disk with a double click, so the data are a script (`data.js`, which sets
`window.TRACKING`) and not a file to fetch.

Positions are resampled to `hz` samples per second: sample `k` of a period shows the first
source frame between `k / hz` and `(k + 1) / hz` seconds, and a sample without a source frame
stays a hole. A player or ball is `[x, y, observed]`, in metres, with observed 1, 0 or null
when the source does not say.

A highlight keeps the columns of `highlights()`; its `start_s` and `end_s` are moved outwards
to the steps of the page, inside the period.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tacticalgraph.tracking.schema import BALL, TEAMS, TrackingData

TEMPLATE = Path(__file__).with_name("tracking_viewer.html")
TITLE_MARK = "__TITLE__"
TIME_STEP_S = 0.2  # the step of the time bar of the page
EVENT_NOTES = {
    "skillcorner": "Corners and free kicks are rebuilt from phases of play: their time can be "
    "wrong, and penalties may be missing.",
}


def _flag(value) -> int | None:
    return None if pd.isna(value) else int(value)


def _key(period: pd.Series, frame: pd.Series) -> np.ndarray:
    return period.to_numpy(dtype=np.int64) * 10_000_000 + frame.to_numpy(dtype=np.int64)


def _number(value) -> float | None:
    return None if pd.isna(value) else float(value)


def _highlight(row, length: float) -> dict:
    """One action for the page, `length` being the last instant of its period on the page."""
    start = np.floor(row.start_s / TIME_STEP_S + 1e-6) * TIME_STEP_S
    end = np.ceil(row.end_s / TIME_STEP_S - 1e-6) * TIME_STEP_S
    return {
        "period": int(row.period),
        "start_s": round(float(max(start, 0.0)), 1),
        "event_s": float(row.event_s),
        "end_s": round(float(min(end, length)), 1),
        "team": row.team,
        "kind": row.kind,
        "kinds": list(row.kinds),
        "approximate": bool(row.approximate),
        "xg": _number(row.xg),
        "usable_share": _number(row.usable_share),
    }


def _goals_missing(highlights: list[dict], score: tuple[int, int]) -> int:
    """Goals of the official result that are in no action, counted team by team."""
    listed = [
        sum(h["kinds"].count("goal") for h in highlights if h["team"] == team) for team in TEAMS
    ]
    return sum(max(official - found, 0) for official, found in zip(score, listed))


def viewer_payload(
    data: TrackingData,
    moments: pd.DataFrame,
    title: str,
    hz: float = 5.0,
    highlights: pd.DataFrame | None = None,
    score: tuple[int, int] | None = None,
) -> dict:
    """Everything the page shows, ready for JSON: no NaN, unknown values are null.

    `highlights` is the table of `highlights()` and `score` the official result, home and
    away; both are None for a source without events.
    """
    hz = min(float(hz), float(data.frame_rate))
    frames = data.frames.sort_values(["period", "frame"], ignore_index=True)
    tick = np.rint(frames["time_s"].to_numpy(dtype=float) * data.frame_rate)
    frames["slot"] = np.floor(tick * hz / data.frame_rate + 1e-9).astype(int)
    frames = frames.drop_duplicates(["period", "slot"], ignore_index=True)

    squad = data.players.reset_index(drop=True)
    index_of = {(t, p): i for i, (t, p) in enumerate(zip(squad["team"], squad["player_id"]))}

    positions = data.positions
    finite = np.isfinite(positions["x"].to_numpy()) & np.isfinite(positions["y"].to_numpy())
    keys = _key(frames["period"], frames["frame"])  # sorted, as frames are
    row_keys = _key(positions["period"], positions["frame"])
    kept = finite & np.isin(row_keys, keys)
    rows, row_keys = positions[kept], row_keys[kept]

    players: list[list] = [[] for _ in range(len(frames))]
    ball: list[list | None] = [None] * len(frames)
    for at, team, player, x, y, seen in zip(
        np.searchsorted(keys, row_keys).tolist(),
        rows["team"],
        rows["player_id"],
        rows["x"].to_numpy(dtype=float).round(2).tolist(),
        rows["y"].to_numpy(dtype=float).round(2).tolist(),
        rows["observed"],
    ):
        if team == BALL:
            ball[at] = [x, y, _flag(seen)]
        else:
            players[at].append([index_of[team, player], x, y, _flag(seen)])

    views = [
        None
        if view is None or not np.isfinite(np.asarray(view, dtype=float)).all()
        else np.asarray(view, dtype=float).round(2).tolist()
        for view in frames["view"]
    ]
    in_play = [_flag(value) for value in frames["in_play"]]

    periods = []
    for period, group in frames.groupby("period", sort=True):
        span = slice(group.index[0], group.index[-1] + 1)
        periods.append(
            {
                "period": int(period),
                "slots": group["slot"].tolist(),
                "in_play": in_play[span],
                "view": views[span],
                "ball": ball[span],
                "players": players[span],
            }
        )

    lengths = {entry["period"]: entry["slots"][-1] / hz for entry in periods}
    actions = (
        []
        if highlights is None
        else [_highlight(h, lengths[h.period]) for h in highlights.itertuples(index=False)]
    )

    return {
        "title": title,
        "hz": hz,
        "pitch_length": float(data.pitch_length),
        "pitch_width": float(data.pitch_width),
        "has_observed": bool(data.positions["observed"].notna().any()),
        "has_view": any(view is not None for view in data.frames["view"]),
        "has_in_play": bool(data.frames["in_play"].notna().any()),
        "players": [
            {"team": team, "shirt": None if pd.isna(shirt) else int(shirt)}
            for team, shirt in zip(squad["team"], squad["shirt"])
        ],
        "periods": periods,
        "moments": [
            {
                "period": int(m.period),
                "start_s": float(m.start_s),
                "end_s": float(m.end_s),
                "usable_share": float(m.usable_share),
                "fast_moves": int(m.fast_moves),
                "kind": m.kind,
            }
            for m in moments.itertuples(index=False)
        ],
        "highlights": actions,
        "has_events": highlights is not None,
        "goals_missing": 0 if score is None else _goals_missing(actions, score),
        "events_note": None if highlights is None else EVENT_NOTES.get(data.source),
    }


def write_viewer(payload: dict, directory: Path) -> Path:
    """Write `index.html` and `data.js` into `directory` and return the page."""
    directory.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    # "<" only occurs inside JSON strings; escaped, no name can close a script element.
    text = text.replace("<", "\\u003c")
    (directory / "data.js").write_text(f"window.TRACKING = {text};\n", encoding="utf-8")
    page = TEMPLATE.read_text(encoding="utf-8").replace(TITLE_MARK, html.escape(payload["title"]))
    index = directory / "index.html"
    index.write_text(page, encoding="utf-8")
    return index
