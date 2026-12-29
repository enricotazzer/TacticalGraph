"""How far a match can be trusted: quality measures, usable shares, verdicts and review moments.

The thresholds are a choice of the project, fixed before the data were measured.

* A player row is *present* if its coordinates are finite and, where the source has the flag,
  it was observed. The same rule applies to the ball.
* *Expected* outfield players: per team, the median number of rows (observed or estimated) over
  5-minute blocks of a period, counting only frames with at least one player row. A sending off
  therefore is not missing data, while an empty frame is.
* A *stretch of play* is a run of consecutive in-play rows of the frames table within one
  period. *Possession* is the last known team inside the stretch.
* The team that has the ball changes when another team keeps it for at least one second.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import numpy as np
import pandas as pd

from tacticalgraph.tracking.schema import BALL, TEAMS, TrackingData

ANALYSES = ("shape", "distances", "transitions", "phases")

EXPECTED_BLOCK_S = 300
MAX_MISSING_SHAPE = 2  # outfield players per team
MAX_MISSING_DISTANCES = 1
TRANSITION_WINDOW_S = 10
TRANSITION_MIN_WINDOW_S = 3
TRANSITION_MIN_USABLE = 0.90
TRANSITION_MIN_HOLD_S = 1
RELIABLE_SHARE = 0.80
LIMITED_SHARE = 0.50
MIN_COMPLETENESS = 0.95  # below it, at most "limited"
SPEED_LAG_S = 0.2
MAX_SPEED_MS = 12.0
MAX_VIOLATION_SHARE = 0.01  # above it, at most "limited"
SOURCE_MIN_MATCH_SHARE = 0.80
DEMO_MIN_MATCHES = 3  # a team with fewer matches in a source is not proposed
DEMO_MAX_MATCHES = 4
MIN_MOMENT_PLAY_S = 30  # a minute with less play than this is not a review moment

_VERDICTS = ("excluded", "limited", "reliable")  # worst to best
_KEY = 10_000_000  # larger than any frame number
_MOMENT_COLUMNS = ("period", "start_s", "end_s", "usable_share", "fast_moves", "kind")


def _key(period: pd.Series, frame: pd.Series) -> np.ndarray:
    return period.to_numpy(dtype=np.int64) * _KEY + frame.to_numpy(dtype=np.int64)


def _present(positions: pd.DataFrame, include_estimated: bool = False) -> np.ndarray:
    finite = np.isfinite(positions["x"].to_numpy()) & np.isfinite(positions["y"].to_numpy())
    if include_estimated:
        return finite
    # A null flag means that the source does not have it.
    return finite & positions["observed"].fillna(True).to_numpy(dtype=bool)


def _speed_pairs(data: TrackingData) -> tuple[pd.DataFrame, np.ndarray]:
    """Player rows present now and 0.2 s later: where they start, and which are too fast."""
    positions = data.positions
    players = positions[(positions["team"] != BALL).to_numpy() & _present(positions)]
    player, _ = pd.factorize(players["player_id"])
    keys = player.astype(np.int64) * 10 * _KEY + _key(players["period"], players["frame"])
    order = np.argsort(keys)
    players, keys = players.iloc[order], keys[order]

    later = keys + round(SPEED_LAG_S * data.frame_rate)
    index = np.searchsorted(keys, later)
    index[index == len(keys)] = 0
    start = np.flatnonzero(keys[index] == later) if len(keys) else index
    end = index[start]
    x, y = players["x"].to_numpy(dtype=float), players["y"].to_numpy(dtype=float)
    speed = np.hypot(x[end] - x[start], y[end] - y[start]) / SPEED_LAG_S
    return players.iloc[start][["period", "frame"]], speed > MAX_SPEED_MS


def _outfield_counts(
    data: TrackingData, frames: pd.DataFrame, include_estimated: bool
) -> tuple[np.ndarray, np.ndarray]:
    """For each frame, outfield players of each team present and expected, as (frames, 2)."""
    positions = data.positions
    on_pitch = (positions["team"] != BALL).to_numpy()
    rows = positions[on_pitch]
    keys = _key(frames["period"], frames["frame"])
    at = np.searchsorted(keys, _key(rows["period"], rows["frame"]))

    goalkeepers = data.players[data.players["role"] == "GK"]
    outfield = ~pd.MultiIndex.from_frame(rows[["team", "player_id"]]).isin(
        pd.MultiIndex.from_frame(goalkeepers[["team", "player_id"]])
    )
    present = _present(rows, include_estimated)
    have, shown = (np.zeros((len(frames), len(TEAMS))) for _ in range(2))
    for column, team in enumerate(TEAMS):
        side = outfield & (rows["team"] == team).to_numpy()
        have[:, column] = np.bincount(at[side], minlength=len(frames))
        shown[:, column] = np.bincount(at[side & present], minlength=len(frames))

    any_player = np.bincount(at, minlength=len(frames)) > 0
    block = frames["tick"] // round(EXPECTED_BLOCK_S * data.frame_rate)
    expected = (
        pd.DataFrame(np.where(any_player[:, None], have, np.nan))
        .groupby([frames["period"], block])
        .transform("median")  # NaN for a block without any player: nothing there is usable
        .to_numpy()
    )
    return shown, expected


def _frame_table(data: TrackingData, include_estimated: bool = False) -> pd.DataFrame:
    """One row per frame, in order, with everything the measures and analyses need."""
    frames = data.frames.sort_values(["period", "frame"], ignore_index=True)
    frames["tick"] = np.rint(frames["time_s"].to_numpy(dtype=float) * data.frame_rate).astype(int)
    in_play = frames["in_play"].fillna(False).to_numpy(dtype=bool)
    starts = (np.diff(in_play, prepend=False) != 0) | (np.diff(frames["period"], prepend=0) != 0)
    frames["in_play"] = in_play
    frames["stretch"] = np.where(in_play, np.cumsum(starts), np.nan)
    frames["possession"] = frames.groupby("stretch")["possession"].ffill().where(in_play)

    shown, expected = _outfield_counts(data, frames, include_estimated)
    missing = expected - shown
    frames["shape"] = (missing <= MAX_MISSING_SHAPE).all(axis=1)
    frames["distances"] = (missing <= MAX_MISSING_DISTANCES).all(axis=1)

    positions = data.positions
    ball = positions[(positions["team"] == BALL).to_numpy()]
    ball = ball[_present(ball, include_estimated)]
    frames["ball"] = np.isin(
        _key(frames["period"], frames["frame"]), _key(ball["period"], ball["frame"])
    )
    return frames


def _share(values) -> float:
    return float(np.mean(values)) if len(values) else float("nan")


def match_quality(data: TrackingData) -> dict[str, float]:
    """Completeness, play, ball, possession, impossible speeds and observed players.

    Ball, possession and observed shares are over the in-play frames; completeness and speeds
    over the whole match.
    """
    frames = _frame_table(data)
    in_play = frames[frames["in_play"]]
    bounds = frames.groupby("period")["frame"].agg(["min", "max"])

    positions = data.positions
    players = positions[(positions["team"] != BALL).to_numpy()]
    players = players[
        np.isin(
            _key(players["period"], players["frame"]), _key(in_play["period"], in_play["frame"])
        )
    ]
    has_flag = positions["observed"].notna().any()
    observed = players["observed"].dropna().to_numpy(dtype=bool) if has_flag else []

    return {
        "frame_completeness": len(frames) / int((bounds["max"] - bounds["min"] + 1).sum()),
        "in_play_minutes": len(in_play) / data.frame_rate / 60,
        "ball_present_share": _share(in_play["ball"]),
        "possession_known_share": _share(in_play["possession"].notna()),
        "speed_violation_share": _share(_speed_pairs(data)[1]),
        "observed_share": _share(observed),
    }


def _transitions(frames: pd.DataFrame, rate: float) -> list[bool]:
    """Whether each counted change of possession has a usable window after it."""
    good = (frames["shape"] & frames["ball"]).to_numpy()
    number = frames["frame"].to_numpy()
    results = []
    for _, stretch in frames[frames["in_play"]].groupby("stretch"):
        known = stretch["possession"].dropna()
        if known.empty:
            continue
        owner = known.iloc[0]
        spells = (known != known.shift()).cumsum()
        stretch_end = stretch.index[-1] + 1
        for _, spell in known.groupby(spells):
            first, last = spell.index[0], spell.index[-1]
            held = (number[last] - number[first] + 1) / rate
            if spell.iloc[0] == owner or held < TRANSITION_MIN_HOLD_S:
                continue
            owner = spell.iloc[0]
            limit = number[first] + round(TRANSITION_WINDOW_S * rate)
            end = first + np.searchsorted(number[first:stretch_end], limit)
            if (number[end - 1] - number[first] + 1) / rate >= TRANSITION_MIN_WINDOW_S:
                results.append(bool(good[first:end].mean() >= TRANSITION_MIN_USABLE))
    return results


def usable_shares(data: TrackingData, include_estimated: bool = False) -> dict[str, float]:
    """Share of usable units per analysis; nan when a match has no unit.

    `include_estimated` counts every row as present: for comparison only, no verdict.
    """
    frames = _frame_table(data, include_estimated)
    in_play = frames[frames["in_play"]]
    phases = in_play["shape"] & in_play["ball"] & in_play["possession"].notna()
    return {
        "shape": _share(in_play["shape"]),
        "distances": _share(in_play["distances"]),
        "transitions": _share(_transitions(frames, data.frame_rate)),
        "phases": _share(phases),
    }


def _verdict(share: float) -> str:
    if share >= RELIABLE_SHARE:
        return "reliable"
    return "limited" if share >= LIMITED_SHARE else "excluded"  # nan is excluded


def match_verdicts(shares: dict[str, float], quality: dict[str, float]) -> dict[str, str]:
    capped = (
        quality["frame_completeness"] < MIN_COMPLETENESS
        or quality["speed_violation_share"] > MAX_VIOLATION_SHARE
    )
    verdicts = {analysis: _verdict(share) for analysis, share in shares.items()}
    if capped:
        verdicts = {a: "limited" if v == "reliable" else v for a, v in verdicts.items()}
    return verdicts


def source_verdict(verdicts: Sequence[str]) -> str:
    """The best verdict reached by at least 80% of the matches."""
    if not verdicts:
        raise ValueError("source_verdict: no match")
    ranks = [_VERDICTS.index(verdict) for verdict in verdicts]
    for rank in (2, 1):
        if sum(r >= rank for r in ranks) / len(ranks) >= SOURCE_MIN_MATCH_SHARE:
            return _VERDICTS[rank]
    return _VERDICTS[0]


def propose_demos(rows: list[dict]) -> list[dict]:
    """For each team with at least three matches in one source, the four (or three) to show.

    `rows` have `source`, `match_id`, `home`, `away`, `verdicts` and `shares` per analysis.
    The matches with the most "reliable" verdicts come first, then the higher mean of the
    shares (a share without units, null or nan, is left out of the mean), then the match id.
    """
    teams: dict[tuple[str, str], list[tuple[int, float, str]]] = {}
    for row in rows:
        shares = [s for s in row["shares"].values() if s is not None and not np.isnan(s)]
        reliable = sum(verdict == "reliable" for verdict in row["verdicts"].values())
        summary = (reliable, float(np.mean(shares)) if shares else 0.0, row["match_id"])
        for team in (row["home"], row["away"]):
            teams.setdefault((row["source"], team), []).append(summary)

    demos = []
    for (source, team), matches in teams.items():
        if len(matches) < DEMO_MIN_MATCHES:
            continue
        chosen = sorted(matches, key=lambda m: (-m[0], -m[1], m[2]))[:DEMO_MAX_MATCHES]
        demos.append(
            {
                "source": source,
                "team": team,
                "match_ids": [match_id for _, _, match_id in chosen],
                "n_reliable": sum(reliable for reliable, _, _ in chosen),
                "mean_share": float(np.mean([share for _, share, _ in chosen])),
            }
        )
    return sorted(
        demos, key=lambda d: (d["source"], -d["n_reliable"], -d["mean_share"], d["team"])
    )


def _moment_minutes(data: TrackingData) -> pd.DataFrame:
    """Finished clock minutes of a period with enough play, measured on their in-play frames."""
    frames = _frame_table(data)
    length = round(60 * data.frame_rate)
    frames["minute"] = frames["tick"] // length
    finished = frames.groupby("period")["tick"].max()

    in_play = frames[frames["in_play"]]
    minutes = in_play.groupby(["period", "minute"], as_index=False).agg(
        play_frames=("frame", "size"), usable_share=("distances", "mean")
    )
    complete = (minutes["minute"] + 1) * length - 1 <= minutes["period"].map(finished)
    enough = minutes["play_frames"] >= round(MIN_MOMENT_PLAY_S * data.frame_rate)
    minutes = minutes[enough & complete].copy()

    # A comparison counts if both of its ends are in play; it belongs to the minute it starts in.
    starts, fast = _speed_pairs(data)
    starts = starts[fast]
    play = _key(in_play["period"], in_play["frame"])
    first = _key(starts["period"], starts["frame"])
    both = np.isin(first, play) & np.isin(first + round(SPEED_LAG_S * data.frame_rate), play)
    minute_of = dict(zip(play, zip(in_play["period"], in_play["minute"])))
    moves = Counter(minute_of[key] for key in first[both])
    minutes["fast_moves"] = np.array(
        [moves[(p, m)] for p, m in zip(minutes["period"], minutes["minute"])], dtype=int
    )
    return minutes


def review_moments(data: TrackingData, n: int = 3) -> pd.DataFrame:
    """Up to `n` worst, median and best minutes of play, ranked on "distances".

    A minute is a candidate if it is a finished clock minute of its period with at least
    `MIN_MOMENT_PLAY_S` in play; its share and its `fast_moves` use the in-play frames only.
    At equal share "worst" takes the minute with more fast moves first and "best" the one with
    fewer, "median" ignores them; then the earlier minute comes first. A minute appears once;
    a match with few candidates shares them among the three kinds.
    """
    minutes = _moment_minutes(data)
    median = minutes["usable_share"].median()
    minutes["distance"] = (minutes["usable_share"] - median).abs()

    def ranked(*columns: str, ascending: tuple[bool, ...]) -> list:
        return minutes.sort_values(
            [*columns, "period", "minute"], ascending=[*ascending, True, True]
        ).index.tolist()

    order = {
        "worst": ranked("usable_share", "fast_moves", ascending=(True, False)),
        "best": ranked("usable_share", "fast_moves", ascending=(False, True)),
        "median": ranked("distance", ascending=(True,)),
    }
    # With fewer than 3n minutes each kind still gets its part of them.
    total = min(len(minutes), len(order) * n)
    chosen: dict = {}
    for position, (kind, candidates) in enumerate(order.items()):
        quota = len(range(position, total, len(order)))
        for index in [i for i in candidates if i not in chosen][:quota]:
            chosen[index] = kind

    rows = [
        (
            minutes.at[i, "period"],
            minutes.at[i, "minute"] * 60.0,
            (minutes.at[i, "minute"] + 1) * 60.0,
            minutes.at[i, "usable_share"],
            minutes.at[i, "fast_moves"],
            k,
        )
        for kind in ("worst", "median", "best")
        for i, k in chosen.items()
        if k == kind
    ]
    moments = pd.DataFrame(rows, columns=list(_MOMENT_COLUMNS))
    return moments.astype({"fast_moves": int})
