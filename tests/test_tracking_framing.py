"""Camera framing measures, on a small synthetic match."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from tacticalgraph.tracking.framing import (
    blackouts,
    observed_by_role,
    observed_by_zone,
    visible_area_share,
)
from tacticalgraph.tracking.schema import COLUMNS, TrackingData, validate

RATE = 10
FRAMES = 100  # 10 s

# id -> (team, role, x, y): on a 105x68 pitch, a third is 35 m long and a channel 22.7 m wide.
PLAYERS = {
    "h0": ("home", "GK", -50.0, 0.0),  # left third, centre
    "h1": ("home", "DEF", -20.0, 20.0),  # left third, top
    "a0": ("away", "FWD", 0.0, -20.0),  # middle third, bottom
    "a1": ("away", "MID", 40.0, 0.0),  # right third, centre
}


def _table(name, columns):
    return pd.DataFrame(
        {column: pd.Series(columns[column], dtype=dtype) for column, dtype in COLUMNS[name].items()}
    )


def make_match() -> TrackingData:
    """Four observed players and the ball, always in play, home in possession."""
    frame = np.arange(FRAMES)
    objects = {**PLAYERS, "ball": ("ball", None, 0.0, 0.0)}
    positions = _table(
        "positions",
        {
            "period": np.ones(FRAMES * len(objects), dtype="int8"),
            "frame": np.tile(frame, len(objects)),
            "team": np.repeat([v[0] for v in objects.values()], FRAMES),
            "player_id": np.repeat(list(objects), FRAMES),
            "x": np.repeat([v[2] for v in objects.values()], FRAMES),
            "y": np.repeat([v[3] for v in objects.values()], FRAMES),
            "z": np.full(FRAMES * len(objects), np.nan),
            "observed": np.ones(FRAMES * len(objects), dtype=bool),
        },
    )
    frames = _table(
        "frames",
        {
            "period": np.ones(FRAMES, dtype="int8"),
            "frame": frame,
            "time_s": frame / RATE,
            "in_play": np.ones(FRAMES, dtype=bool),
            "possession": ["home"] * FRAMES,
            "view": [None] * FRAMES,
        },
    )
    players = _table(
        "players",
        {
            "team": [v[0] for v in PLAYERS.values()],
            "player_id": list(PLAYERS),
            "name": list(PLAYERS),
            "shirt": [1, 2, 1, 2],
            "role": [v[1] for v in PLAYERS.values()],
        },
    )
    return validate(TrackingData("skillcorner", "1", RATE, 105.0, 68.0, positions, frames, players))


@pytest.fixture
def sample():
    return make_match()


def _with_view(data, corners):
    frames = data.frames.copy()
    frames["view"] = pd.Series([corners] * len(frames), dtype=object)
    return validate(replace(data, frames=frames))


def _unobserved(data, mask):
    positions = data.positions.copy()
    positions.loc[mask, "observed"] = False
    return replace(data, positions=positions)


def _with_frames(data, column, mask, value):
    frames = data.frames.copy()
    frames.loc[mask, column] = value
    return replace(data, frames=frames)


def _replay(data, first=30, last=59):
    """No player detected from frame `first` to `last`; the ball stays observed."""
    positions = data.positions
    return _unobserved(
        data, positions["frame"].between(first, last) & (positions["team"] != "ball")
    )


# Corners in ring order: top left, bottom left, bottom right, top right.
LEFT_HALF = [-52.5, 34.0, -52.5, -34.0, 0.0, -34.0, 0.0, 34.0]
EVERYWHERE = [-200.0, 100.0, -200.0, -100.0, 200.0, -100.0, 200.0, 100.0]


# --- visible area ----------------------------------------------------------------------


def test_a_polygon_over_half_the_pitch_is_one_half(sample):
    share = visible_area_share(_with_view(sample, LEFT_HALF))
    assert share.to_numpy() == pytest.approx(0.5, abs=0.02)


def test_a_polygon_outside_the_pitch_does_not_exceed_one(sample):
    share = visible_area_share(_with_view(sample, EVERYWHERE))
    assert share.to_numpy() == pytest.approx(1.0)


def test_a_missing_polygon_is_nan_not_zero(sample):
    share = visible_area_share(sample)
    assert len(share) == 10
    assert share.isna().all()


def test_the_area_is_sampled_once_per_second_of_play(sample):
    data = _with_frames(sample, "in_play", sample.frames["frame"].between(20, 49), False)
    share = visible_area_share(_with_view(data, LEFT_HALF))
    assert share.index.names == ["period", "frame"]
    assert share.index.get_level_values("frame").tolist() == [0, 10, 50, 60, 70, 80, 90]


# --- observed players ------------------------------------------------------------------


def test_observed_share_by_zone(sample):
    hidden = (sample.positions["player_id"] == "h1") & (sample.positions["frame"] < 25)
    table = observed_by_zone(_unobserved(sample, hidden))
    assert list(table.columns) == ["third", "channel", "n", "observed_share"]
    assert len(table) == 9
    zones = table.set_index(["third", "channel"])
    assert zones.loc[("left", "top")].tolist() == [FRAMES, 0.75]
    assert zones.loc[("left", "centre")].tolist() == [FRAMES, 1.0]
    assert zones.loc[("middle", "bottom")].tolist() == [FRAMES, 1.0]
    assert zones.loc[("right", "centre")].tolist() == [FRAMES, 1.0]  # the ball is not a player
    assert zones.loc[("middle", "centre"), "n"] == 0
    assert np.isnan(zones.loc[("middle", "centre"), "observed_share"])


def test_a_position_off_the_pitch_belongs_to_the_nearest_zone(sample):
    positions = sample.positions.copy()
    positions.loc[positions["player_id"] == "a1", ["x", "y"]] = [60.0, -40.0]
    zones = observed_by_zone(replace(sample, positions=positions)).set_index(["third", "channel"])
    assert zones.loc[("right", "bottom"), "n"] == FRAMES


def test_zones_count_play_only(sample):
    data = _with_frames(sample, "in_play", sample.frames["frame"] >= 40, False)
    assert observed_by_zone(data)["n"].sum() == 4 * 40


def test_observed_share_by_role_and_possession(sample):
    data = _with_frames(sample, "possession", sample.frames["frame"] >= 60, "away")
    hidden = (data.positions["player_id"] == "h1") & (data.positions["frame"] >= 80)
    table = observed_by_role(_unobserved(data, hidden))
    assert list(table.columns) == ["role", "in_possession", "n", "observed_share"]
    assert len(table) == 8  # four roles, with and without the ball
    rows = table.set_index(["role", "in_possession"])
    assert rows.loc[("DEF", True)].tolist() == [60, 1.0]  # home has the ball
    assert rows.loc[("DEF", False)].tolist() == [40, 0.5]
    assert rows.loc[("FWD", True)].tolist() == [40, 1.0]  # away has the ball
    assert rows.loc[("FWD", False)].tolist() == [60, 1.0]


def test_unknown_possession_counts_on_neither_side(sample):
    data = _with_frames(sample, "possession", sample.frames["frame"] < 30, None)
    assert observed_by_role(data)["n"].sum() == 4 * 70


def test_possession_is_carried_inside_a_stretch(sample):
    data = _with_frames(sample, "possession", sample.frames["frame"] >= 30, None)
    assert observed_by_role(data)["n"].sum() == 4 * FRAMES


def test_a_player_without_a_role_has_a_row_of_its_own(sample):
    players = sample.players.copy()
    players.loc[players["player_id"] == "a1", "role"] = None
    table = observed_by_role(replace(sample, players=players))
    rows = table.set_index(["role", "in_possession"])
    assert rows.loc[("unknown", False), "n"] == FRAMES
    assert rows.loc[("MID", False), "n"] == 0


# --- blackouts -------------------------------------------------------------------------


def test_a_replay_is_one_blackout(sample):
    table = blackouts(_replay(sample))
    assert list(table.columns) == ["period", "start_s", "duration_s"]
    assert len(table) == 1
    assert table.iloc[0].tolist() == pytest.approx([1, 3.0, 3.0], abs=0.1)


def test_frames_without_any_row_are_a_blackout_too(sample):
    positions = sample.positions
    empty = positions["frame"].between(30, 59)
    table = blackouts(replace(sample, positions=positions[~empty]))
    assert table["duration_s"].tolist() == pytest.approx([3.0])


def test_a_stoppage_is_not_a_blackout(sample):
    data = _with_frames(_replay(sample), "in_play", sample.frames["frame"].between(30, 59), False)
    assert blackouts(data).empty
    assert list(blackouts(data).columns) == ["period", "start_s", "duration_s"]


@pytest.mark.parametrize("last, rows", [(38, 0), (39, 1)])
def test_a_blackout_lasts_at_least_one_second(sample, last, rows):
    assert len(blackouts(_replay(sample, 30, last))) == rows


def test_a_new_period_splits_a_blackout(sample):
    data = _replay(sample)
    second = data.frames["frame"] >= 45
    positions, frames = data.positions.copy(), data.frames.copy()
    positions.loc[positions["frame"] >= 45, "period"] = 2
    frames.loc[second, "period"] = 2
    frames.loc[second, "time_s"] -= 4.5
    table = blackouts(validate(replace(data, positions=positions, frames=frames)))
    assert table["period"].tolist() == [1, 2]
    assert table["start_s"].tolist() == pytest.approx([3.0, 0.0])
    assert table["duration_s"].tolist() == pytest.approx([1.5, 1.5])


# --- sources without the flag ----------------------------------------------------------


@pytest.mark.parametrize("measure", [observed_by_zone, observed_by_role, blackouts])
def test_a_source_without_the_flag_is_refused(sample, measure):
    positions = sample.positions.copy()
    positions["observed"] = pd.array([None] * len(positions), dtype="boolean")
    with pytest.raises(ValueError, match="idsse"):
        measure(replace(sample, source="idsse", positions=positions))


def test_a_player_without_coordinates_is_in_no_zone(sample):
    positions = sample.positions.copy()
    positions.loc[positions["player_id"] == "h0", "x"] = np.nan
    table = observed_by_zone(replace(sample, positions=positions))
    assert table["n"].sum() == 3 * FRAMES


def test_a_polygon_of_nan_is_nan_not_zero(sample):
    frames = sample.frames.copy()
    frames["view"] = pd.Series([[np.nan] * 8] * FRAMES, dtype=object)
    assert visible_area_share(replace(sample, frames=frames)).isna().all()


def test_one_missing_corner_is_enough_for_nan(sample):
    corners = [np.nan, *LEFT_HALF[1:]]
    assert visible_area_share(_with_view(sample, corners)).isna().all()
