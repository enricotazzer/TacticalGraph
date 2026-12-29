"""Common tracking format and SkillCorner reader, on a synthetic match in the real structure."""

from __future__ import annotations

import json
from dataclasses import replace

import pandas as pd
import pytest

from tacticalgraph.tracking.schema import load, save, validate
from tacticalgraph.tracking.skillcorner import read_skillcorner

HOME, AWAY = 100, 200
CORNERS = ("top_left", "bottom_left", "bottom_right", "top_right")
VIEW = [-40.0, 34.0, -20.0, -30.0, 20.0, -30.0, 40.0, 34.0]


def _player(player_id, team_id, number, acronym, group, name):
    return {
        "id": player_id,
        "team_id": team_id,
        "number": number,
        "short_name": name,
        "player_role": {"acronym": acronym, "position_group": group},
    }


META = {
    "id": 1,
    "pitch_length": 104,
    "pitch_width": 68,
    "home_team": {"id": HOME},
    "away_team": {"id": AWAY},
    "match_periods": [
        {"period": 1, "start_frame": 10, "end_frame": 12},
        {"period": 2, "start_frame": 30, "end_frame": 30},
    ],
    "players": [
        _player(10, HOME, 9, "CF", "Center Forward", "A. Nine"),
        _player(11, HOME, 1, "GK", "Other", "B. Keeper"),
        _player(20, AWAY, 4, "LCB", "Central Defender", "C. Back"),
        _player(21, AWAY, 18, "SUB", "Other", "D. Bench"),
    ],
}


def _frame(frame, period, players=(), ball=(None, None, None, None), group=None, view=None):
    keys = [f"{axis}_{corner}" for corner in CORNERS for axis in ("x", "y")]
    return {
        "frame": frame,
        "timestamp": None,
        "period": period,
        "ball_data": dict(zip(("x", "y", "z", "is_detected"), ball)),
        "possession": {"player_id": None, "group": group},
        "image_corners_projection": dict(zip(keys, view or [None] * 8)),
        "player_data": [
            {"x": x, "y": y, "player_id": i, "is_detected": seen} for i, x, y, seen in players
        ],
    }


def _players(detected):
    return [(10, 12.5, -3.25, detected), (11, -50.0, 0.5, False), (20, 51.5, 33.0, detected)]


FRAMES = [
    _frame(0, None),  # before kickoff: no period, not part of the match
    _frame(10, 1, _players(True), ball=(0.5, 0.25, 0.1, True), group="home team", view=VIEW),
    _frame(11, 1),  # replay: nothing detected at all
    _frame(12, 1, _players(False), ball=(1.0, 2.0, 0.2, False), group="away team"),
    _frame(30, 2, _players(True), ball=(1.0, 2.0, 0.2, True), group="home team", view=VIEW),
]


def write_match(directory, meta=META, frames=FRAMES, match_id="1"):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{match_id}_match.json").write_text(json.dumps(meta))
    (directory / f"{match_id}_tracking_extrapolated.jsonl").write_text(
        "".join(json.dumps(frame) + "\n" for frame in frames)
    )
    # Half-open intervals, as in the real files: contiguous phases share the boundary frame.
    pd.DataFrame(
        {"frame_start": [10, 30], "frame_end": [12, 40], "period": [1, 2]}
    ).to_csv(directory / f"{match_id}_phases_of_play.csv", index=False)
    return directory


@pytest.fixture
def sample(tmp_path):
    return read_skillcorner(write_match(tmp_path / "raw"), "1")


def test_estimated_players_stay_marked(sample):
    assert sample.positions["observed"].isin([True, False]).all()
    assert (~sample.positions["observed"]).any()
    first = sample.positions.query("frame == 10 and team != 'ball'").set_index("player_id")
    assert first.loc[["10", "11", "20"], "observed"].tolist() == [True, False, True]


def test_a_frame_without_detections_is_kept(sample):
    assert len(sample.frames) == 4
    assert sample.frames["frame"].tolist() == [10, 11, 12, 30]
    assert sample.positions.query("frame == 11").empty


def test_pitch_is_not_rescaled(sample):
    assert (sample.pitch_length, sample.pitch_width) == (104.0, 68.0)
    assert sample.positions.query("player_id == '10'")["x"].iloc[0] == pytest.approx(12.5)
    assert sample.positions.query("player_id == '10'")["y"].iloc[0] == pytest.approx(-3.25)


def test_play_comes_from_the_phase_intervals(sample):
    assert sample.frames["in_play"].tolist() == [True, True, False, True]


def test_time_restarts_in_each_period(sample):
    assert sample.frame_rate == 10.0
    assert sample.frames["time_s"].tolist() == pytest.approx([0.0, 0.1, 0.2, 0.0])


def test_possession_names_the_side(sample):
    possession = sample.frames["possession"]
    assert possession.iloc[[0, 2, 3]].tolist() == ["home", "away", "home"]
    assert pd.isna(possession.iloc[1])


def test_view_is_the_four_corners_or_null(sample):
    assert sample.frames["view"].iloc[0] == VIEW
    assert sample.frames["view"].iloc[1] is None


def test_the_ball_is_a_row_only_when_it_has_a_position(sample):
    ball = sample.positions.query("team == 'ball'")
    assert ball["player_id"].tolist() == ["ball"] * 3
    assert ball["frame"].tolist() == [10, 12, 30]
    assert ball["observed"].tolist() == [True, False, True]
    assert ball["z"].iloc[0] == pytest.approx(0.1)
    assert sample.positions.query("team != 'ball'")["z"].isna().all()


def test_players_carry_side_shirt_and_role(sample):
    players = sample.players.set_index("player_id")
    assert players["team"].to_dict() == {"10": "home", "11": "home", "20": "away", "21": "away"}
    assert players.loc["10", ["name", "shirt", "role"]].tolist() == ["A. Nine", 9, "FWD"]
    assert players.loc["11", "role"] == "GK"
    assert players.loc["20", "role"] == "DEF"
    assert pd.isna(players.loc["21", "role"])


def test_a_player_missing_from_the_match_file_is_named(tmp_path):
    meta = {**META, "players": META["players"][1:]}
    with pytest.raises(ValueError, match="10"):
        read_skillcorner(write_match(tmp_path, meta=meta), "1")


def test_validate_rejects_a_duplicate_player(sample):
    with pytest.raises(ValueError, match="duplicate"):
        validate(replace(sample, positions=pd.concat([sample.positions, sample.positions.iloc[:1]])))


def test_validate_rejects_a_missing_column(sample):
    with pytest.raises(ValueError, match="columns"):
        validate(replace(sample, positions=sample.positions.drop(columns="z")))


def test_validate_rejects_a_wrong_type(sample):
    with pytest.raises(ValueError, match="dtype"):
        validate(replace(sample, positions=sample.positions.astype({"x": "float64"})))


def test_validate_rejects_an_unknown_team(sample):
    positions = sample.positions.copy()
    positions.loc[positions.index[0], "team"] = "referee"
    with pytest.raises(ValueError, match="team"):
        validate(replace(sample, positions=positions))


def test_validate_rejects_a_position_without_its_frame(sample):
    with pytest.raises(ValueError, match="frame"):
        validate(replace(sample, frames=sample.frames.iloc[1:]))


def test_validate_rejects_a_player_not_in_the_list(sample):
    with pytest.raises(ValueError, match="players"):
        validate(replace(sample, players=sample.players.iloc[1:]))


def test_save_and_load_round_trip(sample, tmp_path):
    save(sample, tmp_path / "out")
    again = load(tmp_path / "out")

    for table in ("positions", "frames", "players"):
        pd.testing.assert_frame_equal(getattr(again, table), getattr(sample, table))
    assert again.frames["view"].iloc[0] == VIEW  # a list again, not an array
    for name in ("source", "match_id", "frame_rate", "pitch_length", "pitch_width"):
        assert getattr(again, name) == getattr(sample, name)


def test_meta_is_the_last_file_written(sample, tmp_path, monkeypatch):
    save(sample, tmp_path)  # an earlier, complete build

    def unplugged(*args, **kwargs):
        raise OSError("drive unplugged")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", unplugged)

    with pytest.raises(OSError):
        save(sample, tmp_path)
    assert not (tmp_path / "meta.json").exists()


def test_validate_rejects_a_duplicate_frame(sample):
    frames = pd.concat([sample.frames, sample.frames.iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        validate(replace(sample, frames=frames))


def test_validate_rejects_a_view_that_is_not_four_corners(sample):
    frames = sample.frames.copy()
    frames["view"] = pd.Series([VIEW[:6], None, None, None], index=frames.index, dtype=object)
    with pytest.raises(ValueError, match="view"):
        validate(replace(sample, frames=frames))


@pytest.mark.parametrize(
    "table, column, value",
    [
        ("players", "team", "referee"),
        ("players", "role", "COACH"),
        ("frames", "possession", "ball"),
    ],
)
def test_validate_rejects_an_unknown_value(sample, table, column, value):
    broken = getattr(sample, table).copy()
    broken.loc[broken.index[0], column] = value
    with pytest.raises(ValueError, match=f"unknown {column}"):
        validate(replace(sample, **{table: broken}))


def _read(tmp_path, frames):
    return read_skillcorner(write_match(tmp_path, frames=frames), "1")


@pytest.mark.parametrize("ball", [(1.0, None, None, True), (None, 2.0, None, True)])
def test_a_ball_with_one_coordinate_is_not_a_row(tmp_path, ball):
    data = _read(tmp_path, [_frame(10, 1, ball=ball)])
    assert data.positions.empty


def test_a_ball_without_height_keeps_its_position(tmp_path):
    data = _read(tmp_path, [_frame(10, 1, ball=(1.0, 2.0, None, True))])
    assert data.positions[["x", "y"]].iloc[0].tolist() == [1.0, 2.0]
    assert pd.isna(data.positions["z"].iloc[0])


def test_a_polygon_with_one_null_corner_is_null(tmp_path):
    data = _read(tmp_path, [_frame(10, 1, view=[*VIEW[:7], None])])
    assert data.frames["view"].iloc[0] is None


@pytest.mark.parametrize("frames", [[], [_frame(0, None)]], ids=["empty file", "no period"])
def test_tracking_without_frames_is_refused(tmp_path, frames):
    with pytest.raises(ValueError, match="no frame"):
        _read(tmp_path, frames)


def test_phases_without_rows_are_refused(tmp_path):
    write_match(tmp_path)
    (tmp_path / "1_phases_of_play.csv").write_text("frame_start,frame_end,period\n")
    with pytest.raises(ValueError, match="phase"):
        read_skillcorner(tmp_path, "1")
