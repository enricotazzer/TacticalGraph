"""IDSSE reader and its check against kloppy, on a synthetic match in the real structure."""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import replace

import pandas as pd
import pytest

from tacticalgraph.config import REPO_ROOT
from tacticalgraph.tracking import catalog
from tacticalgraph.tracking.idsse import read_idsse
from tacticalgraph.tracking.schema import load, validate

MATCH = "J00TEST"
HOME, AWAY, REFEREES = "DFL-CLU-000001", "DFL-CLU-000002", "referee"

# person id, shirt, short name, playing position (None for some substitutes)
SQUADS = {
    HOME: [("H1", 1, "A. Keeper", "TW"), ("H2", 9, "B. Nine", "STZ"), ("H3", 30, "C. Sub", None)],
    AWAY: [("A1", 22, "D. Keeper", "TW"), ("A2", 4, "E. Back", "IVL"), ("A3", 8, "F. Six", "DMR")],
}
# period -> (section, first frame number, kickoff time)
SECTIONS = {
    1: ("firstHalf", 10000, "2022-08-26T16:32:09"),
    2: ("secondHalf", 100000, "2022-08-26T17:34:58"),
}
# (period, offset) -> (ball possession, ball status)
BALL = {(1, 0): (1, 1), (1, 1): (2, 1), (2, 0): (2, 0), (2, 1): (1, 1)}
# team, person -> x, y in the first frame; each following frame moves 0.1 along x
PLAYERS = {
    (HOME, "H1"): (-50.0, 0.5),
    (HOME, "H2"): (12.5, -3.25),
    (AWAY, "A1"): (50.0, -1.0),
    (AWAY, "A2"): (20.0, 33.0),
    (REFEREES, "R1"): (0.0, 10.0),
}


def _match_information(pitch):
    teams = []
    for team_id, role in ((HOME, "home"), (AWAY, "guest")):
        players = "".join(
            f'<Player PersonId="{person}" ShirtNumber="{shirt}" FirstName="X" LastName="{name}" '
            f'Shortname="{name}" Starting="true" TeamLeader="false"'
            + (f' PlayingPosition="{position}"' if position else "")
            + " />"
            for person, shirt, name, position in SQUADS[team_id]
        )
        teams.append(
            f'<Team TeamId="{team_id}" TeamName="{role} FC" Role="{role}">'
            f"<Players>{players}</Players><TrainerStaff>"
            f'<Trainer PersonId="T" Role="headcoach" Shortname="T. Coach" />'
            f"</TrainerStaff></Team>"
        )
    return (
        '<?xml version="1.0" encoding="UTF-8"?><PutDataRequest><MatchInformation>'
        f'<General MatchId="DFL-MAT-{MATCH}" MatchDay="1" Result="1:0" '
        'KickoffTime="2022-08-26T16:32:08.100+00:00" />'
        f'<Environment PitchX="{pitch[0]:.2f}" PitchY="{pitch[1]:.2f}" />'
        f"<Teams>{''.join(teams)}</Teams>"
        '<Referees><Referee PersonId="R1" Role="referee" FirstName="X" LastName="Ref" '
        'Shortname="X. Ref" /></Referees>'
        '<OtherGameInformation TotalTimeFirstHalf="80" TotalTimeSecondHalf="80" />'
        "</MatchInformation></PutDataRequest>"
    )


def _frameset(period, team_id, person, frames):
    section = SECTIONS[period][0]
    return (
        f'<FrameSet GameSection="{section}" MatchId="DFL-MAT-{MATCH}" TeamId="{team_id}" '
        f'PersonId="{person}">{"".join(frames)}</FrameSet>'
    )


def _frame(period, offset, x, y, extra=""):
    _, first, kickoff = SECTIONS[period]
    return (
        f'<Frame N="{first + offset}" T="{kickoff}.{offset * 40:03d}+00:00" X="{x:.2f}" '
        f'Y="{y:.2f}" D="0.00" S="0.00" A="0.00" M="1"{extra}/>'
    )


def _positions(pitch):
    sets = []
    for period in SECTIONS:
        for (team_id, person), (x, y) in PLAYERS.items():
            frames = [_frame(period, i, x + 0.1 * i, y) for i in range(2)]
            sets.append(_frameset(period, team_id, person, frames))
        ball = [
            _frame(
                period,
                i,
                0.5 + i,
                0.25,
                f' Z="1.20" BallPossession="{BALL[period, i][0]}" BallStatus="{BALL[period, i][1]}"',
            )
            for i in range(2)
        ]
        sets.append(_frameset(period, "BALL", "DFL-OBJ-BALL", ball))
    return (
        '<?xml version="1.0" encoding="UTF-8"?><PutDataRequest><Positions>'
        f'<MetaData MatchId="DFL-MAT-{MATCH}" Type="pitch-size">'
        f'<PitchSize X="{pitch[0]:.2f}" Y="{pitch[1]:.2f}" /></MetaData>'
        f"{''.join(sets)}</Positions></PutDataRequest>"
    )


def write_match(directory, pitch=(105.0, 68.0), positions=None):
    directory.mkdir(parents=True, exist_ok=True)
    tail = f"DFL-COM-000002_DFL-MAT-{MATCH}.xml"
    (directory / f"DFL_02_01_matchinformation_{tail}").write_text(_match_information(pitch))
    name = f"DFL_04_03_positions_raw_observed_{tail}"
    (directory / name).write_text(_positions(pitch) if positions is None else positions)
    # exFAT leaves these next to every file; they are not XML.
    (directory / f"._{name}").write_bytes(b"\x00\x05\x16\x07")
    return directory


@pytest.fixture
def sample(tmp_path):
    return read_idsse(write_match(tmp_path / "raw"), MATCH)


def test_no_observed_flag_is_invented(sample):
    assert sample.positions["observed"].isna().all()


def test_referees_are_not_players(sample):
    assert set(sample.positions["team"]) == {"home", "away", "ball"}
    assert "R1" not in set(sample.players["player_id"])


def test_ball_status_and_possession_come_from_the_ball(sample):
    assert sample.frames["in_play"].tolist() == [True, True, False, True]
    assert sample.frames["possession"].tolist() == ["home", "away", "away", "home"]


def test_time_restarts_in_the_second_half(sample):
    assert sample.frame_rate == 25.0
    assert sample.frames["period"].tolist() == [1, 1, 2, 2]
    assert sample.frames["frame"].tolist() == [10000, 10001, 100000, 100001]
    assert sample.frames.groupby("period")["time_s"].min().tolist() == [0.0, 0.0]
    assert sample.frames["time_s"].tolist() == pytest.approx([0.0, 0.04, 0.0, 0.04])
    assert sample.frames["view"].isna().all()


def test_goalkeepers_have_their_role(sample):
    assert (sample.players.groupby("team")["role"].apply(lambda r: (r == "GK").sum()) >= 1).all()


def test_players_carry_side_shirt_and_role(sample):
    players = sample.players.set_index("player_id")
    assert players.loc["H2", ["team", "name", "shirt", "role"]].tolist() == [
        "home",
        "B. Nine",
        9,
        "FWD",
    ]
    assert players.loc["A2", ["team", "role"]].tolist() == ["away", "DEF"]
    assert players.loc["A3", "role"] == "MID"
    assert pd.isna(players.loc["H3", "role"])


def test_positions_are_in_metres_with_the_ball_height(sample):
    first = sample.positions.query("frame == 10001").set_index("player_id")
    assert first.loc["H2", ["x", "y"]].tolist() == pytest.approx([12.6, -3.25])
    assert first.loc["ball", ["x", "y", "z"]].tolist() == pytest.approx([1.5, 0.25, 1.2])
    assert pd.isna(first.loc["H2", "z"])
    assert len(sample.positions) == 4 * 5  # four players and the ball in four frames


def test_pitch_is_not_rescaled(tmp_path):
    data = read_idsse(write_match(tmp_path, pitch=(100.0, 64.0)), MATCH)
    assert (data.pitch_length, data.pitch_width) == (100.0, 64.0)
    assert data.positions.query("player_id == 'H2'")["x"].iloc[0] == pytest.approx(12.5)


def test_positions_without_frames_are_refused(tmp_path):
    empty = "<PutDataRequest><Positions></Positions></PutDataRequest>"
    with pytest.raises(ValueError, match="no frame"):
        read_idsse(write_match(tmp_path, positions=empty), MATCH)


def test_an_unknown_team_is_not_dropped_silently(tmp_path):
    positions = _positions((105.0, 68.0)).replace(f'TeamId="{AWAY}"', 'TeamId="DFL-CLU-XXXXXX"')
    with pytest.raises(ValueError, match="DFL-CLU-XXXXXX"):
        read_idsse(write_match(tmp_path, positions=positions), MATCH)


def test_a_truncated_file_is_an_error(tmp_path):
    positions = _positions((105.0, 68.0))
    with pytest.raises(SyntaxError):  # lxml's XMLSyntaxError
        read_idsse(write_match(tmp_path, positions=positions[: len(positions) // 2]), MATCH)


def test_a_missing_file_is_named(tmp_path):
    with pytest.raises(FileNotFoundError, match="matchinformation"):
        read_idsse(tmp_path, MATCH)


# --------------------------------------------------------------------------------------
# Scripts
# --------------------------------------------------------------------------------------


def _script(name):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    write_match(tmp_path / "raw" / "tracking" / "idsse")
    return tmp_path


def test_the_build_script_reads_idsse(root, monkeypatch):
    match = catalog.TrackingMatch("idsse", MATCH, "2022-08-26", "A", "B", ())
    monkeypatch.setattr(catalog, "matches", lambda source=None: (match,))
    monkeypatch.setattr(sys, "argv", ["build_tracking.py", "--source", "idsse"])

    assert _script("build_tracking").main() == 0
    assert validate(load(root / "tracking" / "idsse" / MATCH)).source == "idsse"


def _check(monkeypatch, script):
    monkeypatch.setattr(sys, "argv", ["check_tracking_reader.py", "--match", MATCH])
    return script.main()


def test_the_reader_agrees_with_kloppy(root, monkeypatch, capsys):
    assert _check(monkeypatch, _script("check_tracking_reader")) == 0
    out = capsys.readouterr().out
    # kloppy is limited to the first half: 2 frames, four players and the ball.
    assert "compared 10 positions in 2 frames of the first half" in out
    assert "median error: 0.0000 m" in out
    assert "max error: 0.0000 m" in out
    assert "peak memory: " in out


def _with_positions(script, monkeypatch, change):
    def broken(directory, match_id):
        data = read_idsse(directory, match_id)
        return replace(data, positions=change(data.positions))

    monkeypatch.setattr(script, "read_idsse", broken)


@pytest.mark.parametrize("column", ["x", "y", "z"])
def test_a_shifted_position_fails_the_check(root, monkeypatch, capsys, column):
    def shift(positions):
        positions = positions.copy()
        positions.loc[positions["player_id"] == "ball", column] += 0.5
        return positions

    script = _script("check_tracking_reader")
    _with_positions(script, monkeypatch, shift)

    assert _check(monkeypatch, script) == 1
    assert "max error: 0.5000 m" in capsys.readouterr().out


def test_a_lost_player_fails_the_check(root, monkeypatch, capsys):
    script = _script("check_tracking_reader")
    _with_positions(script, monkeypatch, lambda p: p[p["player_id"] != "H2"])

    assert _check(monkeypatch, script) == 1
    assert "only in kloppy: 2" in capsys.readouterr().out
