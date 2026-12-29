"""Event readers, on small synthetic DFL XML and SkillCorner CSV files."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from tacticalgraph.tracking.events import KINDS, read_events
from tacticalgraph.tracking.schema import COLUMNS, TrackingData, validate

# --- synthetic tracking -----------------------------------------------------------------


def _table(name, columns):
    return pd.DataFrame(
        {column: pd.Series(columns[column], dtype=dtype) for column, dtype in COLUMNS[name].items()}
    )


def _data(source, rate, periods, stopped=()):
    """Frames of each (period, first, last); the home keeper on the left, the away on the right
    in the first period, the other way round in the second. `stopped` are (first, last) frames
    out of play."""
    period = np.concatenate([np.full(b - a + 1, p) for p, a, b in periods])
    frame = np.concatenate([np.arange(a, b + 1) for _, a, b in periods])
    first = {p: a for p, a, _ in periods}
    in_play = np.ones(len(frame), dtype=bool)
    for a, b in stopped:
        in_play &= ~((frame >= a) & (frame <= b))
    rows = []
    for team, side in (("home", -1.0), ("away", 1.0)):
        rows.append(
            pd.DataFrame(
                {
                    "period": period,
                    "frame": frame,
                    "team": team,
                    "player_id": f"{team}-gk",
                    "x": np.where(period == 1, side, -side) * 45.0,
                    "y": 0.0,
                    "z": np.nan,
                    "observed": True,
                }
            )
        )
    positions = pd.concat(rows, ignore_index=True)
    return validate(
        TrackingData(
            source=source,
            match_id="M1",
            frame_rate=float(rate),
            pitch_length=105.0,
            pitch_width=68.0,
            positions=_table("positions", positions),
            frames=_table(
                "frames",
                {
                    "period": period,
                    "frame": frame,
                    "time_s": [(f - first[p]) / rate for p, f in zip(period, frame)],
                    "in_play": in_play,
                    "possession": [None] * len(frame),
                    "view": [None] * len(frame),
                },
            ),
            players=_table(
                "players",
                {
                    "team": ["home", "away"],
                    "player_id": ["home-gk", "away-gk"],
                    "name": ["h", "a"],
                    "shirt": [1, 1],
                    "role": ["GK", "GK"],
                },
            ),
        )
    )


def _found(events, kind=None):
    rows = events if kind is None else events[events["kind"] == kind]
    return list(zip(rows["kind"], rows["team"], rows["period"], rows["frame"], rows["approximate"]))


# --- IDSSE ------------------------------------------------------------------------------

RATE = 25
FIRST, SECOND = 10_000, 100_000
KICKOFF = {1: datetime(2023, 1, 1, 15, 0), 2: datetime(2023, 1, 1, 16, 0)}


def _stamp(period, frame):
    first = FIRST if period == 1 else SECOND
    return (KICKOFF[period] + timedelta(seconds=(frame - first) / RATE)).isoformat(
        timespec="milliseconds"
    ) + "+01:00"


def _event(period, frame, body, calculated=None, xy=(52.5, 34.0)):
    """An event whose manual `EventTime` is the time of `frame`."""
    extra = ""
    if calculated is not None:
        extra = (
            f' CalculatedFrame="{calculated}" CalculatedTimestamp="{_stamp(period, calculated)}"'
        )
    where = "" if xy is None else f' X-Position="{xy[0]}" Y-Position="{xy[1]}"'
    return f'<Event EventTime="{_stamp(period, frame)}"{where}{extra}>{body}</Event>'


def _shot(team="H", result="SavedShot", xg="0.1"):
    return f'<ShotAtGoal Team="{team}" xG="{xg}"><{result}/></ShotAtGoal>'


# One calculated frame in each period: what turns an EventTime into a frame number.
CLOCK = [
    _event(1, FIRST + 100, "<BallClaiming/>", calculated=FIRST + 100),
    _event(2, SECOND + 100, "<BallClaiming/>", calculated=SECOND + 100),
]


def _idsse(tmp_path, events, stopped=(), result="1:0", clock=CLOCK):
    teams = "".join(
        f'<Team TeamId="{i}" Role="{role}"/>' for i, role in (("H", "home"), ("A", "guest"))
    )
    (tmp_path / "DFL_02_01_matchinformation_X_DFL-MAT-M1.xml").write_text(
        f'<PutDataRequest><MatchInformation><General Result="{result}"/>'
        f"<Teams>{teams}</Teams></MatchInformation></PutDataRequest>"
    )
    (tmp_path / "DFL_03_02_events_raw_X_DFL-MAT-M1.xml").write_text(
        f"<PutDataRequest>{''.join([*clock, *events])}</PutDataRequest>"
    )
    data = _data("idsse", RATE, [(1, FIRST, FIRST + 3000), (2, SECOND, SECOND + 3000)], stopped)
    return read_events(tmp_path, data)


def test_a_shot_and_a_goal_use_the_calculated_frame(tmp_path):
    found = _idsse(
        tmp_path,
        [
            _event(1, FIRST + 500, _shot("H", xg="0.25"), calculated=FIRST + 450),
            _event(2, SECOND + 500, _shot("A", "SuccessfulShot"), calculated=SECOND + 600),
        ],
        result="0:1",
    )
    assert _found(found.events) == [
        ("shot", "home", 1, FIRST + 450, False),
        ("goal", "away", 2, SECOND + 600, False),
    ]
    assert found.events["xg"].tolist() == pytest.approx([0.25, 0.1])
    assert found.score == (0, 1)


def test_a_shot_without_calculated_frame_takes_the_event_time(tmp_path):
    found = _idsse(tmp_path, [_event(2, SECOND + 700, _shot("A"))])
    assert _found(found.events) == [("shot", "away", 2, SECOND + 700, True)]


@pytest.mark.parametrize(
    "tag, kind", [("CornerKick", "corner"), ("FreeKick", "free_kick"), ("Penalty", "penalty")]
)
def test_a_set_piece_takes_the_nearest_restart(tmp_path, tag, kind):
    # play resumes at FIRST + 460 (40 frames before EventTime) and at FIRST + 580
    stopped = [(FIRST + 400, FIRST + 459), (FIRST + 540, FIRST + 579)]
    found = _idsse(tmp_path, [_event(1, FIRST + 500, f'<{tag} Team="A"/>')], stopped)
    assert _found(found.events) == [(kind, "away", 1, FIRST + 460, False)]


@pytest.mark.parametrize("away_s, approximate", [(4.8, False), (5.2, True)])
def test_a_corner_without_a_restart_within_five_seconds_is_approximate(
    tmp_path, away_s, approximate
):
    restart = FIRST + 500 + round(away_s * RATE)
    found = _idsse(
        tmp_path,
        [_event(1, FIRST + 500, '<CornerKick Team="H"/>')],
        stopped=[(FIRST + 300, restart - 1)],
    )
    frame = FIRST + 500 if approximate else restart
    assert _found(found.events) == [("corner", "home", 1, frame, approximate)]


def test_a_penalty_goal_without_calculated_frame_is_at_the_restart(tmp_path):
    penalty = f'<Penalty Team="H">{_shot("H", "SuccessfulShot")}</Penalty>'
    found = _idsse(
        tmp_path, [_event(1, FIRST + 500, penalty)], stopped=[(FIRST + 400, FIRST + 524)]
    )
    assert sorted(_found(found.events)) == [
        ("goal", "home", 1, FIRST + 525, False),
        ("penalty", "home", 1, FIRST + 525, False),
    ]


def test_a_free_kick_shot_keeps_its_calculated_frame(tmp_path):
    free_kick = f'<FreeKick Team="H">{_shot("H")}</FreeKick>'
    found = _idsse(tmp_path, [_event(1, FIRST + 500, free_kick, calculated=FIRST + 510)])
    assert _found(found.events, "shot") == [("shot", "home", 1, FIRST + 510, False)]


def test_the_goal_distance_is_from_the_goal_of_the_opposing_keeper(tmp_path):
    # pitch 105 x 68; the away keeper is on the right in period 1, on the left in period 2
    found = _idsse(
        tmp_path,
        [
            _event(1, FIRST + 500, '<FreeKick Team="H"/>', xy=(85.0, 34.0)),
            _event(2, SECOND + 500, '<FreeKick Team="H"/>', xy=(85.0, 34.0)),
            _event(2, SECOND + 900, '<FreeKick Team="A"/>', xy=None),
            _event(2, SECOND + 950, '<CornerKick Team="A"/>', xy=(105.0, 68.0)),
        ],
    )
    distance = found.events["goal_distance"].tolist()
    assert distance[:2] == pytest.approx([20.0, 85.0])
    assert np.isnan(distance[2:]).all()


def test_a_period_without_a_calculated_frame_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="CalculatedFrame.*period 2"):
        _idsse(tmp_path, [_event(1, FIRST + 500, _shot())], clock=CLOCK[:1])


def test_a_source_without_events_is_refused(tmp_path):
    data = replace(_data("soccertrack", 25, [(1, 0, 10)]))
    with pytest.raises(ValueError, match="soccertrack"):
        read_events(tmp_path, data)


def test_kinds_go_from_most_to_least_important():
    assert KINDS == ("goal", "penalty", "shot", "corner", "free_kick")


# --- SkillCorner ------------------------------------------------------------------------

HOME, AWAY = 11, 22


def _possession(start, end, team=HOME, end_type="pass", before=None, after=None):
    return {
        "event_type": "player_possession",
        "frame_start": start,
        "frame_end": end,
        "team_id": team,
        "end_type": end_type,
        "game_interruption_before": before,
        "game_interruption_after": after,
    }


def _phase(start, end, team=HOME, goal=False, x=0.0, y=0.0):
    return {
        "frame_start": start,
        "frame_end": end,
        "team_in_possession_id": team,
        "team_possession_lead_to_goal": goal,
        "x_start": x,
        "y_start": y,
    }


def _skillcorner(tmp_path, possessions, phases=(), score=(1, 0)):
    meta = {
        "home_team": {"id": HOME},
        "away_team": {"id": AWAY},
        "home_team_score": score[0],
        "away_team_score": score[1],
    }
    (tmp_path / "M1_match.json").write_text(json.dumps(meta))
    # other event types carry the same columns and must be ignored
    other = {**_possession(1, 2, end_type="shot", after="goal_for"), "event_type": "off_ball_run"}
    pd.DataFrame([other, *possessions]).to_csv(tmp_path / "M1_dynamic_events.csv", index=False)
    pd.DataFrame(list(phases) or [_phase(0, 5)]).to_csv(
        tmp_path / "M1_phases_of_play.csv", index=False
    )
    data = _data("skillcorner", 10, [(1, 0, 3000), (2, 3010, 6000)])
    return read_events(tmp_path, data)


def test_a_shot_is_at_the_end_of_its_possession(tmp_path):
    found = _skillcorner(
        tmp_path,
        [_possession(100, 130, end_type="shot"), _possession(3100, 3140, AWAY, "shot")],
    )
    assert _found(found.events) == [
        ("shot", "home", 1, 130, False),
        ("shot", "away", 2, 3140, False),
    ]
    assert np.isnan(found.events["xg"]).all()
    assert found.score == (1, 0)


def test_a_goal_turns_its_shot_into_a_goal(tmp_path):
    found = _skillcorner(
        tmp_path,
        [_possession(100, 130, end_type="shot", after="goal_for")],
        [_phase(90, 140, goal=True)],
    )
    assert _found(found.events) == [("goal", "home", 1, 130, False)]


def test_a_goal_on_a_pass_is_a_goal(tmp_path):
    found = _skillcorner(tmp_path, [_possession(100, 130, AWAY, after="goal_for")])
    assert _found(found.events) == [("goal", "away", 1, 130, False)]


@pytest.mark.parametrize("end_type, team", [("shot", "home"), ("pass", "away")])
def test_goal_against_counts_for_the_shooter_or_else_for_the_opponent(tmp_path, end_type, team):
    # a shot labelled "goal_against" is a goal of the shooter (case of match 2016236)
    found = _skillcorner(
        tmp_path, [_possession(100, 130, end_type=end_type, after="goal_against")]
    )
    assert _found(found.events) == [("goal", team, 1, 130, False)]


def test_a_goal_repeated_on_the_next_possession_is_counted_once(tmp_path):
    found = _skillcorner(
        tmp_path,
        [
            _possession(100, 130, after="goal_for"),
            _possession(140, 150, after="goal_for"),  # repeated, 2 s later
            _possession(700, 710, AWAY, before="goal_against"),  # the kickoff
            _possession(800, 810, before="goal_for"),
        ],
    )
    assert _found(found.events) == [("goal", "home", 1, 130, False)]


def test_a_goal_seen_only_in_the_phases_is_the_last_shot_of_the_last_phase(tmp_path):
    found = _skillcorner(
        tmp_path,
        [
            _possession(100, 110, end_type="shot"),
            _possession(140, 150, end_type="shot"),
            _possession(160, 170, end_type="shot"),
            _possession(172, 174, AWAY, "shot"),
        ],
        [_phase(80, 120, goal=True), _phase(120, 180, goal=True)],
    )
    assert _found(found.events) == [
        ("shot", "home", 1, 110, False),
        ("shot", "home", 1, 150, False),
        ("goal", "home", 1, 170, False),
        ("shot", "away", 1, 174, False),
    ]


def test_a_goal_in_the_phases_without_a_shot_is_at_the_end_of_the_phase(tmp_path):
    found = _skillcorner(
        tmp_path,
        [_possession(100, 110, end_type="shot")],
        [_phase(120, 180, goal=True), _phase(300, 320, AWAY, goal=True)],
    )
    assert _found(found.events) == [
        ("shot", "home", 1, 110, False),
        ("goal", "home", 1, 180, True),
        ("goal", "away", 1, 320, True),
    ]


@pytest.mark.parametrize("name, kind", [("corner", "corner"), ("penalty", "penalty")])
def test_a_set_piece_starts_with_the_phase_that_follows(tmp_path, name, kind):
    found = _skillcorner(
        tmp_path,
        [_possession(100, 130, after=f"{name}_for")],
        [_phase(90, 130), _phase(190, 230)],
    )
    assert _found(found.events) == [(kind, "home", 1, 190, False)]


def test_an_against_interruption_is_the_opponents_set_piece(tmp_path):
    found = _skillcorner(
        tmp_path,
        [_possession(100, 130, after="free_kick_against")],
        [_phase(190, 230, AWAY)],
    )
    assert _found(found.events) == [("free_kick", "away", 1, 190, False)]


def test_before_and_after_of_one_stoppage_are_one_set_piece(tmp_path):
    found = _skillcorner(
        tmp_path,
        [
            _possession(100, 130, after="free_kick_for"),
            _possession(215, 220, before="free_kick_for"),  # the next phase, 2.5 s later
            _possession(505, 520, before="free_kick_for"),  # only "before": its own phase
        ],
        [_phase(190, 215), _phase(215, 260), _phase(500, 560)],
    )
    assert _found(found.events) == [
        ("free_kick", "home", 1, 190, False),
        ("free_kick", "home", 1, 500, False),
    ]


@pytest.mark.parametrize("second, count", [(289, 1), (290, 2)])
def test_two_equal_stoppages_are_one_under_ten_seconds(tmp_path, second, count):
    found = _skillcorner(
        tmp_path,
        [
            _possession(190, 195, before="corner_for"),
            _possession(second, second + 5, before="corner_for"),
        ],
        [_phase(190, second), _phase(second, 400)],
    )
    assert len(found.events) == count


def test_two_stoppages_of_different_teams_are_not_merged(tmp_path):
    found = _skillcorner(
        tmp_path,
        [
            _possession(190, 195, before="free_kick_for"),
            _possession(230, 235, AWAY, before="free_kick_for"),
        ],
        [_phase(190, 230), _phase(230, 300, AWAY)],
    )
    assert [(t, f) for _, t, _, f, _ in _found(found.events)] == [("home", 190), ("away", 230)]


def test_a_stoppage_repeated_at_the_next_kickoff_is_the_first_one(tmp_path):
    # the last free kick of a half is listed again 2.5 s of frames later, at the kickoff
    found = _skillcorner(
        tmp_path,
        [
            _possession(2980, 2985, after="free_kick_for"),
            _possession(3015, 3020, before="free_kick_for"),
        ],
        [_phase(2990, 3005), _phase(3015, 3050)],
    )
    assert _found(found.events) == [("free_kick", "home", 1, 2990, False)]


def test_the_free_kick_point_is_turned_towards_the_attack_of_the_taker(tmp_path):
    # pitch 105: the goal attacked by the phase team is at x = +52.5
    found = _skillcorner(
        tmp_path,
        [
            _possession(100, 130, after="free_kick_for"),
            _possession(400, 430, after="free_kick_for"),
            _possession(700, 730, after="free_kick_for"),
        ],
        [
            _phase(190, 230, x=32.5),
            _phase(490, 530, AWAY, x=32.5),  # oriented for the other team
            _phase(790, 830, x=np.nan, y=np.nan),
        ],
    )
    distance = found.events["goal_distance"].tolist()
    assert distance[:2] == pytest.approx([20.0, 85.0])
    assert np.isnan(distance[2])


def test_an_event_outside_the_frames_moves_to_the_nearest_one(tmp_path):
    found = _skillcorner(tmp_path, [_possession(2990, 3003, end_type="shot")])
    assert _found(found.events) == [("shot", "home", 1, 3000, True)]


@pytest.mark.parametrize(
    "second",
    [
        pytest.param([_phase(300, 360, goal=True)], id="same-team-not-contiguous"),
        pytest.param([_phase(180, 360, AWAY, goal=True)], id="contiguous-other-team"),
    ],
)
def test_two_attacks_that_lead_to_a_goal_are_two_goals(tmp_path, second):
    found = _skillcorner(tmp_path, [_possession(3100, 3110)], [_phase(120, 180, goal=True), *second])
    assert _found(found.events, "goal") == [
        ("goal", "home", 1, 180, True),
        ("goal", "home" if second[0]["team_in_possession_id"] == HOME else "away", 1, 360, True),
    ]


def test_a_shot_of_an_earlier_phase_of_the_attack_is_not_the_goal(tmp_path):
    found = _skillcorner(
        tmp_path,
        [_possession(100, 110, end_type="shot")],
        [_phase(80, 120, goal=True), _phase(120, 180, goal=True)],
    )
    assert _found(found.events) == [
        ("shot", "home", 1, 110, False),
        ("goal", "home", 1, 180, True),
    ]


def test_a_phase_that_starts_as_the_possession_ends_follows_it(tmp_path):
    found = _skillcorner(
        tmp_path,
        [_possession(100, 130, after="corner_for")],
        [_phase(90, 130), _phase(130, 200), _phase(250, 300)],
    )
    assert _found(found.events) == [("corner", "home", 1, 130, False)]


def test_one_calculated_frame_off_the_others_does_not_move_the_clock(tmp_path):
    # the second pair is two seconds off: its frame is 50 before what its time says
    off = (
        f'<Event EventTime="{_stamp(1, FIRST + 200)}" CalculatedFrame="{FIRST + 150}" '
        f'CalculatedTimestamp="{_stamp(1, FIRST + 200)}"><BallClaiming/></Event>'
    )
    clock = [*CLOCK, off, _event(1, FIRST + 300, "<BallClaiming/>", calculated=FIRST + 300)]
    found = _idsse(tmp_path, [_event(1, FIRST + 700, _shot())], clock=clock)
    assert _found(found.events) == [("shot", "home", 1, FIRST + 700, True)]
