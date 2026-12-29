"""Highlights: actions cut around the events, on a synthetic match."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from tacticalgraph.tracking.highlights import highlights
from tests.test_tracking_quality import FRAMES, RATE, make_match

COLUMNS = [
    "period",
    "start_s",
    "event_s",
    "end_s",
    "team",
    "kind",
    "kinds",
    "approximate",
    "xg",
    "usable_share",
]


@pytest.fixture(scope="module")
def base():
    return make_match()


def _match(base, *away, stopped=()):
    """The home team has the ball, except in the `away` spans (seconds, end excluded)."""
    frames = base.frames.copy()
    time = frames["frame"].to_numpy() / RATE
    possession = np.full(len(frames), "home", dtype=object)
    for start, end in away:
        possession[(time >= start) & (time < end)] = "away"
    in_play = np.ones(len(frames), dtype=bool)
    for start, end in stopped:
        in_play[(time >= start) & (time < end)] = False
    frames["possession"] = possession
    frames["in_play"] = pd.Series(in_play, dtype="boolean").astype(frames["in_play"].dtype)
    return replace(base, frames=frames)


def _events(*rows):
    """(kind, second[, team[, extra]]) of the first period."""
    full = []
    for kind, second, *rest in rows:
        row = {
            "kind": kind,
            "team": rest[0] if rest else "home",
            "period": 1,
            "frame": round(second * RATE),
            "approximate": False,
            "xg": np.nan,
            "goal_distance": np.nan,
        }
        row.update(rest[1] if len(rest) > 1 else {})
        full.append(row)
    return pd.DataFrame(full)


def _spans(table):
    return [(row.start_s, row.event_s, row.end_s) for row in table.itertuples()]


def test_the_columns(base):
    table = highlights(_match(base), _events(("shot", 100)))
    assert list(table.columns) == COLUMNS
    assert highlights(_match(base), _events(("shot", 100)).iloc[:0]).columns.tolist() == COLUMNS


@pytest.mark.parametrize("lost, start", [(2, 88.0), (3, 92.0), (4, 92.0)])
def test_a_short_opposing_possession_does_not_break_the_action(base, lost, start):
    # the ball is won at 88 s, lost at 92 - lost, and the shot is at 100 s
    match = _match(base, (80, 88), (92 - lost, 92))
    assert _spans(highlights(match, _events(("shot", 100)))) == [(start, 100.0, 105.0)]


@pytest.mark.parametrize("won, start", [(98, 95.0), (88, 88.0), (50, 80.0)])
def test_a_shot_starts_between_five_and_twenty_seconds_before(base, won, start):
    match = _match(base, (won - 10, won))
    assert _spans(highlights(match, _events(("goal", 100)))) == [(start, 100.0, 105.0)]


@pytest.mark.parametrize("kwargs", [{"away": [(70, 200)]}, {"stopped": [(99, 101)]}])
def test_a_shot_without_possession_starts_ten_seconds_before(base, kwargs):
    match = _match(base, *kwargs.get("away", []), stopped=kwargs.get("stopped", ()))
    assert _spans(highlights(match, _events(("shot", 100)))) == [(90.0, 100.0, 105.0)]


@pytest.mark.parametrize("kind", ["shot", "goal"])
def test_a_goal_like_a_shot_starts_ten_seconds_before_without_possession(base, kind):
    match = _match(base, (70, 200))
    assert _spans(highlights(match, _events((kind, 100)))) == [(90.0, 100.0, 105.0)]


@pytest.mark.parametrize("lost, end", [(101, 108.0), (110, 112.0), (150, 120.0)])
def test_a_set_piece_ends_two_seconds_after_the_possession(base, lost, end):
    match = _match(base, (lost, 200))
    assert _spans(highlights(match, _events(("corner", 100)))) == [(98.0, 100.0, end)]


def test_a_set_piece_ignores_a_short_opposing_possession_at_its_end(base):
    match = _match(base, (109, 111), (114, 130))
    assert _spans(highlights(match, _events(("corner", 100)))) == [(98.0, 100.0, 116.0)]


def test_a_set_piece_possession_can_begin_after_the_restart(base):
    match = _match(base, (95, 101), (112, 130))
    assert _spans(highlights(match, _events(("corner", 100)))) == [(98.0, 100.0, 114.0)]


def test_a_corner_and_its_goal_are_one_goal_action(base):
    table = highlights(
        _match(base),
        _events(
            ("corner", 100),
            ("goal", 106, "home", {"xg": 0.4, "approximate": True}),
            ("shot", 103, "home", {"xg": 0.6}),
        ),
    )
    (row,) = table.to_dict("records")
    assert row["kind"] == "goal"
    assert row["kinds"] == ["corner", "shot", "goal"]
    assert (row["event_s"], row["approximate"], row["xg"]) == (106.0, True, 0.6)
    assert (row["start_s"], row["end_s"]) == (83.0, 120.0)


def test_two_events_of_the_main_kind_keep_the_first(base):
    table = highlights(
        _match(base), _events(("shot", 100, "home", {"approximate": True}), ("shot", 103))
    )
    (row,) = table.to_dict("records")
    assert (row["event_s"], row["approximate"], row["kinds"]) == (100.0, True, ["shot", "shot"])
    assert np.isnan(row["xg"])


def test_two_teams_that_overlap_stay_apart(base):
    table = highlights(_match(base), _events(("shot", 100), ("shot", 101, "away")))
    assert table["team"].tolist() == ["home", "away"]


def test_a_penalty_comes_before_the_goal_of_the_same_instant(base):
    table = highlights(_match(base), _events(("goal", 100), ("penalty", 100)))
    assert table["kinds"].tolist() == [["penalty", "goal"]]
    assert table["kind"].tolist() == ["goal"]


@pytest.mark.parametrize("distance, kept", [(34.0, 1), (35.0, 1), (36.0, 0), (np.nan, 0)])
@pytest.mark.parametrize("team", ["home", "away"])
def test_a_free_kick_is_dangerous_within_35_metres(base, distance, kept, team):
    events = _events(("free_kick", 100, team, {"goal_distance": distance}))
    assert len(highlights(_match(base), events)) == kept


@pytest.mark.parametrize("distance", [36.0, np.nan])
@pytest.mark.parametrize("after, team, kept", [(8, "home", True), (11, "home", False),
                                               (8, "away", False)])
def test_a_far_free_kick_needs_a_shot_of_the_same_team_within_ten_seconds(
    base, distance, after, team, kept
):
    events = _events(
        ("free_kick", 100, "home", {"goal_distance": distance}), ("shot", 100 + after, team)
    )
    table = highlights(_match(base), events)
    assert any("free_kick" in kinds for kinds in table["kinds"]) == kept


def test_no_action_leaves_the_period(base):
    events = _events(("shot", 1), ("corner", FRAMES / RATE - 4, "away"))
    table = highlights(_match(base), events)
    assert table["start_s"].min() == 0.0
    assert table["end_s"].max() == (FRAMES - 1) / RATE
    assert (table["start_s"] <= table["event_s"]).all()
    assert (table["event_s"] <= table["end_s"]).all()


def test_the_usable_share_is_over_the_play_of_the_action(base):
    match = _match(base, stopped=[(103, 110)])
    positions = match.positions
    # two outfield players of the home team missing for the first 10 s of the action
    gone = positions["player_id"].isin(["home1", "home2"]) & positions["frame"].between(
        800, 899
    )
    match = replace(match, positions=positions[~gone].reset_index(drop=True))
    (share,) = highlights(match, _events(("shot", 100)))["usable_share"]
    # 80 s to 105 s: 80 to 90 s unusable, 103 s onwards out of play
    assert share == pytest.approx(1 - 100 / 230)


def test_an_action_without_play_has_no_usable_share(base):
    match = _match(base, stopped=[(0, 200)])
    (share,) = highlights(match, _events(("shot", 100)))["usable_share"]
    assert np.isnan(share)


def test_a_chain_of_shots_over_forty_seconds_gives_two_actions(base):
    events = _events(("shot", 100), ("shot", 108), ("shot", 116), ("shot", 124))
    table = highlights(_match(base), events)
    # 80 to 121 s would be 41 s: the third shot opens a new action
    assert table["kinds"].tolist() == [["shot", "shot"], ["shot", "shot"]]
    assert _spans(table) == [(80.0, 100.0, 113.0), (96.0, 116.0, 129.0)]


def test_an_action_of_forty_seconds_is_still_one(base):
    events = _events(("shot", 100), ("shot", 108), ("shot", 115))
    assert _spans(highlights(_match(base), events)) == [(80.0, 100.0, 120.0)]


def test_the_order_follows_the_event_not_the_start(base):
    # the away shot at 101 s starts at 96 s, after the home action that has a later event
    match = _match(base, (90, 92))
    table = highlights(match, _events(("shot", 103), ("shot", 101, "away")))
    assert table["team"].tolist() == ["away", "home"]
    assert table["event_s"].tolist() == [101.0, 103.0]


LAST = (FRAMES - 1) / RATE  # the time of the last frame of the period


@pytest.mark.parametrize("kind", ["penalty", "corner", "free_kick"])
@pytest.mark.parametrize("left, kept", [(2.0, 0), (2.9, 0), (3.0, 1), (4.0, 1)])
def test_a_set_piece_needs_three_seconds_before_the_end_of_the_period(base, kind, left, kept):
    events = _events((kind, LAST - left, "home", {"goal_distance": 20.0}))
    assert len(highlights(_match(base), events)) == kept


@pytest.mark.parametrize("kind", ["penalty", "corner", "free_kick"])
@pytest.mark.parametrize("shot", ["shot", "goal"])
@pytest.mark.parametrize("after", [0.0, 1.0])
def test_a_late_set_piece_stays_with_the_shot_it_leads_to(base, kind, shot, after):
    events = _events(
        (kind, LAST - 2, "home", {"goal_distance": 20.0}), (shot, LAST - 2 + after)
    )
    assert highlights(_match(base), events)["kinds"].tolist() == [[kind, shot]]


@pytest.mark.parametrize("second, team", [(LAST - 2, "away"), (LAST - 2.5, "home")])
def test_a_late_set_piece_ignores_other_shots(base, second, team):
    # a shot of the other team after the kick, or one of the same team before it
    events = _events(("corner", LAST - 2), ("shot", second, team))
    assert highlights(_match(base), events)["kinds"].tolist() == [["shot"]]


# --- conditions that only a narrow case can tell apart ----------------------------------


@pytest.mark.parametrize(
    "away, second, spans",
    [
        # apart: the home team wins the ball again after the first action has ended
        ([(80, 90), (101, 112)], 117, [(90.0, 100.0, 105.0), (112.0, 117.0, 122.0)]),
        # touching: the second action starts at the instant the first one ends
        ([(80, 90), (101, 105)], 115, [(90.0, 100.0, 105.0), (105.0, 115.0, 120.0)]),
    ],
)
def test_two_actions_of_a_team_that_do_not_overlap_stay_two(base, away, second, spans):
    # both fit in 40 s: only the overlap keeps them apart
    table = highlights(_match(base, *away), _events(("shot", 100), ("shot", second)))
    assert _spans(table) == spans


def test_a_shot_before_a_far_free_kick_does_not_make_it_dangerous(base):
    events = _events(("shot", 97), ("free_kick", 100, "home", {"goal_distance": 36.0}))
    assert highlights(_match(base), events)["kinds"].tolist() == [["shot"]]


def test_a_shot_ten_seconds_after_a_far_free_kick_still_counts(base):
    events = _events(("free_kick", 100, "home", {"goal_distance": 36.0}), ("shot", 110))
    table = highlights(_match(base), events)
    assert [kinds for kinds in table["kinds"] if "free_kick" in kinds]


def test_a_shot_of_the_other_period_does_not_make_a_free_kick_dangerous(base):
    # the second half repeats the frame numbers of the first
    match = _match(base)
    match = replace(
        match,
        positions=pd.concat(
            [match.positions, match.positions.assign(period=2)], ignore_index=True
        ).astype({"period": match.positions["period"].dtype}),
        frames=pd.concat(
            [match.frames, match.frames.assign(period=2)], ignore_index=True
        ).astype({"period": match.frames["period"].dtype}),
    )
    events = _events(
        ("free_kick", 100, "home", {"goal_distance": 36.0}), ("shot", 105, "home", {"period": 2})
    )
    table = highlights(match, events)
    assert table[["period", "kinds"]].values.tolist() == [[2, ["shot"]]]


def test_a_stoppage_breaks_the_possession_of_a_team(base):
    # the home team has the ball before and after two seconds out of play
    match = _match(base, stopped=[(90, 92)])
    assert _spans(highlights(match, _events(("shot", 100)))) == [(92.0, 100.0, 105.0)]


def test_a_shot_at_the_instant_the_ball_is_lost_is_not_held(base):
    match = _match(base, (100, 130))
    assert _spans(highlights(match, _events(("shot", 100)))) == [(90.0, 100.0, 105.0)]


def test_a_possession_that_begins_eight_seconds_after_the_kick_is_its_possession(base):
    match = _match(base, (95, 108), (112, 130))
    assert _spans(highlights(match, _events(("corner", 100)))) == [(98.0, 100.0, 114.0)]
