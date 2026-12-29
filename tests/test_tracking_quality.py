"""Quality measures, verdicts and review moments, on a synthetic match with planted defects."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from tacticalgraph.tracking.quality import (
    ANALYSES,
    match_quality,
    match_verdicts,
    propose_demos,
    review_moments,
    source_verdict,
    usable_shares,
)
from tacticalgraph.tracking.schema import COLUMNS, TrackingData, validate

RATE = 10
MINUTE = 60 * RATE
FRAMES = 10 * MINUTE
MOMENT_COLUMNS = ["period", "start_s", "end_s", "usable_share", "fast_moves", "kind"]


def _table(name, columns):
    return pd.DataFrame(
        {column: pd.Series(columns[column], dtype=dtype) for column, dtype in COLUMNS[name].items()}
    )


def make_match(n_frames: int = FRAMES) -> TrackingData:
    """11 against 11 at 10 Hz, all observed, in play, possession changing every 30 s."""
    frame = np.arange(n_frames)
    drift = 2.0 * np.sin(frame / 200.0)  # at most 0.1 m/s
    objects = [(team, f"{team}{i}", i) for team in ("home", "away") for i in range(11)]
    objects.append(("ball", "ball", 0))
    positions = _table(
        "positions",
        {
            "period": np.ones(n_frames * len(objects), dtype="int8"),
            "frame": np.tile(frame, len(objects)),
            "team": np.repeat([team for team, _, _ in objects], n_frames),
            "player_id": np.repeat([player for _, player, _ in objects], n_frames),
            "x": np.concatenate([drift + 4.0 * i - 20.0 for _, _, i in objects]),
            "y": np.repeat([-10.0 if team == "home" else 10.0 for team, _, _ in objects], n_frames),
            "z": np.full(n_frames * len(objects), np.nan),
            "observed": np.ones(n_frames * len(objects), dtype=bool),
        },
    )
    frames = _table(
        "frames",
        {
            "period": np.ones(n_frames, dtype="int8"),
            "frame": frame,
            "time_s": frame / RATE,
            "in_play": np.ones(n_frames, dtype=bool),
            "possession": np.where((frame // (30 * RATE)) % 2 == 0, "home", "away").astype(object),
            "view": [None] * n_frames,
        },
    )
    squad = objects[:-1]
    players = _table(
        "players",
        {
            "team": [team for team, _, _ in squad],
            "player_id": [player for _, player, _ in squad],
            "name": [player for _, player, _ in squad],
            "shirt": [i + 1 for _, _, i in squad],
            "role": ["GK" if i == 0 else "MID" for _, _, i in squad],
        },
    )
    return validate(TrackingData("skillcorner", "1", RATE, 105.0, 68.0, positions, frames, players))


@pytest.fixture(scope="module")
def clean():
    return make_match()


def _without(data, mask):
    return replace(data, positions=data.positions[~mask].reset_index(drop=True))


def _unobserved(data, ids, mask=True):
    positions = data.positions.copy()
    positions.loc[positions["player_id"].isin(ids) & mask, "observed"] = False
    return replace(data, positions=positions)


def _with_frames(data, column, mask, value):
    frames = data.frames.copy()
    frames.loc[mask, column] = value
    return replace(data, frames=frames)


def _jump(data, player, mask_from, metres=30.0):
    positions = data.positions.copy()
    moved = (positions["player_id"] == player) & (positions["frame"] >= mask_from)
    positions.loc[moved, "x"] += metres
    return replace(data, positions=positions)


TWO_EACH = ["home1", "home2", "away1", "away2"]


# --- the cases of the plan ------------------------------------------------------------


def test_a_clean_match_is_reliable_everywhere(clean):
    shares, quality = usable_shares(clean), match_quality(clean)
    assert shares == dict.fromkeys(ANALYSES, 1.0)
    assert match_verdicts(shares, quality) == dict.fromkeys(ANALYSES, "reliable")
    assert quality == {
        "frame_completeness": 1.0,
        "in_play_minutes": 10.0,
        "ball_present_share": 1.0,
        "possession_known_share": 1.0,
        "speed_violation_share": 0.0,
        "observed_share": 1.0,
    }


def test_dropped_frames_lower_completeness(clean):
    kept = clean.frames["frame"] % 10 != 5
    data = replace(
        _without(clean, clean.positions["frame"] % 10 == 5),
        frames=clean.frames[kept].reset_index(drop=True),
    )
    quality = match_quality(data)
    assert quality["frame_completeness"] == pytest.approx(0.90, abs=0.01)
    assert "reliable" not in match_verdicts(usable_shares(data), quality).values()


def test_a_teleport_is_a_speed_violation(clean):
    assert match_quality(clean)["speed_violation_share"] == 0
    assert match_quality(_jump(clean, "home3", 3000))["speed_violation_share"] > 0


def test_a_red_card_is_not_missing_data(clean):
    gone = (clean.positions["player_id"] == "home3") & (clean.positions["frame"] >= 5 * MINUTE)
    assert usable_shares(_without(clean, gone))["distances"] >= 0.80


def test_two_red_cards_are_not_missing_data(clean):
    # One missing player is tolerated anyway: only two show that the expected number drops.
    ids = clean.positions["player_id"].isin(["home3", "home4"])
    data = _without(clean, ids & (clean.positions["frame"] >= 5 * MINUTE))
    assert usable_shares(data)["distances"] == 1.0


def test_a_substitution_is_not_a_jump(clean):
    later = (clean.positions["player_id"] == "home3") & (clean.positions["frame"] >= 5 * MINUTE)
    positions = clean.positions.copy()
    positions.loc[later, "player_id"] = "sub"
    positions.loc[later, "y"] = 30.0
    players = pd.concat(
        [clean.players, clean.players.iloc[[3]].assign(player_id="sub")], ignore_index=True
    )
    data = validate(replace(clean, positions=positions, players=players))
    assert match_quality(data)["speed_violation_share"] == 0
    assert usable_shares(data)["distances"] == 1.0


def test_estimated_players_do_not_count_as_present(clean):
    shares = usable_shares(_unobserved(clean, TWO_EACH))
    assert (shares["shape"], shares["distances"]) == (1.0, 0.0)
    assert match_quality(_unobserved(clean, TWO_EACH))["observed_share"] == pytest.approx(18 / 22)


def test_a_missing_ball_blocks_transitions_not_shape(clean):
    shares = usable_shares(_without(clean, clean.positions["team"] == "ball"))
    assert (shares["transitions"], shares["phases"], shares["shape"]) == (0.0, 0.0, 1.0)


def test_include_estimated_counts_every_row(clean):
    shares = usable_shares(_unobserved(clean, TWO_EACH), include_estimated=True)
    assert shares["distances"] == 1.0


def test_a_fast_ball_is_not_a_speed_violation(clean):
    positions = clean.positions.copy()
    ball = positions["team"] == "ball"
    positions.loc[ball, "x"] = positions.loc[ball, "frame"] * 2.5  # 25 m/s
    assert match_quality(replace(clean, positions=positions))["speed_violation_share"] == 0


def test_moments_break_ties_and_do_not_repeat(clean):
    moments = review_moments(clean)
    assert list(moments.columns) == MOMENT_COLUMNS
    assert moments["kind"].tolist() == ["worst"] * 3 + ["median"] * 3 + ["best"] * 3
    assert not moments.duplicated(["period", "start_s"]).any()
    assert (moments["end_s"] - moments["start_s"] == 60).all()
    # all equal: the earliest minutes first
    assert moments.query("kind == 'worst'")["start_s"].tolist() == [0.0, 60.0, 120.0]


def test_unknown_play_gives_no_moments(clean):
    moments = review_moments(_with_frames(clean, "in_play", slice(None), pd.NA))
    assert moments.empty
    assert list(moments.columns) == MOMENT_COLUMNS


@pytest.mark.parametrize(
    "share, expected",
    [(0.80, "reliable"), (0.79, "limited"), (0.50, "limited"), (0.49, "excluded")],
)
def test_verdict_thresholds(share, expected):
    quality = {"frame_completeness": 1.0, "speed_violation_share": 0.0}
    assert match_verdicts({"shape": share}, quality) == {"shape": expected}


def test_source_verdict_needs_four_matches_in_five():
    assert source_verdict(["reliable"] * 4 + ["excluded"]) == "reliable"
    assert source_verdict(["reliable"] * 3 + ["limited"] * 2) == "limited"
    assert source_verdict(["limited"] * 3 + ["excluded"] * 2) == "excluded"


# --- verdict rules --------------------------------------------------------------------


@pytest.mark.parametrize(
    "completeness, violations, expected",
    [(0.95, 0.01, "reliable"), (0.949, 0.0, "limited"), (1.0, 0.011, "limited")],
)
def test_the_cap_on_the_verdict(completeness, violations, expected):
    quality = {"frame_completeness": completeness, "speed_violation_share": violations}
    assert match_verdicts({"shape": 1.0}, quality) == {"shape": expected}
    assert match_verdicts({"shape": 0.2}, quality) == {"shape": "excluded"}


def test_no_unit_to_judge_is_excluded(clean):
    data = _with_frames(clean, "in_play", slice(None), False)
    shares = usable_shares(data)
    assert all(np.isnan(share) for share in shares.values())
    assert set(match_verdicts(shares, match_quality(data)).values()) == {"excluded"}


# --- definitions ----------------------------------------------------------------------


def test_a_block_of_mostly_empty_frames_still_expects_ten(clean):
    empty = clean.positions["frame"].between(0, 4 * MINUTE - 1)  # 4 of the first 5 minutes
    data = _without(clean, empty & (clean.positions["team"] != "ball"))
    assert usable_shares(data)["shape"] == pytest.approx(0.6)
    assert usable_shares(data)["distances"] == pytest.approx(0.6)


def test_a_block_without_any_player_is_not_usable(clean):
    empty = clean.positions["frame"] < 5 * MINUTE
    data = _without(clean, empty & (clean.positions["team"] != "ball"))
    assert usable_shares(data)["shape"] == pytest.approx(0.5)


def test_goalkeepers_are_not_outfield_players(clean):
    keepers_and_one = ["home0", "away0", "home1", "away1"]
    assert usable_shares(_unobserved(clean, keepers_and_one))["distances"] == 1.0


def test_a_source_without_the_flag_counts_presence(clean):
    positions = clean.positions.copy()
    positions["observed"] = pd.array([None] * len(positions), dtype="boolean")
    data = replace(clean, positions=positions)
    assert usable_shares(data)["distances"] == 1.0
    assert np.isnan(match_quality(data)["observed_share"])


def test_an_estimated_ball_is_not_present(clean):
    data = _unobserved(clean, ["ball"])
    assert match_quality(data)["ball_present_share"] == 0
    assert usable_shares(data)["phases"] == 0
    assert usable_shares(data, include_estimated=True)["phases"] == 1


def test_possession_is_carried_only_inside_a_stretch(clean):
    frame = clean.frames["frame"]
    data = _with_frames(clean, "possession", frame >= 60, None)
    assert match_quality(data)["possession_known_share"] == 1.0
    data = _with_frames(data, "in_play", frame == 3000, False)
    assert match_quality(data)["possession_known_share"] == pytest.approx(3000 / (FRAMES - 1))


def test_a_new_period_closes_the_stretch_even_in_play(clean):
    second = clean.positions["frame"] >= 3000
    positions = clean.positions.copy()
    positions.loc[second, "period"] = 2
    frames = clean.frames.copy()
    later = frames["frame"] >= 3000
    frames.loc[later, "period"] = 2
    frames.loc[later, "time_s"] -= 300.0
    frames.loc[frames["frame"] >= 60, "possession"] = None
    data = validate(replace(clean, positions=positions, frames=frames))
    assert data.frames["in_play"].all()
    assert match_quality(data)["possession_known_share"] == pytest.approx(0.5)
    assert match_quality(data)["frame_completeness"] == 1.0


def _one_change(clean, at, lasting=None):
    """Home everywhere, away from frame `at` for `lasting` frames (to the end if None)."""
    frame = clean.frames["frame"]
    away = (frame >= at) & (frame < (FRAMES if lasting is None else at + lasting))
    frames = clean.frames.copy()
    frames["possession"] = np.where(away, "away", "home").astype(object)
    return replace(clean, frames=frames)


def _no_ball(data, start, stop):
    mask = (data.positions["team"] == "ball") & data.positions["frame"].between(start, stop - 1)
    return _without(data, mask)


@pytest.mark.parametrize("lost, expected", [(10, 1.0), (11, 0.0)])
def test_a_transition_needs_nine_frames_in_ten_over_ten_seconds(clean, lost, expected):
    data = _no_ball(_one_change(clean, 1000), 1000, 1000 + lost)
    assert usable_shares(data)["transitions"] == expected


def test_the_window_is_ten_seconds_long(clean):
    data = _no_ball(_one_change(clean, 1000), 1100, FRAMES)
    assert usable_shares(data)["transitions"] == 1.0


@pytest.mark.parametrize("lasting, counted", [(9, False), (10, True)])
def test_a_change_needs_one_second_of_possession(clean, lasting, counted):
    # No ball at all: a counted change is unusable (0.0), no change at all gives nan.
    data = _without(_one_change(clean, 1000, lasting), clean.positions["team"] == "ball")
    share = usable_shares(data)["transitions"]
    assert (share == 0.0) if counted else np.isnan(share)


@pytest.mark.parametrize("left, counted", [(29, False), (30, True)])
def test_a_window_under_three_seconds_is_not_counted(clean, left, counted):
    data = _with_frames(_one_change(clean, 1000), "in_play", clean.frames["frame"] == 1000 + left, False)
    share = usable_shares(data)["transitions"]
    assert (share == 1.0) if counted else np.isnan(share)


def test_no_change_across_two_stretches(clean):
    data = _with_frames(_one_change(clean, 1000), "in_play", clean.frames["frame"] == 999, False)
    assert np.isnan(usable_shares(data)["transitions"])


# --- review moments -------------------------------------------------------------------


def test_moments_rank_minutes_on_distances(clean):
    frame = clean.positions["frame"]
    data = _unobserved(clean, TWO_EACH, frame.between(4 * MINUTE, 5 * MINUTE - 1))
    data = _unobserved(data, TWO_EACH, frame.between(7 * MINUTE, 7 * MINUTE + 299))
    moments = review_moments(data, n=1)
    assert moments["kind"].tolist() == ["worst", "median", "best"]
    assert moments["start_s"].tolist() == [240.0, 60.0, 0.0]
    assert moments["usable_share"].tolist() == [0.0, 1.0, 1.0]


def test_at_equal_share_the_minute_with_more_jumps_comes_first(clean):
    data = _jump(clean, "home3", 6 * MINUTE + 100)
    assert review_moments(data, n=1).query("kind == 'worst'")["start_s"].tolist() == [360.0]


def _only_play(data, *ranges):
    """In play only inside the half-open frame ranges."""
    frame = data.frames["frame"]
    mask = np.zeros(len(frame), dtype=bool)
    for start, stop in ranges:
        mask |= (frame >= start) & (frame < stop)
    frames = data.frames.copy()
    frames["in_play"] = pd.array(mask, dtype="boolean")
    return replace(data, frames=frames)


def test_a_minute_needs_thirty_seconds_of_play(clean):
    data = _only_play(
        clean,
        (0, 30 * RATE),  # 30 s
        (MINUTE, MINUTE + 29 * RATE),  # 29 s
        (2 * MINUTE + 100, 3 * MINUTE),  # 50 s
    )
    assert sorted(review_moments(data)["start_s"]) == [0.0, 120.0]


def test_unusable_frames_out_of_play_do_not_lower_the_share(clean):
    data = _only_play(clean, (0, 40 * RATE))
    data = _unobserved(data, TWO_EACH, data.positions["frame"].between(40 * RATE, MINUTE - 1))
    assert review_moments(data)["usable_share"].tolist() == [1.0]


@pytest.mark.parametrize(
    "at, expected",
    [
        (100, 2),  # both ends in play, two comparisons at 10 Hz
        (500, 0),  # both ends stopped
        (399, 1),  # one comparison is wholly in play, the next one ends stopped
        (400, 0),  # both start in play and end stopped
        (600, 0),  # both start stopped and end in play
    ],
)
def test_fast_moves_count_only_comparisons_in_play(clean, at, expected):
    data = _only_play(clean, (0, 400), (MINUTE, 2 * MINUTE))
    moments = review_moments(_jump(data, "home3", at))
    assert moments.query("start_s == 0")["fast_moves"].tolist() == [expected]
    assert moments["fast_moves"].dtype.kind == "i"


def test_a_comparison_belongs_to_the_minute_where_it_starts(clean):
    moments = review_moments(_jump(clean, "home3", MINUTE), n=4)
    fast = dict(zip(moments["start_s"], moments["fast_moves"]))
    assert (fast[0.0], fast.get(60.0, 0)) == (2, 0)


def _jumps(data, *starts):
    """One lasting 30 m jump per start frame, so two fast comparisons each at 10 Hz."""
    for start in starts:
        data = _jump(data, "home3", start)
    return data


def test_fast_moves_split_worst_from_best_at_equal_share(clean):
    # Minute 7 has two jumps, minutes 0 to 5 one each, minutes 6, 8 and 9 none.
    data = _jumps(clean, *[m * MINUTE + 100 for m in range(6)], 7 * MINUTE + 100, 7 * MINUTE + 200)
    moments = review_moments(data, n=2)
    by_kind = {kind: group for kind, group in moments.groupby("kind")}
    assert by_kind["worst"]["start_s"].tolist() == [420.0, 0.0]
    assert by_kind["best"]["start_s"].tolist() == [360.0, 480.0]
    # fast moves do not order the median: the earliest minutes left
    assert by_kind["median"]["start_s"].tolist() == [60.0, 120.0]


def test_median_follows_the_median_not_the_mean(clean):
    # Shares of five candidate minutes: 0, 0.5, 0.9, 1, 1. Median 0.9, mean 0.68.
    data = _only_play(clean, (0, 5 * MINUTE))
    bad = {0: MINUTE, 1: MINUTE // 2, 2: MINUTE // 10}
    frame = data.positions["frame"]
    for minute, length in bad.items():
        data = _unobserved(data, TWO_EACH, frame.between(minute * MINUTE, minute * MINUTE + length - 1))
    moments = review_moments(data, n=1)
    assert moments.query("kind == 'median'")["start_s"].tolist() == [120.0]


def test_a_jump_in_the_second_half_counts_in_that_half(clean):
    half = 5 * MINUTE
    data = _jump(clean, "home3", half + MINUTE + 100)
    positions, frames = data.positions.copy(), data.frames.copy()
    positions.loc[positions["frame"] >= half, "period"] = 2
    frames.loc[frames["frame"] >= half, "period"] = 2
    frames.loc[frames["frame"] >= half, "time_s"] -= half / RATE
    moments = review_moments(validate(replace(data, positions=positions, frames=frames)), n=4)
    fast = {(p, s): f for p, s, f in zip(moments["period"], moments["start_s"], moments["fast_moves"])}
    assert fast[(2, 60.0)] == 2
    assert fast.get((1, 60.0), 0) == 0


def test_an_unfinished_minute_is_not_a_moment():
    moments = review_moments(make_match(MINUTE + MINUTE // 2))
    assert moments["start_s"].tolist() == [0.0]


# --- one team is enough ----------------------------------------------------------------


@pytest.mark.parametrize("team", ["home", "away"])
def test_one_team_short_of_players_is_enough(clean, team):
    two = [f"{team}1", f"{team}2"]
    assert usable_shares(_unobserved(clean, two))["distances"] == 0
    assert usable_shares(_unobserved(clean, [*two, f"{team}3"]))["shape"] == 0


# --- transitions and phases ------------------------------------------------------------

THREE_HOME = ["home1", "home2", "home3"]


def test_a_transition_needs_a_usable_shape_too(clean):
    window = clean.positions["frame"].between(1000, 1099)
    data = _unobserved(_one_change(clean, 1000), THREE_HOME, window)
    assert usable_shares(data)["transitions"] == 0


def test_a_phase_needs_a_usable_shape(clean):
    assert usable_shares(_unobserved(clean, THREE_HOME))["phases"] == 0


def test_a_phase_needs_a_known_possession(clean):
    data = _with_frames(clean, "possession", clean.frames["frame"] < MINUTE, None)
    assert usable_shares(data)["phases"] == pytest.approx(0.9)


def test_each_change_of_possession_counts_from_the_last_owner(clean):
    # home, away, home: the second window has no ball, so one of the two changes is usable.
    data = _no_ball(_one_change(clean, 1000, lasting=1000), 2000, 2100)
    assert usable_shares(data)["transitions"] == 0.5


# --- expected players ------------------------------------------------------------------


def _rows_of(data, ids, frames):
    return data.positions["player_id"].isin(ids) & frames


def test_expected_players_follow_five_minute_blocks():
    data = make_match(20 * MINUTE)
    late = data.positions["frame"] >= 15 * MINUTE
    data = _without(data, _rows_of(data, ["home3", "home4"], late))
    assert usable_shares(data)["distances"] == 1.0


def test_expected_players_are_counted_period_by_period():
    data = make_match(20 * MINUTE)
    second = 10 * MINUTE
    positions, frames = data.positions.copy(), data.frames.copy()
    positions.loc[positions["frame"] >= second, "period"] = 2
    frames.loc[frames["frame"] >= second, "period"] = 2
    frames.loc[frames["frame"] >= second, "time_s"] -= 600.0
    data = replace(data, positions=positions, frames=frames)
    data = _without(data, _rows_of(data, THREE_HOME, data.positions["period"] == 2))
    assert usable_shares(validate(data))["distances"] == 1.0


def test_expected_players_are_a_median_not_a_mean(clean):
    early = clean.positions["frame"] < 2 * MINUTE  # 2 of the first 5 minutes
    data = _without(clean, _rows_of(clean, THREE_HOME, early))
    assert usable_shares(data)["shape"] == pytest.approx(0.8)


# --- presence, speed and shares --------------------------------------------------------


def test_a_row_without_finite_coordinates_is_not_present(clean):
    positions = clean.positions.copy()
    positions.loc[positions["player_id"].isin(["home1", "home2"]), "x"] = np.nan
    assert usable_shares(replace(clean, positions=positions))["distances"] == 0


def test_a_speed_equal_to_the_limit_is_not_a_violation(clean, monkeypatch):
    # 12 m/s over 0.2 s cannot be written exactly in float32; 2.5 m can.
    monkeypatch.setattr("tacticalgraph.tracking.quality.MAX_SPEED_MS", 12.5)
    positions = clean.positions.copy()
    mover = positions["player_id"] == "home3"
    positions.loc[mover, "x"] = np.where(positions.loc[mover, "frame"] >= 3000, 2.5, 0.0)
    assert match_quality(replace(clean, positions=positions))["speed_violation_share"] == 0


def test_an_estimated_position_gives_no_speed(clean):
    data = _jump(clean, "home3", 3000)
    data = _unobserved(data, ["home3"], data.positions["frame"] >= 3000)
    assert match_quality(data)["speed_violation_share"] == 0


def test_ball_and_observed_shares_are_over_play_only(clean):
    stopped = clean.positions["frame"] < 5 * MINUTE
    data = _with_frames(clean, "in_play", clean.frames["frame"] < 5 * MINUTE, False)
    data = _unobserved(data, ["home1"], stopped)
    data = _without(data, (data.positions["team"] == "ball") & stopped)
    quality = match_quality(data)
    assert (quality["ball_present_share"], quality["observed_share"]) == (1.0, 1.0)


def test_a_source_verdict_needs_a_match():
    with pytest.raises(ValueError, match="no match"):
        source_verdict([])


# --- demo order -------------------------------------------------------------------------


def _demo_row(match_id, home, away, reliable=4, share=0.9, source="idsse"):
    verdicts = {a: "reliable" if i < reliable else "limited" for i, a in enumerate(ANALYSES)}
    return {
        "source": source,
        "match_id": match_id,
        "home": home,
        "away": away,
        "verdicts": verdicts,
        "shares": dict.fromkeys(ANALYSES, share),
    }


def test_at_equal_verdicts_and_share_the_lower_match_id_comes_first():
    rows = [_demo_row(i, "A", f"x{i}") for i in ("e", "d", "c", "b", "a")]
    (demo,) = propose_demos(rows)
    assert demo["match_ids"] == ["a", "b", "c", "d"]


def test_demos_are_listed_by_source_then_verdicts_then_share_then_team():
    teams = [
        ("skillcorner", "A", 4, 0.9),
        ("idsse", "Low", 1, 0.99),
        ("idsse", "Zeta", 3, 0.9),
        ("idsse", "Beta", 3, 0.9),
        ("idsse", "Share", 3, 0.95),
        ("idsse", "Most", 4, 0.1),
    ]
    rows = [
        _demo_row(f"{team}{i}", team, f"{team}-x{i}", reliable, share, source)
        for source, team, reliable, share in teams
        for i in range(3)
    ]
    assert [(d["source"], d["team"]) for d in propose_demos(rows)] == [
        ("idsse", "Most"),
        ("idsse", "Share"),
        ("idsse", "Beta"),
        ("idsse", "Zeta"),
        ("idsse", "Low"),
        ("skillcorner", "A"),
    ]
