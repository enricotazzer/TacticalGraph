"""The local viewer: what goes into `data.js` and what the static page must hold."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from tacticalgraph.config import REPO_ROOT
from tacticalgraph.tracking import catalog
from tacticalgraph.tracking.quality import review_moments
from tacticalgraph.tracking.schema import COLUMNS, TrackingData, save, validate
from tacticalgraph.viz.tracking_viewer import viewer_payload, write_viewer

RATE = 10
VIEW = [-20.0, 30.0, -20.0, -30.0, 20.0, -30.0, 20.0, 30.0]


def _table(name, columns):
    return pd.DataFrame(
        {column: pd.Series(columns[column], dtype=dtype) for column, dtype in COLUMNS[name].items()}
    )


def make_sample(n_frames: int = 70 * RATE, match_id: str = "1") -> TrackingData:
    """One player per team and the ball; the away player is always estimated.

    The ball is missing in frame 2, frame 4 has no object at all and frame 6 has no view.
    """
    objects = [("home", "h", True), ("away", "a", False), ("ball", "ball", True)]
    rows = [
        (frame, team, player, float(frame) / 100 + i, float(i), seen)
        for frame in range(n_frames)
        for i, (team, player, seen) in enumerate(objects)
        if frame != 4 and not (team == "ball" and frame == 2)
    ]
    positions = _table(
        "positions",
        {
            "period": [1] * len(rows),
            "frame": [r[0] for r in rows],
            "team": [r[1] for r in rows],
            "player_id": [r[2] for r in rows],
            "x": [r[3] for r in rows],
            "y": [r[4] for r in rows],
            "z": [np.nan] * len(rows),
            "observed": [r[5] for r in rows],
        },
    )
    frames = _table(
        "frames",
        {
            "period": [1] * n_frames,
            "frame": range(n_frames),
            "time_s": np.arange(n_frames) / RATE,
            "in_play": np.arange(n_frames) < n_frames - 10,
            "possession": ["home"] * n_frames,
            "view": [None if frame == 6 else VIEW for frame in range(n_frames)],
        },
    )
    players = _table(
        "players",
        {
            "team": ["home", "away"],
            "player_id": ["h", "a"],
            "name": ["H", "A"],
            "shirt": [7, None],
            "role": ["MID", "MID"],
        },
    )
    return validate(
        TrackingData("skillcorner", match_id, RATE, 104.0, 68.0, positions, frames, players)
    )


@pytest.fixture(scope="module")
def sample():
    return make_sample()


@pytest.fixture(scope="module")
def moments(sample):
    return review_moments(sample)


@pytest.fixture(scope="module")
def payload(sample, moments):
    return viewer_payload(sample, moments, "Home vs Away · 2025-01-01 · SkillCorner")


def _data_js(directory) -> dict:
    text = (directory / "data.js").read_text(encoding="utf-8")
    assert text.startswith("window.TRACKING = ") and text.endswith(";\n")
    return json.loads(text[len("window.TRACKING = ") : -2])


# --- payload --------------------------------------------------------------------------


def test_payload_keeps_the_estimated_flag(payload):
    teams = [player["team"] for player in payload["players"]]
    first = payload["periods"][0]["players"][0]
    assert {teams[index]: seen for index, _, _, seen in first} == {"home": 1, "away": 0}
    assert payload["periods"][0]["ball"][0][2] == 1


def test_payload_is_valid_json_without_nan(sample, moments):
    positions = sample.positions.copy()
    positions.loc[positions["frame"] == 0, "x"] = np.nan
    out = viewer_payload(replace(sample, positions=positions), moments, "t")
    json.loads(json.dumps(out, allow_nan=False))
    assert out["periods"][0]["players"][0] == []  # a row without coordinates is not drawn
    assert out["periods"][0]["ball"][0] is None


def test_unknown_play_stays_null_in_the_payload(sample, moments):
    frames = sample.frames.copy()
    frames["in_play"] = pd.array([None] * len(frames), dtype="boolean")
    out = viewer_payload(replace(sample, frames=frames), moments, "t")
    assert set(out["periods"][0]["in_play"]) == {None}
    assert out["has_in_play"] is False


def test_payload_resamples_to_the_requested_rate(sample, moments):
    out = viewer_payload(sample, moments, "t", hz=5)
    period = out["periods"][0]
    assert out["hz"] == 5
    assert period["slots"] == list(range(len(sample.frames) // 2))
    assert len(period["players"]) == len(period["ball"]) == len(period["slots"])
    assert len(period["view"]) == len(period["in_play"]) == len(period["slots"])
    assert period["players"][1][0][1] == pytest.approx(0.02)  # source frame 2


def test_frames_without_objects_are_kept_and_holes_stay_holes(sample, moments):
    period = viewer_payload(sample, moments, "t")["periods"][0]
    assert period["players"][2] == [] and period["ball"][2] is None  # source frame 4
    assert period["ball"][1] is None and len(period["players"][1]) == 2  # frame 2: no ball
    assert period["view"][3] is None and period["view"][0] == VIEW  # frame 6
    cut = replace(
        sample,
        positions=sample.positions[~sample.positions["frame"].between(20, 29)],
        frames=sample.frames[~sample.frames["frame"].between(20, 29)],
    )
    slots = viewer_payload(cut, moments, "t")["periods"][0]["slots"]
    assert 9 in slots and 15 in slots and not set(range(10, 15)) & set(slots)


def test_the_flags_come_from_the_data_not_from_the_source(sample, moments):
    out = viewer_payload(sample, moments, "t")
    assert (out["has_observed"], out["has_view"], out["has_in_play"]) == (True, True, True)
    positions, frames = sample.positions.copy(), sample.frames.copy()
    positions["observed"] = pd.array([None] * len(positions), dtype="boolean")
    frames["view"] = pd.Series([None] * len(frames), dtype=object)
    out = viewer_payload(replace(sample, positions=positions, frames=frames), moments, "t")
    assert (out["has_observed"], out["has_view"]) == (False, False)
    assert {entry[3] for entry in out["periods"][0]["players"][0]} == {None}


def test_payload_carries_pitch_shirts_and_moments(payload, moments):
    assert (payload["pitch_length"], payload["pitch_width"]) == (104.0, 68.0)
    assert payload["players"] == [{"team": "home", "shirt": 7}, {"team": "away", "shirt": None}]
    assert payload["moments"] == [
        {
            "period": 1,
            "start_s": 0.0,
            "end_s": 60.0,
            "usable_share": moments["usable_share"].iloc[0],
            "fast_moves": 0,
            "kind": "worst",
        }
    ]


def _two_periods(sample):
    """The sample twice: the second half has the same frame numbers, ten times higher."""
    positions = pd.concat(
        [sample.positions, sample.positions.assign(period=2)], ignore_index=True
    ).astype({"period": sample.positions["period"].dtype})
    frames = pd.concat(
        [sample.frames, sample.frames.assign(period=2)], ignore_index=True
    ).astype({"period": sample.frames["period"].dtype})
    return replace(sample, positions=positions, frames=frames)


def test_each_period_keeps_its_own_samples(sample, moments):
    out = viewer_payload(_two_periods(sample), moments, "t")
    assert [period["period"] for period in out["periods"]] == [1, 2]
    first, second = out["periods"]
    assert first["slots"] == second["slots"] == list(range(len(sample.frames) // 2))
    assert first["players"] == second["players"] and first["ball"] == second["ball"]


def test_the_ball_keeps_its_coordinates(payload):
    # source frame 4 has no object, frame 6 is sample 3: x = 6 / 100 + 2, y = 2
    assert payload["periods"][0]["ball"][3] == [2.06, 2.0, 1]
    positions = payload["periods"][0]["players"][3]
    assert positions == [[0, 0.06, 0.0, 1], [1, 1.06, 1.0, 0]]


def test_a_flag_missing_on_some_rows_is_still_a_flag(sample, moments):
    positions = sample.positions.copy()
    positions.loc[positions["team"] == "away", "observed"] = pd.NA
    out = viewer_payload(replace(sample, positions=positions), moments, "t")
    assert out["has_observed"] is True
    assert [entry[3] for entry in out["periods"][0]["players"][0]] == [1, None]


def test_the_rate_never_exceeds_the_one_of_the_source(sample, moments):
    out = viewer_payload(sample, moments, "t", hz=25)
    assert out["hz"] == RATE
    assert out["periods"][0]["slots"] == list(range(len(sample.frames)))


# --- highlights -----------------------------------------------------------------------


def _highlights(*rows) -> pd.DataFrame:
    """(start_s, event_s, end_s, team, kinds) of the first period."""
    return pd.DataFrame(
        [
            {
                "period": 1,
                "start_s": start,
                "event_s": event,
                "end_s": end,
                "team": team,
                "kind": kinds[-1],
                "kinds": kinds,
                "approximate": False,
                "xg": np.nan,
                "usable_share": np.nan,
            }
            for start, event, end, team, kinds in rows
        ]
    )


def test_payload_carries_the_highlights_in_order_and_nan_as_null(sample, moments):
    table = _highlights(
        (10.0, 15.0, 20.0, "home", ["shot"]), (12.0, 16.0, 21.0, "away", ["corner", "goal"])
    )
    table.loc[1, ["approximate", "xg", "usable_share"]] = [True, 0.25, 0.5]
    out = viewer_payload(sample, moments, "t", highlights=table, score=(0, 1))
    json.loads(json.dumps(out, allow_nan=False))
    assert out["has_events"] is True
    assert out["highlights"] == [
        {
            "period": 1,
            "start_s": 10.0,
            "event_s": 15.0,
            "end_s": 20.0,
            "team": "home",
            "kind": "shot",
            "kinds": ["shot"],
            "approximate": False,
            "xg": None,
            "usable_share": None,
        },
        {
            "period": 1,
            "start_s": 12.0,
            "event_s": 16.0,
            "end_s": 21.0,
            "team": "away",
            "kind": "goal",
            "kinds": ["corner", "goal"],
            "approximate": True,
            "xg": 0.25,
            "usable_share": 0.5,
        },
    ]


@pytest.mark.parametrize(
    "start, end, expected",
    [
        (10.12, 20.02, (10.0, 20.2)),  # start down, end up
        (10.2, 20.6, (10.2, 20.6)),  # already on a step
        (0.1, 69.9, (0.0, 69.8)),  # the period of the page ends at 69.8 s
    ],
)
def test_the_times_of_an_action_are_on_the_steps_of_the_page(
    sample, moments, start, end, expected
):
    table = _highlights((start, 15.0, end, "home", ["shot"]))
    (row,) = viewer_payload(sample, moments, "t", highlights=table, score=(0, 0))["highlights"]
    assert (row["start_s"], row["end_s"]) == expected


@pytest.mark.parametrize("score, missing", [((2, 1), 0), ((3, 1), 1), ((4, 2), 3), ((1, 3), 2)])
def test_goals_missing_are_counted_team_by_team(sample, moments, score, missing):
    # two home goals in one action and one away goal; a goal too many hides none missing
    table = _highlights(
        (10.0, 15.0, 20.0, "home", ["goal", "goal"]), (30.0, 35.0, 40.0, "away", ["goal"])
    )
    out = viewer_payload(sample, moments, "t", highlights=table, score=score)
    assert out["goals_missing"] == missing


def test_a_match_without_highlights_still_has_events_and_misses_its_goals(sample, moments):
    table = _highlights((10.0, 15.0, 20.0, "home", ["shot"])).iloc[:0]
    out = viewer_payload(sample, moments, "t", highlights=table, score=(2, 1))
    assert (out["highlights"], out["has_events"], out["goals_missing"]) == ([], True, 3)


def test_a_source_without_events_has_no_highlights(sample, moments):
    out = viewer_payload(sample, moments, "t")
    assert (out["highlights"], out["has_events"], out["goals_missing"]) == ([], False, 0)
    assert out["events_note"] is None


@pytest.mark.parametrize(
    "source, note",
    [
        ("idsse", None),
        (
            "skillcorner",
            "Corners and free kicks are rebuilt from phases of play: their time can be wrong, "
            "and penalties may be missing.",
        ),
    ],
)
def test_only_skillcorner_has_a_note_about_its_events(sample, moments, source, note):
    table = _highlights((10.0, 15.0, 20.0, "home", ["shot"]))
    data = replace(sample, source=source)
    out = viewer_payload(data, moments, "t", highlights=table, score=(0, 0))
    assert out["events_note"] == note


# --- files ----------------------------------------------------------------------------


def test_write_viewer_writes_the_page_and_its_data(payload, tmp_path):
    index = write_viewer(payload, tmp_path / "v")
    assert index == tmp_path / "v" / "index.html"
    assert sorted(p.name for p in index.parent.iterdir()) == ["data.js", "index.html"]
    assert _data_js(index.parent) == payload
    page = index.read_text(encoding="utf-8")
    assert f"<title>{payload['title']}</title>" in page
    assert f"<h1>{payload['title']}</h1>" in page


def test_a_team_name_cannot_close_the_script_tag(payload, tmp_path):
    hostile = {**payload, "title": "</script><b>x vs y"}
    write_viewer(hostile, tmp_path)
    assert "</script><b>" not in (tmp_path / "data.js").read_text()
    assert "</script><b>" not in (tmp_path / "index.html").read_text()
    assert _data_js(tmp_path)["title"] == hostile["title"]


def test_the_page_needs_no_network(payload, tmp_path):
    page = write_viewer(payload, tmp_path).read_text()
    assert not re.search(r"""(src|href)=["']https?:""", page)
    assert not re.search(r"""url\(\s*["']?(https?:|//)|@import|\bfetch\(|XMLHttpRequest""", page)
    assert '<link rel="icon" href="data:,">' in page


def test_the_page_starts_loading_with_every_command_disabled(payload, tmp_path):
    page = write_viewer(payload, tmp_path).read_text()
    assert '<html lang="en">' in page
    assert "Loading match data…" in page
    controls = re.findall(r"<(?:button|input)\b[^>]*>", page)
    assert controls and all(" disabled" in control for control in controls)
    for identifier in (
        "pitch",
        "clock",
        "time",
        "play",
        "ball-status",
        "frame-info",
        "moments",
        "legend",
    ):
        assert f'id="{identifier}"' in page
    assert "Could not load data.js. Keep it in the same folder as index.html" in page


def test_the_page_has_the_tabs_and_the_highlight_hooks(payload, tmp_path):
    page = write_viewer(payload, tmp_path).read_text()
    for identifier in (
        "tab-highlights",
        "tab-quality",
        "panel-highlights",
        "panel-quality",
        "reel",
        "kind-filter",
        "highlight-notes",
        "highlights",
        "action-status",
    ):
        assert f'id="{identifier}"' in page
    assert 'role="tablist"' in page and page.count('role="tabpanel"') == 2
    assert re.search(r'<select id="kind-filter"[^>]* disabled', page)


def test_the_page_has_no_video_in_this_milestone(payload, tmp_path):
    page = write_viewer(payload, tmp_path).read_text()
    assert "<video" not in page and 'id="offset"' not in page


def test_the_scrollbar_of_the_moments_is_styled(payload, tmp_path):
    page = write_viewer(payload, tmp_path).read_text()
    assert "#moments::-webkit-scrollbar " in page
    assert "#moments::-webkit-scrollbar-thumb" in page
    assert "#highlights::-webkit-scrollbar " in page
    assert "#highlights::-webkit-scrollbar-thumb" in page
    assert "scrollbar-width" not in page and "scrollbar-color" not in page


def test_the_current_action_keeps_a_solid_team_mark(payload, tmp_path):
    # a hollow ring means "Estimated": on the blue of the current card the home disc turns white
    page = write_viewer(payload, tmp_path).read_text()
    rule = '#highlights button[aria-current="true"] .mark.home'
    assert rule + " { background: #fff; border-color: #fff; }" in page


def test_the_clock_gives_time_and_length_the_same_precision(payload, tmp_path):
    page = write_viewer(payload, tmp_path).read_text()
    assert '"Time in period " + tenths(now) + " / " + tenths(end)' in page
    assert '"aria-valuetext", minutes(now) + " of " + minutes(end)' in page


# --- the script -----------------------------------------------------------------------


def _script():
    path = REPO_ROOT / "scripts" / "build_tracking_viewer.py"
    spec = importlib.util.spec_from_file_location("build_tracking_viewer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _raw_events(directory, match_id):
    """Three shots of the sample, 10, 30 and 60 s in, and a result of one goal."""
    directory.mkdir(parents=True, exist_ok=True)
    meta = {
        "home_team": {"id": 1},
        "away_team": {"id": 2},
        "home_team_score": 1,
        "away_team_score": 0,
    }
    (directory / f"{match_id}_match.json").write_text(json.dumps(meta))
    possessions = [
        {
            "event_type": "player_possession",
            "frame_start": frame - 5,
            "frame_end": frame,
            "team_id": team,
            "end_type": "shot",
            "game_interruption_before": None,
            "game_interruption_after": None,
        }
        for frame, team in ((10 * RATE, 1), (30 * RATE, 2), (60 * RATE, 1))
    ]
    pd.DataFrame(possessions).to_csv(directory / f"{match_id}_dynamic_events.csv", index=False)
    phase = {
        "frame_start": 0,
        "frame_end": 5,
        "team_in_possession_id": 1,
        "team_possession_lead_to_goal": False,
        "x_start": 0.0,
        "y_start": 0.0,
    }
    pd.DataFrame([phase]).to_csv(directory / f"{match_id}_phases_of_play.csv", index=False)


def _run(monkeypatch, tmp_path, match_id, built=True) -> int:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    if built:
        save(make_sample(match_id=match_id), tmp_path / "tracking" / "skillcorner" / match_id)
    _raw_events(tmp_path / "raw" / "tracking" / "skillcorner", match_id)
    arguments = ["build_tracking_viewer.py", "--source", "skillcorner", "--match", match_id]
    monkeypatch.setattr(sys, "argv", arguments)
    return _script().main()


def test_the_script_titles_the_page_from_the_catalog(monkeypatch, tmp_path, capsys):
    assert _run(monkeypatch, tmp_path, "1899585") == 0
    match = catalog.get_match("skillcorner", "1899585")
    folder = tmp_path / "tracking" / "viewer" / "skillcorner_1899585"
    assert _data_js(folder)["title"] == f"{match.home} vs {match.away} · {match.date} · SkillCorner"
    assert str(folder / "index.html") in capsys.readouterr().out
    assert not (folder.parent / "state_error").exists()


def test_the_script_derives_the_two_state_pages(monkeypatch, tmp_path):
    viewer = tmp_path / "tracking" / "viewer"
    (viewer / "state_error").mkdir(parents=True)
    (viewer / "state_error" / "data.js").write_text("stale")
    assert _run(monkeypatch, tmp_path, "1886347") == 0
    built = viewer / "skillcorner_1886347"
    assert [p.name for p in (viewer / "state_error").iterdir()] == ["index.html"]
    assert (viewer / "state_error" / "index.html").read_text() == (built / "index.html").read_text()
    empty = _data_js(viewer / "state_no_moments")
    assert empty["moments"] == []
    assert empty == {**_data_js(built), "moments": []}


def test_the_script_adds_the_highlights_of_the_match(monkeypatch, tmp_path):
    assert _run(monkeypatch, tmp_path, "1899585") == 0
    out = _data_js(tmp_path / "tracking" / "viewer" / "skillcorner_1899585")
    assert [(h["event_s"], h["team"]) for h in out["highlights"]] == [
        (10.0, "home"),
        (30.0, "away"),
        (60.0, "home"),
    ]
    assert (out["has_events"], out["goals_missing"]) == (True, 1)


def test_the_script_derives_the_three_highlight_state_pages(monkeypatch, tmp_path):
    assert _run(monkeypatch, tmp_path, "1886347") == 0
    viewer = tmp_path / "tracking" / "viewer"
    built = _data_js(viewer / "skillcorner_1886347")

    flags = _data_js(viewer / "state_flags")
    first, second, third = flags["highlights"]
    assert first == {**built["highlights"][0], "approximate": True}
    assert second == {**built["highlights"][1], "usable_share": None}
    assert third == {**built["highlights"][2], "kind": "goal", "kinds": ["corner", "goal"]}
    assert flags["goals_missing"] == 2
    assert {**flags, "highlights": 0, "goals_missing": 0} == {
        **built,
        "highlights": 0,
        "goals_missing": 0,
    }

    none = _data_js(viewer / "state_no_highlights")
    assert none == {**built, "highlights": [], "has_events": True, "goals_missing": 1}
    no_events = _data_js(viewer / "state_no_events")
    assert no_events == {**built, "highlights": [], "has_events": False, "goals_missing": 0}


def test_the_script_names_a_match_that_is_not_built(monkeypatch, tmp_path, capsys):
    assert _run(monkeypatch, tmp_path, "1899585", built=False) == 1
    assert "1899585: FAILED" in capsys.readouterr().out
