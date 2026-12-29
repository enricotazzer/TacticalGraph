"""Demo proposals, the audit report and the tables made from it, on synthetic matches."""

from __future__ import annotations

import importlib.util
import json
import math
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from tacticalgraph.tracking import catalog, quality, schema
from tacticalgraph.tracking.quality import ANALYSES, propose_demos
from tests.test_tracking_quality import FRAMES, RATE, make_match

ROOT = Path(__file__).resolve().parents[1]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _row(match_id, home, away, reliable=4, share=0.9, source="idsse"):
    return {
        "source": source,
        "match_id": match_id,
        "home": home,
        "away": away,
        "verdicts": {a: "reliable" if i < reliable else "limited" for i, a in enumerate(ANALYSES)},
        "shares": dict.fromkeys(ANALYSES, share),
    }


def test_a_team_with_two_matches_is_not_proposed():
    assert propose_demos([_row("1", "A", "B"), _row("2", "B", "A")]) == []


def test_three_matches_are_all_proposed():
    rows = [_row("1", "A", "B"), _row("2", "C", "A"), _row("3", "A", "D")]
    (demo,) = propose_demos(rows)
    assert (demo["source"], demo["team"]) == ("idsse", "A")
    assert sorted(demo["match_ids"]) == ["1", "2", "3"]


def test_five_matches_give_the_four_with_most_reliable_verdicts():
    rows = [_row(str(i), "A", f"x{i}", reliable=r) for i, r in enumerate([4, 1, 3, 2, 4])]
    (demo,) = propose_demos(rows)
    assert sorted(demo["match_ids"]) == ["0", "2", "3", "4"]
    assert demo["n_reliable"] == 13
    assert demo["mean_share"] == pytest.approx(0.9)


def test_at_equal_reliable_the_higher_mean_share_wins():
    shares = [0.9, 0.95, 0.85, 0.99, 0.97]
    rows = [_row(str(i), "A", f"x{i}", share=s) for i, s in enumerate(shares)]
    (demo,) = propose_demos(rows)
    assert sorted(demo["match_ids"]) == ["0", "1", "3", "4"]
    assert demo["mean_share"] == pytest.approx((0.9 + 0.95 + 0.99 + 0.97) / 4)


def test_two_sources_are_not_mixed():
    rows = [_row("1", "A", "B"), _row("2", "A", "C"), _row("3", "A", "D", source="skillcorner")]
    assert propose_demos(rows) == []


def test_a_share_without_units_is_left_out_of_the_mean():
    rows = [_row(str(i), "A", f"x{i}") for i in range(3)]
    rows[0]["shares"]["transitions"] = None
    rows[1]["shares"]["transitions"] = float("nan")
    (demo,) = propose_demos(rows)
    assert demo["mean_share"] == pytest.approx(0.9)


# --- the audit script -------------------------------------------------------------------


def _match(source, match_id, home, away):
    return catalog.TrackingMatch(source, match_id, "2024-01-01", home, away, ())


MATCHES = (
    _match("idsse", "I1", "Alpha", "Beta"),
    _match("skillcorner", "S1", "Gamma", "Delta"),
    _match("skillcorner", "S2", "Delta", "Gamma"),
    _match("skillcorner", "S3", "Gamma", "Epsilon"),
)


def _idsse_like():
    data = make_match()
    positions = data.positions.copy()
    positions["observed"] = positions["observed"].astype("boolean")
    positions["observed"] = None
    positions["observed"] = positions["observed"].astype("boolean")
    return replace(data, source="idsse", positions=positions)


def _skillcorner_like():
    """One 3 s run without any observed player: 1 s with no row, then 2 s only estimated."""
    data = make_match()
    positions = data.positions.copy()
    player = positions["team"] != "ball"
    number = positions["frame"]
    dark = player & number.between(100, 100 + 3 * RATE - 1)
    positions.loc[dark, "observed"] = False
    positions = positions[~(player & number.between(100, 100 + RATE - 1))]
    return replace(data, positions=positions.reset_index(drop=True))


@pytest.fixture
def audit(tmp_path, monkeypatch):
    module = _script("audit_tracking")
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setattr(module.catalog, "matches", lambda source=None: MATCHES)
    monkeypatch.setattr(module, "REPORT", tmp_path / "out" / "tracking_audit.json")
    for match in MATCHES:
        data = _idsse_like() if match.source == "idsse" else _skillcorner_like()
        schema.save(data, catalog.derived_dir(match.source, match.match_id))
    return module


def test_the_report_has_every_match_with_four_verdicts(audit):
    assert audit.main([]) == 0
    report = json.loads(audit.REPORT.read_text())
    assert {"generated_at", "git_sha", "thresholds", "excluded", "demos"} <= set(report)
    assert report["n_matches"] == len(report["matches"]) == 4
    for row in report["matches"]:
        for key in ("verdicts", "shares", "shares_with_estimated"):
            assert set(row[key]) == set(ANALYSES)
    assert report["thresholds"]["RELIABLE_SHARE"] == quality.RELIABLE_SHARE
    assert set(report["sources"]) == {"idsse", "skillcorner"}
    assert report["sources"]["idsse"]["analyses"]["shape"]["verdict"] == "reliable"
    assert [d["team"] for d in report["demos"]] == ["Gamma"]


def test_a_source_without_the_flag_has_null_and_no_framing(audit):
    audit.main([])
    text = audit.REPORT.read_text()
    assert "NaN" not in text
    report = json.loads(text)
    idsse = report["matches"][0]
    assert idsse["quality"]["observed_share"] is None
    assert idsse["framing"] is None
    assert set(report["framing"]) == {"skillcorner"}


def test_blackouts_tell_empty_frames_from_estimated_ones(audit):
    audit.main([])
    report = json.loads(audit.REPORT.read_text())
    found = report["matches"][1]["framing"]["blackouts"]
    assert found == {
        "count": 1,
        "total_s": pytest.approx(3.0),
        "max_s": pytest.approx(3.0),
        "share_of_play": pytest.approx(30 / FRAMES),
        "frames_without_rows": RATE,
        "frames_estimated_only": 2 * RATE,
    }
    total = report["framing"]["skillcorner"]["blackouts"]
    assert total["count"] == 3
    assert total["frames_estimated_only"] == 6 * RATE


def test_zones_are_pooled_by_their_row_counts(audit):
    audit.main([])
    report = json.loads(audit.REPORT.read_text())
    zones = report["framing"]["skillcorner"]["observed_by_zone"]
    assert len(zones) == 9
    # 22 players, FRAMES frames, minus the 1 s without rows; 3 matches
    assert sum(z["n"] for z in zones) == 3 * 22 * (FRAMES - RATE)
    observed = sum(z["n"] * z["observed_share"] for z in zones if z["n"])
    assert observed == pytest.approx(3 * 22 * (FRAMES - 3 * RATE))


def test_a_missing_match_stops_the_audit(audit, capsys):
    (catalog.derived_dir("skillcorner", "S2") / "meta.json").unlink()
    assert audit.main([]) == 1
    assert "S2" in capsys.readouterr().out
    assert not audit.REPORT.exists()


def test_an_excluded_match_is_listed_with_its_reason(audit, monkeypatch):
    (catalog.derived_dir("skillcorner", "S2") / "meta.json").unlink()
    monkeypatch.setitem(audit.catalog.EXCLUDED_MATCHES, ("skillcorner", "S2"), "unreadable file")
    assert audit.main([]) == 0
    report = json.loads(audit.REPORT.read_text())
    assert report["n_matches"] == 3
    assert report["excluded"] == [
        {"source": "skillcorner", "match_id": "S2", "reason": "unreadable file"}
    ]


def test_the_tables_are_made_from_the_report(audit, monkeypatch):
    audit.main([])
    tables = _script("render_tables")
    monkeypatch.setattr(tables, "TRACKING_REPORT", audit.REPORT)
    assert "docs/TRACKING_DATA.md" in tables.DOCUMENTS
    quality_table = tables.TABLES["tracking_quality"]()
    assert all(m.match_id in quality_table for m in MATCHES)
    verdicts = tables.TABLES["tracking_verdicts"]()
    assert "not its precision" in verdicts
    assert "Gamma" in tables.TABLES["tracking_demos"]()
    assert "bottom" in tables.TABLES["tracking_framing"]()


def test_shares_with_estimated_count_the_estimated_positions(audit):
    audit.main([])
    row = json.loads(audit.REPORT.read_text())["matches"][1]
    # 1 s without rows and 2 s only estimated, out of FRAMES
    assert row["shares"]["shape"] == pytest.approx(1 - 30 / FRAMES)
    assert row["shares_with_estimated"]["shape"] == pytest.approx(1 - RATE / FRAMES)


def _with_dark_run(data, first, seconds, stopped_from=FRAMES):
    """No player observed for `seconds` from frame `first`; out of play from `stopped_from`."""
    positions = data.positions.copy()
    dark = (positions["team"] != "ball") & positions["frame"].between(
        first, first + seconds * RATE - 1
    )
    positions.loc[dark, "observed"] = False
    frames = data.frames.copy()
    frames.loc[frames["frame"] >= stopped_from, "in_play"] = False
    return replace(data, positions=positions, frames=frames)


def test_blackout_shares_are_over_play_and_differ_by_match(audit):
    half = FRAMES // 2
    for match_id, seconds, stopped_from in (("S1", 3, half), ("S2", 6, FRAMES), ("S3", 12, FRAMES)):
        data = _with_dark_run(make_match(), 100, seconds, stopped_from)
        schema.save(data, catalog.derived_dir("skillcorner", match_id))
    audit.main([])
    report = json.loads(audit.REPORT.read_text())
    shares = [3 * RATE / half, 6 * RATE / FRAMES, 12 * RATE / FRAMES]
    by_match = [row["framing"]["blackouts"]["share_of_play"] for row in report["matches"][1:]]
    assert by_match == pytest.approx(shares)
    total = report["framing"]["skillcorner"]["blackouts"]
    assert total["max_s"] == pytest.approx(12.0)
    assert total["share_of_play"] == pytest.approx(21 * RATE / (half + 2 * FRAMES))
    assert total["share_of_play_by_match"] == pytest.approx(
        {"median": sorted(shares)[1], "min": min(shares), "max": max(shares)}
    )


def test_the_share_of_samples_without_a_polygon(audit):
    seconds = FRAMES // RATE
    for match_id, with_view in (("S1", 0.75), ("S2", 0.5), ("S3", 0.0)):
        data = make_match()
        frames = data.frames.copy()
        corners = [-10.0, 10.0, -10.0, -10.0, 10.0, -10.0, 10.0, 10.0]
        frames["view"] = pd.Series(
            [corners if f < with_view * FRAMES else None for f in frames["frame"]], dtype=object
        )
        schema.save(replace(data, frames=frames), catalog.derived_dir("skillcorner", match_id))
    audit.main([])
    report = json.loads(audit.REPORT.read_text())
    assert report["matches"][1]["framing"]["visible_area_samples"] == seconds
    assert report["matches"][1]["framing"]["visible_area_missing_samples"] == seconds // 4
    assert report["framing"]["skillcorner"]["visible_area_missing_share"] == pytest.approx(
        {"median": 0.5, "min": 0.25, "max": 1.0}
    )


def test_a_match_without_a_value_is_left_out_of_the_spread(audit):
    nan = float("nan")
    assert audit._spread([nan, 3.0, 1.0]) == {"median": 2.0, "min": 1.0, "max": 3.0}
    assert all(math.isnan(v) for v in audit._spread([nan]).values())


# --- the four tables, row by row --------------------------------------------------------


def _quality(step):
    return {
        "frame_completeness": 0.9 + step / 100,
        "in_play_minutes": 50 + step,
        "ball_present_share": 0.8 + step / 100,
        "possession_known_share": 0.7 + step / 100,
        "speed_violation_share": step / 10000,
        "observed_share": None if step == 1 else 0.6 + step / 100,
    }


def _zones():
    return [
        {"third": third, "channel": channel, "n": 10 * i + j, "observed_share": (10 * i + j) / 100}
        for i, third in enumerate(("left", "middle", "right"), start=1)
        for j, channel in enumerate(("bottom", "centre", "top"), start=1)
    ]


def _report():
    match = {
        "source": "idsse",
        "match_id": "I1",
        "home": "Alpha",
        "away": "Beta",
        "quality": _quality(1),
        "shares": {"shape": 0.91, "distances": 0.62},
        "shares_with_estimated": {"shape": 0.93, "distances": 0.64},
        "verdicts": {"shape": "reliable", "distances": "limited"},
        "framing": None,
    }
    other = {
        **match,
        "source": "skillcorner",
        "match_id": "S1",
        "home": "Gamma",
        "away": "Alpha",
        "quality": _quality(2),
        "shares": {"shape": 0.45, "distances": 0.25},
        "shares_with_estimated": {"shape": 0.96, "distances": 0.86},
        "verdicts": {"shape": "excluded", "distances": "excluded"},
        "framing": {
            "visible_area_share": 0.31,
            "visible_area_missing_samples": 7,
            "visible_area_samples": 90,
            "blackouts": {
                "count": 4,
                "total_s": 12.5,
                "max_s": 6.2,
                "share_of_play": 0.052,
                "frames_without_rows": 33,
                "frames_estimated_only": 92,
            },
        },
    }

    def analysis(verdict, median, with_estimated):
        return {
            "verdict": verdict,
            "n_reliable": 5,
            "n_limited": 3,
            "n_excluded": 1,
            "share": {"median": median, "min": median - 0.1, "max": median + 0.1},
            "share_with_estimated": {
                "median": with_estimated,
                "min": with_estimated - 0.02,
                "max": with_estimated + 0.02,
            },
        }

    roles = [
        {"role": "DEF", "in_possession": True, "n": 100, "observed_share": 0.71},
        {"role": "DEF", "in_possession": False, "n": 200, "observed_share": 0.82},
    ]
    return {
        "matches": [match, other],
        "sources": {
            "idsse": {"analyses": {"shape": analysis("limited", 0.75, 0.77)}},
            "skillcorner": {"analyses": {"shape": analysis("excluded", 0.35, 0.95)}},
        },
        "framing": {"skillcorner": {"observed_by_zone": _zones(), "observed_by_role": roles}},
        "demos": [
            {
                "source": "idsse",
                "team": "Alpha",
                "match_ids": ["I1"],
                "n_reliable": 3,
                "mean_share": 0.765,
            }
        ],
    }


@pytest.fixture
def rendered(tmp_path, monkeypatch):
    path = tmp_path / "report.json"
    report = _report()
    # two more matches of Alpha in the source, so that "available" differs from "proposed"
    report["matches"] += [{**report["matches"][0], "match_id": i} for i in ("I2", "I3")]
    path.write_text(json.dumps(report))
    tables = _script("render_tables")
    monkeypatch.setattr(tables, "TRACKING_REPORT", path)
    return lambda name: tables.TABLES[name]().splitlines()


def test_the_quality_table_rows(rendered):
    lines = rendered("tracking_quality")
    assert (
        "| IDSSE | I1 | Alpha - Beta | 91.0% | 51.0 | 81.0% | 71.0% | 0.010% | n/a |" in lines
    )
    assert (
        "| SkillCorner | S1 | Gamma - Alpha | 92.0% | 52.0 | 82.0% | 72.0% | 0.020% | 62.0% |"
        in lines
    )
    assert "| IDSSE | I1 | 91.0% (93.0%) reliable | 62.0% (64.0%) limited |" in lines
    assert "| SkillCorner | S1 | 45.0% (96.0%) excluded | 25.0% (86.0%) excluded |" in lines


def test_the_verdicts_table_rows(rendered):
    lines = rendered("tracking_verdicts")
    assert (
        "| IDSSE | shape | limited | 5 / 3 / 1 | 75.0% | 65.0% to 85.0% "
        "| 77.0% (75.0% to 79.0%) | presence of the data, not its precision (no observed flag) |"
        in lines
    )
    assert (
        "| SkillCorner | shape | excluded | 5 / 3 / 1 | 35.0% | 25.0% to 45.0% "
        "| 95.0% (93.0% to 97.0%) | players observed by the provider |" in lines
    )


def test_the_framing_table_rows(rendered):
    lines = rendered("tracking_framing")
    assert "| S1 | 31.0% | 7 of 90 | 4 | 12.5 | 6.2 | 5.2% | 33 | 92 |" in lines
    zones = lines.index("| Channel \\ third | left | middle | right |")
    assert lines[zones + 2 : zones + 5] == [
        "| top | 13.0% (n 13) | 23.0% (n 23) | 33.0% (n 33) |",
        "| centre | 12.0% (n 12) | 22.0% (n 22) | 32.0% (n 32) |",
        "| bottom | 11.0% (n 11) | 21.0% (n 21) | 31.0% (n 31) |",
    ]
    assert "| DEF | 71.0% (n 100) | 82.0% (n 200) |" in lines


def test_the_demos_table_rows(rendered):
    assert (
        "| IDSSE | Alpha | 3 | I1 (home, Beta) | 3 of 4 | 76.5% |" in rendered("tracking_demos")
    )
