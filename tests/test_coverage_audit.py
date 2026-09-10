"""The completeness rule that decides which competition-seasons Module 0 may use.

This rule was wrong twice before it was right, and both failures were silent -- they produced a
verdict for every season and an inclusion list that looked reasonable:

  1. "any stage other than Regular Season means tournament" filed NWSL 2023, the Indian Super
     League and Serie A Women as tournaments, because a league with playoffs carries both. All
     three are complete league seasons and all three were then dropped.
  2. "a tournament is complete iff it contains a Final" passed all fifteen Champions League
     releases, each of which is a single match between two teams.

Neither would have raised. The corpus would simply have been the wrong corpus, and every Module 0
number computed on it would have inherited that quietly. These tests pin the traps rather than the
happy path.
"""

from __future__ import annotations

import importlib.util

import pytest

from tacticalgraph.config import REPO_ROOT


def _load_audit():
    path = REPO_ROOT / "scripts" / "audit_coverage.py"
    spec = importlib.util.spec_from_file_location("audit_coverage", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


audit = _load_audit()


def _match(home: str, away: str, stage: str = "Regular Season", week: int | None = None) -> dict:
    return {
        "home_team": {"home_team_name": home},
        "away_team": {"away_team_name": away},
        "competition_stage": {"name": stage},
        **({"match_week": week} if week is not None else {}),
    }


def _double_round_robin(n_teams: int, weeks: bool = True) -> list[dict]:
    teams = [f"T{i}" for i in range(n_teams)]
    out, week = [], 1
    for home in teams:
        for away in teams:
            if home != away:
                out.append(_match(home, away, week=week if weeks else None))
                week = week % (2 * (n_teams - 1)) + 1
    return out


def _row(**kw) -> dict:
    base = {
        "competition_id": 1, "season_id": 1, "competition_name": "X", "season_name": "S",
        "country_name": "C", "competition_gender": "male", "competition_youth": False,
        "competition_international": False, "match_available_360": None,
    }
    return {**base, **kw}


def test_a_full_double_round_robin_is_complete() -> None:
    verdict = audit._classify(_row(), _double_round_robin(20))
    assert verdict["format"] == "league"
    assert verdict["verdict"] == "complete"


def test_a_league_with_playoffs_is_still_a_league() -> None:
    """NWSL 2023, the Indian Super League and Serie A Women all ship Regular Season + knockout."""
    matches = _double_round_robin(12)
    matches += [_match("T0", "T1", stage="Semi-finals"), _match("T0", "T2", stage="Final")]
    verdict = audit._classify(_row(), matches)
    assert verdict["format"] == "league", "playoffs must not reclassify a league as a tournament"
    assert verdict["verdict"] == "complete"


def test_a_finals_only_release_is_not_a_complete_tournament() -> None:
    """Fifteen Champions League seasons are exactly this: one match, two teams, a Final."""
    verdict = audit._classify(
        _row(competition_international=True), [_match("A", "B", stage="Final")]
    )
    assert verdict["format"] == "tournament"
    assert verdict["verdict"] == "sample"
    assert "finals-only" in verdict["reason"]


def test_a_real_tournament_is_complete() -> None:
    matches = [_match(f"T{i}", f"T{i + 1}", stage="Group Stage") for i in range(16)]
    matches.append(_match("T0", "T1", stage="Final"))
    verdict = audit._classify(_row(competition_international=True), matches)
    assert verdict["verdict"] == "complete"


def test_a_sparse_league_sample_is_a_sample() -> None:
    """La Liga 2018/19 is 34 matches of 380, spread across the calendar."""
    matches = [_match(f"T{i % 20}", f"T{(i + 1) % 20}", week=i * 5 % 38 + 1) for i in range(34)]
    verdict = audit._classify(_row(), matches)
    assert verdict["verdict"] == "sample"


def test_an_abandoned_season_is_curtailed_not_sampled() -> None:
    """WSL 2019/20 stopped in March 2020: dense up to the week it stopped, then nothing."""
    matches = []
    for week in range(1, 18):
        for pair in range(6):
            matches.append(_match(f"T{pair}", f"T{pair + 6}", week=week))
    verdict = audit._classify(_row(), matches)
    assert verdict["verdict"] == "curtailed", verdict["reason"]
    assert verdict["week_density"] >= audit.CURTAILED_MIN_DENSITY


@pytest.mark.parametrize("n_teams", [2, 4, 7])
def test_small_tournaments_never_pass_the_team_floor(n_teams: int) -> None:
    """The historic World Cup releases are 1-6 matches; none is a tournament."""
    teams = [f"T{i}" for i in range(n_teams)]
    matches = [_match(teams[i], teams[(i + 1) % n_teams], stage="Final") for i in range(n_teams)]
    verdict = audit._classify(_row(competition_international=True), matches)
    assert verdict["verdict"] == "sample"


def test_the_deficit_is_recorded_rather_than_rounded_away() -> None:
    """Ligue 1 2015/16 is 377 of 380 and passes -- but the three absent matches are reported."""
    matches = _double_round_robin(20)[:-3]
    verdict = audit._classify(_row(), matches)
    assert verdict["verdict"] == "complete"
    assert verdict["matches_absent"] == 3
    assert verdict["pct_of_expected"] < 1.0
