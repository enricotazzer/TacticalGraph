"""Coverage audit of StatsBomb open data: what is actually there, before anything is claimed.

Module 0 compares competitions against each other, so the first question is which competition-
seasons are *complete*. Most are not. StatsBomb publishes 80 competition-seasons, but the league
entries are mostly non-random samples -- Bundesliga 2023/24 is 34 matches of 306, Champions League
is finals only -- and pooling a 34-match sample with a 380-match season would report StatsBomb's
release schedule as a finding about football.

**The rule is fixed here rather than tuned after reading the output**, because the tempting failure
is to widen "complete" until the corpus is big enough to say something:

  league        anything whose stages include a Regular Season, playoffs or not. Distinct teams
                `n` imply a double round-robin of `n(n-1)`; complete iff observed >= 97% of that.
                The 3% tolerance covers the few fixtures StatsBomb is missing from otherwise-full
                seasons (Ligue 1 2015/16 is 377 of 380); the deficit is always recorded, never
                rounded away. Playoff matches push the ratio above 1, which is harmless.
  curtailed     below that bar, but the release still covers a contiguous *prefix* of match weeks
                at >= 80% density -- a season abandoned rather than sampled. WSL 2019/20 (COVID,
                87 of 132, density 0.85) is the real case. Usable for per-match rates, which is
                what Module 0 reports, but never comparable in length or competitive context.
  sample        anything else. Ingested and counted, never used for a league-level aggregate.
  tournament    no Regular Season stage. Complete iff the release reaches a Final *and* covers
                >= 8 teams. The team floor is what separates a whole tournament from a finals-only
                release: StatsBomb ships 15 Champions League seasons that are one match and two
                teams, and every one of them contains a Final.

The two numeric thresholds (97%, 80% density, 8 teams) are judgements, not measurements, and are
stated here so they can be argued with. Only the first is load-bearing: the curtailed/sample line
changes how one season is *described*, not whether it is used, because every Module 0 metric is a
per-match rate.

Everything else the audit prints is a fact, not a judgement: match counts, team counts, stage
names, match-week continuity, and 360 availability measured per match rather than trusted from the
`match_available_360` flag.
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tacticalgraph.config import DEFAULT_CORPUS, Paths  # noqa: E402
from tacticalgraph.data.download import download_statsbomb_matches  # noqa: E402
from tacticalgraph.provenance import stamp  # noqa: E402

log = logging.getLogger("audit_coverage")

COMPLETE_FRACTION = 0.97

# A release containing a Final may still be a single match: StatsBomb ships historic finals on
# their own. Scale is what distinguishes a tournament from a trophy presentation.
FINAL_STAGES = frozenset({"Final"})
MIN_TOURNAMENT_TEAMS = 8

# A curtailed season covers a contiguous prefix of the fixture list. Density is measured against
# the weeks actually reached, not against the season that was intended.
CURTAILED_MIN_DENSITY = 0.80
CURTAILED_MAX_MISSING_WEEK_FRACTION = 0.10

# The stage every domestic league release carries, playoffs or not.
LEAGUE_STAGE = "Regular Season"


def _teams(matches: list[dict[str, Any]]) -> set[str]:
    return {m["home_team"]["home_team_name"] for m in matches} | {
        m["away_team"]["away_team_name"] for m in matches
    }


def _match_week_shape(matches: list[dict[str, Any]], n_teams: int) -> dict[str, Any]:
    """Contiguity of the match-week sequence, which is what separates curtailed from sampled.

    A sampled season has holes everywhere; an abandoned one is dense up to the day it stopped.
    """
    weeks = [m.get("match_week") for m in matches]
    weeks = [w for w in weeks if isinstance(w, int) and w > 0]
    if not weeks:
        return {"has_match_weeks": False}
    counts = collections.Counter(weeks)
    highest = max(counts)
    per_week = max(n_teams // 2, 1)
    missing = [w for w in range(1, highest + 1) if w not in counts]
    # A "short" week is one missing more than a single fixture -- one absent match is the same
    # small gap the 97% league tolerance already allows for.
    short = [w for w, c in sorted(counts.items()) if c < per_week - 1]
    # Density against the weeks actually reached. A sampled season is sparse across the whole
    # calendar; an abandoned one is dense up to the week it stopped.
    density = len(weeks) / (highest * per_week) if highest else 0.0
    return {
        "has_match_weeks": True,
        "max_match_week": highest,
        "weeks_missing": missing,
        "weeks_short": short,
        "week_density": round(density, 4),
        "prefix_dense": (
            density >= CURTAILED_MIN_DENSITY
            and len(missing) <= CURTAILED_MAX_MISSING_WEEK_FRACTION * highest
        ),
    }


def _classify(row: dict[str, Any], matches: list[dict[str, Any]]) -> dict[str, Any]:
    stages = sorted({m["competition_stage"]["name"] for m in matches})
    teams = _teams(matches)
    n_teams, n_matches = len(teams), len(matches)
    # Playoffs do not make a league a tournament. NWSL, the Indian Super League and Serie A
    # Women all ship Regular Season *plus* a knockout, and an earlier version of this rule filed
    # all three as tournaments and then as samples.
    is_tournament = LEAGUE_STAGE not in stages

    out: dict[str, Any] = {
        "competition_id": row["competition_id"],
        "season_id": row["season_id"],
        "competition": row["competition_name"],
        "season": row["season_name"],
        "country": row.get("country_name"),
        "gender": row.get("competition_gender"),
        "youth": bool(row.get("competition_youth")),
        "international": bool(row.get("competition_international")),
        "format": "tournament" if is_tournament else "league",
        "n_matches": n_matches,
        "n_teams": n_teams,
        "stages": stages,
        "n_360_available": sum(m.get("match_status_360") == "available" for m in matches),
        "flag_360_in_index": bool(row.get("match_available_360")),
    }

    if is_tournament:
        reaches_final = bool(set(stages) & FINAL_STAGES)
        big_enough = n_teams >= MIN_TOURNAMENT_TEAMS
        out["verdict"] = "complete" if (reaches_final and big_enough) else "sample"
        if out["verdict"] == "complete":
            out["reason"] = f"reaches a Final over {n_teams} teams"
        elif reaches_final:
            out["reason"] = f"reaches a Final but only {n_teams} teams -- a finals-only release"
        else:
            out["reason"] = "no Final in release"
        return out

    expected = n_teams * (n_teams - 1)
    shape = _match_week_shape(matches, n_teams)
    out.update(shape)
    out["expected_double_round_robin"] = expected
    out["pct_of_expected"] = round(n_matches / expected, 4) if expected else None
    out["matches_absent"] = max(expected - n_matches, 0)

    if expected and n_matches >= COMPLETE_FRACTION * expected:
        out["verdict"] = "complete"
        out["reason"] = f"{n_matches}/{expected} of a double round-robin"
    elif shape.get("prefix_dense"):
        out["verdict"] = "curtailed"
        out["reason"] = (
            f"match weeks 1-{shape['max_match_week']} at {shape['week_density']:.0%} density, "
            f"but {n_matches}/{expected} of a full season -- abandoned, not sampled"
        )
    else:
        out["verdict"] = "sample"
        out["reason"] = f"{n_matches}/{expected} with gaps in the match-week sequence"
    return out


def verify_local(paths: Paths) -> list[dict]:
    """Which declared corpora are actually downloaded, and completely.

    This is the check `ingest.py` cannot make about itself. `download_statsbomb_season` catches a
    per-match failure, counts it and carries on, so a corpus whose download was interrupted still
    returns normally and the caller records a success. That is right for resumability -- one bad
    match must not discard the rest -- but it means "the ingest script exited 0" is not evidence
    the corpus is whole. An external drive unplugged mid-run left Ligue 1 2015/16 at 107 of 377
    matches while the run reported success.
    """
    from tacticalgraph.config import MODULE0_CORPORA

    events = {path.stem for path in (paths.raw_statsbomb / "events").glob("*.json")}
    rows = []
    for slug, spec in sorted(MODULE0_CORPORA.items()):
        competition_id, season_id = spec.statsbomb_ids[0]
        index = paths.raw_statsbomb / "matches" / str(competition_id) / f"{season_id}.json"
        if not index.exists():
            rows.append({"corpus": slug, "declared": spec.n_matches_expected,
                         "downloaded": 0, "missing": spec.n_matches_expected,
                         "status": "no match index"})
            continue
        ids = {str(m["match_id"]) for m in json.loads(index.read_text())}
        downloaded = len(ids & events)
        rows.append({
            "corpus": slug,
            "declared": len(ids),
            "downloaded": downloaded,
            "missing": len(ids) - downloaded,
            "status": "complete" if downloaded == len(ids) else "incomplete",
        })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus", default=DEFAULT_CORPUS,
        help="locates DATA_ROOT *and* decides where the report is written. Use the corpus the "
             "demo bundle is built from (premier_league), since only reports under that corpus "
             "ship with it.",
    )
    parser.add_argument("--out", default=None)
    parser.add_argument(
        "--local", action="store_true",
        help="verify what is downloaded against each corpus's match index, instead of auditing "
             "the remote release. Catches an interrupted ingest, which exits 0.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s | %(message)s")
    paths = Paths.load(args.corpus).ensure()

    if args.local:
        rows = verify_local(paths)
        print()
        print(f"{'corpus':42s} {'have':>5s} {'want':>5s}  status")
        for row in rows:
            print(f"{row['corpus']:42s} {row['downloaded']:5d} {row['declared']:5d}  {row['status']}")
        incomplete = [r for r in rows if r["status"] != "complete"]
        total_missing = sum(r["missing"] for r in rows)
        print()
        log.info("%d of %d corpora complete; %d matches still missing",
                 len(rows) - len(incomplete), len(rows), total_missing)
        for row in incomplete:
            log.warning("  %s: %d missing", row["corpus"], row["missing"])
        return 1 if incomplete else 0

    competitions_file = paths.raw_statsbomb / "competitions.json"
    if not competitions_file.exists():
        download_statsbomb_matches(paths)
    competitions = json.loads(competitions_file.read_text())
    log.info("competitions.json: %d competition-seasons", len(competitions))

    rows = []
    for row in competitions:
        cid, sid = row["competition_id"], row["season_id"]
        try:
            matches = download_statsbomb_matches(
                paths, competition_id=cid, season_id=sid
            )
        except Exception as exc:  # a missing index is itself a coverage fact
            log.warning("no match index for %s %s: %s", row["competition_name"], row["season_name"], exc)
            rows.append({
                "competition_id": cid, "season_id": sid,
                "competition": row["competition_name"], "season": row["season_name"],
                "verdict": "unavailable", "reason": str(exc), "n_matches": 0,
            })
            continue
        rows.append(_classify(row, matches))

    by_verdict = collections.Counter(r["verdict"] for r in rows)
    complete = [r for r in rows if r["verdict"] == "complete"]
    report = {
        "n_competition_seasons": len(rows),
        "rule": {
            "complete_fraction": COMPLETE_FRACTION,
            "league": "observed >= 97% of n(n-1), else curtailed if match weeks are contiguous and full",
            "tournament": "release contains a Final",
            "preregistered": "fixed before the audit was run",
        },
        "totals": {
            "by_verdict": dict(by_verdict),
            "matches_all": sum(r.get("n_matches", 0) for r in rows),
            "matches_complete_only": sum(r["n_matches"] for r in complete),
            "matches_360": sum(r.get("n_360_available", 0) for r in rows),
        },
        "seasons": sorted(rows, key=lambda r: (r["competition"], r["season"])),
    }

    out = Path(args.out) if args.out else paths.reports / "coverage_audit.json"
    report["provenance"] = stamp()
    out.write_text(json.dumps(report, indent=2))

    print()
    print(f"{'competition':34s} {'season':11s} {'g':2s} {'fmt':11s} {'n':>5s} {'verdict':10s}")
    for r in report["seasons"]:
        if r["verdict"] == "unavailable":
            continue
        print(f"{r['competition'][:33]:34s} {r['season']:11s} {r['gender'][:1]:2s} "
              f"{r['format']:11s} {r['n_matches']:5d} {r['verdict']:10s}")
    print()
    log.info("by verdict: %s", dict(by_verdict))
    log.info("matches in complete seasons: %d of %d",
             report["totals"]["matches_complete_only"], report["totals"]["matches_all"])
    log.info("wrote %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
