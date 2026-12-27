"""Module 0: measure every complete competition-season and write the league-wide baseline.

Reads many corpora and compares them; never merges them. Per-corpus namespacing exists so two
competitions cannot land in one table, and this script respects that -- it loads each corpus's
action store separately and joins only the summarised rows.

Three comparison axes, each matched to what the data can carry (see `docs/MODULE0_LEAGUE_BASELINE.md`):

  cross_league_2015_16   the four complete men's league seasons. All 2015/16, one provider, so a
                         difference between them is not a difference in era or annotation.
  womens_league_trend    the FA WSL's four seasons -- the only genuine season panel in the open
                         corpus. Gated by `scripts/audit_annotation_drift.py`: a metric built on an
                         action type whose per-match rate moves across seasons is not reported as
                         a trend.
  tournament_pairs       two time points per competition. A comparison, never a trend.

Every figure carries a 95% interval resampled **by match**, and every pairwise claim is checked for
separability. Overlapping intervals are reported as overlapping rather than ranked.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tacticalgraph.analysis.league_baseline import (  # noqa: E402
    METRICS,
    gate,
    per_team_match,
    separable,
    summarise,
)
from tacticalgraph.config import MODULE0_CORPORA, Paths  # noqa: E402
from tacticalgraph.eval.resources import ResourceMonitor  # noqa: E402
from tacticalgraph.provenance import stamp  # noqa: E402

log = logging.getLogger("build_league_baseline")

# The four complete men's league seasons. They share a season by necessity, not by design: it is
# the only one StatsBomb released in full for more than one league.
CROSS_LEAGUE_2015_16: tuple[str, ...] = (
    "premier_league",
    "serie_a",
    "la_liga_2015_2016",
    "ligue_1_2015_2016",
)

WOMENS_TREND: tuple[str, ...] = tuple(
    s for s in sorted(MODULE0_CORPORA) if s.startswith("fa_womens_super_league")
)

TOURNAMENT_PAIRS: tuple[tuple[str, str], ...] = (
    ("fifa_world_cup_2018", "world_cup_2022"),
    ("uefa_euro_2020", "uefa_euro_2024"),
    ("womens_world_cup_2019", "womens_world_cup_2023"),
    ("uefa_womens_euro_2022", "uefa_womens_euro_2025"),
)


def _available(slugs: tuple[str, ...]) -> list[str]:
    """Corpora whose action store has actually been built.

    Reported rather than silently skipped: a missing corpus changes what a comparison means, so
    the report records which members of each axis were present.
    """
    out = []
    for slug in slugs:
        try:
            paths = Paths.load(slug)
        except Exception:  # noqa: BLE001
            continue
        if any(paths.spadl.glob("season=*")):
            out.append(slug)
    return out


def _axis(summary: pd.DataFrame, slugs: list[str], expected: tuple[str, ...]) -> dict:
    """One comparison axis: its members, its drift verdict, and its separability.

    The gate runs per axis rather than once globally, because comparability is a property of the
    comparison being made. Four leagues in one season and four seasons of one league are exposed
    to different failure modes, and a type safe for one may not be safe for the other.
    """
    rows = summary[summary["corpus"].isin(slugs)]
    pairs = []
    for metric in METRICS:
        for i, a in enumerate(slugs):
            for b in slugs[i + 1 :]:
                pairs.append({
                    "metric": metric,
                    "a": a,
                    "b": b,
                    "separable": separable(rows, metric, a, b),
                })
    n_sep = sum(p["separable"] for p in pairs)
    verdict = gate(tuple(slugs)) if len(slugs) > 1 else {}
    return {
        "members": slugs,
        "drift_gate": verdict,
        "missing": [s for s in expected if s not in slugs],
        "n_pairwise_comparisons": len(pairs),
        "n_separable": n_sep,
        "pairwise": pairs,
        "summary": json.loads(rows.to_json(orient="records")),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpora", nargs="+", default=None)
    parser.add_argument("--n-boot", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    parser.add_argument(
        "--report-corpus", default="premier_league",
        help="whose reports/ directory the cross-corpus report is written to. Module 0 spans "
             "twenty corpora but the demo bundle is built from one, and only reports under that "
             "corpus ship with it -- the same arrangement Module 5's reports already use.",
    )
    parser.add_argument(
        "--per-match-out", default=None,
        help="optional parquet of the raw per-team-match rows, for the Kaggle cache",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s | %(message)s")

    wanted = tuple(args.corpora) if args.corpora else tuple(
        sorted(set(MODULE0_CORPORA) | {"premier_league", "serie_a", "world_cup_2022"})
    )
    slugs = _available(wanted)
    if not slugs:
        log.error("no corpus has a built action store; run ingest.py then build_spadl.py")
        return 1
    log.info("measuring %d of %d corpora", len(slugs), len(wanted))

    frames = []
    with ResourceMonitor("module0-per-team-match") as monitor:
        for slug in slugs:
            try:
                frame = per_team_match(Paths.load(slug))
            except Exception as exc:  # noqa: BLE001 - one bad corpus must not lose the rest
                log.error("%s failed: %s", slug, exc)
                continue
            log.info("%-38s %5d team-matches", slug, len(frame))
            frames.append(frame)
    per_match = pd.concat(frames, ignore_index=True)

    with ResourceMonitor("module0-bootstrap") as boot_monitor:
        summary = summarise(per_match, n_boot=args.n_boot, seed=args.seed)

    measured = sorted(per_match["corpus"].unique())
    report = {
        "corpora_measured": measured,
        "n_team_matches": int(len(per_match)),
        "n_matches": int(per_match["game_id"].nunique()),
        "metrics": list(METRICS),
        "uncertainty": {
            "n_boot": args.n_boot,
            "seed": args.seed,
            "resampled_by": "match",
            "why": "the two rows of a match share an opponent, a referee and a game state; "
                   "resampling rows would narrow every interval",
        },
        "axes": {
            "cross_league_2015_16": _axis(
                summary, [s for s in CROSS_LEAGUE_2015_16 if s in measured], CROSS_LEAGUE_2015_16
            ),
            "womens_league_trend": _axis(
                summary, [s for s in WOMENS_TREND if s in measured], WOMENS_TREND
            ),
        },
        "tournament_pairs": [
            {
                "before": a,
                "after": b,
                "present": a in measured and b in measured,
                "separable": {
                    metric: separable(summary, metric, a, b) for metric in METRICS
                } if a in measured and b in measured else {},
            }
            for a, b in TOURNAMENT_PAIRS
        ],
        "summary": json.loads(summary.to_json(orient="records")),
        "resources": [monitor.as_dict(), boot_monitor.as_dict()],
    }

    out = (
        Path(args.out) if args.out
        else Paths.load(args.report_corpus).reports / "module0_league_baseline.json"
    )
    report["provenance"] = stamp()
    out.write_text(json.dumps(report, indent=2))

    for axis, payload in report["axes"].items():
        log.info("%s: %d corpora, %d/%d pairwise comparisons separable",
                 axis, len(payload["members"]), payload["n_separable"],
                 payload["n_pairwise_comparisons"])
        if payload["missing"]:
            log.warning("  missing from this axis: %s", ", ".join(payload["missing"]))
        verdicts = payload.get("drift_gate", {}).get("metric_verdicts", {})
        if verdicts:
            usable = [m for m, v in verdicts.items() if v["verdict"] == "comparable"]
            log.info("  drift gate: %d of %d metrics comparable%s",
                     len(usable), len(verdicts), f" ({', '.join(usable)})" if usable else "")
            if not usable:
                log.warning("  no metric on this axis survives the gate; no trend may be drawn")

    if args.per_match_out:
        destination = Path(args.per_match_out)
        destination.parent.mkdir(parents=True, exist_ok=True)
        per_match.to_parquet(destination, index=False)
        log.info("wrote per-team-match rows to %s (%.1f KB)",
                 destination, destination.stat().st_size / 1e3)

    log.info("wrote %s", out)
    print()
    print(summary.pivot_table(index="corpus", columns="metric", values="mean").round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
