#!/usr/bin/env python
"""Tune the possession-segmentation rule against StatsBomb's native possession counter.

    python scripts/tune_possession.py --corpus premier_league

**Why this is not in `validate_harmonization.py`.** That script refuses to run on a single-provider
corpus by design -- every section of it contrasts the StatsBomb season against the Wyscout one --
and the best ground truth for segmentation is the 380-match single-provider Premier League corpus.
It also *reports* the rule rather than fitting it, and mixing "score the shipped rule" with "search
for a better one" in one entry point invites reporting a swept number as if it were a held-out one.

**The measurement that motivated this.** Against StatsBomb's counter on 40 Premier League matches
the shipped rule produces 248.7 chains per match against StatsBomb's 184.7. The published
explanation -- that chains restart on every set piece -- is wrong: StatsBomb starts a new possession
at 100.0% of set-piece restarts too, of every type. All 3,613 excess chain starts come from the
team-change rule, and 1,786 of them land on `tackle`/`clearance`/`interception`, the contest types
the flicker guard was supposed to absorb but could not, because it only ever looked one action wide.

**The trade-off that sets the objective.** We over-split 90.3/match *and* under-split 26.2/match.
Absorbing harder fixes the first and worsens the second, so chain count is a diagnostic, never the
target: a rule that matched StatsBomb's count while scrambling the boundaries would look like a
win. Adjusted Rand index is the objective because it is the one metric that penalises both
directions.

**Tuned and reported on disjoint matchweeks.** A rule fitted against the counter and then scored on
the same matches is overfitted, which is the same failure this project rejects for its models. The
grid is searched on early matchweeks and the winner is reported on late ones, once.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from tacticalgraph.config import CORPORA, Paths  # noqa: E402
from tacticalgraph.data.enrichment import load_enrichment  # noqa: E402
from tacticalgraph.data.possession import (  # noqa: E402
    evaluate_possessions,
    reconstruct_possessions,
)
from tacticalgraph.data.spadl_store import read_actions, read_games  # noqa: E402
from tacticalgraph.eval.resources import ResourceMonitor  # noqa: E402
from tacticalgraph.provenance import stamp  # noqa: E402

log = logging.getLogger("tune_possession")

# The rule as it shipped before this search, the baseline the winner is judged against. Pinned as
# literals on purpose: the search's winner is now `DEFAULT_MIN_HOLD`/`DEFAULT_MAX_CONTEST_RUN`, so
# reading the baseline from the defaults compares the winner with itself (delta 0, "REJECT").
SHIPPED = (2, 2)

MIN_HOLD_GRID = (1, 2, 3, 4, 5, 6)
MAX_CONTEST_RUN_GRID = (1, 2, 3, 4, 6)


def _games_with_truth(paths: Paths, actions: pd.DataFrame) -> dict[int, pd.DataFrame]:
    """Per-game frames carrying StatsBomb's own possession id, keyed by game."""
    truth = load_enrichment(paths, "statsbomb_event_truth")[
        ["original_event_id", "statsbomb_possession"]
    ]
    frame = actions[actions["provider"] == "statsbomb"]
    out: dict[int, pd.DataFrame] = {}
    for game_id, game in frame.groupby("game_id", sort=True):
        merged = game.merge(truth, on="original_event_id", how="left")
        merged = merged[merged["statsbomb_possession"].notna()]
        if not merged.empty:
            out[int(game_id)] = merged
    return out


def _score(games: dict[int, pd.DataFrame], min_hold: int, max_contest_run: int) -> dict[str, float]:
    """Mean agreement over a set of games for one parameter pair.

    Averaged over games rather than pooled over actions, so a 900-action game does not outweigh a
    600-action one. The chain-count *ratio* is carried through as a diagnostic; it is deliberately
    not part of the objective.
    """
    rows = []
    for game_id, frame in games.items():
        rebuilt = reconstruct_possessions(
            frame, min_hold=min_hold, max_contest_run=max_contest_run
        )
        rows.append(
            evaluate_possessions(
                rebuilt, rebuilt["statsbomb_possession"], context=str(game_id)
            )
        )
    scored = pd.DataFrame(rows)
    return {
        "min_hold": min_hold,
        "max_contest_run": max_contest_run,
        "n_games": int(len(scored)),
        "adjusted_rand": round(float(scored["adjusted_rand"].mean()), 4),
        "boundary_jaccard": round(float(scored["boundary_jaccard"].mean()), 4),
        "chains_ours": round(float(scored["n_chains_ours"].mean()), 1),
        "chains_statsbomb": round(float(scored["n_chains_statsbomb"].mean()), 1),
        "chain_ratio": round(
            float(scored["n_chains_ours"].sum() / scored["n_chains_statsbomb"].sum()), 3
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default="premier_league", choices=sorted(CORPORA))
    parser.add_argument("--tune-until", type=int, default=19,
                        help="last matchweek used for the grid search (default: %(default)s)")
    parser.add_argument("--report-from", type=int, default=20,
                        help="first matchweek used for the held-out report (default: %(default)s)")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)-7s | %(message)s", datefmt="%H:%M:%S"
    )
    if args.report_from <= args.tune_until:
        raise SystemExit(
            f"--report-from ({args.report_from}) must be after --tune-until ({args.tune_until}); "
            "overlapping folds would report a tuned number as a held-out one"
        )

    paths = Paths.load(args.corpus).ensure()
    actions, games_table = read_actions(paths), read_games(paths)
    matchweek = dict(zip(games_table["game_id"].astype(int), games_table["game_day"].astype(int)))

    with ResourceMonitor("tune-possession") as monitor:
        everything = _games_with_truth(paths, actions)
        tune = {g: f for g, f in everything.items() if matchweek.get(g, 0) <= args.tune_until}
        held_out = {g: f for g, f in everything.items() if matchweek.get(g, 0) >= args.report_from}
        if not tune or not held_out:
            raise SystemExit(
                f"empty fold: {len(tune)} tuning and {len(held_out)} held-out games have "
                "StatsBomb possession truth. Has `build_spadl.py` written the enrichment table?"
            )
        log.info(
            "%d games with truth: %d tuning (mw<=%d), %d held out (mw>=%d)",
            len(everything), len(tune), args.tune_until, len(held_out), args.report_from,
        )

        grid = [
            _score(tune, min_hold, max_contest_run)
            for min_hold in MIN_HOLD_GRID
            for max_contest_run in MAX_CONTEST_RUN_GRID
        ]
        # Ties broken toward *less* absorption. Several settings score identically to four
        # decimals, and picking among them by sort order would adopt the most aggressive rule on
        # a rounding artefact -- every extra unit of `min_hold` or `max_contest_run` is a stronger
        # claim that an opponent touching the ball did not really have it.
        table = pd.DataFrame(grid).sort_values(
            ["adjusted_rand", "min_hold", "max_contest_run"], ascending=[False, True, True]
        )
        best = table.iloc[0]
        chosen = (int(best["min_hold"]), int(best["max_contest_run"]))

        # Both scored on the held-out fold, so the comparison that decides this is made once and on
        # matches neither setting was chosen against.
        held_shipped = _score(held_out, *SHIPPED)
        held_chosen = _score(held_out, *chosen)

    delta = held_chosen["adjusted_rand"] - held_shipped["adjusted_rand"]
    improved = bool(delta > 0)

    report = {
        "corpus": args.corpus,
        "tune_until": args.tune_until,
        "report_from": args.report_from,
        "n_tune_games": len(tune),
        "n_held_out_games": len(held_out),
        "shipped": {"min_hold": SHIPPED[0], "max_contest_run": SHIPPED[1]},
        "chosen": {"min_hold": chosen[0], "max_contest_run": chosen[1]},
        "grid_on_tuning_fold": grid,
        "held_out_shipped": held_shipped,
        "held_out_chosen": held_chosen,
        "held_out_delta_adjusted_rand": round(delta, 4),
        "improved": improved,
        "resources": monitor.as_dict(),
    }
    out = Path(args.out) if args.out else paths.reports / f"possession_tuning_{args.corpus}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    report["provenance"] = stamp()
    out.write_text(json.dumps(report, indent=2))

    print()
    print("=" * 84)
    print(f"POSSESSION SEGMENTATION -- grid on matchweeks 1-{args.tune_until} "
          f"({len(tune)} games)")
    print("=" * 84)
    print(table.to_string(index=False))
    print()
    print(f"HELD OUT -- matchweeks {args.report_from}+ ({len(held_out)} games), scored once")
    print(pd.DataFrame([
        {"setting": f"shipped  min_hold={SHIPPED[0]} max_contest_run={SHIPPED[1]}", **held_shipped},
        {"setting": f"chosen   min_hold={chosen[0]} max_contest_run={chosen[1]}", **held_chosen},
    ]).to_string(index=False))
    print()
    print(f"held-out adjusted Rand delta: {delta:+.4f}  ->  "
          f"{'ADOPT' if improved else 'REJECT, the shipped rule stands'}")
    print()
    print("Chain counts are a diagnostic, not the objective: a rule can match StatsBomb's count")
    print("while disagreeing about where the boundaries are. Adjusted Rand is the one that")
    print("penalises over- and under-segmentation together.")
    print()
    print(f"wrote {out}")
    print(f"resource footprint: {monitor.summary()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
