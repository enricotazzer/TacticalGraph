"""Is a change across seasons football, or is it StatsBomb?

Module 0's only genuine season panel is the FA WSL, 2018/19 to 2023/24. Six years is long enough
for a provider's annotation spec to move, and a per-match rate that steps between two seasons
looks exactly like a tactical trend. This repo has already been caught by the same failure mode in
its cross-provider form: StatsBomb logs 29.6 `bad_touch` per match against Wyscout's 0.1, a 296x
gap that is annotation convention and not football.

**The rule is fixed before the gate runs**, and reuses the band this project already defends for
providers rather than inventing a new one:

    a type is `comparable` iff max(per-match rate) / min(per-match rate) across the panel <= 1.33

That is the same 0.75-1.33 band `validate_harmonization.py` applies to the two Serie A providers.
A type outside it is **not** declared an annotation artefact -- this gate cannot separate the two
causes, and saying otherwise would be the same overreach it exists to prevent. What it does is
bound the claim: any Module 0 metric built on a flagged type is reported as uninterpretable across
seasons, and the trend is not drawn.

The adjacent-jump column is the diagnostic that helps a reader guess: a gradual drift across four
seasons is plausibly football, a step between two adjacent ones is plausibly a spec change.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tacticalgraph.analysis.league_baseline import (  # noqa: E402
    COMPARABLE_BAND,
    drift_table,
    metric_materiality,
    metric_verdicts,
)
from tacticalgraph.config import CORPORA, MODULE0_CORPORA, Paths  # noqa: E402
from tacticalgraph.provenance import stamp  # noqa: E402

log = logging.getLogger("audit_annotation_drift")

# The one league in StatsBomb open data with more than one complete season.
WSL_PANEL = tuple(
    slug for slug in sorted(MODULE0_CORPORA) if slug.startswith("fa_womens_super_league")
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpora", nargs="+", default=list(WSL_PANEL))
    parser.add_argument("--out", default=None)
    parser.add_argument(
        "--report-corpus", default="premier_league",
        help="whose reports/ directory to write to. Only reports under the corpus the demo "
             "bundle is built from ship with it.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s | %(message)s")
    slugs = tuple(args.corpora)
    for slug in slugs:
        if slug not in CORPORA:
            parser.error(f"unknown corpus {slug!r}")

    table = drift_table(slugs)
    flagged = sorted(table.index[~table["comparable"]])
    rate_columns = [c for c in table.columns
                    if c not in ("max_over_min", "largest_adjacent_jump", "comparable")]
    verdicts = metric_verdicts(set(flagged))
    materiality = metric_materiality(table[rate_columns], set(flagged))

    report = {
        "panel": list(slugs),
        "seasons": [CORPORA[s].seasons[0].key for s in slugs],
        "providers": [CORPORA[s].seasons[0].provider for s in slugs],
        "rule": {
            "comparable_band": COMPARABLE_BAND,
            "definition": "max/min per-match rate across the panel <= band",
            "preregistered": "fixed before the gate was run; the same band this repo applies "
                             "to the two Serie A providers",
            "interpretation": "a flagged type is not proven to be an annotation artefact; it is "
                              "declared uninterpretable across seasons, and no trend is drawn "
                              "from a metric that depends on it",
        },
        "flagged_types": flagged,
        "metric_verdicts": verdicts,
        "metric_materiality": materiality,
        "comparable_types": sorted(table.index[table["comparable"]]),
        "table": json.loads(table.reset_index().to_json(orient="records")),
    }

    print()
    print(table.to_string())
    print()
    log.info("%d of %d action types outside the comparable band", len(flagged), len(table))
    if flagged:
        log.warning("uninterpretable across this axis: %s", ", ".join(flagged))
    usable = [m for m, v in verdicts.items() if v["verdict"] == "comparable"]
    log.info("%d of %d metrics comparable: %s", len(usable), len(verdicts), usable or "none")
    for metric, share in sorted(materiality.items(), key=lambda kv: -kv[1])[:3]:
        if share:
            log.info("  worst affected: %-24s %.1f%% of its worst component", metric, 100 * share)

    out = (
        Path(args.out) if args.out
        else Paths.load(args.report_corpus).reports / "annotation_drift.json"
    )
    report["provenance"] = stamp()
    out.write_text(json.dumps(report, indent=2))
    log.info("wrote %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
