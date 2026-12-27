#!/usr/bin/env python
"""Module 3 (brief numbering) -- the per-team playbook, and the multiplicity it survives.

    python scripts/build_playbook.py

Runs, in this order, mirroring `analysis.playbook`'s own pre-registration:

  1. pool the four complete 2015/16 leagues' chains, condition them on game state / venue /
     substitution timing, cluster at k=8 (the published value, not re-selected)
  2. build the whole declared family -- 5,760 tests -- and correct it once with
     Benjamini-Hochberg at q=0.05
  3. the negative control: permute team labels at team-match granularity and confirm the
     surviving count collapses toward the nominal FDR rate
  4. the coherence check: do chains grouped by geometry also share action-type grammar,
     against a label-permutation null
  5. only then, the playbook table and per-pattern timestamps for video review

Writes `reports/module3_playbook.json`, `models/module3_playbook.parquet` (the surviving
claims) and `models/module3_pattern_timestamps.parquet` (chain instances behind the surviving
signature claims).

The pre-registered rules live in `analysis/playbook.py`'s module docstring, not here.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


from tacticalgraph.analysis import playbook as pb  # noqa: E402
from tacticalgraph.analysis.team_roles import POOL_PROVIDER  # noqa: E402
from tacticalgraph.config import Paths  # noqa: E402
from tacticalgraph.eval.resources import ResourceMonitor  # noqa: E402
from tacticalgraph.features.chains import cluster_profiles  # noqa: E402
from tacticalgraph.provenance import stamp  # noqa: E402

log = logging.getLogger("build_playbook")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--k", type=int, default=pb.K_CLUSTERS,
                        help="clusters, default the published Module 4 value (not re-selected)")
    parser.add_argument("--min-cell", type=int, default=pb.MIN_CELL_CHAINS)
    parser.add_argument("--fdr-q", type=float, default=pb.FDR_Q)
    parser.add_argument("--family-permutations", type=int, default=50,
                        help="draws for the team-label negative control")
    parser.add_argument("--coherence-permutations", type=int, default=100,
                        help="draws for the sequence-coherence label-permutation null")
    parser.add_argument("--top-n", type=int, default=5,
                        help="top-N over-used signature patterns reported per team")
    parser.add_argument("--report-corpus", default="premier_league",
                        help="whose reports/ and models/ directories the cross-corpus output "
                             "lands in -- the arrangement Module 0 and Module 2 both use")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)-7s | %(message)s", datefmt="%H:%M:%S"
    )
    out_paths = Paths.load(args.report_corpus).ensure()

    # ---------------------------------------------------------------- pool, chains, conditions
    with ResourceMonitor("module3-pool") as pool_monitor:
        actions, games, fold = pb.load_playbook_pool()
        chains = pb.build_playbook_chains(actions, games, fold)
        chains = pb.add_conditions(chains, actions, games)
        labels = pb.fit_playbook_clusters(chains, k=args.k, seed=args.seed)
        chains = chains.assign(cluster=labels)

    # ---------------------------------------------------------------- the family
    with ResourceMonitor("module3-family") as family_monitor:
        family = pb.build_family(chains, k=args.k, min_cell=args.min_cell)
        corrected = pb.correct_family(family, q=args.fdr_q)

    # What the pooled z-test (chains as independent) would have claimed, for the record.
    naive = pb.correct_family(family.assign(p_value=family["p_value_naive"]), q=args.fdr_q)
    naive_by_block = naive[naive["surviving"]].groupby("block").size().to_dict()
    log.info("naive (non cluster-robust) survivors would have been %d: %s",
             int(naive["surviving"].sum()), naive_by_block)

    # ---------------------------------------------------------------- negative control
    with ResourceMonitor("module3-permutation") as permutation_monitor:
        started = time.perf_counter()
        control = pb.permutation_control(
            chains, k=args.k, min_cell=args.min_cell, q=args.fdr_q,
            n_permutations=args.family_permutations, seed=args.seed,
        )
        log.info("negative control: %.1fs", time.perf_counter() - started)

    real_surviving = int(corrected["surviving"].sum())
    control_verdict = (
        "passed: real survival exceeds the maximum permuted draw"
        if real_surviving > control["max_surviving_count"]
        else "FAILED: a permuted draw matched or exceeded the real survival count -- the "
             "family may be measuring the correction procedure rather than team structure"
    )
    log.info(
        "family negative control: real %d surviving vs permuted mean %.1f (max %d) -- %s",
        real_surviving, control["mean_surviving_count"], control["max_surviving_count"],
        control_verdict,
    )
    verdicts = pb.block_verdicts(corrected, control)
    for block, v in verdicts.items():
        log.info("control [%s]: real %d vs permuted mean %.1f (max %d) -- %s",
                 block, v["real"], v["permuted_mean"], v["permuted_max"],
                 "passed" if v["passed"] else "FAILED, not supported")

    # ---------------------------------------------------------------- coherence
    with ResourceMonitor("module3-coherence") as coherence_monitor:
        coherence = pb.sequence_coherence(
            actions, chains, labels, k=args.k,
            n_permutations=args.coherence_permutations, seed=args.seed,
        )

    # ---------------------------------------------------------------- the deliverable
    playbook_table = pb.build_playbook_table(corrected, chains, labels)
    top_signatures = pb.top_n_signatures(playbook_table, n=args.top_n)
    timestamps = pb.pattern_timestamps(
        chains, labels, playbook_table, games=games, names=pb.team_names()
    )

    profile = cluster_profiles(chains, labels)

    report = {
        "pool": {
            "corpora": list(pb.PLAYBOOK_CORPORA),
            "season": pb.POOL_SEASON,
            "provider": POOL_PROVIDER,
            "n_games": int(games["game_id"].nunique()),
            "n_teams": int(chains["team_id"].nunique()),
            "n_chains": int(len(chains)),
            "base_shot_rate": round(float(chains["ends_in_shot"].mean()), 4),
            "k": args.k,
        },
        "conditions": {
            dim: chains[dim].value_counts(normalize=True).round(4).to_dict()
            for dim in pb.CONDITIONS
        },
        "cluster_profiles": profile.to_dict(orient="records"),
        "family": {
            "declared_size": int(len(family)),
            "block_sizes": family["block"].value_counts().to_dict(),
            "min_cell_chains": args.min_cell,
            "n_excluded_for_size": int((~family["tested"]).sum()),
            "fdr_q": args.fdr_q,
            "n_surviving": real_surviving,
            "surviving_fraction_of_family": round(real_surviving / len(family), 4),
            "surviving_by_block": corrected[corrected["surviving"]]
            .groupby("block").size().to_dict(),
            "n_surviving_naive": int(naive["surviving"].sum()),
            "surviving_naive_by_block": naive_by_block,
            "n_team_specific": int(corrected["team_specific"].sum()),
        },
        "negative_control": {
            **control, "real_surviving": real_surviving, "verdict": control_verdict,
            "block_verdicts": verdicts,
        },
        "coherence": coherence,
        "resources": [
            pool_monitor.as_dict(), family_monitor.as_dict(),
            permutation_monitor.as_dict(), coherence_monitor.as_dict(),
        ],
    }

    destination = out_paths.reports / "module3_playbook.json"
    report["provenance"] = stamp()
    destination.write_text(json.dumps(report, indent=2, default=str))
    log.info("wrote %s", destination)

    playbook_path = out_paths.models / "module3_playbook.parquet"
    playbook_table.to_parquet(playbook_path, index=False)
    log.info("wrote %s (%d surviving claims)", playbook_path, len(playbook_table))

    top_path = out_paths.models / "module3_top_signatures.parquet"
    top_signatures.to_parquet(top_path, index=False)
    log.info("wrote %s", top_path)

    timestamps_path = out_paths.models / "module3_pattern_timestamps.parquet"
    timestamps.to_parquet(timestamps_path, index=False)
    log.info("wrote %s (%.1f MB, %d chain instances)",
             timestamps_path, timestamps_path.stat().st_size / 1e6, len(timestamps))

    print()
    print("=" * 86)
    print(f"MODULE 3 -- {report['pool']['n_teams']} teams, {report['pool']['n_chains']:,} chains, "
          f"k={args.k}")
    print("=" * 86)
    print(f"family: {len(family):,} tests declared, {real_surviving} surviving at q={args.fdr_q}")
    print(f"negative control: {control_verdict}")
    for block, v in verdicts.items():
        print(f"  {block}: real {v['real']}, permuted max {v['permuted_max']} -- "
              f"{'passed' if v['passed'] else 'not supported'}")
    print(f"coherence lift: {coherence['lift']} (p={coherence['p_value']:.4f})")
    print()
    print("top over-used signature patterns (first 5 teams):")
    print(
        top_signatures[top_signatures["team_id"].isin(top_signatures["team_id"].unique()[:5])][
            ["team_name", "pattern_name", "lift", "q_value"]
        ].to_string(index=False)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
