#!/usr/bin/env python
"""Module 5, extraction step -- turn raw 360 into a self-contained training table.

Split from training on purpose. Extraction needs the raw freeze frames (~1.8 M objects, only on
the external drive); training needs a single parquet and nothing else, so it can run on Kaggle
with the table uploaded as a Dataset and no `DATA_ROOT` in sight.

**The fold assignment is baked in here, not computed at training time.** Deciding folds requires
`games.competition_stage`, which lives in the store; writing `fold_tournament_stage` and
`fold_group_stage` as columns means the training script needs no corpus, no split machinery and
no drive. It also freezes the split into the artifact, so a Kaggle run and a local run are
provably scoring the same partition rather than two independently derived ones.

    python scripts/build_pass_options.py --corpus world_cup_2022
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from tacticalgraph.config import CORPORA, DEFAULT_CORPUS, Paths  # noqa: E402
from tacticalgraph.data.freeze_frames import (  # noqa: E402
    actor_alignment_error,
    load_freeze_frames,
)
from tacticalgraph.data.spadl_store import read_actions, read_games  # noqa: E402
from tacticalgraph.eval.resources import ResourceMonitor  # noqa: E402
from tacticalgraph.eval.splits import reject_random_split, temporal_split  # noqa: E402
from tacticalgraph.features.pass_options import (  # noqa: E402
    pass_candidates,
    pass_completion_features,
)
from tacticalgraph.features.xthreat import fit_xthreat_grid, xt_at  # noqa: E402

log = logging.getLogger("build_pass_options")

ALIGNMENT_TOLERANCE_M = 1.0
MIN_ALIGNED_SHARE = 99.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=DEFAULT_CORPUS, choices=sorted(CORPORA))
    parser.add_argument("--radius", type=float, default=20.0,
                        help="candidate radius for the policy table (default: %(default)s m)")
    parser.add_argument("--skip-candidates", action="store_true",
                        help="build only the completion table, which is the module's headline")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)-7s | %(message)s", datefmt="%H:%M:%S"
    )
    paths = Paths.load(args.corpus).ensure()
    spec = paths.spec
    if not spec.has_360:
        raise SystemExit(
            f"corpus {args.corpus!r} ({spec.label}) has no 360 data; Module 5 needs a corpus "
            f"with has_360=True (see config.CORPORA)"
        )

    with ResourceMonitor("pass-options") as monitor:
        actions = read_actions(paths)
        games = read_games(paths)
        frames = load_freeze_frames(paths, actions)

        # The transform guard runs on every build, not just the first. A silent coordinate
        # regression here would poison every feature downstream and look like a modelling result.
        error = actor_alignment_error(frames, actions)
        aligned = float((error <= ALIGNMENT_TOLERANCE_M).mean() * 100.0)
        if aligned < MIN_ALIGNED_SHARE:
            raise SystemExit(
                f"actor alignment is {aligned:.2f}% within {ALIGNMENT_TOLERANCE_M} m, below the "
                f"{MIN_ALIGNED_SHARE}% floor. The freeze-frame coordinate transform is wrong -- "
                "see data/freeze_frames.py; a mirrored pitch produces plausible-looking features."
            )
        log.info("actor alignment: %.2f%% within %.0f m", aligned, ALIGNMENT_TOLERANCE_M)

        features = pass_completion_features(actions, frames)

        for kind in spec.split_kinds:
            split = temporal_split(games, kind=kind, corpus=args.corpus)
            features[f"fold_{kind}"] = split.assign(features["game_id"])
            reject_random_split(features[f"fold_{kind}"], features["game_id"])

        out = paths.derived / "module5_pass_features.parquet"
        features.to_parquet(out, index=False)
        log.info("wrote %d passes -> %s (%.1f MB)", len(features), out,
                 out.stat().st_size / 1e6)

        if not args.skip_candidates:
            candidates = pass_candidates(actions, frames, radius=args.radius)
            for kind in spec.split_kinds:
                split = temporal_split(games, kind=kind, corpus=args.corpus)
                candidates[f"fold_{kind}"] = split.assign(candidates["game_id"])
                reject_random_split(candidates[f"fold_{kind}"], candidates["game_id"])

                # One xT surface per split, each fitted on that split's own train fold. Sharing a
                # single surface would leak the tournament split's knockout matches into the
                # group-stage control's rewards -- the whole reason that control exists.
                grid = fit_xthreat_grid(actions, split.train)
                candidates[f"xt_start_{kind}"] = xt_at(
                    grid, candidates["start_x"], candidates["start_y"]
                )
                candidates[f"xt_end_{kind}"] = xt_at(
                    grid, candidates["end_x"], candidates["end_y"]
                )
            cand_out = paths.derived / "module5_pass_candidates.parquet"
            candidates.to_parquet(cand_out, index=False)
            log.info("wrote %d candidate rows -> %s (%.1f MB)", len(candidates), cand_out,
                     cand_out.stat().st_size / 1e6)

    print()
    print("=" * 78)
    print("MODULE 5 -- extraction complete")
    print("=" * 78)
    print(f"passes: {len(features)} | completion rate {features['completed'].mean():.4f}")
    for kind in spec.split_kinds:
        counts = features[f"fold_{kind}"].value_counts().reindex(["train", "val", "test"])
        print(f"  fold_{kind:18s} " + "  ".join(
            f"{name}={int(n) if pd.notna(n) else 0}" for name, n in counts.items()
        ))
    print()
    print("Train the two layers with")
    print("  python scripts/train_pass_completion.py --split <kind>   # headline, real label")
    print("  python scripts/train_pass_policy.py     --split <kind>   # exploratory policy")
    print(f"resource footprint: {monitor.summary()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
