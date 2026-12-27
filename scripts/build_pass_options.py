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
import json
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
from tacticalgraph.data.spadl_store import read_actions, read_games, read_teams  # noqa: E402
from tacticalgraph.eval.resources import ResourceMonitor  # noqa: E402
from tacticalgraph.eval.splits import reject_random_split, temporal_split  # noqa: E402
from tacticalgraph.features.pass_options import (  # noqa: E402
    pass_candidates,
    pass_completion_features,
    sample_decision_ids,
)
from tacticalgraph.features.xthreat import fit_xthreat_grid, xt_at  # noqa: E402

log = logging.getLogger("build_pass_options")

ALIGNMENT_TOLERANCE_M = 1.0
MIN_ALIGNED_SHARE = 99.0


def _fixture_labels(games: pd.DataFrame, teams: pd.DataFrame) -> pd.DataFrame:
    """`game_id -> "England v Iran"`, resolved here rather than in the app.

    Module 5's corpus is never the corpus the bundle exports, so the app's own team lookup reads a
    Premier League `teams.parquet` and would silently render every World Cup side as "team 3565".
    Resolving at export time is the only place both tables are in scope at once.
    """
    names = dict(zip(teams["team_id"].astype(int), teams["team_name"].astype(str)))
    out = games[["game_id", "home_team_id", "away_team_id"]].copy()
    out["fixture"] = [
        f"{names.get(int(h), f'team {h}')} v {names.get(int(a), f'team {a}')}"
        for h, a in zip(out["home_team_id"], out["away_team_id"])
    ]
    return out[["game_id", "fixture"]]


def _player_names(lineup_dir: Path, game_ids: list[int]) -> dict[int, str]:
    """`player_id -> name` from the raw lineups. This corpus has no players table, and the bundle's
    one belongs to another competition. A missing file leaves those players unnamed."""
    names: dict[int, str] = {}
    for game_id in game_ids:
        source = lineup_dir / f"{int(game_id)}.json"
        if not source.exists():
            continue
        for team in json.loads(source.read_text(encoding="utf-8")):
            for player in team["lineup"]:
                names[int(player["player_id"])] = (
                    player.get("player_nickname") or player["player_name"]
                )
    return names


def _frame_sample(
    frames: pd.DataFrame,
    actions: pd.DataFrame,
    sample: pd.DataFrame,
    games: pd.DataFrame,
    teams: pd.DataFrame,
) -> pd.DataFrame:
    """Every visible object for the sampled decisions, with the played pass carried alongside.

    Denormalised on purpose: the pass start and end are repeated on each of the ~15 rows of a
    decision. It costs a few hundred KB and saves the app a join against a second table, which
    matters more -- the app must stay presentation glue rather than grow a second data model.
    """
    objects = frames.merge(sample, on=["game_id", "original_event_id"], how="inner")
    played = (
        actions.loc[
            actions["original_event_id"].isin(set(sample["original_event_id"])),
            ["original_event_id", "start_x", "start_y", "end_x", "end_y", "player_id",
             "team_id", "period_id", "time_seconds", "result_name"],
        ]
        .drop_duplicates("original_event_id")
        .rename(columns={
            "start_x": "pass_start_x", "start_y": "pass_start_y",
            "end_x": "pass_end_x", "end_y": "pass_end_y",
        })
    )
    objects = objects.merge(played, on="original_event_id", how="left")
    objects = objects.merge(_fixture_labels(games, teams), on="game_id", how="left")
    names = dict(zip(teams["team_id"].astype(int), teams["team_name"].astype(str)))
    objects["team_name"] = [
        names.get(int(t), f"team {int(t)}") if pd.notna(t) else "unknown"
        for t in objects["team_id"]
    ]
    return objects


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=DEFAULT_CORPUS, choices=sorted(CORPORA))
    parser.add_argument("--radius", type=float, default=20.0,
                        help="candidate radius for the policy table (default: %(default)s m)")
    parser.add_argument("--skip-candidates", action="store_true",
                        help="build only the completion table, which is the module's headline")
    parser.add_argument("--sample-decisions", type=int, default=150,
                        help="decisions to keep for the app's inspector (default: %(default)s)")
    parser.add_argument("--sample-split", default=None,
                        help="split whose test fold the inspector samples; defaults to the "
                             "corpus's last declared split kind, which by convention is the "
                             "unconfounded control")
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

            # Module 6's decision inspector needs the *whole* frame -- opponents included -- which
            # neither table above carries: candidates are team-mates only. The full frame table is
            # 1.8 M objects and the candidate table is 17 MB, so neither can be committed, but a
            # deterministic ~150-decision slice is a few hundred KB and ships in the bundle.
            sample_split = args.sample_split or spec.split_kinds[-1]
            if sample_split not in spec.split_kinds:
                raise SystemExit(
                    f"--sample-split {sample_split!r} is not a split kind of {args.corpus!r}; "
                    f"known: {list(spec.split_kinds)}"
                )
            sample = sample_decision_ids(
                candidates, f"fold_{sample_split}", n=args.sample_decisions
            )
            frame_sample = _frame_sample(frames, actions, sample, games, read_teams(paths))
            frame_sample["sample_split"] = sample_split
            players = _player_names(
                paths.raw_statsbomb / "lineups", frame_sample["game_id"].unique().tolist()
            )
            frame_sample["player_name"] = frame_sample["player_id"].map(players)
            frame_out = paths.derived / "module5_frame_sample.parquet"
            frame_sample.to_parquet(frame_out, index=False)
            log.info(
                "wrote %d frame objects over %d decisions (%s test fold) -> %s (%.2f MB)",
                len(frame_sample), len(sample), sample_split, frame_out,
                frame_out.stat().st_size / 1e6,
            )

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
