#!/usr/bin/env python
"""Module 5, step 0 -- can 360 support a pass-choice action space at all?

Two gating measurements, run before any model exists, because both can invalidate the module and
neither is visible once a model is producing plausible-looking numbers.

1. **Coordinate alignment.** Every freeze frame contains the actor, and the actor is the player
   performing the event, so the actor's converted location must equal the action's start location.
   This is what caught the direction flip being applied when it should not have been -- see
   `data/freeze_frames.py`.
2. **Action-space coverage.** 360 shows a mean 14.9 of 22 players, so the pass actually played
   sometimes has no visible recipient. Every off-policy estimator assumes the behaviour action is
   inside the action space; the share where it is not is the honest ceiling on what Module 5 can
   claim.

    python scripts/measure_360_coverage.py --corpus world_cup_2022
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from tacticalgraph.config import CORPORA, DEFAULT_CORPUS, Paths  # noqa: E402
from tacticalgraph.data.freeze_frames import (  # noqa: E402
    actor_alignment_error,
    load_freeze_frames,
)
from tacticalgraph.data.recipient import PASS_LIKE_TYPES  # noqa: E402
from tacticalgraph.data.spadl_store import read_actions  # noqa: E402
from tacticalgraph.eval.resources import ResourceMonitor  # noqa: E402
from tacticalgraph.provenance import stamp  # noqa: E402

log = logging.getLogger("coverage")

ALIGNMENT_TOLERANCE_M = 1.0
CANDIDATE_RADII = (15.0, 20.0, 25.0)
MATCH_TOLERANCE_M = 5.0
LENGTH_BUCKETS = [0, 5, 10, 15, 20, 30, 50, 200]


def completed_passes(actions: pd.DataFrame) -> pd.DataFrame:
    return actions[
        actions["type_name"].isin(PASS_LIKE_TYPES)
        & (actions["result_name"] == "success")
        & actions["original_event_id"].notna()
        & actions["player_id"].notna()
    ].copy()


def coverage_by_radius(
    passes: pd.DataFrame, mate_positions: dict[str, np.ndarray], radius: float
) -> dict:
    """Coverage under a *state-side* candidate restriction.

    The radius filters team-mates by their distance from the passer, which is a property of the
    state and so is a legitimate way to define the action space. Filtering instead by the length
    of the pass that was actually played would select on the action taken, and would report a
    flattering number for a biased sample -- worth stating because that version scores ~18 points
    higher.
    """
    matched = 0
    states = 0
    candidates = []
    for event_id, sx, sy, ex, ey in zip(
        passes["original_event_id"],
        passes["start_x"],
        passes["start_y"],
        passes["end_x"],
        passes["end_y"],
    ):
        mates = mate_positions[event_id]
        near = mates[np.hypot(mates[:, 0] - sx, mates[:, 1] - sy) <= radius]
        if len(near) == 0:
            continue
        states += 1
        candidates.append(len(near))
        if np.hypot(near[:, 0] - ex, near[:, 1] - ey).min() <= MATCH_TOLERANCE_M:
            matched += 1
    return {
        "radius_m": radius,
        "n_states": states,
        "mean_candidates": round(float(np.mean(candidates)), 2) if candidates else 0.0,
        "matched_share": round(100.0 * matched / states, 2) if states else 0.0,
        "n_decisions": matched,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=DEFAULT_CORPUS, choices=sorted(CORPORA))
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)-7s | %(message)s", datefmt="%H:%M:%S"
    )
    paths = Paths.load(args.corpus).ensure()

    with ResourceMonitor("360-coverage") as monitor:
        actions = read_actions(paths)
        frames = load_freeze_frames(paths, actions)

        error = actor_alignment_error(frames, actions)
        aligned = float((error <= ALIGNMENT_TOLERANCE_M).mean() * 100.0)

        mates = frames[frames["teammate"] & ~frames["actor"]]
        mate_positions = {k: v[["x", "y"]].to_numpy() for k, v in mates.groupby("original_event_id")}

        passes = completed_passes(actions)
        with_frame = passes[passes["original_event_id"].isin(mate_positions)].copy()
        radii = [coverage_by_radius(with_frame, mate_positions, r) for r in CANDIDATE_RADII]

        with_frame["length"] = np.hypot(
            with_frame["end_x"] - with_frame["start_x"],
            with_frame["end_y"] - with_frame["start_y"],
        )
        nearest = [
            float(np.hypot(mate_positions[e][:, 0] - ex, mate_positions[e][:, 1] - ey).min())
            for e, ex, ey in zip(
                with_frame["original_event_id"], with_frame["end_x"], with_frame["end_y"]
            )
        ]
        with_frame["nearest_mate_m"] = nearest
        with_frame["bucket"] = pd.cut(with_frame["length"], LENGTH_BUCKETS)
        by_length = (
            with_frame.groupby("bucket", observed=True)
            .agg(
                n=("nearest_mate_m", "size"),
                median_m=("nearest_mate_m", "median"),
                within_5m=("nearest_mate_m", lambda s: 100.0 * (s <= MATCH_TOLERANCE_M).mean()),
            )
            .round(2)
        )

    report = {
        "corpus": args.corpus,
        "n_matches": int(frames["game_id"].nunique()),
        "n_frame_objects": int(len(frames)),
        "n_events_with_frame": int(frames["original_event_id"].nunique()),
        "mean_visible_per_frame": round(
            len(frames) / max(frames["original_event_id"].nunique(), 1), 2
        ),
        "alignment": {
            "n": int(len(error)),
            "within_1m_share": round(aligned, 2),
            "median_m": round(float(error.median()), 4),
            "p99_m": round(float(error.quantile(0.99)), 3),
            "target_met": bool(aligned >= 99.0),
        },
        "coverage": {
            "n_completed_passes": int(len(passes)),
            "n_with_freeze_frame": int(len(with_frame)),
            "by_radius": radii,
            "by_pass_length": by_length.reset_index().astype({"bucket": str}).to_dict("records"),
            # The pre-registered bar was 70% on the state-side definition.
            "target_met": bool(max(r["matched_share"] for r in radii) >= 70.0),
        },
        "resources": monitor.as_dict(),
    }

    out = paths.reports / "module5_360_coverage.json"
    report["provenance"] = stamp()
    out.write_text(json.dumps(report, indent=2))

    print()
    print("=" * 78)
    print("MODULE 5 STEP 0 -- can 360 support a pass-choice action space?")
    print("=" * 78)
    print(
        f"{report['n_matches']} matches | {report['n_events_with_frame']} events with a frame | "
        f"mean {report['mean_visible_per_frame']} objects visible"
    )
    print()
    print("TARGET 2 -- coordinate alignment (actor must sit on the action's start point)")
    a = report["alignment"]
    print(
        f"  within {ALIGNMENT_TOLERANCE_M:.0f} m: {a['within_1m_share']:.2f}%  "
        f"(median {a['median_m']:.3f} m, p99 {a['p99_m']:.1f} m)  "
        f"-> {'MET' if a['target_met'] else 'FAILED'}"
    )
    print()
    print("TARGET 1 -- is the pass actually played inside the action space?")
    print(pd.DataFrame(radii).to_string(index=False))
    print(f"  -> {'MET' if report['coverage']['target_met'] else 'FAILED'} against a 70% bar")
    print()
    print("Why it fails, by pass length (the frame is taken at ball RELEASE):")
    print(by_length.to_string())
    print(
        "\nThe receiver moves while the ball travels, so 'pass to where a team-mate is standing'\n"
        "describes a short pass well and a ball played into space not at all. That is a limit of\n"
        "the action space, not of the data."
    )
    print(f"\nwrote {out}")
    print(f"resource footprint: {monitor.summary()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
