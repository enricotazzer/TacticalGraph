#!/usr/bin/env python
"""Module 5 -- does 360 help predict pass completion? The ablation that has a real label.

Runs anywhere, including a Kaggle notebook with no external drive: point `--table` at the parquet
`scripts/build_pass_options.py` produced and nothing else is needed. The fold assignment is a
column in that table, so this script imports no corpus, no split machinery and no `DATA_ROOT`.

    # local
    python scripts/train_pass_completion.py --corpus world_cup_2022 --split group_stage
    # kaggle
    python scripts/train_pass_completion.py \
        --table /kaggle/input/tacticalgraph-m5/module5_pass_features.parquet \
        --split group_stage --out /kaggle/working

Three arms and two baselines, all scored on the same test fold:

    B0            the training fold's completion rate for everyone
    B1            logistic on pass length alone -- the thing everyone already knows
    event_only    all the geometry an event stream gives
    event+360     the same, plus who was standing in the way   <- the question
    frame_only    the 360 features alone, as the mirror of event_only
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

from tacticalgraph.eval.resources import ResourceMonitor  # noqa: E402
from tacticalgraph.features.pass_options import (  # noqa: E402
    FEATURE_SETS,
    PRE_PASS_FEATURE_SETS,
)
from tacticalgraph.models.pass_completion import (  # noqa: E402
    baseline_base_rate,
    baseline_length_only,
    fit_completion_model,
    score,
)
from tacticalgraph.provenance import stamp  # noqa: E402

log = logging.getLogger("pass_completion")


def bootstrap_delta(
    labels: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, float]:
    """Paired bootstrap of the log-loss difference, **resampled by match**.

    By match, not by pass: passes within a game share a team, an opponent and a game state, so
    resampling them independently would treat ~1,700 correlated rows as 1,700 observations and
    report an interval several times too tight. The same correction Module 3 applies per match.
    """
    from tacticalgraph.models.pass_completion import log_loss

    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    index_by_group = {g: np.flatnonzero(groups == g) for g in unique}

    deltas = np.empty(n_boot)
    for i in range(n_boot):
        picked = rng.choice(unique, size=len(unique), replace=True)
        rows = np.concatenate([index_by_group[g] for g in picked])
        deltas[i] = log_loss(labels[rows], left[rows]) - log_loss(labels[rows], right[rows])

    low, high = np.percentile(deltas, [2.5, 97.5])
    return {
        "delta_log_loss": round(float(log_loss(labels, left) - log_loss(labels, right)), 5),
        "ci_low": round(float(low), 5),
        "ci_high": round(float(high), 5),
        "significant": bool(low > 0 or high < 0),
    }


# An opponent this close to the recorded end point is, for a failed pass, usually the player who
# stopped the ball.
LEAKAGE_RADIUS_M = 1.0


def leakage_diagnostic(features: pd.DataFrame) -> dict[str, float]:
    """Share of failed and of completed passes with an opponent right on the end point."""
    near = features["nearest_opponent_to_target"] < LEAKAGE_RADIUS_M
    done = features["completed"] == 1
    return {
        "radius_m": LEAKAGE_RADIUS_M,
        "failed_share": round(float(near[~done].mean()), 5),
        "completed_share": round(float(near[done].mean()), 5),
    }


def pre_pass_report(
    train: pd.DataFrame, test: pd.DataFrame, seed: int = 0
) -> dict[str, object]:
    """The ablation again with nothing read from the end point (the lower bound)."""
    labels = test["completed"].to_numpy(dtype=float)
    groups = test["game_id"].to_numpy()
    predictions = {
        name: fit_completion_model(train, columns, seed=seed).predict(test)
        for name, columns in PRE_PASS_FEATURE_SETS.items()
    }
    paired = {
        f"{name}+360 vs {name}": bootstrap_delta(
            labels, predictions[f"{name}+360"], predictions[name], groups, seed=seed
        )
        for name in ("pre_pass_event", "pre_pass+angle_event")
    }
    return {
        "bound": "lower",
        "results": [{"model": n, **score(labels, p)} for n, p in predictions.items()],
        "paired": paired,
        "sensitivity_only": [n for n in PRE_PASS_FEATURE_SETS if "+angle" in n],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, default=None,
                        help="parquet from build_pass_options.py; omit to resolve from DATA_ROOT")
    parser.add_argument("--corpus", default="world_cup_2022",
                        help="only used to locate the table when --table is omitted")
    parser.add_argument("--split", default="group_stage",
                        help="which fold_<kind> column to use (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None,
                        help="directory for the report; defaults to the corpus reports dir")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)-7s | %(message)s", datefmt="%H:%M:%S"
    )

    table = args.table
    out_dir = args.out
    if table is None:
        # Only touched when the caller did not supply a table, so a Kaggle run never imports this.
        from tacticalgraph.config import Paths

        paths = Paths.load(args.corpus).ensure()
        table = paths.derived / "module5_pass_features.parquet"
        out_dir = out_dir or paths.reports
    out_dir = Path(out_dir or ".")
    out_dir.mkdir(parents=True, exist_ok=True)

    features = pd.read_parquet(table)
    fold_column = f"fold_{args.split}"
    if fold_column not in features.columns:
        available = sorted(c for c in features.columns if c.startswith("fold_"))
        raise SystemExit(f"{fold_column!r} not in the table; available: {available}")

    folds = {name: features[features[fold_column] == name] for name in ("train", "val", "test")}
    for name, frame in folds.items():
        if frame.empty:
            raise SystemExit(f"fold {name!r} is empty under {fold_column!r}")
    train, test = folds["train"], folds["test"]
    labels = test["completed"].to_numpy(dtype=float)
    groups = test["game_id"].to_numpy()

    log.info(
        "%s: train=%d val=%d test=%d passes | train completion %.4f, test %.4f",
        args.split, len(folds["train"]), len(folds["val"]), len(test),
        train["completed"].mean(), test["completed"].mean(),
    )

    predictions: dict[str, np.ndarray] = {}
    with ResourceMonitor(f"pass-completion-{args.split}") as monitor:
        predictions["B0 base rate"] = baseline_base_rate(train, test)
        predictions["B1 length only"] = baseline_length_only(train, test)
        for name, columns in FEATURE_SETS.items():
            model = fit_completion_model(train, columns, seed=args.seed)
            predictions[name] = model.predict(test)

    pre_pass = pre_pass_report(train, test, seed=args.seed)

    rows = [{"model": name, **score(labels, p)} for name, p in predictions.items()]
    results = pd.DataFrame(rows)

    # The comparisons that carry the claim, each paired and resampled by match.
    comparisons = {
        "event+360 vs event_only": ("event+360", "event_only"),
        "event_only vs B1 length only": ("event_only", "B1 length only"),
        "event+360 vs B1 length only": ("event+360", "B1 length only"),
    }
    paired = {
        label: bootstrap_delta(
            labels, predictions[left], predictions[right], groups, seed=args.seed
        )
        for label, (left, right) in comparisons.items()
    }

    report = {
        "split": args.split,
        "seed": args.seed,
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "test_completion_rate": round(float(labels.mean()), 5),
        "results": rows,
        "paired": paired,
        # The arms above read the end point, which for a failed pass is where it was stopped.
        "end_point_bound": "upper",
        "pre_pass": pre_pass,
        "leakage_diagnostic": leakage_diagnostic(features),
        "resources": monitor.as_dict(),
    }
    out = out_dir / f"module5_completion_{args.split}_seed{args.seed}.json"
    report["provenance"] = stamp()
    out.write_text(json.dumps(report, indent=2))

    print()
    print("=" * 78)
    print(f"MODULE 5 -- pass completion, {args.split} split, seed {args.seed}")
    print(f"{len(train)} train / {len(test)} test passes | test completion rate {labels.mean():.4f}")
    print("=" * 78)
    print(results.to_string(index=False))
    print()
    print("Paired bootstrap on log loss, resampled BY MATCH (negative = first model better):")
    for label, stats in paired.items():
        mark = "significant" if stats["significant"] else "n.s."
        print(f"  {label:32s} {stats['delta_log_loss']:+.5f} "
              f"[{stats['ci_low']:+.5f}, {stats['ci_high']:+.5f}]  {mark}")
    print()
    print("End-point arms above are an UPPER bound. Pre-pass arms (LOWER bound):")
    print(pd.DataFrame(pre_pass["results"]).to_string(index=False))
    for label, stats in pre_pass["paired"].items():
        print(f"  {label:52s} {stats['delta_log_loss']:+.5f} "
              f"[{stats['ci_low']:+.5f}, {stats['ci_high']:+.5f}]")
    print(f"leakage diagnostic: {report['leakage_diagnostic']}")
    print()
    print(f"wrote {out}")
    print(f"resource footprint: {monitor.summary()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
