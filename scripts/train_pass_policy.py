#!/usr/bin/env python
"""Module 5, exploratory layer -- pass choice, scored two ways and honest about both.

Runs anywhere the candidate parquet goes, including a Kaggle notebook with no external drive:
`--table` and `--out` are the only paths, the fold assignment and the xT surface are columns baked
in by `scripts/build_pass_options.py`, and nothing here imports `DATA_ROOT`.

    python scripts/train_pass_policy.py --split group_stage
    python scripts/train_pass_policy.py --split tournament_stage --seed 1

**Two claims, deliberately separated, because they have completely different evidential status.**

  imitation   did we predict the pass a World Cup player actually made?   REAL observed label,
              scored against B0/B1/B3, bootstrapped by match.             falsifiable.

  value       what does each policy score under P(complete) x xT(end)     OUR OWN reward model.
              - xT(start)?                                               circular; reported,
                                                                         never claimed as skill.

The value column is where an "RL agent beats humans" headline would come from, and it is exactly
the headline this module refuses to write: the greedy policy maximises the reward function by
construction, so its winning is arithmetic, not football. Pre-registered target 4 says no claim is
made against B2 (the human) and none is. What the value column is genuinely good for is the
cross-comparison -- whether the policy that imitates humans best is also the one that scores
highest on threat -- and that can, and does, come out either way.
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

from tacticalgraph.eval.off_policy import evaluate_policy  # noqa: E402
from tacticalgraph.eval.resources import ResourceMonitor  # noqa: E402
from tacticalgraph.features.pass_options import (  # noqa: E402
    FEATURE_SETS,
    sample_decision_ids,
)
from tacticalgraph.models.pass_completion import fit_completion_model  # noqa: E402
from tacticalgraph.models.pass_policy import (  # noqa: E402
    EPSILON,
    baseline_most_advanced,
    baseline_nearest,
    baseline_played,
    baseline_uniform,
    candidate_reward,
    choice_score,
    decision_codes,
    decision_hits,
    fit_policy_model,
    grouped_softmax,
    smooth,
)
from tacticalgraph.provenance import stamp  # noqa: E402

log = logging.getLogger("pass_policy")

# The behaviour policy has to be our best estimate of what humans did, or every importance ratio is
# measuring the wrong denominator. It gets the richest feature set for that reason, independently of
# which arm is being evaluated as the target.
BEHAVIOUR_FEATURES = "event+360"

# Temperature for the greedy-value agent. Small enough to be effectively argmax, large enough that
# the policy stays a distribution -- a hard argmax makes the importance ratio of every non-selected
# action zero and the ESS collapse to the handful of decisions where agent and human agree.
GREEDY_TEMPERATURE = 0.01


def bootstrap_accuracy_delta(
    left: np.ndarray,
    right: np.ndarray,
    games: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, float]:
    """Paired bootstrap of the top-1 accuracy difference, **resampled by match**.

    By match, not by decision: the ~250 pass decisions in one game share two teams, one game state
    and one referee, so resampling them independently would treat correlated rows as independent
    observations and report an interval several times too tight. Same correction Module 3 applies
    per match and `train_pass_completion.py` applies per pass.

    `left` and `right` are per-decision hit indicators; `games` is the match each decision belongs
    to.
    """
    rng = np.random.default_rng(seed)
    unique = np.unique(games)
    index_by_game = {g: np.flatnonzero(games == g) for g in unique}

    deltas = np.empty(n_boot)
    for i in range(n_boot):
        picked = rng.choice(unique, size=len(unique), replace=True)
        rows = np.concatenate([index_by_game[g] for g in picked])
        deltas[i] = left[rows].mean() - right[rows].mean()

    low, high = np.percentile(deltas, [2.5, 97.5])
    return {
        "delta_accuracy": round(float(left.mean() - right.mean()), 5),
        "ci_low": round(float(low), 5),
        "ci_high": round(float(high), 5),
        "significant": bool(low > 0 or high < 0),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, default=None,
                        help="module5_pass_candidates.parquet; omit to resolve from DATA_ROOT")
    parser.add_argument("--completion-table", type=Path, default=None,
                        help="module5_pass_features.parquet, for the reward's completion model")
    parser.add_argument("--corpus", default="world_cup_2022",
                        help="only used to locate the tables when --table is omitted")
    parser.add_argument("--split", default="group_stage",
                        help="which fold_<kind> column to use (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epsilon", type=float, default=EPSILON,
                        help="uniform blend for deterministic policies (default: %(default)s)")
    parser.add_argument("--sample-decisions", type=int, default=150,
                        help="decisions to score for the app's inspector, 0 to skip "
                             "(default: %(default)s); must match build_pass_options.py")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)-7s | %(message)s", datefmt="%H:%M:%S"
    )

    table, completion_table, out_dir = args.table, args.completion_table, args.out
    # The inspector sample is a parquet, and `reports/` is JSON-only -- the bundle exporter globs
    # `*.json` there, so a parquet dropped in would simply never ship. Locally it belongs beside
    # the other Module 5 tables; with an explicit --out (a Kaggle run) everything goes together.
    sample_dir = out_dir
    if table is None or completion_table is None:
        # Only touched when a path was not supplied, so a Kaggle run never imports the config.
        from tacticalgraph.config import Paths

        paths = Paths.load(args.corpus).ensure()
        table = table or paths.derived / "module5_pass_candidates.parquet"
        completion_table = completion_table or paths.derived / "module5_pass_features.parquet"
        out_dir = out_dir or paths.reports
        sample_dir = sample_dir or paths.derived
    out_dir = Path(out_dir or ".")
    out_dir.mkdir(parents=True, exist_ok=True)
    sample_dir = Path(sample_dir or out_dir)
    sample_dir.mkdir(parents=True, exist_ok=True)

    candidates = pd.read_parquet(table)
    fold_column = f"fold_{args.split}"
    xt_start_column, xt_end_column = f"xt_start_{args.split}", f"xt_end_{args.split}"
    for column in (fold_column, xt_start_column, xt_end_column):
        if column not in candidates.columns:
            raise SystemExit(
                f"{column!r} is not in {table}. Rebuild it with "
                f"`python scripts/build_pass_options.py --corpus {args.corpus}` -- the xT columns "
                "were added after the first build and are fitted per split on the train fold only."
            )

    # A game on both sides of a fold boundary would make every number below meaningless, and the
    # table is an artifact that could have been rebuilt by anything. Cheap to re-check here.
    spanning = candidates.groupby("game_id")[fold_column].nunique()
    if (spanning > 1).any():
        raise SystemExit(f"games span folds under {fold_column!r}: {spanning[spanning > 1].index.tolist()}")

    train = candidates[candidates[fold_column] == "train"]
    test = candidates[candidates[fold_column] == "test"].reset_index(drop=True)
    if train.empty or test.empty:
        raise SystemExit(f"train or test fold is empty under {fold_column!r}")

    codes = decision_codes(test)
    chosen = test["chosen"].to_numpy(dtype=float)
    known = test["chosen_known"].to_numpy(dtype=bool)
    n_decisions = int(codes.max()) + 1

    with ResourceMonitor(f"pass-policy-{args.split}") as monitor:
        # --- the reward. Completion model from the headline layer, xT surface from the table. ---
        completion_train = pd.read_parquet(completion_table)
        completion_train = completion_train[completion_train[fold_column] == "train"]
        completion_model = fit_completion_model(
            completion_train, FEATURE_SETS[BEHAVIOUR_FEATURES], seed=args.seed
        )
        completion = completion_model.predict(test)
        rewards = candidate_reward(test, completion, xt_start_column, xt_end_column)

        # --- the policies ---
        behaviour_model = fit_policy_model(
            train, FEATURE_SETS[BEHAVIOUR_FEATURES], seed=args.seed
        )
        behaviour = smooth(behaviour_model.predict_proba(test, codes), codes, args.epsilon)

        policies: dict[str, np.ndarray] = {
            "B0 nearest": baseline_nearest(test, codes, args.epsilon),
            "B1 most advanced": baseline_most_advanced(test, codes, args.epsilon),
            "B2 played (human)": baseline_played(test, codes, args.epsilon),
            "B3 uniform": baseline_uniform(test, codes),
            "greedy value (agent)": smooth(
                grouped_softmax(rewards / GREEDY_TEMPERATURE, codes), codes, args.epsilon
            ),
        }
        for name in ("event_only", "frame_only", "event+360"):
            model = fit_policy_model(train, FEATURE_SETS[name], seed=args.seed)
            policies[f"imitation {name}"] = smooth(
                model.predict_proba(test, codes), codes, args.epsilon
            )

    # --- claim 1: imitation, on the decisions where the taken action is identifiable ---
    known_codes, _ = pd.factorize(codes[known])
    known_chosen = chosen[known]
    per_decision_game = (
        test.loc[known, ["game_id"]].assign(code=known_codes).groupby("code")["game_id"].first().to_numpy()
    )

    imitation = {}
    hits = {}
    for name, probabilities in policies.items():
        subset = probabilities[known]
        imitation[name] = choice_score(subset, known_chosen, known_codes)
        hits[name] = decision_hits(subset, known_chosen, known_codes)

    comparisons = {
        "imitation event+360 vs B3 uniform": ("imitation event+360", "B3 uniform"),
        "imitation event+360 vs B0 nearest": ("imitation event+360", "B0 nearest"),
        "imitation event+360 vs imitation event_only": ("imitation event+360", "imitation event_only"),
        "greedy value vs B3 uniform": ("greedy value (agent)", "B3 uniform"),
    }
    paired = {
        label: bootstrap_accuracy_delta(hits[left], hits[right], per_decision_game, seed=args.seed)
        for label, (left, right) in comparisons.items()
    }

    # --- claim 2: value, under our own reward. Circular, and labelled as such. ---
    value = [
        evaluate_policy(name, probabilities, behaviour, rewards, codes, known & (chosen == 1))
        for name, probabilities in policies.items()
    ]

    report = {
        "split": args.split,
        "seed": args.seed,
        "epsilon": args.epsilon,
        "n_train_rows": int(len(train)),
        "n_test_rows": int(len(test)),
        "n_test_decisions": n_decisions,
        "n_identifiable": int(len(per_decision_game)),
        "identifiable_share": round(float(len(per_decision_game) / n_decisions), 4),
        "mean_candidates": round(float(len(test) / n_decisions), 3),
        "imitation": [{"policy": k, **v} for k, v in imitation.items()],
        "imitation_paired": paired,
        "value": value,
        # Which column of `value` to quote. `dm_value` averages in decisions whose choice is
        # unknown, where the played policy has only ~epsilon of mass, so it is superseded.
        "value_headline": "dm_value_identifiable",
        "resources": monitor.as_dict(),
        "caveats": [
            "The chosen action is identifiable for only part of the decisions; imitation is scored "
            "on that subset and the share is reported above.",
            "Behaviour propensities are estimated, not logged, so every importance-weighted "
            "estimate is biased. ESS is reported next to each.",
            "The reward is this project's own model, so the doubly-robust residual is exactly zero "
            "and DR equals the direct method by construction.",
            "No claim is made against B2 (the human policy). Beating it on our own reward is "
            "pre-registered as uninformative.",
        ],
    }
    out = out_dir / f"module5_policy_{args.split}_seed{args.seed}.json"
    report["provenance"] = stamp()
    out.write_text(json.dumps(report, indent=2))

    # --- Module 6's decision inspector: per-candidate scores for a deterministic slice ---
    # Written only on seed 0. The inspector shows one model's view of a decision, and shipping
    # three near-identical copies would invite a reader to treat seed spread as uncertainty --
    # which the completion layer already establishes it is not.
    if args.sample_decisions > 0 and args.seed == 0:
        sample = sample_decision_ids(candidates, fold_column, n=args.sample_decisions)
        # Masked rather than merged: `rewards`, `completion` and every policy's probabilities are
        # numpy arrays aligned to `test`'s rows, so a merge would reorder the frame out from under
        # them and attach each candidate's score to a different candidate.
        mask = pd.MultiIndex.from_frame(test[["game_id", "original_event_id"]]).isin(
            pd.MultiIndex.from_frame(sample)
        )
        columns = ["game_id", "original_event_id", "candidate_index", "start_x", "start_y",
                   "end_x", "end_y", "chosen", "chosen_known"]
        inspector = test.loc[mask, columns].copy()
        inspector["reward"] = rewards[mask]
        inspector["completion"] = completion[mask]
        for name, probabilities in policies.items():
            inspector[f"p_{name}"] = probabilities[mask]
        inspector["split"] = args.split
        sample_out = sample_dir / f"module5_decision_sample_{args.split}.parquet"
        inspector.to_parquet(sample_out, index=False)
        log.info(
            "inspector sample: %d candidates over %d decisions -> %s (%.2f MB)",
            len(inspector), inspector["original_event_id"].nunique(), sample_out,
            sample_out.stat().st_size / 1e6,
        )

    print()
    print("=" * 86)
    print(f"MODULE 5 (exploratory) -- pass choice, {args.split} split, seed {args.seed}")
    print(f"{n_decisions} test decisions, {report['mean_candidates']} candidates each | "
          f"chosen action identifiable for {report['identifiable_share']:.1%}")
    print("=" * 86)
    print()
    print(f"CLAIM 1 -- imitation (real observed label, {len(per_decision_game)} decisions)")
    print(pd.DataFrame([{"policy": k, **v} for k, v in imitation.items()]).to_string(index=False))
    print()
    print("Paired bootstrap on top-1 accuracy, resampled BY MATCH (positive = first better):")
    for label, stats in paired.items():
        mark = "significant" if stats["significant"] else "n.s."
        print(f"  {label:46s} {stats['delta_accuracy']:+.5f} "
              f"[{stats['ci_low']:+.5f}, {stats['ci_high']:+.5f}]  {mark}")
    print()
    print("CLAIM 2 -- value under OUR OWN reward model. Circular; not a skill claim.")
    print(pd.DataFrame(value)[
        ["policy", "dm_value_identifiable", "dm_value", "snips_value", "dr_value",
         "residual_max_abs", "ess", "ess_share", "clipped_share"]
    ].to_string(index=False))
    print()
    print(f"  Quote dm_value_identifiable: every policy on the same {len(per_decision_game)} "
          "decisions. dm_value and dr_value average all decisions and are superseded.")
    print("  residual_max_abs is 0 by construction: the reward is known for every candidate, so")
    print("  doubly-robust has no unobserved outcome to correct and collapses onto the direct")
    print("  method. That is the finding about off-policy evaluation here, not a bug.")
    print()
    print(f"wrote {out}")
    print(f"resource footprint: {monitor.summary()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
