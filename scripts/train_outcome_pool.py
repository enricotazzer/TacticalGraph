#!/usr/bin/env python
"""Module 4 (brief numbering) -- in-match result prediction on the four-league 2015/16 pool.

The single-corpus path in `scripts/train_outcome.py` is untouched: its published numbers must
stay exactly reproducible, and every rule this script shares with it is imported rather than
copied.

What is different here is the denominator. One corpus gives a 50-match test fold; the pool gives
roughly 200, which is the whole point -- see the pre-registration in
`tacticalgraph.analysis.outcome_pool`, which states before any result exists that pooling is
expected to buy precision rather than accuracy, and that the deliverable is the interval.

    # the full pool (H1)
    python scripts/train_outcome_pool.py --seed 0

    # the confirmation corpus, never used by any result-prediction run here (H2)
    python scripts/train_outcome_pool.py --corpora confirmation --node-features volume+direction

    # the negative control: labels shuffled across matches, everything else identical
    python scripts/train_outcome_pool.py --permute-labels

    # several seeds on one data load, then the H1/H2/H3 verdicts over all of them
    python scripts/train_outcome_pool.py --seeds 0 1 2 3 4 5 6 7 8 9 --checkpoint-weights uniform
    python scripts/aggregate_outcome_pool.py
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from tacticalgraph.analysis.outcome_pool import (  # noqa: E402
    CONFIRMATION_CORPORA,
    OUTCOME_POOL_CORPORA,
    build_pooled_state_table,
    goal_derivation_gate,
    load_outcome_pool,
    minimum_detectable_delta,
    outcome_balance,
    per_league_breakdown,
    per_match_delta,
    permute_match_labels,
    pooled_split,
)
from tacticalgraph.config import Paths  # noqa: E402
from tacticalgraph.eval.outcome_metrics import (  # noqa: E402
    compare_models,
    paired_difference,
    per_checkpoint,
)
from tacticalgraph.eval.resources import ResourceMonitor  # noqa: E402
from tacticalgraph.eval.splits import reject_random_split, stratified_report  # noqa: E402
from tacticalgraph.features.match_state import match_outcomes  # noqa: E402
from tacticalgraph.features.xthreat import fit_xthreat  # noqa: E402
from tacticalgraph.models.outcome_baselines import fit_ladder  # noqa: E402
from tacticalgraph.provenance import stamp  # noqa: E402

# Imported from the single-corpus script rather than restated. A third copy of this grid is
# exactly the drift `tests/test_capacity_pin.py` was written to prevent: two arms that look
# comparable because both say "medium" while sweeping different models. `train_outcome.py`
# imports no torch at module level, so this costs nothing under `--skip-gnn`.
from train_outcome import CAPACITY_GRID, CHECKPOINT_WEIGHT_SCHEMES  # noqa: E402

log = logging.getLogger("train_outcome_pool")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpora", choices=("pool", "confirmation"), default="pool",
        help="`pool` is all four leagues (H1); `confirmation` is La Liga + Ligue 1 (H2), "
             "which no result-prediction run in this repository has ever touched",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=None,
        help="run several seeds on one data load; overrides --seed",
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--skip-gnn", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--n-boot", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr-grid", nargs="+", type=float, default=None)
    parser.add_argument(
        "--node-features", choices=("volume", "volume+direction"), default="volume",
    )
    parser.add_argument(
        "--capacity", choices=sorted(CAPACITY_GRID), default=None,
        help="pin capacity instead of sweeping it. The pre-registration pins it and pools "
             "validation across seeds, because per-seed selection anti-correlates with test "
             "at rho = -0.359",
    )
    parser.add_argument(
        "--checkpoint-weights", nargs="+", choices=CHECKPOINT_WEIGHT_SCHEMES, default=None,
    )
    parser.add_argument(
        "--permute-labels", action="store_true",
        help="negative control: shuffle outcomes across matches within each league, keeping "
             "each match's 16 checkpoint rows together. Every model must collapse to the prior",
    )
    parser.add_argument(
        "--no-open-play", action="store_true",
        help="read the plain windowed tables instead of the *_openplay ones. Off the "
             "pre-registered path; provided so the exclusion's cost can be measured, not "
             "so it can be skipped",
    )
    parser.add_argument("--tag", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)-7s | %(message)s", datefmt="%H:%M:%S"
    )

    corpora = OUTCOME_POOL_CORPORA if args.corpora == "pool" else CONFIRMATION_CORPORA
    log.info("corpora: %s", ", ".join(corpora))

    # ------------------------------------------------------------------ pool
    with ResourceMonitor("load-pool") as load_monitor:
        actions, games, window_nodes, window_edges = load_outcome_pool(
            corpora, open_play=not args.no_open_play
        )

    # The pre-flight gate, before anything is fitted. Two of these corpora have never been
    # exercised on this path, and the running scoreline is B0's dominant feature.
    goal_checks = goal_derivation_gate(actions, games)

    outcomes = pd.concat(
        [match_outcomes(frame) for _, frame in games.groupby("corpus", sort=True)],
        ignore_index=True,
    )
    log.info("outcomes: %d games | %s", len(outcomes),
             outcomes["outcome"].value_counts(normalize=True).round(3).to_dict())

    split = pooled_split(games)
    xt = fit_xthreat(actions, split.train)

    with ResourceMonitor("state-table") as state_monitor:
        state = build_pooled_state_table(
            actions, games, window_nodes, window_edges, xt_values=xt
        )

    state["fold"] = split.assign(state["game_id"])
    reject_random_split(state["fold"], state["game_id"])

    for seed in args.seeds or [args.seed]:
        run_seed(
            args, seed, corpora, state, window_nodes, window_edges, outcomes, goal_checks,
            (load_monitor, state_monitor),
        )
    return 0


def run_seed(
    args, seed, corpora, state, window_nodes, window_edges, outcomes, goal_checks, data_monitors
) -> None:
    """Fit, score and write one seed. `state` is shared between seeds and never modified."""
    log.info("seed %d", seed)
    print()
    print(stratified_report(state).to_string(index=False))
    print()
    print("## outcome balance per league (home advantage is not identical across them)")
    print(outcome_balance(state).to_string(index=False))

    if args.permute_labels:
        # Applied AFTER the fold assignment, so the folds themselves are untouched and the only
        # thing that changed is which match carries which label.
        log.warning("NEGATIVE CONTROL: shuffling outcomes across matches within each league")
        state = permute_match_labels(state, seed=seed)

    folds = {name: state[state["fold"] == name].reset_index(drop=True)
             for name in ("train", "val", "test")}
    for name, frame in folds.items():
        if frame.empty:
            raise RuntimeError(f"fold {name!r} is empty; check the pooled split definition")
        log.info("fold %-5s %5d rows / %4d matches", name, len(frame),
                 frame["game_id"].nunique())

    # ------------------------------------------------------------------ ladder
    with ResourceMonitor("ladder") as ladder_monitor:
        ladder, ladder_diagnostics = fit_ladder(folds["train"], folds, seed=seed)
    predictions = {rung: probabilities["test"] for rung, probabilities in ladder.items()}

    # ------------------------------------------------------------------ graph model
    gnn_history: dict[str, list[float]] = {}
    gnn_resources = None
    sweep: list[dict] = []
    cells: list[tuple[dict, float, np.ndarray]] = []  # (config, val loss, test probabilities)
    best_config: dict | None = None

    if not args.skip_gnn:
        from tacticalgraph.models.outcome_gnn_transformer import (
            CHECKPOINT_WEIGHT_SCHEMES as MODEL_SCHEMES,
        )
        from tacticalgraph.models.outcome_gnn_transformer import (
            NODE_FEATURE_SETS,
            SEQUENCE_STATE_FEATURES,
            build_window_features,
            checkpoint_weights,
            evaluate_loss,
            make_sequences,
            predict_proba,
            train_outcome_model,
        )

        assert tuple(MODEL_SCHEMES) == CHECKPOINT_WEIGHT_SCHEMES, (
            "checkpoint weight schemes drifted between this script and the model module: "
            f"{MODEL_SCHEMES} vs {CHECKPOINT_WEIGHT_SCHEMES}"
        )
        node_columns = NODE_FEATURE_SETS[args.node_features]
        log.info("node features: %s (%d columns)", args.node_features, len(node_columns))

        # B1 is already fitted above, so the frozen baseline is provably the same B1 the report
        # compares against. Same arrangement as the single-corpus path.
        base_columns = ("b1_logit_home", "b1_logit_draw", "b1_logit_away")
        for name, frame in folds.items():
            frame[list(base_columns)] = np.log(np.clip(ladder["B1"][name], 1e-6, 1.0))
        log.info("residual mode: head zero-initialised on top of frozen B1 logits")

        window_features = build_window_features(window_nodes, window_edges)
        train_sequences, scaler = make_sequences(
            folds["train"], window_features, window_edges, outcomes,
            base_logit_columns=base_columns, node_columns=node_columns,
        )
        val_sequences, _ = make_sequences(
            folds["val"], window_features, window_edges, outcomes, scaler=scaler,
            base_logit_columns=base_columns, node_columns=node_columns,
        )
        test_sequences, _ = make_sequences(
            folds["test"], window_features, window_edges, outcomes, scaler=scaler,
            base_logit_columns=base_columns, node_columns=node_columns,
        )
        log.info("sequences: %d train / %d val / %d test matches",
                 len(train_sequences), len(val_sequences), len(test_sequences))

        schemes = tuple(args.checkpoint_weights or CHECKPOINT_WEIGHT_SCHEMES)
        train_b0 = per_checkpoint(folds["train"], ladder["B0"]["train"])
        b0_train_loss = train_b0.sort_values("checkpoint_minute")["log_loss"].to_numpy()
        weight_schemes = {
            scheme: checkpoint_weights(scheme, b0_log_loss=b0_train_loss) for scheme in schemes
        }

        capacity_grid = (
            [CAPACITY_GRID[args.capacity]] if args.capacity else list(CAPACITY_GRID.values())
        )
        learning_rates = args.lr_grid or ([3e-4] if args.batch_size == 1 else [1e-3, 3e-3])

        best_model, best_val = None, float("inf")

        def test_probabilities(model) -> np.ndarray:
            tidy = predict_proba(model, test_sequences, device=args.device)
            merged = folds["test"][["game_id", "window_index"]].merge(
                tidy, on=["game_id", "window_index"], how="left"
            )
            if merged[["p_home_win", "p_draw", "p_away_win"]].isna().any().any():
                raise RuntimeError("graph model produced no prediction for some test rows")
            return merged[["p_home_win", "p_draw", "p_away_win"]].to_numpy()

        def try_config(capacity: dict, learning_rate: float, scheme: str) -> float:
            nonlocal best_val, best_config, best_model, gnn_history
            candidate, history = train_outcome_model(
                train_sequences,
                val_sequences,
                node_in_channels=len(node_columns),
                state_in_channels=len(SEQUENCE_STATE_FEATURES),
                epochs=args.epochs,
                device=args.device,
                seed=seed,
                batch_size=args.batch_size,
                baseline_residual=True,
                checkpoint_weights=weight_schemes[scheme],
                lr=learning_rate,
                **capacity,
            )
            val_loss = evaluate_loss(candidate, val_sequences, device=args.device)
            config = {**capacity, "lr": learning_rate, "weights": scheme}
            # Stored for every configuration so that `aggregate_outcome_pool.py` can choose one
            # across seeds on validation and only then read its test predictions.
            cells.append(({**config, "batch_size": args.batch_size}, val_loss,
                          test_probabilities(candidate)))
            sweep.append({
                **config,
                "batch_size": args.batch_size,
                "params": sum(p.numel() for p in candidate.parameters()),
                "val_log_loss": round(val_loss, 4),
                "val_log_loss_at_init": round(float(history["val_loss_at_init"]), 4),
                "epochs_run": len(history["train_loss"]),
                "best_val_epoch": int(history["best_epoch"]),
            })
            log.info("config %s -> val log-loss %.4f (best epoch %d)",
                     config, val_loss, int(history["best_epoch"]))
            if val_loss < best_val:
                best_val, best_config, best_model, gnn_history = (
                    val_loss, config, candidate, history
                )
            return val_loss

        control = schemes[0]
        with ResourceMonitor("gnn-transformer") as gnn_monitor:
            for capacity in capacity_grid:
                for learning_rate in learning_rates:
                    try_config(capacity, learning_rate, control)
            stage1_capacity = {k: best_config[k] for k in capacity_grid[0]}
            for scheme in schemes[1:]:
                try_config(stage1_capacity, best_config["lr"], scheme)
        gnn_resources = gnn_monitor.as_dict()

        log.info("selected %s (val log-loss %.4f)", best_config, best_val)
        print()
        print("## GNN capacity sweep (selected on validation, never on test)")
        print(pd.DataFrame(sweep).to_string(index=False))

        predictions["gnn_transformer"] = test_probabilities(best_model)

    # ------------------------------------------------------------------ scoring
    test = folds["test"]
    comparison = compare_models(test, predictions, n_boot=args.n_boot, seed=seed)

    print()
    print("=" * 82)
    print(f"MODULE 4 (brief numbering) -- pooled test comparison "
          f"({args.corpora}, seed {seed}, arm {args.node_features})")
    print(f"{test['game_id'].nunique()} test matches; CI is a 95% bootstrap resampled BY MATCH")
    print("=" * 82)
    print(comparison.to_string(index=False))

    paired = {
        f"vs_{reference}": [
            paired_difference(test, predictions[model], predictions[reference],
                              n_boot=args.n_boot, seed=seed) | {"model": model}
            for model in predictions
            if model != reference
        ]
        for reference in ("B0", "B1")
        if reference in predictions
    }

    # ------------------------------------------------------------------ power (H3)
    #
    # Reported whichever way the comparison points. A null without this is indistinguishable
    # from an underpowered study, which is the most common way a negative result misleads.
    power = {}
    if "B1" in predictions:
        for model in predictions:
            if model == "B1":
                continue
            deltas = per_match_delta(test, predictions[model], predictions["B1"])
            power[model] = {
                "reference": "B1",
                "n_matches": int(deltas.size),
                "mean_delta": round(float(deltas.mean()), 5),
                "minimum_detectable_delta": minimum_detectable_delta(deltas),
            }
    print()
    print("## minimum detectable effect against B1 (80% power, two-sided 0.05)")
    print(pd.DataFrame(power).T.to_string())

    league_table = per_league_breakdown(test, predictions)
    print()
    print("## test log-loss per league -- does one pooled model serve all of them?")
    print(league_table.to_string(index=False))

    # ------------------------------------------------------------------ report
    report = {
        "corpora": list(corpora),
        "corpora_mode": args.corpora,
        "open_play": not args.no_open_play,
        "permuted_labels": bool(args.permute_labels),
        "node_features": args.node_features,
        "seed": seed,
        "n_matches": {
            "train": int(folds["train"]["game_id"].nunique()),
            "val": int(folds["val"]["game_id"].nunique()),
            "test": int(folds["test"]["game_id"].nunique()),
        },
        "goal_derivation_check": goal_checks,
        "outcome_balance": outcome_balance(state).to_dict(orient="records"),
        "ladder_diagnostics": ladder_diagnostics,
        "comparison": comparison.to_dict(orient="records"),
        "paired": paired,
        "power": power,
        "per_league": league_table.to_dict(orient="records"),
        "per_checkpoint": {
            model: per_checkpoint(test, probabilities).to_dict(orient="records")
            for model, probabilities in predictions.items()
        },
        "gnn_history": gnn_history,
        "gnn_capacity_sweep": sweep,
        "gnn_selected_capacity": best_config,
        "resources": [
            monitor.as_dict()
            for monitor in (*data_monitors, ladder_monitor)
        ] + ([gnn_resources] if gnn_resources else []),
    }

    # Reports live under the first corpus's tree, as the playbook's do, so a pooled artefact
    # never lands in a place that implies it belongs to one league.
    paths = Paths.load(corpora[0]).ensure()
    tag = f"_{args.tag}" if args.tag else ""
    arm = "" if args.node_features == "volume" else "_direction"
    # Every switch that changes what was measured is in the filename, so a control or a partial
    # run can never overwrite the pre-registered report.
    arm += "_ladder" if args.skip_gnn else ""
    arm += "_allplay" if args.no_open_play else ""
    arm += "_permuted" if args.permute_labels else ""
    name = f"module4_outcome_{args.corpora}_seed{seed}{arm}{tag}.json"
    destination = paths.reports / name
    report["provenance"] = stamp()
    destination.write_text(json.dumps(report, indent=2, default=str))
    log.info("wrote %s", destination)

    if cells:
        arrays = paths.models / f"module4_pool_{args.corpora}_seed{seed}{arm}{tag}.npz"
        np.savez_compressed(
            arrays,
            game_id=test["game_id"].to_numpy(),
            window_index=test["window_index"].to_numpy(),
            outcome_index=test["outcome_index"].to_numpy(),
            configs=np.array([json.dumps(config, sort_keys=True) for config, _, _ in cells]),
            val_loss=np.array([loss for _, loss, _ in cells]),
            test=np.stack([probabilities for _, _, probabilities in cells]),
            **{f"ladder_{rung}": predictions[rung] for rung in ladder},
        )
        log.info("wrote %s", arrays)


if __name__ == "__main__":
    raise SystemExit(main())
