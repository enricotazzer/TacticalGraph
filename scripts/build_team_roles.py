#!/usr/bin/env python
"""Module 2 -- team tactical roles, the fingerprint, and the three tests that decide them.

    python scripts/build_team_roles.py
    python scripts/build_team_roles.py --capacity-sweep      # the GPU-hour trade-off curve

Runs, in this order and no other, because the order is what makes the result a test rather
than a description:

  1. train the role encoder on the pooled four-league matchweek split
  2. select k on VALIDATION by chance-corrected role agreement -- test never consulted
  3. validation 1: is the vocabulary anything more than the label it was supervised on?
  4. validation 2: is a player's role stable across matches?
  5. validation 3: does any of the three declared arms predict how differently the team plays
     without a player? Both permutation nulls, both halves, negative control.
  6. only then, the fingerprint

Writes `reports/module2_team_roles.json`, the per-team tables, and a self-contained
`models/module2_role_pool.parquet` for Kaggle.

The pre-registered rules live in `analysis/team_roles.py`'s docstring, not here.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402

from tacticalgraph.analysis import team_roles as tr  # noqa: E402
from tacticalgraph.config import Paths  # noqa: E402
from tacticalgraph.data.schema import assert_no_enrichment_leakage  # noqa: E402
from tacticalgraph.eval.clustering import half_season_stability  # noqa: E402
from tacticalgraph.eval.resources import ResourceMonitor, device_label  # noqa: E402
from tacticalgraph.models.role_gnn import (  # noqa: E402
    FEATURE_SETS,
    build_graphs,
    evaluate_accuracy,
    extract_embeddings,
    save_checkpoint,
    train_model,
)
from tacticalgraph.provenance import stamp  # noqa: E402

log = logging.getLogger("build_team_roles")

#: Capacity rungs for the GPU-hour trade-off. The constraint asks for models at the upper end
#: of the budget; this measures whether the upper end buys anything on ~12-node graphs before
#: spending the hours, which is the only way to state the trade-off rather than assume it.
CAPACITY_GRID: dict[str, dict[str, int]] = {
    "small": {"hidden_channels": 32, "embedding_dim": 16},
    "medium": {"hidden_channels": 64, "embedding_dim": 32},
    "large": {"hidden_channels": 256, "embedding_dim": 128},
    "xlarge": {"hidden_channels": 512, "embedding_dim": 256},
}
DEFAULT_CAPACITY = "medium"


def _folds(features: pd.DataFrame, edges: pd.DataFrame, feature_set: str):
    parts = {f: features[features["fold"] == f] for f in ("train", "val", "test")}
    train = build_graphs(parts["train"], edges, feature_set)
    scaler = (train.scaler_mean, train.scaler_std)
    bundles = {
        "train": train,
        "val": build_graphs(parts["val"], edges, feature_set, scaler=scaler),
        "test": build_graphs(parts["test"], edges, feature_set, scaler=scaler),
    }
    for name, bundle in bundles.items():
        assert_no_enrichment_leakage(
            bundle.meta[list(bundle.feature_names)], context=f"module2/{name}"
        )
    return bundles, scaler


def _train(bundles, capacity: str, epochs: int, device: str, seed: int, resume_path=None):
    started = time.perf_counter()
    model, history = train_model(
        bundles["train"].data,
        bundles["val"].data,
        in_channels=len(bundles["train"].feature_names),
        epochs=epochs,
        device=device,
        seed=seed,
        resume_path=resume_path,
        **CAPACITY_GRID[capacity],
    )
    return model, history, time.perf_counter() - started


def choose_capacity(
    rows: list[dict], requested: str, swept: bool, use_validation: bool
) -> dict[str, object]:
    """Which rung ships and which rung validation preferred, recorded as separate facts.

    They differ by default: the shipped model stays at `--capacity` so published numbers remain
    reproducible. Without a sweep there was no comparison, so no preference is claimed.
    """
    val_acc = {row["capacity"]: row["val_acc"] for row in rows}
    preferred = max(rows, key=lambda r: r["val_acc"])["capacity"] if swept else None
    shipped = preferred if use_validation else requested
    return {
        "shipped_capacity": shipped,
        "shipped_val_acc": val_acc[shipped],
        "validation_preferred_capacity": preferred,
        "validation_preferred_val_acc": val_acc.get(preferred),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-set", default="all", choices=sorted(FEATURE_SETS))
    parser.add_argument("--capacity", default=DEFAULT_CAPACITY, choices=sorted(CAPACITY_GRID))
    parser.add_argument("--capacity-sweep", action="store_true",
                        help="train every capacity rung and report the accuracy/GPU-hour curve")
    parser.add_argument("--use-validation-capacity", action="store_true",
                        help="with --capacity-sweep, ship the rung validation prefers instead of "
                             "--capacity")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu", help="cpu | mps | cuda")
    parser.add_argument("--n-boot", type=int, default=400)
    parser.add_argument("--n-permutations", type=int, default=tr.N_PERMUTATIONS)
    parser.add_argument("--report-corpus", default="premier_league",
                        help="whose reports/ directory the cross-corpus report lands in; the "
                             "same arrangement Module 0 uses")
    parser.add_argument("--resume", action="store_true",
                        help="write and reuse a per-epoch checkpoint, for Kaggle sessions")
    args = parser.parse_args()
    if args.use_validation_capacity and not args.capacity_sweep:
        parser.error("--use-validation-capacity needs --capacity-sweep: one rung has no rival")

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)-7s | %(message)s", datefmt="%H:%M:%S"
    )
    out_paths = Paths.load(args.report_corpus).ensure()

    # ---------------------------------------------------------------- the pool
    nodes, edges, games = tr.load_pool()
    features = tr.build_pool_features(nodes, edges)
    split = tr.pooled_matchweek_split(games)
    features["fold"] = split.assign(features["game_id"]).to_numpy()

    bundles, scaler = _folds(features, edges, args.feature_set)

    # ---------------------------------------------------------------- capacity, measured
    capacity_rows = []
    rungs = sorted(CAPACITY_GRID) if args.capacity_sweep else [args.capacity]
    models = {}
    for rung in rungs:
        resume_path = (
            out_paths.models / f"module2_resume_{rung}_seed{args.seed}.pt"
            if args.resume else None
        )
        with ResourceMonitor(f"module2-{rung}") as monitor:
            model, history, wall = _train(
                bundles, rung, args.epochs, args.device, args.seed, resume_path
            )
        row = {
            "capacity": rung,
            "parameters": int(sum(p.numel() for p in model.parameters())),
            **CAPACITY_GRID[rung],
            "train_acc": round(evaluate_accuracy(model, bundles["train"].data), 4),
            "val_acc": round(evaluate_accuracy(model, bundles["val"].data), 4),
            "test_acc": round(evaluate_accuracy(model, bundles["test"].data), 4),
            "epochs_run": len(history["train_loss"]),
            "seconds": round(wall, 1),
            "gpu_hours": round(wall / 3600.0, 5),
            "resources": monitor.as_dict(),
        }
        capacity_rows.append(row)
        log.info("%-7s %7d params | val %.4f test %.4f | %.1fs",
                 rung, row["parameters"], row["val_acc"], row["test_acc"], wall)
        models[rung] = model

    # Selection is on validation, as everywhere in this project -- but it only decides what ships
    # under --use-validation-capacity.
    capacity = choose_capacity(
        capacity_rows, args.capacity, args.capacity_sweep, args.use_validation_capacity
    )
    preferred = capacity["validation_preferred_capacity"]
    if preferred not in (None, capacity["shipped_capacity"]):
        log.info("validation prefers capacity=%s but %s ships", preferred,
                 capacity["shipped_capacity"])
    best_model = models[capacity["shipped_capacity"]]

    all_bundle = build_graphs(features, edges, args.feature_set, scaler=scaler)
    embedding = extract_embeddings(best_model, all_bundle, device=args.device)
    meta = all_bundle.meta
    save_checkpoint(
        out_paths.models / "module2_role_encoder.pt", best_model, all_bundle, args.feature_set
    )

    # ---------------------------------------------------------------- k, on validation only
    best_k, k_table = tr.select_k(embedding, meta, meta["fold"], seed=args.seed)
    train_mask = (meta["fold"] == "train").to_numpy()

    k_rows = []
    for k in tr.K_GRID:
        labels = KMeans(n_clusters=k, n_init=10, random_state=args.seed).fit(
            embedding[train_mask]
        ).predict(embedding)
        scored = meta.assign(role=labels)
        k_rows.append({
            "k": k,
            "reliability": float(k_table.loc[k_table["k"] == k, "adjusted"].iat[0]),
            **tr.position_refinement(scored, fold=meta["fold"]),
        })
        if k == best_k:
            meta = scored
    k_tradeoff = pd.DataFrame(k_rows)
    log.info("k trade-off:\n%s", k_tradeoff.to_string(index=False))

    # ---------------------------------------------------------------- validations 1 and 2
    refinement = tr.position_refinement(meta, fold=meta["fold"])
    stability = half_season_stability(embedding, meta, games, label=f"pooled role k={best_k}")
    log.info("validation 1 (refinement): %s", refinement)
    log.info("validation 2 (stability):  %s", stability)

    # ---------------------------------------------------------------- validation 3
    scores = tr.disruption_scores(nodes, edges)
    scored = meta.merge(scores, on=["corpus", "game_id", "team_id", "player_id"], how="left")
    scored, r2_table = tr.residualise_disruption(scored)

    style = tr.team_style(nodes, edges)
    avail = tr.availability()
    pairs = tr.eligible_pairs(avail)
    with ResourceMonitor("module2-absence") as absence_monitor:
        effects = tr.absence_effects(
            pairs, avail, style, games, n_permutations=args.n_permutations, seed=args.seed
        )
    arms = tr.arm_scores(scored, avail)

    correlation = tr.absence_correlation(arms, effects)
    venue_effects = effects.drop(columns=["effect_z"]).rename(
        columns={"effect_z_venue": "effect_z"}
    )
    correlation_venue = tr.absence_correlation(arms, venue_effects)
    controls = [tr.negative_control(arms, effects, arm=arm) for arm in tr.ARMS]

    # ---------------------------------------------------------------- the fingerprint
    scarcity = tr.role_scarcity(scored.dropna(subset=["role"]))
    mix, concentration = tr.team_fingerprint(
        scored.dropna(subset=["role"]), scarcity, n_boot=args.n_boot, seed=args.seed
    )
    profiles = tr.role_profiles(scored.dropna(subset=["role"]))

    # ---------------------------------------------------------------- persistence
    report = {
        "pool": {
            "corpora": list(tr.ROLE_POOL_CORPORA),
            "season": tr.POOL_SEASON,
            "provider": tr.POOL_PROVIDER,
            "n_games": int(games["game_id"].nunique()),
            "n_teams": int(nodes["team_id"].nunique()),
            "n_team_matches": int(nodes.groupby(["corpus", "game_id", "team_id"]).ngroups),
            "n_player_matches": int(len(features)),
            "excluded_pass_types": sorted(
                __import__(
                    "tacticalgraph.graphs.passing_network", fromlist=["x"]
                ).GATE_FLAGGED_PASS_TYPES
            ),
        },
        "split": {
            "kind": "pooled matchweek",
            "train": len(split.train), "val": len(split.val), "test": len(split.test),
        },
        "feature_set": args.feature_set,
        "capacity": {"grid": CAPACITY_GRID, "runs": capacity_rows,
                     **capacity, "device": device_label()},
        "vocabulary": {
            "k_selected": best_k,
            "selection_rule": "chance-corrected role agreement on validation",
            "k_selection": k_table.to_dict(orient="records"),
            "k_tradeoff": k_tradeoff.to_dict(orient="records"),
            "profiles": profiles.to_dict(orient="records"),
        },
        "validations": {
            "position_refinement": refinement,
            "cross_match_stability": stability,
            "absence_test": {
                "arms": list(tr.ARMS),
                "null_schemes": list(tr.NULL_SCHEMES),
                "n_permutations": args.n_permutations,
                "n_pairs": int(len(effects)),
                "correlation_block_null": correlation.to_dict(orient="records"),
                "correlation_venue_null": correlation_venue.to_dict(orient="records"),
                "negative_control": controls,
                "mean_absence_run_length": round(
                    float(effects["absence_run_mean"].mean()), 3
                ),
                "mean_opponent_strength_gap": round(
                    float(effects["opponent_strength_gap"].mean()), 3
                ),
                "resources": absence_monitor.as_dict(),
            },
            "disruption_is_volume": {
                "mean_within_team_match_r2": round(float(r2_table["r2"].mean()), 4),
                "spearman_vs_touches": round(
                    float(scored["disruption"].corr(scored["touches"], method="spearman")), 4
                ),
                "spearman_excess_vs_touches": round(
                    float(
                        scored["disruption_excess"].corr(scored["touches"], method="spearman")
                    ), 4
                ),
            },
        },
        "fingerprint": {
            "n_teams": int(mix.groupby(["corpus", "team_id"]).ngroups),
            "n_above_population": int(mix["above_population"].sum()),
            "n_below_population": int(mix["below_population"].sum()),
        },
    }
    destination = out_paths.reports / "module2_team_roles.json"
    report["provenance"] = stamp()
    destination.write_text(json.dumps(report, indent=2, default=str))
    log.info("wrote %s", destination)

    mix.to_parquet(out_paths.models / "module2_team_mix.parquet", index=False)
    concentration.to_parquet(out_paths.models / "module2_role_concentration.parquet", index=False)
    effects.to_parquet(out_paths.models / "module2_absence_effects.parquet", index=False)

    # Self-contained cache: fold and role baked in as columns, so a Kaggle run and a local run
    # provably score the same partition. Same arrangement `build_pass_options.py` established.
    keep = [
        "corpus", "game_id", "team_id", "player_id", "player_name", "fold", "role",
        "coarse_role", "disruption", "disruption_excess", *FEATURE_SETS[args.feature_set],
    ]
    cache = scored[[c for c in keep if c in scored.columns]]
    cache_path = out_paths.models / "module2_role_pool.parquet"
    cache.to_parquet(cache_path, index=False)
    log.info("wrote %s (%.1f MB)", cache_path, cache_path.stat().st_size / 1e6)

    print()
    print("=" * 86)
    print(f"MODULE 2 -- {report['pool']['n_teams']} teams, "
          f"{report['pool']['n_team_matches']} team-matches, k={best_k}")
    print("=" * 86)
    print(profiles[["role", "name", "share", "mean_x", "progression_made",
                    "progression_received"]].round(3).to_string(index=False))
    print()
    print("validation 3 -- does anything predict how a team plays without a player?")
    print(correlation.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
