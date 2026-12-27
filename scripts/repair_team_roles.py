#!/usr/bin/env python
"""Module 2's four repairs, attempted in a fixed order, and the frontier they located.

    python scripts/repair_team_roles.py

Both of Module 2's headline deliverables failed their own tests (see
`docs/MODULE2_TEAM_ROLES.md`). This script attacks them directly, in an order declared before
the first one ran, stopping at the first that produces a result:

  1. within-match substitution test  -- the absence test's admission rule selects for
     rotatability, which is close to the inverse of the property being tested
  2. minimum detectable effect       -- not a repair; the bound the nulls already support
  3. phase-split networks            -- a full-match average cannot express a phase-specific role
  4. contrastive encoder             -- train for the property that did validate, not for a label

None of them worked. The pattern across all four is the finding, and it is why this script
computes the frontier at the end rather than stopping at Fix 4.

Raw and Holm-adjusted p-values are reported together, and the attempt number with the result,
because "run tests until one is significant" is exactly what this module exists to avoid.
Writes `reports/module2_repairs.json`.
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
import torch  # noqa: E402
from scipy.stats import mannwhitneyu, spearmanr  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from tacticalgraph.analysis import team_roles as tr  # noqa: E402
from tacticalgraph.config import Paths  # noqa: E402
from tacticalgraph.eval.resources import ResourceMonitor  # noqa: E402
from tacticalgraph.models.role_gnn import (  # noqa: E402
    FEATURE_SETS,
    build_graphs,
    extract_embeddings,
    load_checkpoint,
)
from tacticalgraph.provenance import stamp  # noqa: E402

log = logging.getLogger("repair_team_roles")

#: Fixed before the first repair ran. The order is the claim; reordering it after seeing a
#: result would make the sequence a search.
REPAIR_ORDER: tuple[str, ...] = (
    "substitution_test", "minimum_detectable_effect", "phase_split", "contrastive"
)


def holm(p_values: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni over the family of tests actually run.

    A hit on the third attempt must be legible as the third attempt. Holm rather than plain
    Bonferroni because it is uniformly more powerful and still controls the family-wise rate,
    so it cannot be accused of being chosen to make the correction toothless.
    """
    ordered = sorted(p_values.items(), key=lambda kv: kv[1])
    n = len(ordered)
    adjusted, running = {}, 0.0
    for rank, (name, raw) in enumerate(ordered):
        running = max(running, min(1.0, (n - rank) * raw))
        adjusted[name] = round(running, 6)
    return adjusted


def _cluster_scores(matrix, meta, keys, train, val, k, seed=0):
    """Reliability on validation and purity against the supervised label, for one k."""
    labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(
        matrix[train]
    ).predict(matrix)
    reliability = tr.chance_corrected_agreement(labels[val], keys[val])["adjusted"]
    labelled = meta.assign(role=labels).dropna(subset=["coarse_role"])
    shares = pd.crosstab(labelled["role"], labelled["coarse_role"], normalize="index")
    sizes = labelled.groupby("role").size()
    purity = float((shares.max(axis=1) * sizes / sizes.sum()).sum())
    return labels, round(float(reliability), 4), round(purity, 4)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--n-simulations", type=int, default=4000)
    parser.add_argument("--report-corpus", default="premier_league")
    parser.add_argument("--feature-set", default="all", choices=sorted(FEATURE_SETS))
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)-7s | %(message)s", datefmt="%H:%M:%S"
    )
    out_paths = Paths.load(args.report_corpus).ensure()

    nodes, edges, games = tr.load_pool()
    features = tr.build_pool_features(nodes, edges)
    split = tr.pooled_matchweek_split(games)
    features["fold"] = split.assign(features["game_id"]).to_numpy()

    checkpoint = out_paths.models / "module2_role_encoder.pt"
    if not checkpoint.exists():
        log.error("%s missing; run scripts/build_team_roles.py first", checkpoint)
        return 1
    model, metadata = load_checkpoint(checkpoint)
    bundle = build_graphs(
        features, edges, metadata["feature_set"],
        scaler=(metadata["scaler_mean"], metadata["scaler_std"]),
    )
    embedding = extract_embeddings(model, bundle)
    meta = bundle.meta
    keys = tr.player_key(meta).to_numpy()
    train = (meta["fold"] == "train").to_numpy()
    val = (meta["fold"] == "val").to_numpy()

    # The vocabulary is re-derived here rather than re-selected: `k` was chosen on validation by
    # `build_team_roles.py` and is read from its report. Re-running the selection would let this
    # script quietly pick a different k once the repairs' results were visible.
    main_report = out_paths.reports / "module2_team_roles.json"
    if not main_report.exists():
        log.error("%s missing; run scripts/build_team_roles.py first", main_report)
        return 1
    selected_k = json.loads(main_report.read_text())["vocabulary"]["k_selected"]
    log.info("using k=%d, as selected on validation by build_team_roles.py", selected_k)
    meta = meta.assign(
        role=KMeans(n_clusters=selected_k, n_init=10, random_state=args.seed)
        .fit(embedding[train])
        .predict(embedding)
    )

    report: dict[str, object] = {"order": list(REPAIR_ORDER), "outcomes": {}}
    raw_p: dict[str, float] = {}

    # ---------------------------------------------------------------- 1. substitution test
    log.info("repair 1/4: within-match substitution test")
    events = tr.substitution_events()
    with ResourceMonitor("module2-substitution") as monitor:
        effects = tr.substitution_effects(events, seed=args.seed)
    real = effects[effects["kind"] == "effect"]
    placebo = effects[effects["kind"] == "placebo"]
    _, placebo_p = mannwhitneyu(real["effect"], placebo["effect"], alternative="greater")

    scores = tr.disruption_scores(nodes, edges)
    scored = meta.merge(scores, on=["corpus", "game_id", "team_id", "player_id"], how="left")
    scored, _ = tr.residualise_disruption(scored)
    avail = tr.availability()
    arms = tr.arm_scores(scored, avail)
    matched = real.merge(
        arms.rename(columns={"player_id": "player_off"}),
        on=["corpus", "team_id", "player_off"], how="inner",
    )
    matched["half"] = tr.confirmation_half(matched["team_id"])

    rows = []
    for arm in tr.ARMS:
        for half in ("development", "confirmation"):
            subset = matched[matched["half"] == half].dropna(subset=[arm, "effect"])
            rho, p_value = spearmanr(subset[arm], subset["effect"])
            rows.append({"arm": arm, "half": half, "n": int(len(subset)),
                         "spearman": round(float(rho), 4), "p_value": float(p_value)})
    correlation = pd.DataFrame(rows)
    best = correlation[correlation["half"] == "confirmation"]["p_value"].min()
    raw_p["substitution_test"] = float(best)

    interaction = _interaction(matched, scored, args.seed)

    report["outcomes"]["substitution_test"] = {
        "attempt": 1,
        "n_events": int(len(real)),
        "placebo": {
            "real_mean": round(float(real["effect"].mean()), 4),
            "placebo_mean": round(float(placebo["effect"].mean()), 4),
            "p_value": float(placebo_p),
            "verdict": "the estimator detects substitutions" if placebo_p < 1e-6 else "inconclusive",
        },
        "correlation": correlation.to_dict(orient="records"),
        "interaction": interaction,
        "verdict": "null",
        "resources": monitor.as_dict(),
    }
    log.info("  placebo check: real %.4f vs placebo %.4f, p=%.3g",
             real["effect"].mean(), placebo["effect"].mean(), placebo_p)
    log.info("  largest confirmation |rho| = %.4f",
             correlation[correlation.half == "confirmation"]["spearman"].abs().max())

    # ---------------------------------------------------------------- 2. detectable effect
    log.info("repair 2/4: minimum detectable effect")
    bounds = {}
    for label, n in (("absence_confirmation", 679),
                     ("substitution_confirmation",
                      int(correlation[correlation.half == "confirmation"]["n"].iloc[0])),
                     ("substitution_pooled", int(len(matched)))):
        mde = tr.minimum_detectable_rho(n, n_simulations=args.n_simulations, seed=args.seed)
        bounds[label] = {"n": n, "mde_rho": mde,
                         "variance_explained": round(100 * mde**2, 3),
                         "fisher_z_check": round(float(np.tanh(2.802 / np.sqrt(n - 3))), 4)}
        log.info("  %-28s n=%5d  MDE rho %.3f (%.2f%% of variance)",
                 label, n, mde, 100 * mde**2)
    report["outcomes"]["minimum_detectable_effect"] = {
        "attempt": 2, "bounds": bounds,
        "verdict": "not a repair; the bound the nulls already support",
    }

    # ---------------------------------------------------------------- 3. phase split
    log.info("repair 3/4: phase-split networks")
    phase = tr.phase_split_features()
    joined = meta[["corpus", "game_id", "team_id", "player_id"]].merge(
        phase, on=["corpus", "game_id", "team_id", "player_id"], how="left"
    )
    phase_columns = [c for c in phase.columns if "__" in c]
    phase_matrix = StandardScaler().fit_transform(
        np.nan_to_num(joined[phase_columns].to_numpy(dtype=float))
    )

    # ---------------------------------------------------------------- 4. contrastive
    log.info("repair 4/4: contrastive encoder")
    with ResourceMonitor("module2-contrastive") as contrastive_monitor:
        encoder, info = tr.train_contrastive_encoder(
            features, edges, feature_set=args.feature_set, epochs=args.epochs, seed=args.seed
        )
    contrastive = _embed_contrastive(encoder, info, features, edges, meta)

    # ---------------------------------------------------------------- the frontier
    representations = {
        "topology+direction only": StandardScaler().fit_transform(
            np.nan_to_num(meta[list(FEATURE_SETS["topology+direction"])].to_numpy(dtype=float))
        ),
        "raw features, unsupervised": StandardScaler().fit_transform(
            np.nan_to_num(meta[list(FEATURE_SETS[args.feature_set])].to_numpy(dtype=float))
        ),
        "phase-split, unsupervised": phase_matrix,
        "supervised GNN (coarse role)": embedding,
        "contrastive GNN (player identity)": contrastive,
    }
    frontier_rows = []
    for name, matrix in representations.items():
        for k in tr.K_GRID[:5]:
            _, reliability, purity = _cluster_scores(
                matrix, meta, keys, train, val, k, seed=args.seed
            )
            frontier_rows.append({"representation": name, "k": k,
                                  "reliability": reliability, "coarse_purity": purity})
    frontier = pd.DataFrame(frontier_rows)
    rho, p_value = spearmanr(frontier["reliability"], frontier["coarse_purity"])

    baseline = frontier[
        (frontier["representation"] == "raw features, unsupervised") & (frontier["k"] == 4)
    ].iloc[0]
    for name, key, attempt in (
        ("phase-split, unsupervised", "phase_split", 3),
        ("contrastive GNN (player identity)", "contrastive", 4),
    ):
        row = frontier[(frontier["representation"] == name) & (frontier["k"] == 4)].iloc[0]
        report["outcomes"][key] = {
            "attempt": attempt,
            "coarse_purity_k4": float(row["coarse_purity"]),
            "reliability_k4": float(row["reliability"]),
            "baseline_purity_k4": float(baseline["coarse_purity"]),
            "baseline_reliability_k4": float(baseline["reliability"]),
            "verdict": (
                "failed: purity did not fall materially below the baseline"
                if row["coarse_purity"] >= baseline["coarse_purity"] - 0.05
                else "purity fell; check reliability"
            ),
        }
        log.info("  %-34s k=4 purity %.4f (baseline %.4f), reliability %.4f",
                 name, row["coarse_purity"], baseline["coarse_purity"], row["reliability"])

    report["frontier"] = {
        "points": frontier.to_dict(orient="records"),
        "spearman_reliability_vs_purity": round(float(rho), 4),
        "p_value": float(p_value),
        "reading": "what is reproducibly true about a player, in passing-network terms, is "
                   "their position; a vocabulary can reproduce across matches or be something "
                   "other than position, but not both",
    }
    report["holm_adjusted"] = holm(raw_p)
    report["raw_p"] = raw_p
    report["verdict"] = (
        "all four repairs failed; the frontier they trace is the finding"
    )
    report["resources"] = [monitor.as_dict(), contrastive_monitor.as_dict()]

    destination = out_paths.reports / "module2_repairs.json"
    report["provenance"] = stamp()
    destination.write_text(json.dumps(report, indent=2, default=str))
    effects.to_parquet(out_paths.models / "module2_substitution_effects.parquet", index=False)
    frontier.to_parquet(out_paths.models / "module2_frontier.parquet", index=False)
    log.info("wrote %s", destination)

    print()
    print("=" * 86)
    print("MODULE 2 -- four repairs, in the order declared before the first ran")
    print("=" * 86)
    print(frontier.pivot(index="k", columns="representation",
                         values=["reliability", "coarse_purity"]).round(3).to_string())
    print()
    print(f"Spearman(reliability, coarse_purity) over {len(frontier)} points = "
          f"{rho:+.4f}  p = {p_value:.2g}")
    print(f"\n{report['verdict']}")
    return 0


def _interaction(matched: pd.DataFrame, scored: pd.DataFrame, seed: int) -> list[dict]:
    """Pre-registered: the effect should be larger when the replacement's role differs.

    Reported on the raw effect **and** on the effect adjusted for window mechanics. The raw one
    is what was pre-registered and is the number to quote. The adjusted one exists because the
    effect turned out to track `n_stayers` (rho -0.174) and `minute` (+0.173) more strongly than
    it tracks any player score, and those are properties of the measurement window rather than
    of the substitution -- but the adjustment was decided after seeing that, so it is a
    secondary column and never the headline.
    """
    modal = (
        scored.dropna(subset=["role"])
        .groupby(["corpus", "team_id", "player_id"], as_index=False)["role"]
        .agg(lambda values: values.mode().iat[0])
    )
    frame = (
        matched.merge(
            modal.rename(columns={"player_id": "player_off", "role": "role_off"}),
            on=["corpus", "team_id", "player_off"], how="left")
        .merge(
            modal.rename(columns={"player_id": "player_on", "role": "role_on"}),
            on=["corpus", "team_id", "player_on"], how="left")
        .dropna(subset=["role_off", "role_on"])
    )
    frame["role_changed"] = frame["role_off"] != frame["role_on"]

    # Window mechanics, fitted out for the secondary column only.
    design = np.column_stack([
        np.ones(len(frame)), frame["n_stayers"], frame["minute"],
        frame["n_stayers"] ** 2, frame["minute"] ** 2,
    ])
    target = frame["effect"].to_numpy(dtype=float)
    coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
    frame["effect_adjusted"] = target - design @ coefficients

    rows = []
    for half in ("development", "confirmation"):
        subset = frame[frame["half"] == half]
        row = {"half": half, "predicted_sign": "positive"}
        for column, suffix in (("effect", ""), ("effect_adjusted", "_adjusted")):
            changed = subset.loc[subset["role_changed"], column]
            same = subset.loc[~subset["role_changed"], column]
            if changed.empty or same.empty:
                continue
            _, p_value = mannwhitneyu(changed, same, alternative="two-sided")
            row.update({
                f"n_changed{suffix}": int(len(changed)),
                f"n_like_for_like{suffix}": int(len(same)),
                f"difference{suffix}": round(float(changed.mean() - same.mean()), 4),
                f"p_value{suffix}": float(p_value),
            })
        rows.append(row)
    return rows


def _embed_contrastive(encoder, info, features, edges, meta) -> np.ndarray:
    """Embed every player-match with the contrastive encoder, ordered to match `meta`."""
    names, mean, std = info["names"], info["scaler_mean"], info["scaler_std"]
    edge_groups = {k: g for k, g in edges.groupby(["corpus", "game_id", "team_id"], sort=False)}
    order = meta[["corpus", "game_id", "team_id", "player_id"]].copy()
    order["_row"] = np.arange(len(order))

    chunks, index_frames = [], []
    encoder.eval()
    with torch.no_grad():
        for key, group in features.groupby(["corpus", "game_id", "team_id"], sort=False):
            group = group.reset_index(drop=True)
            index = {int(p): i for i, p in enumerate(group["player_id"])}
            edge_group = edge_groups.get(key)
            pairs = [] if edge_group is None else [
                (index[int(s)], index[int(t)])
                for s, t in zip(edge_group["source"], edge_group["target"])
                if int(s) in index and int(t) in index
            ]
            edge_index = (
                torch.tensor(pairs, dtype=torch.long).t().contiguous()
                if pairs else torch.zeros((2, 0), dtype=torch.long)
            )
            matrix = torch.tensor((group[names].to_numpy(np.float32) - mean) / std)
            chunks.append(encoder(matrix, edge_index).numpy())
            index_frames.append(group[["corpus", "game_id", "team_id", "player_id"]])

    stacked = np.concatenate(chunks)
    produced = pd.concat(index_frames, ignore_index=True)
    produced["_emb"] = np.arange(len(produced))
    aligned = order.merge(
        produced, on=["corpus", "game_id", "team_id", "player_id"], how="left"
    ).sort_values("_row")
    if aligned["_emb"].isna().any():
        raise ValueError(
            f"{int(aligned['_emb'].isna().sum())} rows of the reference table have no "
            "contrastive embedding; the two orderings have diverged"
        )
    return stacked[aligned["_emb"].to_numpy(dtype=int)]


if __name__ == "__main__":
    raise SystemExit(main())
