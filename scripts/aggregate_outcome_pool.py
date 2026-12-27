#!/usr/bin/env python
"""Module 4 (brief numbering) -- the H1/H2/H3 verdicts over every seed of the pooled runs.

Reads the per-seed arrays `train_outcome_pool.py` writes (validation loss and test
probabilities for every configuration) and applies the pre-registered protocol of
`tacticalgraph.analysis.outcome_pool`, in this order:

1. ONE configuration per arm, by validation loss averaged over seeds.
2. Only then is that configuration's test fold scored.

    H1        graph minus B1 on the pool: by-match paired bootstrap of the seed-averaged
              per-match delta, plus how many single seeds are significant
    H2        `volume+direction` against `volume` on the confirmation corpus: paired Wilcoxon
              over seeds; promotion needs a lower mean AND p < 0.05
    H3        minimum detectable delta for both
    control   permuted labels must not beat the class prior, or this script fails

    python scripts/aggregate_outcome_pool.py
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

from tacticalgraph.analysis.outcome_pool import (  # noqa: E402
    CONFIRMATION_CORPORA,
    OUTCOME_POOL_CORPORA,
    minimum_detectable_delta,
    per_match_delta,
)
from tacticalgraph.config import Paths  # noqa: E402
from tacticalgraph.eval.outcome_metrics import paired_difference  # noqa: E402
from tacticalgraph.provenance import stamp  # noqa: E402

log = logging.getLogger("aggregate_outcome_pool")


def load_runs(directory: Path, mode: str, suffix: str) -> dict[int, dict]:
    """Per-seed arrays of one arm, keyed by seed.

    The filename is matched whole, so tagged trial runs and `--no-open-play` runs are never
    mixed into the pre-registered arm.
    """
    pattern = re.compile(rf"module4_pool_{mode}_seed(\d+){re.escape(suffix)}\.npz")
    runs = {}
    for path in sorted(directory.glob("*.npz")):
        found = pattern.fullmatch(path.name)
        if found:
            with np.load(path) as stored:
                runs[int(found[1])] = {key: stored[key] for key in stored.files}
    return dict(sorted(runs.items()))


def select_config(runs: dict[int, dict]) -> tuple[str, dict[str, float]]:
    """The configuration with the lowest validation loss averaged over seeds.

    Reads `configs` and `val_loss` only. Only configurations every seed ran are eligible: an
    average over a subset of seeds is not comparable with one over all of them.
    """
    losses = [
        dict(zip(run["configs"].tolist(), run["val_loss"].tolist(), strict=True))
        for run in runs.values()
    ]
    shared = sorted(set.intersection(*(set(per_seed) for per_seed in losses)))
    if not shared:
        raise RuntimeError("no configuration was run by every seed")
    means = {config: float(np.mean([per_seed[config] for per_seed in losses]))
             for config in shared}
    return min(means, key=means.get), means


def _log_loss(labels: np.ndarray, probabilities: np.ndarray) -> float:
    picked = probabilities[np.arange(len(labels)), labels]
    return float(-np.log(np.clip(picked, 1e-15, 1.0)).mean())


def _interval(deltas: np.ndarray, n_boot: int) -> list[float]:
    """95% bootstrap interval of a per-match mean: each element is one match."""
    rng = np.random.default_rng(0)
    means = [rng.choice(deltas, size=len(deltas)).mean() for _ in range(n_boot)]
    return [round(float(x), 5) for x in np.percentile(means, [2.5, 97.5])]


def score_arm(runs: dict[int, dict], n_boot: int = 2000) -> tuple[dict, dict]:
    """Choose on validation, then score test. Returns (summary, per-match losses by seed)."""
    config, val = select_config(runs)
    per_seed, losses, against_b1, against_prior = [], {}, [], []
    first = next(iter(runs.values()))
    for seed, run in runs.items():
        for key in ("game_id", "window_index"):
            if not np.array_equal(run[key], first[key]):
                raise RuntimeError(f"seed {seed} was scored on different test rows ({key})")
        frame = pd.DataFrame(
            {"game_id": run["game_id"], "outcome_index": run["outcome_index"]}
        )
        graph = run["test"][run["configs"].tolist().index(config)]
        ladder = {
            key.removeprefix("ladder_"): value
            for key, value in run.items() if key.startswith("ladder_")
        }
        labels = run["outcome_index"]
        per_seed.append({
            "seed": seed,
            "gnn": _log_loss(labels, graph),
            **{rung: _log_loss(labels, value) for rung, value in ladder.items()},
            "vs_B1": paired_difference(
                frame, graph, ladder["B1"], n_boot=n_boot, seed=seed
            ),
        })
        against_b1.append(per_match_delta(frame, graph, ladder["B1"]))
        against_prior.append(per_match_delta(frame, graph, ladder["prior"]))
        picked = graph[np.arange(len(labels)), labels]
        losses[seed] = pd.Series(-np.log(np.clip(picked, 1e-15, 1.0))).groupby(
            run["game_id"]
        ).mean()

    delta = pd.concat(against_b1, axis=1).mean(axis=1).to_numpy()
    rungs = [key for key in per_seed[0] if key not in ("seed", "vs_B1")]
    summary = {
        "config": json.loads(config),
        "val_log_loss_by_config": {key: round(value, 4) for key, value in val.items()},
        "seeds": list(runs),
        "n_test_matches": int(delta.size),
        "test_log_loss": {
            rung: round(float(np.mean([row[rung] for row in per_seed])), 4) for rung in rungs
        },
        "gnn_log_loss_by_seed": [round(row["gnn"], 4) for row in per_seed],
        "delta_vs_B1": round(float(delta.mean()), 5),
        "ci_vs_B1": _interval(delta, n_boot),
        "minimum_detectable_delta": minimum_detectable_delta(delta),
        "seeds_significant_vs_B1": sum(row["vs_B1"]["significant"] for row in per_seed),
        "delta_vs_prior": round(
            float(pd.concat(against_prior, axis=1).mean(axis=1).mean()), 5
        ),
    }
    return summary, losses


def compare_arms(
    base: dict, candidate: dict, base_losses: dict, candidate_losses: dict, n_boot: int = 2000
) -> dict:
    """H2, on the seeds both arms ran."""
    seeds = sorted(set(base_losses) & set(candidate_losses))
    if len(seeds) < 2:
        raise RuntimeError(f"H2 needs at least two seeds common to both arms, got {seeds}")
    per_match = pd.concat(
        [candidate_losses[s] - base_losses[s] for s in seeds], axis=1
    )
    if per_match.isna().any().any():
        raise RuntimeError("the two H2 arms were scored on different test matches")
    by_seed = per_match.mean(axis=0).to_numpy()
    deltas = per_match.mean(axis=1).to_numpy()
    p_value = float(wilcoxon(by_seed).pvalue) if np.any(by_seed) else 1.0
    return {
        "candidate": candidate["config"],
        "base": base["config"],
        "seeds": seeds,
        "n_test_matches": int(deltas.size),
        "mean_delta": round(float(by_seed.mean()), 5),
        "ci_by_match": _interval(deltas, n_boot),
        "wilcoxon_p": round(p_value, 4),
        "candidate_better_in": int((by_seed < 0).sum()),
        "minimum_detectable_delta": minimum_detectable_delta(deltas),
        "promote": bool(by_seed.mean() < 0 and p_value < 0.05),
    }


def check_control(control: dict) -> None:
    """Permuted labels carry no signal, so beating the class prior means something leaks."""
    if control["delta_vs_prior"] < 0:
        raise RuntimeError(
            "NEGATIVE CONTROL FAILED: with permuted labels the graph model beats the class "
            f"prior by {-control['delta_vs_prior']} log-loss"
        )


def aggregate(pool_dir: Path, confirmation_dir: Path, n_boot: int = 2000) -> dict:
    arms = {
        "H1": (pool_dir, "pool", ""),
        "control": (pool_dir, "pool", "_permuted"),
        "volume": (confirmation_dir, "confirmation", ""),
        "volume+direction": (confirmation_dir, "confirmation", "_direction"),
    }
    summaries, losses = {}, {}
    for name, (directory, mode, suffix) in arms.items():
        runs = load_runs(directory, mode, suffix)
        if not runs:
            raise FileNotFoundError(
                f"no module4_pool_{mode}_seed*{suffix}.npz in {directory}; run "
                "train_outcome_pool.py for this arm first"
            )
        summaries[name], losses[name] = score_arm(runs, n_boot=n_boot)

    check_control(summaries["control"])
    return {
        "protocol": "one configuration per arm by validation loss averaged over seeds; test "
                    "scored only for that configuration",
        "H1": summaries["H1"],
        "H2": compare_arms(
            summaries["volume"], summaries["volume+direction"],
            losses["volume"], losses["volume+direction"], n_boot=n_boot,
        ),
        "confirmation_arms": {
            name: summaries[name] for name in ("volume", "volume+direction")
        },
        "control": summaries["control"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s | %(message)s")

    pool = Paths.load(OUTCOME_POOL_CORPORA[0])
    report = aggregate(
        pool.models, Paths.load(CONFIRMATION_CORPORA[0]).models, n_boot=args.n_boot
    )
    destination = args.out or pool.reports / "module4_outcome_pool_summary.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    report["provenance"] = stamp()
    destination.write_text(json.dumps(report, indent=2))

    h1, h2 = report["H1"], report["H2"]
    log.info("H1 graph - B1: %+.5f CI %s, %d/%d seeds significant, MDE %.5f",
             h1["delta_vs_B1"], h1["ci_vs_B1"], h1["seeds_significant_vs_B1"],
             len(h1["seeds"]), h1["minimum_detectable_delta"])
    log.info("H2 direction - volume: %+.5f, p=%.4f, promote=%s, MDE %.5f",
             h2["mean_delta"], h2["wilcoxon_p"], h2["promote"],
             h2["minimum_detectable_delta"])
    log.info("wrote %s", destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
