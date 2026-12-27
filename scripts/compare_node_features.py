"""Settle the Module 3 node-feature question at n=10, under a rule fixed before the runs.

`volume+direction` was published as a negative on three seeds, two of which were the best
individual results in the project and the third of which collapsed. Three seeds cannot separate
"these features are unstable" from "one run was unlucky", and the README says so. This script
reads the per-seed reports both arms already write and applies the decision rule below.

**The rule was written down before any seed past 2 had run**, because the tempting failure here is
to run ten seeds and then pick the summary statistic that flatters the arm one already prefers:

  primary metric   test log-loss on the corpus's canonical split, as published. Lower is better.
  promotion        `volume+direction` becomes the default only if BOTH (a) its mean is lower and
                   (b) the seed-paired difference is significant by two-sided Wilcoxon at p<0.05.
  (a) without (b)  "promising, under-powered" -- the default does not move.
  instability      if the direction arm's std stays >10x the volume arm's, that is the headline
                   finding whatever the means say.
  outliers         never removed. Every summary carries the full per-seed list.

Pairing by seed is what makes the Wilcoxon appropriate: the two arms share a seed, hence the same
initialisation stream and batch order, so the difference isolates the feature set.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import statistics
import sys
from pathlib import Path

from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tacticalgraph.config import CORPORA, DEFAULT_CORPUS, Paths  # noqa: E402
from tacticalgraph.provenance import stamp  # noqa: E402

log = logging.getLogger("compare_node_features")

# The arm whose reports carry no tag is the canonical one the app reads; the other is tagged.
# These two are the pre-registered comparison and the only ones the verdict may consider.
ARMS: dict[str, str | None] = {"volume": None, "volume+direction": "direction"}

# Phase 2: the same two arms with the configuration pinned once per arm on pooled validation
# instead of re-selected inside every seed. **Reported, never decisive.** These runs were designed
# after Phase 1's test numbers were known, so letting them move the verdict would be precisely the
# post-hoc selection the pre-registration exists to prevent. They are evidence about the
# *mechanism* -- whether the spread is selection noise -- and a hypothesis for a confirmatory run
# on a split that was not used to form it.
SECONDARY_ARMS: dict[str, str] = {
    "volume (pooled)": "pooled",
    "volume+direction (pooled)": "direction_pooled",
}

INSTABILITY_RATIO = 10.0
ALPHA = 0.05


def _report_paths(reports: Path, split: str, tag: str | None) -> dict[int, Path]:
    """Seed -> report path for one arm, refusing to mix a tagged arm into the canonical one."""
    suffix = f"_{tag}" if tag else ""
    pattern = re.compile(rf"^module3_outcome_{re.escape(split)}_seed(\d+){re.escape(suffix)}\.json$")
    found: dict[int, Path] = {}
    for path in sorted(reports.glob(f"module3_outcome_{split}_seed*.json")):
        match = pattern.match(path.name)
        if match:
            found[int(match.group(1))] = path
    return found


def _gnn_row(report: dict) -> dict:
    return next(r for r in report["comparison"] if r["model"] == "gnn_transformer")


def _arm_summary(name: str, paths_by_seed: dict[int, Path]) -> dict:
    per_seed = {}
    for seed, path in sorted(paths_by_seed.items()):
        report = json.loads(path.read_text())
        row = _gnn_row(report)
        sweep = report.get("gnn_capacity_sweep") or []
        vals = [c.get("val_log_loss", c.get("val_loss")) for c in sweep]
        vals = [v for v in vals if v is not None]
        per_seed[seed] = {
            "log_loss": row["log_loss"],
            "accuracy": row.get("accuracy"),
            "best_val": min(vals) if vals else None,
            "selected": report.get("gnn_selected_capacity"),
        }
    losses = [v["log_loss"] for v in per_seed.values()]
    return {
        "arm": name,
        "n_seeds": len(losses),
        "mean": round(statistics.fmean(losses), 4),
        "std": round(statistics.stdev(losses), 4) if len(losses) > 1 else 0.0,
        "median": round(statistics.median(losses), 4),
        "min": round(min(losses), 4),
        "max": round(max(losses), 4),
        "per_seed": {str(k): v for k, v in per_seed.items()},
    }


def _selection_correlation(arms: dict[str, dict]) -> dict:
    """Does winning the validation sweep predict doing well on test?

    A negative correlation means the sweep is fitting validation noise: the configuration that
    looks best on ~70 validation matches is the one that generalises worst.
    """
    pairs = [
        (v["best_val"], v["log_loss"])
        for arm in arms.values()
        for v in arm["per_seed"].values()
        if v["best_val"] is not None
    ]
    if len(pairs) < 3:
        return {"n": len(pairs), "correlation": None}
    val = [a for a, _ in pairs]
    test = [b for _, b in pairs]
    return {
        "n": len(pairs),
        "correlation": round(statistics.correlation(val, test), 3),
        "note": "negative => the config that wins on validation tends to lose on test",
    }


# Stage 1 of the sweep evaluates every capacity x learning rate under the *control* weighting;
# stage 2 then tries the other schemes only at whichever config won stage 1. So the stage-1 cells
# are the only ones present in every seed's sweep, and they are therefore the only ones a pooled
# average is defined over. Pooling across seeds means averaging those cells and taking the argmin
# -- 10x the validation data behind one choice, instead of one choice re-made inside each seed.
#
# Pinning the scheme to the control gives up the chance that `linear` or `b0_signal` is better.
# That is the conservative direction: the schemes are this project's own proposed change, so the
# bias should point against them, exactly as the two-stage sweep already argues.
POOLED_SCHEME = "uniform"


def _pooled_config(paths_by_seed: dict[int, Path]) -> tuple[dict, list[dict]]:
    """Average validation loss per stage-1 cell across seeds; return the argmin and the table."""
    cells: dict[tuple, list[float]] = {}
    for path in paths_by_seed.values():
        report = json.loads(path.read_text())
        for entry in report.get("gnn_capacity_sweep") or []:
            if entry.get("weights") != POOLED_SCHEME:
                continue
            key = (entry["graph_out"], entry["d_model"], entry["n_heads"],
                   entry["n_layers"], entry["dropout"], entry["lr"])
            cells.setdefault(key, []).append(entry["val_log_loss"])
    complete = {k: v for k, v in cells.items() if len(v) == len(paths_by_seed)}
    if not complete:
        raise AssertionError("no sweep cell is present in every seed; cannot pool")
    table = sorted(
        ({"graph_out": k[0], "d_model": k[1], "n_heads": k[2], "n_layers": k[3],
          "dropout": k[4], "lr": k[5], "mean_val": round(statistics.fmean(v), 4),
          "n_seeds": len(v)} for k, v in complete.items()),
        key=lambda r: r["mean_val"],
    )
    return table[0], table


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=DEFAULT_CORPUS, choices=sorted(CORPORA))
    parser.add_argument("--split", default=None, help="defaults to the corpus's primary kind")
    parser.add_argument("--out", default=None)
    parser.add_argument(
        "--pooled-config", action="store_true",
        help="print each arm's pooled-on-validation configuration and the command that pins it, "
             "instead of running the comparison. Never reads the test fold.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s | %(message)s")
    paths = Paths.load(args.corpus)
    split = args.split or CORPORA[args.corpus].split_kinds[0]

    arms = {}
    for name, tag in ARMS.items():
        found = _report_paths(paths.reports, split, tag)
        if not found:
            log.error("no reports for arm %s (tag=%s) in %s", name, tag, paths.reports)
            return 1
        arms[name] = _arm_summary(name, found)

    if args.pooled_config:
        capacity_names = {(8, 16): "small", (16, 32): "medium", (32, 64): "large"}
        for name, tag in ARMS.items():
            best, table = _pooled_config(_report_paths(paths.reports, split, tag))
            log.info("--- %s: pooled over %d seeds", name, best["n_seeds"])
            for row in table:
                mark = "<-" if row is best else "  "
                log.info("  %s d_model=%-3d lr=%-6g mean_val %.4f",
                         mark, row["d_model"], row["lr"], row["mean_val"])
            capacity = capacity_names[(best["graph_out"], best["d_model"])]
            suffix = f" --node-features {name} --tag direction_pooled" if tag else " --tag pooled"
            log.info("  pin: --capacity %s --lr-grid %g --checkpoint-weights %s%s",
                     capacity, best["lr"], POOLED_SCHEME, suffix)
        return 0

    control, treatment = arms["volume"], arms["volume+direction"]

    # Pair on seed. An unpaired comparison would throw away the fact that both arms share an
    # initialisation stream, which is the only thing making a 10-sample test worth running.
    shared = sorted(set(control["per_seed"]) & set(treatment["per_seed"]), key=int)
    control_losses = [control["per_seed"][s]["log_loss"] for s in shared]
    treatment_losses = [treatment["per_seed"][s]["log_loss"] for s in shared]
    deltas = [t - c for c, t in zip(control_losses, treatment_losses)]

    if len(shared) < 3:
        log.error("only %d paired seeds; the rule needs the arms run on the same seeds", len(shared))
        return 1
    stat, p_value = wilcoxon(treatment_losses, control_losses, alternative="two-sided")

    # bool()/float() rather than the numpy scalars scipy hands back: those serialise to a
    # TypeError, and a report that cannot be written is a result that cannot be checked.
    p_value = float(p_value)
    lower_mean = bool(treatment["mean"] < control["mean"])
    significant = bool(p_value < ALPHA)
    unstable = bool(treatment["std"] > INSTABILITY_RATIO * max(control["std"], 1e-9))

    if unstable:
        verdict = "instability is the finding"
    elif lower_mean and significant:
        verdict = "promote volume+direction to the Module 3 default"
    elif lower_mean:
        verdict = "promising, under-powered -- volume stays the default"
    else:
        verdict = "negative confirmed -- volume stays the default"

    secondary = {}
    for name, tag in SECONDARY_ARMS.items():
        found = _report_paths(paths.reports, split, tag)
        if found:
            secondary[name] = _arm_summary(name, found)
    if secondary:
        for arm in secondary.values():
            log.info("%-26s n=%d mean %.4f +/- %.4f  (secondary, not decisive)",
                     arm["arm"], arm["n_seeds"], arm["mean"], arm["std"])

    report = {
        "corpus": args.corpus,
        "split": split,
        "paired_seeds": [int(s) for s in shared],
        "rule": {
            "primary_metric": "test log_loss",
            "alpha": ALPHA,
            "instability_ratio": INSTABILITY_RATIO,
            "promotion_requires": "lower mean AND paired Wilcoxon p < alpha",
            "preregistered": "written before any seed past 2 had run",
        },
        "arms": arms,
        "paired_test": {
            "n": len(shared),
            "mean_delta": round(statistics.fmean(deltas), 4),
            "median_delta": round(statistics.median(deltas), 4),
            "seeds_direction_better": sum(d < 0 for d in deltas),
            "wilcoxon_stat": float(stat),
            "p_value": round(p_value, 4),
        },
        "checks": {
            "lower_mean": lower_mean,
            "significant": significant,
            "unstable": unstable,
        },
        "selection_overfitting": _selection_correlation(arms),
        "secondary_arms": secondary,
        "secondary_arms_note": (
            "Configuration pinned once per arm on validation pooled across seeds. Designed after "
            "Phase 1's test numbers were known, so reported but never decisive."
        ),
        "verdict": verdict,
    }

    for arm in (control, treatment):
        log.info(
            "%-16s n=%d mean %.4f +/- %.4f  median %.4f  range %.4f-%.4f",
            arm["arm"], arm["n_seeds"], arm["mean"], arm["std"],
            arm["median"], arm["min"], arm["max"],
        )
    log.info("paired delta %.4f (p=%.4f, %d/%d seeds better)",
             report["paired_test"]["mean_delta"], p_value,
             report["paired_test"]["seeds_direction_better"], len(shared))
    log.info("corr(best_val, test) = %s over n=%d",
             report["selection_overfitting"]["correlation"], report["selection_overfitting"]["n"])
    log.info("VERDICT: %s", verdict)

    out = Path(args.out) if args.out else paths.reports / f"module3_node_features_{args.corpus}.json"
    report["provenance"] = stamp()
    out.write_text(json.dumps(report, indent=2))
    log.info("wrote %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
