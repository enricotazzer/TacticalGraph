"""Write the result tables of the documents from the report files, and check they still match.

    python scripts/render_tables.py            # rewrite the tables in place
    python scripts/render_tables.py --check    # exit 1 if a document differs from the reports

Version 1 was reviewed with figures in the README that no longer matched any report: a table typed
by hand goes stale without anything failing. So a table that quotes a result sits between
`<!-- table:NAME -->` and `<!-- /table -->`, and only this script writes there. The prose around it
stays hand-written. Everything is read from `demo_data/reports/` and, for the tracking tables, from
`docs/reports/tracking_audit.json`. Both are committed, so the check runs in CI without the data
drive.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORTS = REPO_ROOT / "demo_data" / "reports"
TRACKING_REPORT = REPO_ROOT / "docs" / "reports" / "tracking_audit.json"
DOCUMENTS = ("README.md", "docs/RESULTS_V1.md", "docs/TRACKING_DATA.md")
MARKER = re.compile(r"(<!-- table:(\w+) -->\n).*?(<!-- /table -->)", re.S)

MODELS = {
    "prior": "Class frequencies",
    "B0": "B0: score and minutes left",
    "B1": "B1: B0 + shots, passes, xT",
    "B2": "B2: B1 + form and network (boosting)",
    "gnn_transformer": "GNN + Transformer, starting from B1",
}
SPLITS = {
    "Premier League": "module3_outcome_matchweek_seed*.json",
    "Serie A, across seasons": "serie_a/module3_outcome_cross_season_seed*.json",
    "Serie A, within season": "serie_a/module3_outcome_within_season_seed*.json",
}
BLOCKS = {
    "signature": "Signature: uses a pattern more or less than other teams",
    "success": "Success: reaches a shot more or less often",
    "conditional": "Condition: changes with score, venue or substitutions",
    "team_specific": "Condition, beyond the league-wide effect",
}


def load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text())


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines) + "\n"


def seeds(pattern: str) -> list[dict]:
    """The canonical arm only: tagged runs end in `_something` after the seed number."""
    paths = [p for p in REPORTS.glob(pattern) if re.search(r"_seed\d+$", p.stem)]
    if not paths:
        raise FileNotFoundError(f"no report matches {pattern} in {REPORTS}")
    return [json.loads(p.read_text()) for p in sorted(paths)]


def spread(values: list[float]) -> str:
    mean = f"{statistics.fmean(values):.4f}"
    if len(values) < 2 or statistics.stdev(values) < 5e-5:
        return mean
    return f"{mean} ± {statistics.stdev(values):.4f}"


def interval(stats: dict) -> str:
    return (f"{stats['delta_log_loss']:+.4f} "
            f"[{stats['ci_low']:+.4f}, {stats['ci_high']:+.4f}]")


def prediction() -> str:
    runs = {name: seeds(pattern) for name, pattern in SPLITS.items()}
    rows = []
    for model, label in MODELS.items():
        row = [label]
        for reports in runs.values():
            losses = [r["log_loss"] for rep in reports for r in rep["comparison"]
                      if r["model"] == model]
            row.append(spread(losses))
        rows.append(row)
    against = ["GNN minus B1"]
    for reports in runs.values():
        stats = [r for rep in reports for r in rep["paired_vs_b1"]
                 if r["model"] == "gnn_transformer"]
        mean = statistics.fmean(s["delta_log_loss"] for s in stats)
        against.append(f"{mean:+.4f}, significant in {sum(s['significant'] for s in stats)} "
                       f"of {len(stats)} seeds")
    rows.append(against)
    return table(["Log-loss, lower is better",
                  *[f"{n} ({len(r)} seeds)" for n, r in runs.items()]], rows)


def pool() -> str:
    report = load("module4_outcome_pool_summary.json")
    arms = {
        "Four leagues, pass volume": report["H1"],
        "La Liga and Ligue 1, pass volume": report["confirmation_arms"]["volume"],
        "La Liga and Ligue 1, volume and direction":
            report["confirmation_arms"]["volume+direction"],
        "Control: shuffled results": report["control"],
    }
    rows = []
    for label, arm in arms.items():
        low, high = arm["ci_vs_B1"]
        loss = arm["test_log_loss"]
        rows.append([label, str(arm["n_test_matches"]), f"{loss['prior']:.4f}",
                     f"{loss['B1']:.4f}", f"{loss['B2']:.4f}", f"{loss['gnn']:.4f}",
                     f"{arm['delta_vs_B1']:+.4f} [{low:+.4f}, {high:+.4f}]",
                     f"{arm['seeds_significant_vs_B1']} of {len(arm['seeds'])}",
                     f"{arm['minimum_detectable_delta']:.4f}"])
    return table(["Training data", "Test matches", "Class frequencies", "B1", "B2", "GNN",
                  "GNN minus B1", "Significant seeds", "Smallest detectable difference"], rows)


def patterns() -> str:
    report = load("module4_patterns_matchweek.json")
    rows = []
    for name, label in (("hand-crafted", "Hand-made features"), ("gru-autoencoder", "GRU encoder")):
        best = max(report["clusterings"][name]["shot_lift_test"], key=lambda r: r["lift"])
        rows.append([label, f"{best['shot_rate']:.1%}", f"{best['base_rate']:.1%}",
                     f"{best['lift']:.2f}", str(best["n_chains"])])
    return table(["Representation", "Shot rate, best cluster", "Shot rate, all chains", "Lift",
                  "Chains in the cluster"], rows)


def playbook() -> str:
    control = load("module3_playbook.json")["negative_control"]["block_verdicts"]
    rows = [[label, str(control[b]["real"]), f"{control[b]['permuted_mean']:.1f}",
             str(control[b]["permuted_max"]),
             "supported" if control[b]["passed"] else "not supported"]
            for b, label in BLOCKS.items()]
    return table(["Kind of claim", "Survive correction", "Shuffled teams, mean",
                  "Shuffled teams, max", "Verdict"], rows)


def completion() -> str:
    rows = []
    for split, label in (("group_stage", "Group stage"), ("tournament_stage", "Knock-out stage")):
        report = load(f"module5_completion_{split}_seed0.json")
        upper = report["paired"]["event+360 vs event_only"]
        lower = report["pre_pass"]["paired"]["pre_pass_event+360 vs pre_pass_event"]
        auc = {r["model"]: r["auc"] for r in report["results"] + report["pre_pass"]["results"]}
        rows.append([label, f"{interval(lower)}, AUC {auc['pre_pass_event+360']:.3f}",
                     f"{interval(upper)}, AUC {auc['event+360']:.3f}"])
    return table(["Gain from 360 data (log-loss)", "Lower bound: before the pass only",
                  "Upper bound: with the recorded end point"], rows)


def policy() -> str:
    names = {"B3 uniform": "Uniform choice", "B0 nearest": "Nearest team-mate",
             "B1 most advanced": "Most advanced team-mate",
             "B2 played (human)": "What players did",
             "greedy value (agent)": "Highest estimated value",
             "imitation event_only": "Model, events only",
             "imitation frame_only": "Model, 360 data only",
             "imitation event+360": "Model, events and 360 data"}
    reports = [load(f"module5_policy_{s}_seed0.json") for s in ("group_stage", "tournament_stage")]
    rows = []
    for policy_name in [r["policy"] for r in reports[0]["value"]]:
        row = [names.get(policy_name, policy_name)]
        for report in reports:
            top = {r["policy"]: r["top1_accuracy"] for r in report["imitation"]}
            value = {r["policy"]: r["dm_value_identifiable"] for r in report["value"]}
            row += [f"{top[policy_name]:.1%}" if policy_name in top else "n/a",
                    f"{1000 * value[policy_name]:+.2f}"]
        rows.append(row)
    return table(["Policy", "Same choice as the player, group", "Value x1000, group",
                  "Same choice, knock-out", "Value x1000, knock-out"], rows)


SOURCES = {"idsse": "IDSSE", "skillcorner": "SkillCorner"}
MEASURED = {  # what a verdict of the source says
    True: "players observed by the provider",
    False: "presence of the data, not its precision (no observed flag)",
}


def tracking() -> dict:
    return json.loads(TRACKING_REPORT.read_text())


def percent(share: float | None) -> str:
    return "n/a" if share is None else f"{share:.1%}"


def percent_range(spread_: dict) -> str:
    return f"{percent(spread_['min'])} to {percent(spread_['max'])}"


def tracking_quality() -> str:
    report = tracking()
    measures, verdicts = [], []
    for match in report["matches"]:
        key = [SOURCES[match["source"]], match["match_id"]]
        quality = match["quality"]
        measures.append([*key, f"{match['home']} - {match['away']}",
                         percent(quality["frame_completeness"]),
                         f"{quality['in_play_minutes']:.1f}",
                         percent(quality["ball_present_share"]),
                         percent(quality["possession_known_share"]),
                         f"{quality['speed_violation_share']:.3%}",
                         percent(quality["observed_share"])])
        verdicts.append([*key, *[f"{percent(share)} ({percent(match['shares_with_estimated'][a])}) "
                                 f"{match['verdicts'][a]}"
                                 for a, share in match["shares"].items()]])
    first = table(["Source", "Match", "Teams", "Frames present", "In play, min", "Ball present",
                   "Possession known", "Moves over the speed limit", "Players observed"], measures)
    second = table(["Source", "Match",
                    *[a.capitalize() for a in report["matches"][0]["shares"]]], verdicts)
    return first + "\nUsable share (with estimated positions) and verdict:\n\n" + second


def tracking_verdicts() -> str:
    report = tracking()
    rows = []
    for source, summary in report["sources"].items():
        for analysis, found in summary["analyses"].items():
            with_estimated = found["share_with_estimated"]
            rows.append([
                SOURCES[source], analysis, found["verdict"],
                f"{found['n_reliable']} / {found['n_limited']} / {found['n_excluded']}",
                percent(found["share"]["median"]), percent_range(found["share"]),
                f"{percent(with_estimated['median'])} ({percent_range(with_estimated)})",
                MEASURED[source in report["framing"]],
            ])
    return table(["Source", "Analysis", "Source verdict", "Matches reliable / limited / excluded",
                  "Median usable share", "Range", "With estimated positions: median (range)",
                  "What the verdict measures"], rows)


def tracking_framing() -> str:
    report = tracking()
    matches = []
    for match in report["matches"]:
        found = match["framing"]
        if found is None:
            continue
        dark = found["blackouts"]
        matches.append([match["match_id"], percent(found["visible_area_share"]),
                        f"{found['visible_area_missing_samples']} of "
                        f"{found['visible_area_samples']}",
                        str(dark["count"]), f"{dark['total_s']:.1f}", f"{dark['max_s']:.1f}",
                        percent(dark["share_of_play"]), str(dark["frames_without_rows"]),
                        str(dark["frames_estimated_only"])])
    out = table(["Match", "Pitch in view, mean", "Samples without a polygon",
                 "Stretches without observed players", "Total, s", "Longest, s",
                 "Share of play", "Frames with no player row", "Frames with estimates only"],
                matches)
    for source, found in report["framing"].items():
        zones = {(z["third"], z["channel"]): z for z in found["observed_by_zone"]}
        rows = [[channel, *[f"{percent(zones[third, channel]['observed_share'])} "
                            f"(n {zones[third, channel]['n']})"
                            for third in ("left", "middle", "right")]]
                for channel in ("top", "centre", "bottom")]
        out += f"\n{SOURCES[source]}, observed player rows by fixed part of the pitch:\n\n"
        out += table(["Channel \\ third", "left", "middle", "right"], rows)
        roles = {(r["role"], r["in_possession"]): r for r in found["observed_by_role"]}
        rows = [[role, *[f"{percent(roles[role, own]['observed_share'])} (n {roles[role, own]['n']})"
                         for own in (True, False)]]
                for role in dict.fromkeys(r["role"] for r in found["observed_by_role"])]
        out += f"\n{SOURCES[source]}, observed player rows by role:\n\n"
        out += table(["Role", "Own team in possession", "Other team in possession"], rows)
    return out


def tracking_demos() -> str:
    report = tracking()
    matches = {(m["source"], m["match_id"]): m for m in report["matches"]}
    rows = []
    for demo in report["demos"]:
        source, team = demo["source"], demo["team"]
        chosen = []
        for match_id in demo["match_ids"]:
            match = matches[source, match_id]
            at_home = match["home"] == team
            chosen.append(f"{match_id} ({'home' if at_home else 'away'}, "
                          f"{match['away' if at_home else 'home']})")
        played = sum(team in (m["home"], m["away"]) for (s, _), m in matches.items()
                     if s == source)
        rows.append([SOURCES[source], team, str(played), "; ".join(chosen),
                     f"{demo['n_reliable']} of {4 * len(demo['match_ids'])}",
                     percent(demo["mean_share"])])
    return table(["Source", "Team", "Matches available", "Proposed matches",
                  "Reliable verdicts", "Mean usable share"], rows)


TABLES = {"prediction": prediction, "pool": pool, "patterns": patterns, "playbook": playbook,
          "completion": completion, "policy": policy,
          "tracking_quality": tracking_quality, "tracking_verdicts": tracking_verdicts,
          "tracking_framing": tracking_framing, "tracking_demos": tracking_demos}


def render(text: str) -> str:
    return MARKER.sub(lambda m: m.group(1) + TABLES[m.group(2)]() + m.group(3), text)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare only, write nothing")
    args = parser.parse_args()
    stale = []
    for name in DOCUMENTS:
        path = REPO_ROOT / name
        before = path.read_text()
        after = render(before)
        if before != after:
            stale.append(name)
            if not args.check:
                path.write_text(after)
    print(f"{'stale' if args.check else 'updated'}: {', '.join(stale) or 'none'}")
    return 1 if args.check and stale else 0


if __name__ == "__main__":
    sys.exit(main())
