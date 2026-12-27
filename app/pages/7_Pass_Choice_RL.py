"""Module 5 — pass completion from 360 freeze frames, plus the pass-choice layer above it."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from _shared import page_header, reports, sidebar_provenance, status_banner

st.set_page_config(page_title="M5 · Pass Choice", page_icon="🤖", layout="wide")

page_header(
    "🤖 Module 5 — Pass Completion and Pass Choice (360 freeze frames)",
    "The only module with data no event stream can supply: where the other twenty players "
    "were standing.",
)
sidebar_provenance()
status_banner(5)

st.warning(
    "**This module runs on a different corpus from the rest of the app.** Modules 1–4 use the "
    "Premier League 2015/16; Module 5 uses the **FIFA World Cup 2022** (64 matches), because it "
    "is the only StatsBomb open-data competition here with 360 freeze frames. Nothing below "
    "transfers back to the league analysis, and nothing above transfers forward."
)

ALL = reports()
completion = {k: v for k, v in ALL.items() if k.startswith("module5_completion_")}
policy = {k: v for k, v in ALL.items() if k.startswith("module5_policy_")}
coverage = ALL.get("module5_360_coverage")

# ============================================================== the headline result
st.subheader("Does knowing where everyone stood predict whether a pass completes?")
st.markdown(
    "This is the module's headline rather than the pass-choice policy for one reason: **the "
    "label is actually observed.** Whether a pass completed is in the data. Which team-mate a "
    "player *should* have picked is not, so any policy can only ever be scored against a value "
    "function this project invented. The ablation below can be scored the way Modules 2–4 are."
)

if not completion:
    st.error(
        "No Module 5 completion reports in the bundle. Run "
        "`python scripts/build_pass_options.py --corpus world_cup_2022` then "
        "`python scripts/train_pass_completion.py --corpus world_cup_2022 --split group_stage`."
    )
else:
    rows = []
    for report in completion.values():
        for result in report["results"]:
            rows.append({"split": report["split"], "seed": report["seed"], **result})
    frame = pd.DataFrame(rows)

    ORDER = ["B0 base rate", "B1 length only", "event_only", "frame_only", "event+360"]
    LABEL = {
        "B0 base rate": "B0 · completion rate of the training fold",
        "B1 length only": "B1 · logistic on pass length alone",
        "event_only": "event_only · all event-stream geometry",
        "frame_only": "frame_only · the 360 features alone",
        "event+360": "event+360 · both",
    }

    split_pick = st.radio(
        "Split",
        sorted(frame["split"].unique()),
        horizontal=True,
        format_func=lambda s: (
            "group_stage — unconfounded control" if s == "group_stage"
            else "tournament_stage — headline, CONFOUNDED"
        ),
    )
    chosen = frame[frame["split"] == split_pick]
    table = (
        chosen.groupby("model")[["log_loss", "brier", "auc"]]
        .mean()
        .reindex([m for m in ORDER if m in set(chosen["model"])])
        .round(4)
        .reset_index()
    )
    table["model"] = table["model"].map(LABEL).fillna(table["model"])
    table.columns = ["Model", "Log loss ↓", "Brier ↓", "AUC ↑"]
    st.dataframe(table, hide_index=True, width="stretch")

    deltas = [
        r["paired"]["event+360 vs event_only"]
        for r in completion.values()
        if r["split"] == split_pick
    ]
    if deltas:
        mean_delta = float(np.mean([d["delta_log_loss"] for d in deltas]))
        n_sig = sum(bool(d["significant"]) for d in deltas)
        st.success(
            f"**Upper bound: event+360 beats event_only by {mean_delta:+.4f} log loss**, "
            "significant in "
            f"{n_sig} of {len(deltas)} seeds under a paired bootstrap **resampled by match**. "
            "Passes inside one game share a team, an opponent and a game state, so resampling "
            "them independently would treat correlated rows as independent observations and "
            "report an interval several times too tight."
        )
        st.warning(
            "**This figure contains outcome information.** A failed pass is recorded where it was "
            "stopped, so length, angle, target pressure and lane features at the end point partly "
            "describe the failure itself. `frame_only` reads the end point too, so its lead over "
            "`event_only` is affected in the same way."
        )

    # Older bundles have no `pre_pass` key.
    early = [
        r["pre_pass"] for r in completion.values()
        if r["split"] == split_pick and "pre_pass" in r
    ]
    st.markdown("**Lower bound — only what is known before the pass is struck.**")
    if not early:
        st.caption(
            "These reports predate the pre-pass comparison: rerun "
            "`scripts/train_pass_completion.py` and re-export the bundle."
        )
    else:
        early_table = (
            pd.DataFrame([row for r in early for row in r["results"]])
            .groupby("model")[["log_loss", "brier", "auc"]]
            .mean()
            .round(4)
            .reset_index()
        )
        early_table.columns = ["Model", "Log loss ↓", "Brier ↓", "AUC ↑"]
        st.dataframe(early_table, hide_index=True, width="stretch")
        key = "pre_pass_event+360 vs pre_pass_event"
        lower = [r["paired"][key] for r in early]
        angle = [
            r["paired"]["pre_pass+angle_event+360 vs pre_pass+angle_event"] for r in early
        ]
        st.info(
            f"**Lower bound: 360 changes log loss by "
            f"{np.mean([d['delta_log_loss'] for d in lower]):+.4f}**, significant in "
            f"{sum(bool(d['significant']) for d in lower)} of {len(lower)} seeds. It is a lower "
            "bound because it also drops the intended target, which the passer knows. "
            "Sensitivity only, with pass angle added "
            f"({np.mean([d['delta_log_loss'] for d in angle]):+.4f}): direction is largely chosen "
            "before the outcome, but an interception shifts it somewhat."
        )
        # Measured on all passes of the tournament, so it is the same for both splits.
        leak = next(
            r["leakage_diagnostic"] for r in completion.values() if "leakage_diagnostic" in r
        )
        st.caption(
            f"Why two bounds: over the whole tournament, an opponent is within {leak['radius_m']:.0f} m of the recorded end "
            f"point for {leak['failed_share']:.1%} of failed passes and "
            f"{leak['completed_share']:.2%} of completed ones."
        )

    with st.expander("Seed spread — and why it is not the uncertainty here"):
        st.dataframe(
            chosen.pivot_table(index="model", columns="seed", values="log_loss")
            .reindex([m for m in ORDER if m in set(chosen["model"])])
            .round(5),
            width="stretch",
        )
        st.caption(
            "Near-zero, because a logistic regression on a fixed fold is a convex problem — the "
            "seeds differ only in initialisation. The bootstrap interval above is the honest "
            "uncertainty; the seed spread is not."
        )

# ============================================================== the gate that failed
st.divider()
st.subheader("What 360 could not support, and why it is reported here")

if coverage:
    align = coverage["alignment"]
    cov = coverage["coverage"]
    left, right = st.columns(2)
    left.metric(
        "Coordinate alignment", f"{align['within_1m_share']:.2f}%",
        "target ≥99% — MET", border=True,
    )
    best = max(r["matched_share"] for r in cov["by_radius"])
    right.metric(
        "Played pass inside the action space", f"{best:.1f}%",
        "target ≥70% — FAILED", delta_color="inverse", border=True,
    )

    st.markdown(
        "The pass-**choice** layer needs to know which team-mate was chosen. It cannot be known "
        "reliably: the freeze frame is captured when the ball is **released**, and the receiver "
        "moves while it travels. So the recipient sits near where the ball arrived only for "
        "short passes."
    )
    st.dataframe(
        pd.DataFrame(cov["by_pass_length"]).rename(
            columns={"bucket": "Pass length (m)", "n": "Passes",
                     "median_m": "Median distance to nearest team-mate (m)",
                     "within_5m": "Matched within 5 m (%)"}
        ),
        hide_index=True, width="stretch",
    )
    st.info(
        "**This is a limit of the action space, not of the data.** 'Pass to where a team-mate is "
        "standing' describes a short pass well and a ball played into space not at all. Filtering "
        "to passes under 20 m raises the match rate to 71.7% and would clear the pre-registered "
        "bar — but that selects on the action actually taken, so it is not reported as a pass. "
        "The completion model above never needs to identify the recipient: it asks whether a "
        "pass to *this location* survives, at the price of the end-point caveat above."
    )
else:
    st.caption("Coverage report not in the bundle — run `scripts/measure_360_coverage.py`.")

st.divider()
st.subheader("The pass-choice layer — two claims with very different standing")
st.markdown(
    "The layer above the completion model asks which team-mate should get the ball. It is "
    "reported as **exploratory**, and it is split into two claims that are not the same kind of "
    "statement:\n\n"
    "- **Imitation** — did we predict the pass a World Cup player actually made? The label is "
    "real, the baselines are explicit, and it can fail.\n"
    "- **Value** — what does each policy score under `P(complete) × xT(end) − xT(start)`? That "
    "reward is *our own model*, so this one is circular and is never presented as skill."
)

if not policy:
    st.caption(
        "No policy reports in the bundle — run "
        "`python scripts/train_pass_policy.py --split group_stage`."
    )
else:
    POLICY_ORDER = [
        "B3 uniform", "B0 nearest", "B1 most advanced", "greedy value (agent)",
        "imitation event_only", "imitation frame_only", "imitation event+360",
        "B2 played (human)",
    ]
    POLICY_LABEL = {
        "B3 uniform": "B3 · uniform over visible team-mates",
        "B0 nearest": "B0 · nearest visible team-mate",
        "B1 most advanced": "B1 · team-mate furthest up the pitch",
        "B2 played (human)": "B2 · the pass actually played — uninformative by design",
        "greedy value (agent)": "greedy value · the agent, maximising our reward",
        "imitation event_only": "imitation · event geometry only",
        "imitation frame_only": "imitation · 360 features only",
        "imitation event+360": "imitation · both",
    }
    policy_split = st.radio(
        "Split ",
        sorted({r["split"] for r in policy.values()}),
        horizontal=True,
        format_func=lambda s: (
            "group_stage — unconfounded control" if s == "group_stage"
            else "tournament_stage — headline, CONFOUNDED"
        ),
        key="policy_split",
    )
    picked = [r for r in policy.values() if r["split"] == policy_split]
    first = picked[0]

    a, b, c = st.columns(3)
    a.metric("Test decisions", f"{first['n_test_decisions']:,}", border=True)
    b.metric("Candidates per decision", f"{first['mean_candidates']:.2f}",
             "not the 10 a full frame would give", border=True)
    c.metric("Chosen action identifiable", f"{first['identifiable_share']:.1%}",
             "target ≥70% — FAILED", delta_color="inverse", border=True)

    st.markdown("**Claim 1 — imitation.** Real observed label; scored on the identifiable subset.")
    imitation = pd.DataFrame(
        [{"seed": r["seed"], **row} for r in picked for row in r["imitation"]]
    )
    table = (
        imitation.groupby("policy")[["top1_accuracy", "decision_log_loss"]]
        .mean()
        .reindex([m for m in POLICY_ORDER if m in set(imitation["policy"])])
        .round(4)
        .reset_index()
    )
    table["policy"] = table["policy"].map(POLICY_LABEL).fillna(table["policy"])
    table.columns = ["Policy", "Top-1 accuracy ↑", "Decision log loss ↓"]
    st.dataframe(table, hide_index=True, width="stretch")

    uniform = float(
        imitation[imitation["policy"] == "B3 uniform"]["top1_accuracy"].mean()
    )
    st.caption(
        f"Read every accuracy against B3, not against zero: with "
        f"{first['mean_candidates']:.2f} candidates per decision, guessing already scores "
        f"{uniform:.1%}. B2 scores 1.000 by construction — it *is* the played pass."
    )

    deltas = [r["imitation_paired"]["imitation event+360 vs B3 uniform"] for r in picked]
    mean_delta = float(np.mean([d["delta_accuracy"] for d in deltas]))
    n_sig = sum(bool(d["significant"]) for d in deltas)
    st.success(
        f"**The imitation policy beats uniform by {mean_delta:+.3f} top-1 accuracy**, "
        f"significant in {n_sig} of {len(deltas)} seeds under a paired bootstrap **resampled by "
        "match**. Human pass choice is partly predictable from the frame — which is a weaker and "
        "much better-supported statement than anything about optimal play."
    )

    st.markdown("**Claim 2 — value under our own reward.** Circular; reported, never claimed.")
    value = pd.DataFrame([{"seed": r["seed"], **row} for r in picked for row in r["value"]])
    # Every policy averaged over the same identifiable decisions; older bundles lack the column.
    has_identifiable = "dm_value_identifiable" in value.columns
    columns = {
        "dm_value_identifiable": "Value (same decisions)",
        "snips_value": "SNIPS",
        "ess_share": "ESS / n",
        "dm_value": "Superseded: DM, all decisions",
        "dr_value": "Superseded: DR, all decisions",
    }
    if not has_identifiable:
        del columns["dm_value_identifiable"]
        columns.update(dm_value="Direct method", dr_value="Doubly robust")
    value_table = (
        value.groupby("policy")[list(columns)]
        .mean()
        .reindex([m for m in POLICY_ORDER if m in set(value["policy"])])
        .round(5)
        .reset_index()
    )
    value_table["policy"] = value_table["policy"].map(POLICY_LABEL).fillna(value_table["policy"])
    value_table.columns = ["Policy", *columns.values()]
    st.dataframe(value_table, hide_index=True, width="stretch")
    if has_identifiable:
        st.caption(
            "The all-decisions columns are superseded: where the choice is unknown the played "
            "policy (B2) has only about 0.05 of probability mass, so those decisions counted as "
            "near zero for it."
        )
    else:
        st.caption(
            "This bundle predates the same-decisions column. B2 is not comparable here: "
            "decisions with an unknown choice count as near zero for it."
        )

    st.warning(
        "**The greedy agent wins this table by construction.** It selects the candidate that "
        "maximises the very quantity the column measures, so its lead is arithmetic, not "
        "football. That is why no target was ever set against B2, and why the module's headline "
        "is the completion model rather than this."
    )

    with st.expander("Why doubly-robust equals the direct method exactly"):
        st.markdown(
            "Importance sampling exists to recover the reward of actions that were **not** "
            "taken. Here the reward is `P(complete) × xT(end) − xT(start)`, computable at every "
            "candidate, so there is no unobserved outcome to recover: the doubly-robust residual "
            "`r − Q(s, a)` is identically zero and DR collapses onto the direct method on every "
            "dataset. The reports carry `residual_max_abs` so the collapse is visible in the "
            "output rather than asserted in prose.\n\n"
            "The **ESS / n** column is the one to read in the SNIPS row. Behaviour propensities "
            "are not logged — they are estimated by a model fitted here — so every "
            "importance-weighted estimate is biased, and a policy far from human behaviour "
            "burns effective sample size to reach its number."
        )

st.divider()
st.subheader("What the policy layer cannot claim, stated before it was run")

st.markdown(
    "Three constraints were pre-registered before any number was produced, so none of them is "
    "an excuse written afterwards:\n\n"
    "0. **The chosen action is identifiable for only ~53% of decisions**, against a "
    "pre-registered bar of 70%. The module is reported as data-limited rather than patched by "
    "filtering to the short passes where the match rate clears the bar — that would select on "
    "the action actually taken.\n"
    "1. **Behaviour propensities are not observed.** These are human decisions with no logged "
    "action distribution, so importance weights need an *estimated* behaviour policy — which "
    "makes IPS biased rather than unbiased. Any estimate must be self-normalised or "
    "doubly-robust and reported next to its effective sample size.\n"
    "2. **The reward would be our own model.** xThreat × a fitted completion probability. "
    "'The agent beats the human' would then mean 'the agent scores higher on our value "
    "function', which is circular as a claim about football. It was pre-registered as "
    "uninformative so it could not be presented as a result later.\n\n"
    "The completion model is what carries the module, because it is the part with a real label."
)
st.markdown(
    "**A further limit of the reward.** The completion model is trained on real pass end points, "
    "including where passes were intercepted, but applied to candidate team-mates' positions, "
    "which are never interception points: its probabilities there are extrapolated."
)
