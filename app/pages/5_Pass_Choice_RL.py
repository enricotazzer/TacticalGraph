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
            f"**event+360 beats event_only by {mean_delta:+.4f} log loss**, significant in "
            f"{n_sig} of {len(deltas)} seeds under a paired bootstrap **resampled by match**. "
            "Passes inside one game share a team, an opponent and a game state, so resampling "
            "them independently would treat correlated rows as independent observations and "
            "report an interval several times too tight."
        )
        st.markdown(
            "Note `frame_only` — the 360 features with **no event geometry at all** — also beats "
            "`event_only`. Where the opponents were standing carries more about whether a pass "
            "survives than the length and direction of the pass itself."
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
        "The completion model above sidesteps this entirely: it asks whether a pass to *this "
        "location* survives, and never needs to identify the recipient."
    )
else:
    st.caption("Coverage report not in the bundle — run `scripts/measure_360_coverage.py`.")

st.divider()
st.subheader("The pass-choice layer, and what it can honestly claim")
st.markdown(
    "The candidate table (`module5_pass_candidates.parquet`, ~164k options over ~47k decisions) "
    "is built and shipped, and a policy over it would be a one-step offline contextual bandit. "
    "Two things bound what it could report, both stated before anything was run:\n\n"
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
