"""Module 6 — the decision inspector: one pass, the whole frame, and what the model saw.

The coach-facing view of Module 5. Every other page in this app reports a metric; this one shows
a single decision the way it existed on the pitch — where all twenty-two players were, which
team-mates were reachable, what the model thought of each, and what the player actually did.

**It deliberately does not tell you which pass was better.** That framing is available and it is
wrong here: the value function is this project's own model, so ranking options by it and calling
the top one correct is circular. The honest object is *what the model saw and predicted*, next to
*what happened*, with the disagreements left visible.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from mplsoccer import Pitch

from _shared import (
    decision_inspector,
    page_header,
    player_names,
    reports,
    sidebar_provenance,
    status_banner,
)
from tacticalgraph.viz.pitch import PITCH_KWARGS

st.set_page_config(page_title="M6 · Decision Inspector", page_icon="🔍", layout="wide")

page_header(
    "🔍 Module 6 — Decision Inspector",
    "One pass, rendered from the freeze frame that produced it: every visible player, every "
    "candidate, and the model's probability on each.",
)
sidebar_provenance()
status_banner(6)

DATA = decision_inspector()

if DATA is None:
    st.error(
        "No decision sample in this bundle. It is not in the public repository, because "
        "StatsBomb's data may not be redistributed. It is produced locally by "
        "`python scripts/build_pass_options.py --corpus world_cup_2022` (the freeze frames) and "
        "`python scripts/train_pass_policy.py --split group_stage --seed 0` (the scores), then "
        "picked up by `python scripts/export_demo_bundle.py`."
    )
    st.stop()

FRAMES, SCORED = DATA
SPLIT = str(FRAMES["sample_split"].iloc[0])

st.warning(
    "**These decisions come from the FIFA World Cup 2022, not from the corpus the rest of the "
    f"app shows.** They are drawn from the `{SPLIT}` **test** fold — matches the policy never "
    "trained on — because a model shown its own training data is a memory test, not a "
    "demonstration."
)

# --------------------------------------------------------------------------- pick a decision
POLICY_COLUMNS = [c for c in SCORED.columns if c.startswith("p_")]
MODEL = "p_imitation event+360"

# StatsBomb player ids are global, so the bundle's own players table can name a passer who also
# appears in it. A frame sample that carries `player_name` covers everyone.
try:
    BUNDLE_NAMES = {
        player_id: name
        for (provider, player_id), name in player_names().items()
        if provider == "statsbomb"
    }
except Exception:  # noqa: BLE001 - names are decoration, the page works without them
    BUNDLE_NAMES = {}


def passer_name(row) -> str:
    name = getattr(row, "player_name", None)
    if isinstance(name, str) and name:
        return name
    if pd.isna(row.player_id):
        return "unknown passer"
    return BUNDLE_NAMES.get(int(row.player_id), f"player {int(row.player_id)}")


index = (
    FRAMES[[c for c in (
        "game_id", "original_event_id", "fixture", "team_name", "period_id", "time_seconds",
        "player_id", "player_name") if c in FRAMES.columns]]
    .drop_duplicates("original_event_id")
    .sort_values(["fixture", "period_id", "time_seconds"])
    .reset_index(drop=True)
)
index["clock"] = [
    f"{int(t // 60):02d}:{int(t % 60):02d}" for t in index["time_seconds"]
]
index["label"] = [
    f"{r.fixture} · {passer_name(r)} ({r.team_name}) · H{r.period_id} {r.clock}"
    for r in index.itertuples(index=False)
]

left, right = st.columns([3, 2])
with left:
    choice = st.selectbox(
        f"Decision ({len(index)} sampled from the {SPLIT} test fold)",
        index["original_event_id"],
        format_func=lambda e: index.loc[index["original_event_id"] == e, "label"].iloc[0],
    )
with right:
    show_names = st.checkbox("Label candidates with their probability", value=True)

frame = FRAMES[FRAMES["original_event_id"] == choice]
candidates = SCORED[SCORED["original_event_id"] == choice].sort_values(MODEL, ascending=False)
meta = frame.iloc[0]

PASSER = passer_name(next(frame.head(1).itertuples(index=False)))
st.markdown(f"**Passer:** {PASSER} · **Team:** {meta['team_name']}")

# --------------------------------------------------------------------------- the picture
mates = frame[frame["teammate"] & ~frame["actor"]]
opponents = frame[~frame["teammate"]]
actor = frame[frame["actor"]]

pitch = Pitch(**PITCH_KWARGS)
fig, ax = pitch.draw(figsize=(11, 7.2))

pitch.scatter(opponents["x"], opponents["y"], ax=ax, s=170, c="#d1495b", edgecolors="white",
              linewidth=1.2, zorder=3, label=f"opponent ({len(opponents)} visible)")
pitch.scatter(mates["x"], mates["y"], ax=ax, s=170, c="#3d5a80", edgecolors="white",
              linewidth=1.2, zorder=3, label=f"team-mate ({len(mates)} visible)")
if len(actor):
    pitch.scatter(actor["x"], actor["y"], ax=ax, s=420, c="#f0a202", marker="*",
                  edgecolors="black", linewidth=1.0, zorder=6, label=f"passer: {PASSER}")

# Candidates, sized by the model's probability. Colour is not doubled up on the same variable:
# the ring marks the model's pick, size carries the distribution.
best = candidates.iloc[0] if len(candidates) else None
for end_x, end_y, probability in zip(
    candidates["end_x"], candidates["end_y"], candidates[MODEL]
):
    area = 120 + 1400 * probability
    pitch.scatter([end_x], [end_y], ax=ax, s=area, facecolors="none",
                  edgecolors="#3d5a80", linewidth=1.6, zorder=4)
    if show_names:
        # Offset scaled to the ring, not fixed: matplotlib's `s` is an *area* in points squared,
        # so the confident candidates draw the biggest circles and a constant offset puts their
        # label inside the ring -- exactly the ones a reader most wants to read.
        ax.annotate(f"{probability:.0%}", (end_x, end_y), xytext=(0, area**0.5 / 2 + 5),
                    textcoords="offset points", ha="center", fontsize=8.5, color="#1d3557",
                    zorder=7)

if best is not None:
    pitch.scatter([best.end_x], [best.end_y], ax=ax, s=520, facecolors="none",
                  edgecolors="#2a9d8f", linewidth=2.6, zorder=5, label="model's most likely")

pitch.arrows(meta["pass_start_x"], meta["pass_start_y"], meta["pass_end_x"], meta["pass_end_y"],
             ax=ax, width=2.4, headwidth=5, headlength=5, color="#1d1d1d", zorder=8,
             label="pass actually played")
# Below the pitch, not on it: decisions in a defensive third put players exactly where an
# "upper left" legend sits, and a legend covering the frame defeats the point of the page.
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), ncols=4, fontsize=9,
          frameon=False)
ax.set_title(
    f"{meta['fixture']} · {meta['team_name']} in possession · attacking left → right",
    fontsize=11,
)
st.pyplot(fig, use_container_width=True)
plt.close(fig)

st.caption(
    "360 is **partial and anonymous**: it carries no player identity, and a mean of 15.2 of 22 "
    "players per frame. Anyone not in the frame is not on this picture — which is a property of "
    "the data, not of the moment."
)

# --------------------------------------------------------------------------- the numbers
a, b, c, d = st.columns(4)
a.metric("Candidates", len(candidates), border=True)
b.metric("Visible players", f"{len(frame)} of 22", border=True)
identifiable = bool(candidates["chosen_known"].max()) if len(candidates) else False
c.metric("Played pass identifiable", "yes" if identifiable else "no",
         "receiver moves in flight" if not identifiable else None,
         delta_color="off", border=True)
matched = (
    bool(candidates.iloc[0]["chosen"]) if identifiable and len(candidates) else None
)
d.metric("Model's pick = played pass", "—" if matched is None else ("yes" if matched else "no"),
         border=True)

st.markdown("**Every candidate, as the model scored it**")
display = candidates[["candidate_index", "end_x", "end_y", "completion", "reward", "chosen"]].copy()
display["model probability"] = candidates[MODEL].to_numpy()
display["greedy value picks"] = candidates["p_greedy value (agent)"].to_numpy()
display = display.rename(columns={
    "candidate_index": "#", "end_x": "x", "end_y": "y",
    "completion": "P(complete)", "reward": "reward P(complete)·xT(end) − xT(start)",
    "chosen": "played",
})
display["played"] = display["played"].map({1: "◀ this one", 0: ""})
st.dataframe(display.round(4), hide_index=True, width="stretch")

if not identifiable:
    st.info(
        "**The played pass could not be matched to any candidate here**, so no option is marked. "
        "The freeze frame is captured when the ball is *released* and the receiver moves while it "
        "travels, so a ball into space lands nowhere near where anyone was standing. This happens "
        "on about **46%** of decisions and is the bound the whole policy layer carries."
    )

# --------------------------------------------------------------------------- across the sample
st.divider()
st.subheader("Across all sampled decisions")

known = SCORED[SCORED["chosen_known"] == 1]
by_decision = known.groupby("original_event_id")
summary = []
for column in POLICY_COLUMNS:
    hits, total = 0.0, 0
    for _, group in by_decision:
        top = group[column].to_numpy()
        winners = top == top.max()
        hits += float((winners & (group["chosen"].to_numpy() == 1)).sum()) / float(winners.sum())
        total += 1
    summary.append({"policy": column[2:], "top-1 accuracy": hits / max(total, 1)})
table = pd.DataFrame(summary).sort_values("top-1 accuracy", ascending=False).round(4)
st.dataframe(table, hide_index=True, width="stretch")

st.caption(
    f"Computed over the {by_decision.ngroups} sampled decisions whose played pass is "
    f"identifiable, out of {SCORED['original_event_id'].nunique()} shown here. This is a small "
    "slice for browsing — the module's actual numbers come from the full test fold and live on "
    "the Module 5 page. Ties share credit, so `B3 uniform` scores 1/k rather than 1."
)

# Read from the policy reports of the same split, so the figures move with a retrain.
ACCURACY: dict[str, list[float]] = {}
for name, report in reports().items():
    if name.startswith("module5_policy_") and report.get("split") == SPLIT:
        for row in report["imitation"]:
            ACCURACY.setdefault(row["policy"], []).append(row["top1_accuracy"])
NUMBERS = ""
if "greedy value (agent)" in ACCURACY and "B3 uniform" in ACCURACY:
    greedy = sum(ACCURACY["greedy value (agent)"]) / len(ACCURACY["greedy value (agent)"])
    uniform = sum(ACCURACY["B3 uniform"]) / len(ACCURACY["B3 uniform"])
    NUMBERS = (
        f"On the full test fold that greedy policy predicts human choice at **{greedy:.3f}** "
        f"against **{uniform:.3f}** for guessing. "
    )

st.info(
    "**Why there is no 'the agent would have done better' verdict here.** The reward is "
    "`P(complete) × xT(end) − xT(start)`, and both halves are models this project fitted. A "
    "policy that maximises it necessarily tops any table scored by it, which is arithmetic "
    "rather than football — so the greedy column is shown as *a* view, never as the right "
    f"answer. {NUMBERS}It is a description of our reward, not of how these players decide. "
    "The disagreements above are worth looking at; the ranking is not a verdict."
)

st.divider()
st.subheader("What this page still cannot do")
st.markdown(
    "- **No video deep links.** The original Module 6 specification called for a timestamp link "
    "into match footage. StatsBomb open data ships no video and no broadcast timecode, so the "
    "link has nowhere to point. It is dropped rather than faked with a stadium-clock guess.\n"
    "- **Only the passer can be named.** The name comes from the event, not the frame: other 360 "
    "objects carry `teammate`/`actor`/`keeper` flags and nothing else, so team-mates and "
    "opponents stay anonymous.\n"
    "- **P(complete) is extrapolated for candidates.** The completion model is trained on real "
    "pass end points, including where passes were intercepted, and applied to team-mates' "
    "positions, which are never interception points.\n"
    "- **One corpus.** These decisions are World Cup 2022; the other pages are whichever league "
    "corpus was exported. The sidebar names both so they cannot be confused."
)
