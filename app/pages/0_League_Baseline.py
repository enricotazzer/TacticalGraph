"""Module 0 — what the open corpus can say about modern football, and what it cannot."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from _shared import glossary, page_header, reports, sidebar_provenance, status_banner

st.set_page_config(page_title="M0 · League Baseline", page_icon="🌍", layout="wide")

page_header(
    "🌍 Module 0 — League-wide baseline",
    "The population every later module compares a single team against. Built only from "
    "competition-seasons audited as complete, because most of the open corpus is not.",
)
sidebar_provenance()
status_banner(0)
glossary("confidence interval", "xT")

baseline = reports().get("module0_league_baseline", {})
coverage = reports().get("coverage_audit", {})
drift = reports().get("annotation_drift", {})

if not baseline:
    st.error(
        "No Module 0 report in the bundle. Run `python scripts/audit_coverage.py`, then "
        "`python scripts/build_league_baseline.py`."
    )
    st.stop()

# ---------------------------------------------------------------------------------------
# What the corpus actually contains. This comes first on purpose: it is the finding that
# decided what the rest of the page is allowed to claim.
# ---------------------------------------------------------------------------------------
st.subheader("The corpus, audited before use")

if coverage:
    totals = coverage.get("totals", {})
    by_verdict = totals.get("by_verdict", {})
    left, middle, right = st.columns(3)
    left.metric("Competition-seasons released", coverage.get("n_competition_seasons", 0))
    middle.metric("Complete", by_verdict.get("complete", 0))
    right.metric("Samples, excluded", by_verdict.get("sample", 0))

    st.markdown(
        f"""
StatsBomb publishes **{coverage.get('n_competition_seasons', 0)} competition-seasons**, but most
of the league entries are non-random subsets: 1. Bundesliga 2023/24 is 34 matches of 306, and all
fifteen Champions League releases are a single final. Only
**{by_verdict.get('complete', 0)} are complete** ({totals.get('matches_complete_only', 0):,}
matches of {totals.get('matches_all', 0):,} released). Pooling a 34-match sample with a 380-match
season would report the provider's release schedule as a finding about football.

**The consequence decides this whole module: there is exactly one complete men's league season.**
Four leagues share 2015/16, and nothing else in the men's game is whole. A season-over-season
trend in men's league football is not computable from this corpus, so none is shown.
"""
    )

st.info(
    "**The only genuine season panel here is the women's game.** The FA WSL has four complete "
    "seasons (2018/19 to 2023/24). That is the single longitudinal league dataset in the open "
    "corpus, and it is why the trend section below is women's football rather than men's."
)

summary = pd.DataFrame(baseline.get("summary", []))
if summary.empty:
    st.warning("The report contains no summary rows.")
    st.stop()

metrics = baseline.get("metrics", [])
uncertainty = baseline.get("uncertainty", {})


def _axis_table(members: list[str], metric: str) -> pd.DataFrame:
    rows = summary[(summary["corpus"].isin(members)) & (summary["metric"] == metric)]
    out = rows[["competition", "season", "mean", "ci_low", "ci_high", "n_team_matches"]].copy()
    return out.sort_values("mean").rename(
        columns={
            "competition": "Competition",
            "season": "Season",
            "mean": metric,
            "ci_low": "CI low",
            "ci_high": "CI high",
            "n_team_matches": "team-matches",
        }
    )


# ---------------------------------------------------------------------------------------
# Axis 1: four leagues, one season.
# ---------------------------------------------------------------------------------------
st.subheader("Four men's leagues, one season (2015/16)")
cross = baseline.get("axes", {}).get("cross_league_2015_16", {})
members = cross.get("members", [])

if not members:
    st.warning("No cross-league corpora were measured.")
else:
    st.caption(
        f"{len(members)} leagues, all 2015/16 and all StatsBomb, so a difference between them is "
        "not a difference in era or annotation. Every figure carries a 95% interval resampled by "
        f"**match** ({uncertainty.get('n_boot', 0)} draws) — the two rows of a game share an "
        "opponent and a game state, so resampling rows would narrow every interval."
    )
    metric = st.selectbox("Metric", metrics, index=metrics.index("ppda") if "ppda" in metrics else 0)
    st.dataframe(_axis_table(members, metric).round(3), width="stretch", hide_index=True)

    pairs = [p for p in cross.get("pairwise", []) if p["metric"] == metric]
    separable = [p for p in pairs if p["separable"]]
    st.markdown(
        f"**{len(separable)} of {len(pairs)}** league pairs are separable on `{metric}` — their "
        "intervals do not overlap. The rest are reported as indistinguishable rather than ranked; "
        "a table sorted by mean invites reading an order into differences the data does not support."
    )

# ---------------------------------------------------------------------------------------
# Axis 2: the women's panel, gated on annotation drift.
# ---------------------------------------------------------------------------------------
st.subheader("The women's season panel (FA WSL, 2018/19 → 2023/24)")
trend = baseline.get("axes", {}).get("womens_league_trend", {})
trend_members = trend.get("members", [])

if drift:
    flagged = drift.get("flagged_types", [])
    if flagged:
        st.warning(
            f"**Annotation-drift gate: {len(flagged)} action types are not comparable across "
            f"these seasons** — {', '.join(flagged)}. Their per-match rate moves by more than the "
            "band this project applies to two different providers. The gate cannot separate a "
            "spec change from a tactical one, so any metric depending on these types is reported "
            "as uninterpretable across seasons rather than drawn as a trend."
        )
    else:
        st.success(
            "**Annotation-drift gate: passed.** No action type's per-match rate moves across "
            "these four seasons by more than the band applied to two different providers."
        )
else:
    st.warning(
        "The annotation-drift gate has not been run. Until it is, nothing on this axis should be "
        "read as a trend: a change across six seasons of one provider may be the provider."
    )

if trend_members:
    trend_metric = st.selectbox(
        "Metric ", metrics, index=metrics.index("ppda") if "ppda" in metrics else 0,
        key="trend_metric",
    )
    st.dataframe(_axis_table(trend_members, trend_metric).round(3), width="stretch", hide_index=True)
    st.caption(
        "WSL 2019/20 is 87 matches rather than 132 because COVID curtailed the season. The record "
        "is complete as played; the season is not comparable in length or competitive context, "
        "and every metric here is a per-match rate for that reason."
    )
else:
    st.warning("No women's league corpora were measured.")

# ---------------------------------------------------------------------------------------
# Axis 3: tournaments, as pairs.
# ---------------------------------------------------------------------------------------
st.subheader("Tournaments, before and after")
pairs = [p for p in baseline.get("tournament_pairs", []) if p.get("present")]
if pairs:
    rows = []
    for pair in pairs:
        n_sep = sum(bool(v) for v in pair.get("separable", {}).values())
        rows.append({
            "Before": pair["before"],
            "After": pair["after"],
            "Metrics separable": f"{n_sep} of {len(pair.get('separable', {}))}",
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption(
        "Two time points is a comparison, not a trend. These are reported as before/after pairs "
        "for that reason, and no line is drawn through them."
    )
else:
    st.info("No tournament pair had both halves measured.")

with st.expander("What is measured, and what is deliberately not"):
    st.markdown(
        """
Every metric here is a **direct count or distance** — no xG, no xThreat, no model output.
StatsBomb's xG sits in this project's enrichment quarantine and has no Wyscout counterpart, and a
fitted xThreat surface would have to be fitted on *some* competition, which would make every
cross-competition comparison partly a statement about the fitting corpus. Shot distance and box
share answer the same question without that circularity.

Two definitions of "set piece" coexist on purpose. `possession.SET_PIECE_TYPES` cuts possession
chains and therefore includes throw-ins and goal kicks, because every dead ball ends the previous
possession. `set_piece_shot_share` counts only **attacking** dead balls — corners, free kicks,
penalties. Using the first definition for the second question put this metric at 64% of shots
when the honest figure is a third: throw-ins alone start 20.3% of shot-ending chains.

`PROVIDER_COMPARABLE_TYPES`, the 14-type intersection that exists because Serie A spans two
providers, does **not** apply here. Module 0 is single-provider throughout, so the full StatsBomb
vocabulary is used — but only within a comparison the drift gate has cleared.
"""
    )

with st.expander("Per-corpus measurements (all metrics)"):
    wide = summary.pivot_table(index=["competition", "season"], columns="metric", values="mean")
    st.dataframe(wide.round(3), width="stretch")
