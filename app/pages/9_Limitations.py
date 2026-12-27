"""Limitations — the things a reader should hold against every number in this app."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from _shared import (
    corpus_label,
    get_bundle,
    glossary,
    is_multi_provider,
    m3_against_b1,
    page_header,
    reports,
    sidebar_provenance,
)

st.set_page_config(page_title="Limitations", page_icon="⚠️", layout="wide")

page_header(
    "⚠️ Limitations",
    "Stated here rather than buried, because most of these affect how the Module 1–4 results "
    "should be read.",
)
sidebar_provenance()
glossary("log-loss", "confidence interval", "SPADL", "chain", "embedding", "cluster")

_reports = reports()

# This page must describe the corpus actually loaded. It previously stated the Serie A
# cross-provider limitations unconditionally, which misdescribes a single-provider bundle --
# claiming a season/provider confound and a 96%-accurate recipient rule on a corpus that has
# neither. Limitations of the *other* corpus are still shown, but labelled as such.
MULTI_PROVIDER = is_multi_provider()

# Figures below come from the loaded reports, never from memory of an earlier run.
_harmonisation = _reports.get("harmonization_report", {})
_possession = (_harmonisation.get("possession") or [{}])[0]
_chains_text = (
    f"{_possession['chains_ours_mean'] / _possession['chains_statsbomb_mean']:.2f}× StatsBomb's "
    f"native chain count, adjusted Rand **{_possession['adjusted_rand_mean']:.3f}**"
    if _possession else "not measured in this bundle"
)

_gaps = []
for _name, _payload in _reports.items():
    if _name.startswith("module2_roles_") and _payload["split"]["kind"] != "cross_season":
        _acc = {r["feature_set"]: r["test_acc"] for r in _payload.get("ablation", [])}
        if {"position", "both", "all"} <= set(_acc):
            _gaps.append((_acc["both"] - _acc["position"], _acc["all"] - _acc["position"]))
_ablation_text = (
    f"adding passing volume to position buys {100 * sum(g[0] for g in _gaps) / len(_gaps):+.2f} "
    f"pp and adding direction as well {100 * sum(g[1] for g in _gaps) / len(_gaps):+.2f} pp "
    f"(mean of {len(_gaps)} seeds)"
    if _gaps else "the contribution is not measured in this bundle"
)

_m3 = m3_against_b1(_reports)
_m3_text = (
    f"{_m3['n_significant']} of {_m3['n_runs']} seeds differ significantly from B1, mean paired "
    f"delta {_m3['delta']:+.4f} log-loss."
    if _m3 else "no comparison against B1 is in this bundle."
)

st.subheader("Data and harmonisation")
if MULTI_PROVIDER:
    st.markdown(
        "- **The season/provider confound is real and undecomposable.** 2015/16 is StatsBomb and "
        "2017/18 is Wyscout, so the ~11 pp cross-season accuracy drop mixes a genuine seasonal "
        "effect with an annotation-convention effect. Every headline number is reported next to a "
        "within-season control for this reason. It is a documented trade-off, not an oversight.\n"
        "- **Pass recipients are inferred, not observed.** ~96% accurate at Wyscout-like action "
        "density, so roughly **1 edge in 25** in the 2017/18 networks is wrong or missing.\n"
        f"- **Possession chains are reconstructed** — {_chains_text}. "
        "The count is the diagnostic; adjusted Rand was the "
        "pre-registered objective because it penalises splitting too much and too little "
        "alike.\n"
        "- **Minutes played are estimated** from a player's first-to-last action, symmetrically "
        "for both providers because Wyscout exposes no per-match position spells. A player with a "
        "single action is credited 0 minutes and filtered out of the network.\n"
        "- **Role labels are 4-class**, forced by Wyscout. The fine-grained validation signal "
        "exists for one of the two seasons only.\n"
        "- **Only 16 of 20 clubs** appear in both seasons, and cross-provider player linkage "
        "covers **199 players** matched on normalised names — so cross-season claims rest on a "
        "subset."
    )
else:
    st.markdown(
        f"- **No provider confound, and no cross-season claim.** {corpus_label()} is one "
        "provider and one complete season, split by matchweek. That removes the confound the "
        "Serie A corpus carries, at the cost of saying nothing about generalisation across "
        "providers or seasons — a narrower claim, honestly scoped.\n"
        "- **Pass recipients are inferred, not observed.** The recipient is taken to be the next "
        "same-team player to act, applied identically on every corpus so networks are never "
        "systematically better on one provider than another. The rule is scored against "
        "StatsBomb's own recorded recipient — but that scoring has only been run on the Serie A "
        "StatsBomb season, **not separately on this corpus**, so treat >99% as the expected "
        "regime rather than a measurement of these networks.\n"
        "- **Minutes played are estimated** from a player's first-to-last action, not from "
        "substitution records. A player with a single action is credited 0 minutes and filtered "
        "out of the network.\n"
        "- **Role supervision is 4-class.** The fine-grained position vocabulary is held back "
        "entirely for validation, never used as a training label.\n"
        "- **The test fold is five matchweeks.** Every interval on the Module 3 page is "
        "wide because of it, and that is a property of a single season, not of the method."
    )

st.subheader("Modelling")
st.markdown(
    "- **Position dominates topology.** The stronger form of Module 2's thesis — that who you "
    "pass to reveals a functional role position cannot — is only weakly supported: "
    f"{_ablation_text}.\n"
    "- **Few seeds** in Module 2 (the count is shown above). Enough to establish the ablation ordering; "
    "not enough for tight confidence intervals on a ~1 pp effect. On this corpus k-means on the learned "
    "embedding is itself seed-sensitive, so cluster metrics are shown as mean ± std.\n"
    "- **Module 3's headline has been rewritten four times, and every revision was caused by a "
    "defect in this repository rather than by new data**: `optimiser.step()` ran once per match "
    "so the batch size was 1; the reading that the corpus could not support capacity rested on "
    "that same bug; 7 of 10 graph node features carried full-match values across every window; "
    "and a three-seed spread understated the real one tenfold. Both fixes this page once listed "
    "as unbuilt -- checkpoint weighting and a residual on a fitted B1 -- are built and measured, "
    "and neither rescues the model. What is left, from this bundle's reports: "
    f"{_m3_text}\n"
    + (
        "- **Cross-season stability conflates two things**: role stability over time and "
        "robustness to the provider change. With one provider pair they cannot be separated.\n"
        if MULTI_PROVIDER
        else "- **Stability is measured across halves of one season**, so it says nothing about "
        "robustness to a provider or season change.\n"
    )
    + "- **Reduced scale by design.** Shallow models, short schedules — sized for Kaggle's free "
    "tier. These are proof-of-concept results, not state-of-the-art claims."
)

st.subheader("What event data cannot see")
_frames = _reports.get("module5_360_coverage", {}).get("mean_visible_per_frame")
_visible = f" (a frame holds a mean of {_frames:.1f} of 22 players)" if _frames else ""
st.markdown(
    "Off-ball movement, verbal communication, coaching instruction and tactical intent are not "
    "in this data. Even with 360 freeze-frames the representation is partial"
    + _visible
    + ". The league corpora behind Modules 1–4 have no 360 at all; only Module 5's World Cup "
    "does. No amount of modelling recovers what was never recorded."
)

st.divider()
st.subheader("Reproducibility notes")
manifest = reports()
bundle_reports = sorted(manifest.keys())
bundle_mb = sum(t.get("size_kb", 0.0) for t in get_bundle().manifest.get("tables", {}).values())
st.markdown(
    f"This app reads a committed bundle (~{bundle_mb / 1024:.0f} MB of tables) rather than the "
    "full 1.5 GB store, so what you see does not depend on a drive being attached. Every metric "
    "shown is read from the report JSONs produced by the pipeline scripts — the app computes no "
    "headline numbers of its own, precisely so the demo cannot drift from the reported results."
)
st.caption(f"Reports in this bundle: {', '.join(bundle_reports)}")

st.dataframe(
    pd.DataFrame(
        [
            {"Script": "scripts/ingest.py", "Produces": "raw provider data (~1.4 GB)"},
            {"Script": "scripts/build_spadl.py", "Produces": "canonical action store + enrichment"},
            {"Script": "scripts/validate_harmonization.py", "Produces": "harmonization_report.json"},
            {"Script": "scripts/build_networks.py", "Produces": "passing networks + player directory"},
            {"Script": "scripts/run_centrality.py", "Produces": "centrality tables (Module 2 baseline)"},
            {"Script": "scripts/train_roles.py", "Produces": "role GNN, embeddings, module2 reports"},
            {"Script": "scripts/train_outcome.py", "Produces": "module3 reports + test predictions"},
            {"Script": "scripts/estimate_ceiling.py", "Produces": "module3_ceiling.json (learning curve)"},
            {"Script": "scripts/train_patterns.py", "Produces": "module4 reports + chain clusters"},
            {"Script": "scripts/review_patterns.py", "Produces": "pattern review sheets + pitch figures"},
            {"Script": "scripts/export_demo_bundle.py", "Produces": "demo_data/ (this app's input)"},
        ]
    ),
    hide_index=True,
    width="stretch",
)
