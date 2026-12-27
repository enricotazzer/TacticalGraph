# Roadmap — what remains

> **Version 1 is closed.** Current results are in [RESULTS_V1.md](RESULTS_V1.md) and future work is in
> [ROADMAP_V2.md](ROADMAP_V2.md). This file is kept as the record of version 1. It predates the final
> review, so its figures for prediction, patterns, the playbook and passes are superseded.

All six modules are implemented and reported in the [README](../README.md), plus **Module 0**, the
league-wide baseline — 23 audited competition-seasons, 3,220 matches, written up in
[MODULE0_LEAGUE_BASELINE.md](MODULE0_LEAGUE_BASELINE.md). Module 0 is what a later team-level
claim is measured against, and its main result is a constraint: only 22 of StatsBomb's 80
competition-seasons are complete, exactly one complete men's league season exists, and the one
genuine season panel (the FA WSL) fails the annotation-drift gate on every metric.
What follows is what is left — open questions and measured limitations, recorded so the
constraints already established are not re-litigated later. Data availability is documented
separately in [DATA_SOURCES.md](DATA_SOURCES.md) — read that before proposing a corpus change.

## Corpus strategy (settled)

- **`premier_league`** (380 matches, StatsBomb, matchweek split) is the primary corpus for
  Modules 1–4. One provider, one complete season, so no provider confound.
- **`serie_a`** (760 matches, StatsBomb + Wyscout) is retained as a cross-*provider*
  generalisation study, which is the only question it can answer cleanly.
- **`world_cup_2022`** (64 matches, StatsBomb, all with 360) hosts **Module 5 and nothing else**.
  64 matches is far too few for Module 3, whose unit is a match; Module 5's unit is a pass, of
  which there are ~57k. The cost is honest: it is a tournament, not a league, so nothing
  transfers back to the league analysis in either direction.
- **Tracking is out of scope.** No open tracking exists at league-season scale. If it is ever
  added, PFF FC's World Cup 2022 release (64 matches, 30 fps, identified players) is the
  candidate, because it overlaps StatsBomb's WC 2022 events and 360 exactly.

## Phases 4-5 — Modules 3 and 4: IMPLEMENTED

Result prediction and tactical pattern discovery are built on both corpora; see the README.
Findings worth carrying forward:

- **Module 3's negative result was four bugs, not a finding.** Each fix changed the conclusion; the current one is at the end of this entry.

  The published claim was "the GNN+Transformer is significantly worse than B0 in all 9 runs
  because 300 independent training matches cannot support a sequence model". Both halves were
  wrong, and they were falsified in this order:

  **(a) Data scarcity was not the cause.** `scripts/estimate_ceiling.py` measured the learning
  curve on the pooled 1,140-match corpus: B0 **plateaus** by ~280 training matches (doubling to
  560 moves it −0.002 to −0.004, inside subsample noise) and the total headroom below B0 is only
  **~0.037** log-loss. The deficit was +0.15 to +0.24 — four to six times that. No amount of
  extra data could have closed it.

  **(b) `optimiser.step()` was inside the per-match loop**, so batch size was literally 1:
  ~260-300 updates per epoch, each from one match's 16 heavily-correlated checkpoints. Best
  validation epoch was 0 or 1 in 6 of 8 runs. Batching 16 matches per step, and encoding all
  window graphs in one PyG pass, moved "significantly worse than B0" from **9 of 9 runs to 1 of
  9** — and on Serie A cross-season the point estimate is now *better* than B0 (Δ −0.0168, CI
  spanning zero). Wall time fell 663 s → 145 s for the same 6-config sweep. A controlled arm with
  an identical config budget confirms the gain is the batching, not a wider search.

  A third claim also had to be withdrawn: the sweep's consistent preference for the *smallest*
  capacity was reported as evidence the corpus could not support a larger model. With batching
  capacity becomes roughly **neutral** — the spread between the best 5k, 13k and 77k config falls
  from 0.25–0.28 to a mean of 0.038 log-loss, and across 9 canonical runs the winner is 13k four
  times, 5k three times, 77k twice. The 77k model went from consistently *worst* to competitive,
  so the old preference was measuring gradient noise, not the corpus.

  **A fourth bug found after those fixes changed the answer again: the graph node features leaked
  the future.** `engineer_node_features` aggregated edges without `window_index` while Module 3
  called it on the windowed tables, so **7 of 10 node features were full-match values repeated
  across all 16 windows**. Fixing it moved the graph model from "worse than B1 everywhere" to
  **indistinguishable from B1 on both unconfounded splits** (0/3 significant each at the time;
  0/10 significant on the Premier League once re-measured). The claim that it also became *the
  best model on the primary corpus* is **withdrawn**: 0.7795 was three seeds, ten give 0.7989
  against B1's 0.7913, and the point estimate flips from −0.0119 to +0.0076. Seed spread fell
  **2.9×** on the Premier League (±0.068 → ±0.024); the "31–45×" once claimed here compared one
  3-seed spread against another, and three seeds estimate a standard deviation badly.

  The effect was the *opposite* of the prediction: leakage is meant to flatter a model. These six
  features were constant along the sequence, so a Transformer got no signal from them — only spent
  capacity and a fold-specific offset that did not transfer. Note the existing causality test could
  never have caught it: it perturbs graphs already handed to the model, so it is blind to feature
  construction. `tests/test_outcome_gnn.py` now carries a truncation test that provably fails on
  the old behaviour.

  **The two fixes below were built before that discovery. Neither rescued the model on its own.**

  1. **Residual on a fitted B1 — built, and it is the decisive experiment.** B1 is fitted (reusing
     `fit_ladder`'s existing per-fold predictions, so it is provably the same B1 the report
     compares against), frozen, and its clipped log-probabilities added to the output with a
     zero-initialised head. The model therefore *is* B1 at step 0 and learns only a correction.
     It is the right experimental design and it is what makes Δ vs B1 interpretable, but on its own
     (with the node features still leaking) it produced Δ vs B1 = +0.0278 / +0.0056 / +0.1795 and
     the wrong conclusion. Post-leak-fix the same design gives **−0.0119 / +0.0264 / −0.0042**.
     Keep the design; the numbers above it in this section are the ones to quote.

     A third fix fell out of building it: early stopping only ever scored the model *after* each
     epoch, so the initial state — the one equal to B1 — could never win, and "B1 is the floor" was
     unenforceable. The trainer now scores the untrained model and reports `best_epoch = -1` when
     nothing beats it (3 of 72 configurations).
  2. **Checkpoint weighting — built, measured, and not justified.** Three schemes (`uniform`,
     `linear`, `b0_signal` = inverse of B0's per-checkpoint train log-loss), each selected on
     validation with all reported metrics left unweighted. The control `uniform` won 5 of 9
     selections, margins were 0.004–0.038 (noise), and the two runs where `b0_signal` won selection
     produced the *worst* two test scores of the nine. Kept as a validation-selected option;
     **not** an improvement.
  3. **Seed variance is no longer the problem it was.** ±0.0022 on PL and ±0.0033 on within-season
     after the leak fix, down from ±0.068 and ±0.147; best-epoch is consistent (3–6 on PL). The
     earlier instability was the leak, not the optimiser. The model still overfits after its
     validation minimum.
  4. **A protocol problem worth recording.** The validation and test folds do not rank the
     baselines the same way. On PL, B1 scores 0.8763 on validation (behind B0's 0.8249) and 0.7913
     on test (ahead of B0). Config selection on this module is therefore selecting against a fold
     that misranks the thing being measured — worth remembering before reading much into any single
     sweep winner.

  **Process note, and it is the most transferable thing in this file.** Module 3's headline
  conclusion has now been rewritten four times. Every single revision was caused by a defect in
  this repository, and not one by new data:

  | claim | falsified by |
  |---|---|
  | "significantly worse than B0 in 9/9; 300 labels are too few" | `optimiser.step()` inside the per-match loop |
  | "the corpus cannot support capacity" | that same batch size of 1 |
  | "cannot beat B1 even when handed it; variance is inherent" | 7 of 10 node features were full-match |

  The evaluation methodology was sound the whole time — temporal splits, per-match bootstrap,
  validation-only sweeps, `reject_random_split`, a truncation test on the state table — and it
  caught **none** of them. Each was found by reading or exercising the code, not by a metric looking
  wrong; two of the three were found only because a number looked *surprising* and got chased.

  The specific gap worth generalising: the causality test guarded the *model* (does the mask leak?)
  while the leak sat in the *features handed to it*. A test that starts downstream of the bug cannot
  see it. `tests/test_outcome_gnn.py` went from 0 tests before this work to 34, and the two that
  matter most — the state-table and node-feature truncation tests — are both of the form "rebuild
  from truncated history and assert nothing changed". That shape is worth applying to every new
  feature this project adds.

  Also measured: **pooling corpora is safe and mildly helpful** (B0 −0.005 to −0.011, B1 −0.017
  on the Premier League fold, B2 −0.17 to −0.23), so cross-provider training needs no domain
  adaptation to be worth doing.
- **Module 2: passing *volume* adds almost nothing over position, passing *direction* adds a lot.**
  The ten `TOPOLOGY_FEATURES` are all volume measures and buy +1.00 pp (Premier League) to +1.07 pp
  (Serie A within-season) over pitch position, inside their own seed spread. Adding the four
  `DIRECTION_FEATURES` takes it to **+2.65 pp / +2.53 pp**, five to ten times the seed spread —
  the first non-trivial contribution from graph structure in this project. The original conclusion
  ("graph topology adds almost nothing for role identification") was true of the features that
  existed, not of graphs.
- **Module 2: pass *value* adds nothing, and that is informative.** The follow-up to direction was
  four threat features — `xt_generated`, `shot_involvement`, and in/out strength on xT-weighted
  edges. `all+threat` falls **below** `all` by 0.43 pp (Premier League), 0.36 pp (within-season)
  and 0.53 pp (cross-season), each inside a seed spread of 0.20–1.76 pp. A null — and after the
  possession rule was retuned, a null that points the same way on all three splits rather than two.
  `threat` alone is the weakest feature set in the project (0.6320, below `topology`'s 0.7538).
  The reading: direction helped because it is *geometric* and the 4-class target is a question
  about pitch location; value is orthogonal to that. The features stay because the centrality
  leaderboard needs them, not because the classifier does — see the graph-gaps section below for
  what they did and did not fix there.
- **Module 4's chains over-segmented, and the cause published here was wrong. Both are now
  fixed.** This entry used to read "the set-piece rule still over-segments — chains restart on
  every set piece, which splits one phase of play into fragments". The over-segmentation was real
  (249.4 chains per match against StatsBomb's 187.2) but the explanation was not: measured on 40
  Premier League matches, **StatsBomb starts a new possession at 100.0% of set-piece restarts
  too** — every type, and whether or not the team already had the ball. Corners are 97% same-team
  restarts and StatsBomb splits all of them. Rule 2 agreed with the reference exactly.

  Every one of the 3,613 excess chain starts came from **rule 3, the team-change rule**. 1,786
  landed on `tackle`/`clearance`/`interception` — the contest types the flicker guard was meant to
  absorb but could not, because it only ever looked one action wide — and 1,827 on `dribble` and
  `pass`, where the opponent really did touch the ball and StatsBomb still counted one possession.

  `scripts/tune_possession.py` fixed it by search rather than argument: a grid over `min_hold` and
  `max_contest_run`, tuned on Premier League matchweeks 1–19 and reported once on 20–38. Adjusted
  Rand **0.8054 → 0.9006**, boundary Jaccard **0.5868 → 0.6830**. Serie A's own grid then selected
  the same `(min_hold=5, max_contest_run=3)` independently and scored **0.9079** held out, so the
  setting is a property of football rather than of one competition.

  Two things stated rather than buried. The chain count now sits *below* StatsBomb's (0.88× rather
  than 1.33×) — adjusted Rand was pre-registered as the objective precisely so the count could not
  be optimised instead, and it is the metric that penalises over- and under-segmentation together.
  And `min_hold` does essentially all the work: widening contest absorption, which the diagnosis
  pointed at, is worth **+0.0012**. The diagnosis located the right rule and the wrong lever.

## Module 2 at team level: IMPLEMENTED, and two deliverables withdrawn

Built on the four complete 2015/16 leagues (1,517 matches, 80 teams, 3,034 team-matches). Full
argument in [MODULE2_TEAM_ROLES.md](MODULE2_TEAM_ROLES.md). What to carry forward:

- **"Structurally load-bearing" is not supported, and the test was well powered.** 1,372
  (team, player) pairs have >=10 appearances and >=5 absences, so the claim is checkable against
  how differently the team actually plays without them. Three scores were declared together --
  `touches` as a mandatory volume baseline, `disruption` (network efficiency lost on node
  removal), and `disruption` with volume fitted out. **All three give abs(rho) <= 0.015, p >= 0.69
  on a confirmation half of 679 pairs.** Nominal role does not predict it either (p = 0.49, 0.70).
  This is a null with power behind it, not an underpowered shrug.

- **The permutation null failed its own negative control, and repairing it withdrew a result.**
  This is the most transferable thing in the module. The pre-registered null drew absences at
  random within venue; low-load frequent absentees, who must sit at z = 0, came out at +0.21 to
  +0.29 (p = 0.001-0.011). Cause: real absences are **spells** (mean run 3.88 matches, **8.51 for
  goalkeepers**), and a contiguous block sits further from a team's season mean than a scattered
  draw of the same size. Under that null the effect ordered by role -- GK 0.503 > FWD 0.415 >
  DEF 0.318 > MID 0.225 -- which reads as an obviously correct finding and is entirely an artefact
  of keepers having the longest spells. A block-preserving (rotation) null fixes the control
  (+0.035, p = 0.67) and the ordering vanishes. Both nulls stay in the report.
  A residual +0.193 mean z survives, from rotations that carry a spell over the matchweek-38
  boundary; it biases the null low and the z high, i.e. toward manufacturing significance, and is
  reported rather than patched.

- **The role vocabulary is 87% the label it was supervised on**, at every k from 4 to 16 -- extra
  clusters subdivide within GK/DEF/MID/FWD rather than escaping it -- and its AMI against the
  24-class position (0.469) does not beat what the four-class label scores alone (0.483).
  Clustering the *same 18 features* unsupervised gives 0.54 purity, so the cause is the training
  signal, not the data. **A self-supervised encoder was the identified next experiment. It has
  since been run, and it refuted that diagnosis** -- see Fix 4 below, where a contrastive encoder
  trained on player identity with no position label in the loss at all reaches 0.868 purity
  against the supervised encoder's 0.872. The supervision was never the cause.

- **`coarse_purity` had to be added because three other measures agreed and were all misleading.**
  AMI against a 24-class label is capped well below 1 for a 4-to-16-cluster vocabulary, so 0.469
  read as "refines position" when the truth was the opposite; `mean roles per position` (2.958)
  and `split_reproducibility` (0.87) read the same way for the same cardinality reason. Purity
  against the *supervised* label has no such cap. Fifth time in this project a plausible number
  survived until it was chased.

- **`disruption` is 87.5% volume** within a team-match (rho +0.805 against `touches`), the fifth
  graph metric here to collapse that way. It is why the volume baseline is mandatory rather than
  optional in any future version of this test.

- **Capacity buys nothing at this graph size, and now there is a curve saying so.** 2,292 ->
  282,372 parameters (123x) moves test accuracy by **-0.0030**, a spread smaller than the module's
  own seed spread, and validation prefers the smallest rung. The graphs have ~12 nodes. GPU-hours
  belong on seeds and configurations, where Module 3 measured a validation-winner/test
  anti-correlation of rho = -0.359.

- **Two brief deliverables the corpus cannot support**: role change *across teams* (nobody
  transfers within one season; the only route confounds the team change with a provider change),
  and "which opponent roles to disrupt" (it needs the load-bearing ranking).

- **Module numbering is deliberately not changed.** The brief numbers patterns M3 and prediction
  M4; this repo has them reversed. A mapping table lives in the README instead -- renaming ~48
  report files, app pages and tests the demo bundle keys on is a large diff with no measurement
  in it.

### The four repairs, and the frontier they located

All four were attempted in an order declared in advance, stopping at the first to produce a
result. None did, and the pattern across them is worth more than any of them would have been.

- **Fix 1, the within-match substitution test: the instrument passed, the hypothesis did not.**
  5,302 events against the absence test's 1,372, style measured only over the *stayers*, and a
  difference-in-differences against the opponent over the same two windows of the same match.
  Real substitutions move the estimator to 6.545 against a placebo's 5.653, p = 5e-69 -- the
  first validity check in this module to pass outright. But no arm predicts the size:
  abs(rho) <= 0.046, and the one p < 0.05 cell has the wrong sign and flips between halves.
  The pre-registered interaction (bigger effect when the replacement's role differs) has the
  **right sign in both independent halves** -- +0.097 and +0.108 raw (p = 0.53, 0.39), +0.147 and
  +0.117 once window mechanics are fitted out (p = 0.23, 0.32) -- and is significant under
  neither treatment. The adjusted pair flatters the result and was decided after seeing that
  `n_stayers` and `minute` dominate the effect, so it is reported second and never quoted alone.
  That interaction is the one thread worth pulling with more data.

  It also exposed why the absence test was asking the wrong population: requiring >=5 absences
  excludes 265 players with >=10 appearances who average 35.5 appearances and score *highest*
  on the load measure. Managers do not rest load-bearing players.

- **Fix 2, minimum detectable effect.** Do this for every null, not just this one. The absence
  test rules out abs(rho) > 0.110 and the substitution test abs(rho) > 0.055 at 80% power --
  under 0.3% of variance. "We can rule out more than x" is falsifiable; "we found nothing" is
  not.

- **Fix 3, phase-split networks: failed in the opposite direction to the hypothesis.** Purity
  *rose* from 0.540 to 0.653 at k=4. Splitting by pitch third is itself spatial, so it encodes
  location more finely rather than escaping it. Reliability improved a lot (0.368 -> 0.604), so
  it is a better description of where players act -- just not a way out of position.

- **Fix 4, a contrastive encoder trained on player identity, no position label in the loss:
  purity 0.868 against the supervised encoder's 0.872.** This overturned the diagnosis. The
  supervision was never the cause.

**The frontier is the finding.** Across 25 (representation, k) points,
Spearman(reliability, coarse purity) = **+0.749, p = 1.7e-05**. What is reproducibly true about a
player, in passing-network terms, is their position; a vocabulary can reproduce across matches
or be something other than position, but not both. The earlier reading that unsupervised
clustering "escaped" position at 0.54 purity was wrong in an instructive way -- it escaped by
being unreliable (0.368), so low purity was bought with noise rather than insight.

This is the third and sharpest time this project has reached the same place. **The limit is the
relation, not the model.** A graph whose only edge is "passed to" describes ball circulation,
and ball circulation is where people stand. Escaping it needs a different relation -- off-ball
movement, defensive positioning -- which is what tracking provides and event data does not.
See the tracking note in the corpus strategy section.

## Module 3 (brief numbering) -- the team playbook: IMPLEMENTED

Built on the same four-league pool as Module 2 (1,517 matches, 80 teams), pattern usage
conditioned on game state, venue and substitution timing. Full argument in
[MODULE3_PLAYBOOK.md](MODULE3_PLAYBOOK.md). What to carry forward:

- **A playbook is a multiple-comparisons problem, and it is declared as one.** 80 teams x 8
  clusters x (1 signature + 7 condition levels + 1 success) = **5,760 tests**, fixed before any
  p-value existed. Uncorrected, roughly 288 fire by chance alone. Benjamini-Hochberg at q=0.05
  controls the false-discovery rate across the whole declared family (not per block, which
  would let each block spend its own 5% budget and understate the effective rate); undersized
  cells (<30 chains either side) are counted in the family total but excluded from correction
  and reported as `not_tested` rather than folded silently into the same table.

- **The negative control caught a real bug, and it is the module's transferable lesson.** The
  first version of `permute_team_labels` shuffled whole SEASONS -- team 24's entire 38-game
  identity swapped with team 31's. That is a bijection on labels: it produces the exact same
  multiset of p-values, just attached to different team_id values, so the surviving count after
  correction was identical to the real run on **every one of 30 draws**. Season-level relabeling
  is a statistical no-op, not a null. The fix shuffles at **team-match granularity** (one game's
  worth of one team's chains, moved as a unit, never across leagues) -- this destroys the
  within-team, across-games consistency a genuine signature depends on while preserving every
  cell-size guarantee. Under the corrected permutation, real survival sits well above the
  maximum of many permuted draws, a clean pass.

- **Coherence is measured, and it is real but modest.** Clustering runs on 14 purely geometric
  features, so a chain's action-type sequence (with the first token dropped, since
  `started_with_set_piece` is a function of exactly that token and is one of the fourteen)
  is genuinely held out. Chains sharing a cluster match their own cluster's action-grammar
  bigram profile more than a random other cluster's, against a label-permutation null -- a
  small but statistically robust lift. The clusters describe something beyond the coordinates
  that built them; the effect size is not large.

- **Descriptive only, by design.** The playbook reports over-used patterns and their
  conditions, never a generated counter-tactic -- the same discipline Module 2 applied to
  "which opponent roles to disrupt" after its own load-bearing claim failed testing. Nothing in
  this corpus records whether a counter would have worked.

- **Two brief deliverables this corpus cannot support**: pressing triggers (out-of-possession;
  already measured as unbuildable from event data) and an era comparison (one season exists;
  Module 0's finding). A four-league comparison is reported on this axis instead.

## Known gaps in the graph representation

Raised during review. Item 1's four candidate fixes are now all built and measured; items 2-4 are
not. These are real limitations, not speculation — the measurements behind them are in
[DATA_SOURCES.md](DATA_SOURCES.md).

1. **Pass-only edges make centrality a volume proxy — all four fixes built, and the limitation
   stands.** Every candidate has now been tried: pass direction, role-relative z-scoring,
   xT-weighted edges and shot-chain involvement. Direction is a real win for the *classifier*;
   none of the four makes the *leaderboard* measure tactical importance rather than volume.
   Reweighting changes which position is favoured — `pagerank_xt` swaps a 76% midfielder top-50
   for a 90% forward one — and z-scoring evens the mix by construction. The conclusion to carry
   forward is that this is not a weighting problem: a graph whose only relation is "passed to"
   describes ball circulation, and ball circulation is positional. A different *relation* is
   needed, and the two candidates for it (defensive actions, off-ball movement) are bounded by
   what event data records.

   **The cause is now measured rather than inferred.**
   `features/centrality.residualise_against_position` regresses each metric on mean pitch position
   with a quadratic basis (volume peaks in midfield, so a linear fit would leave that arch in the
   residual and understate the very thing being tested). xT weighting makes a metric **more**
   positional in 6 of 7 cases — `pagerank` R² 0.416 → **0.773** — because xThreat is itself a
   spatial surface. Two things did help and are worth keeping: **`strength_out_xt`**, the one
   metric that got *less* positional (0.368 → 0.244) and the best non-mechanical metric produced
   here; and **residualisation itself**, which improves 6 of 7 metrics' role composition.

   The baseline it is all measured against: midfielders take **84% of the top 50 by degree**
   against a 31-33% population share, and goalkeepers take 0% on all ten metrics. It replicates on
   the single-provider Premier League corpus, so it is not a harmonisation artefact. Per fix:
   - **Pass progressiveness — BUILT, and it is the biggest win here.** `DIRECTION_FEATURES` in
     `models/role_gnn.py` derives progression made/received, mean length and progressive share
     from `mean_dx`/`mean_length`, which had been on the edge table since Module 1 and unused.
     Module 2's contribution over pitch position goes from +1.00 pp (`both`) to **+2.65 pp**
     (`all`) on the Premier League, +2.53 pp on the within-season control and +5.74 pp on the
     confounded split — five to ten times the seed spread, where the old volume-only gap sat
     inside it. Direction separates what volume cannot: forwards *receive* +13.7 m passes, keepers
     *send* +30.3 m ones, and both can share a degree with anyone.
     **"They do not transfer to Module 3" is withdrawn — settled at 10 seeds as a null.** That
     verdict was three seeds (0.8213 ± 0.1078 against 0.7795 ± 0.0022). At ten seeds per arm, all
     runs at one commit, the arms are **indistinguishable**: 0.7984 ± 0.0507 against
     0.7989 ± 0.0236, paired p = 0.49, direction ahead in 6 of 10. `volume` stays the default
     because the pre-registered rule needs a significant paired difference, not because direction
     lost. `scripts/compare_node_features.py` applies that rule and writes the report.
     The mechanism asserted here — sample size per feature — is **not what the evidence supports**.
     The per-seed sweep selects on ~70 validation matches, and across the 20 runs the validation
     winner is negatively correlated with test performance (ρ = −0.359); ten seeds chose ten
     different configurations. Pinning the choice with the new `--capacity` flag and pooling
     validation across seeds cuts the direction arm's spread **3.4×** (0.0507 → 0.0148) and gives
     the best arm in the project (0.7790, beating B1 in 8 of 10 seeds). Those runs were designed
     after Phase 1's test numbers were known, so they are a mechanism and a hypothesis, not a
     promotion: confirming needs a fresh pre-registered run on a split not used to form it.
     Caveats: `topology+direction` without position is worse than position alone on every split,
     so it complements location rather than replacing it; and three of the four are in metres
     rather than shares, so they carry provider annotation differences that the share-based
     features do not.
   - **Role-relative reporting — BUILT.** `role_relative_metrics` in `features/centrality.py`
     z-scores within coarse role. Top-50 composition moves from 84% MID to 32% against a 31%
     population share and a goalkeeper becomes rankable. Note this is **largely true by
     construction** — z-scoring within role forces the composition toward the population — so it
     makes "central for a centre-back" expressible rather than proving the metric measures
     tactical importance.
   - **xT-weighted edges — BUILT, and the honest verdict is that they do not fix this.**
     `features/xthreat.xt_edge_weights` sets `weight = Σ positive xT delta`. The cost worry was
     unfounded: nothing has to be rebuilt and no split-dependent artifact is needed, because the
     persisted edge grouping is reproducible from the actions and the result **left-joins** onto
     `full_edges.parquet`. `attach_xt_edge_weights` asserts the recomputed pass count equals the
     persisted `weight` exactly, which is what makes the join safe — a misattached xT value is
     otherwise invisible. Total cost on the Premier League corpus: **6.7 s**, running the whole
     centrality pipeline twice.
     The result: `pagerank_xt` moves the top-50 from 76% MID to **90% FWD** (92% on Serie A).
     That inverts the bias rather than removing it. Two pre-registered targets failed — the
     xT-weighted metrics **agree with each other less** than the same seven metrics on pass-count
     weights (0.65 vs 0.71 on the Premier League, 0.53 vs 0.70 on Serie A), and goalkeepers stay at 0% on every one of them.
     Only `strength_out_xt` lands near the population share. Full tables in
     [DATA_SOURCES.md](DATA_SOURCES.md).
   - **Shot-chain involvement — BUILT, and it is substantially another volume proxy.**
     `features/chains.shot_chain_involvement` gives a player's share of their team's shot-ending
     possessions, via `possession_id`. It is **split-free** — nothing is fitted — unlike every
     other feature in this group. It does rank forwards (38% of the top 50 against 26% of the
     population, where `strength_out` gave them 2%), but it correlates **+0.710** with
     `degree_total` on the Premier League against a pre-registered bar of < 0.70, so it is
     largely measuring involvement again. `xt_generated` is the feature that clears that bar
     comfortably (+0.457).
     **`shot_conversion` fixes the denominator and swaps the confound.** Dividing by the
     possessions the player was actually in (rather than the team's shot count, which is constant
     within a team-match and so never normalises their touch frequency) drops ρ vs `degree_total`
     to **−0.094** on the Premier League and −0.116 on Serie A. What is left is position: its
     positional R² rises from 0.056 to **0.473**, and its top-50 is 76% forwards. As a GNN feature
     it is worse than `all` on both unconfounded splits (+2.41 and +2.11 pp against +2.65 and
     +2.53), which is what the R² predicts — the model already gets position directly. Kept as
     `all+threat+conv` so the published `all+threat` stays comparable at 22 features.
2. **Verticality as a team style feature.** Validated but not yet a model input: mean pass
   verticality ranks Serie A teams sensibly (Napoli and Juventus most patient in both seasons;
   Sassuolo and Crotone most vertical) and survives the provider change at Spearman ρ = 0.509
   (p = 0.044). It carries a **+0.036 provider offset**, so it must be ranked or z-scored
   within season, never compared absolutely.
3. **Category graphs by action type** — a possession layer and a set-piece layer are buildable;
   a goalkeeping layer is nearly edgeless; a **defensive layer is not buildable from event
   data** (median 3–4 out-of-possession events per player). Defensive phase work needs
   tracking, or must be reported as team-level scalars (line height, recovery zones, PPDA).
4. **Phase-split networks.** In-possession shape is well observed (median 63 events per player
   on StatsBomb); out-of-possession is not. Splitting on `possession_team_id` is cheap and
   would at least stop contested touches polluting the possession network.

## Module 5 — pass completion and pass choice: IMPLEMENTED

Built on `world_cup_2022`. The module has two layers with very different evidential status, and
which one is the headline was decided by a measurement rather than by preference.

**The headline is pass completion, because its label is observed.** Whether a pass completed is
in the data; which team-mate a player *should* have chosen is not. A policy can therefore only be
scored against a value function this project invented, while completion can be scored the way
Modules 2-4 are — explicit baselines, a temporal split, a paired bootstrap resampled by match.

The pre-registered ablation, 3 seeds, mean over seeds:

| | group_stage (control) | tournament_stage (confounded) |
|---|---|---|
| B0 completion rate of the train fold | 0.4592 / AUC 0.500 | 0.4411 / 0.500 |
| B1 logistic on pass length alone | 0.4432 / 0.572 | 0.4201 / 0.587 |
| `event_only` all event-stream geometry | 0.3646 / 0.807 | 0.3382 / 0.827 |
| `frame_only` the 360 features alone | 0.3241 / 0.872 | 0.3045 / 0.881 |
| **`event+360`** | **0.3074 / 0.886** | **0.2873 / 0.895** |

`event+360` beats `event_only` by **−0.0572** (control) and **−0.0509** (headline) log loss,
**significant in 3 of 3 seeds on both splits**. Two things are worth carrying forward:

- **`frame_only` beats `event_only`.** Where the opponents were standing carries more about
  whether a pass survives than the length and direction of the pass do. This is the first
  unambiguous "the enrichment works" result in the project, and unlike the graph-representation
  work it rests on an observed label rather than on a metric this project chose.
- **Seed spread is ~1e-5 and is not the uncertainty.** A logistic regression on a fixed fold is
  convex; the seeds differ only in initialisation. The bootstrap interval is the honest one.

**The pass-choice layer is built, exploratory, and bounded.** A conditional logit over the
~164k candidates in ~47k decisions, reported as two claims that do not have the same standing.

*Imitation* has a real label and could have failed. Top-1 accuracy, 3 seeds, ties given `1/k`:
the learned `event+360` policy reaches **0.6137 / 0.6135** (control / headline) against **0.3227 /
0.3218** for uniform and **0.4462 / 0.4681** for nearest-team-mate — **+0.291 and +0.168 over
those two, significant in 3 of 3 seeds on both splits**, paired bootstrap resampled by match.
`event+360` beats `event_only` by **+0.138 / +0.132**, and `frame_only` again beats `event_only`.
Two independent tasks on this corpus now agree on the same ordering.

*Value* under `P(complete) x xT(end) - xT(start)` is circular and is labelled so. The greedy agent
tops that column by construction, since it maximises the quantity being measured. The informative
part is the cross-comparison: **the value-maximising policy predicts human choice at 0.368, barely
above guessing at 0.323.** Either players optimise something else or the reward is a poor proxy;
this data cannot separate them.

Three pre-registered bounds, all of which held. The chosen action is identifiable for **53.6%** of
decisions against a 70% bar, so imitation is scored on that subset rather than patched by
filtering to short passes. Behaviour propensities are unobserved, so every importance-weighted
estimate is biased and ESS is printed beside it (0.14 of the sample for B1, 1.00 for the arm that
*is* the behaviour model). And because the reward is computable at every candidate, the
doubly-robust residual is **identically zero** — `residual_max_abs` is 0.0 in all six reports —
so DR collapses onto the direct method. The estimator returns that residual rather than asserting
the collapse in prose; it is the module's actual finding about off-policy evaluation.

Open, if the module is taken further: a short-pass-only policy (candidates within 15 m, where
identification is 72-84%), which would trade the coverage bound for a selection one.

## Module 6 — Coach-facing dashboard: IMPLEMENTED

The Streamlit app in `app/` covers all six modules across eight pages: passing networks with
centrality and functional role, the result-prediction ladder with per-match probability timelines,
pattern clusters with shot lift, the 360 completion ablation and policy layer, and the decision
inspector. Pages are numbered to match module numbers, with Limitations at 7.

**The decision inspector** (`app/pages/8_Decision_Inspector.py`) is the coach-facing view and the
piece that needed Module 5 first. It renders a single pass from the freeze frame that produced it:
every visible player, every candidate team-mate sized by the policy's probability, the model's most
likely option ringed, and the pass actually played drawn on top. 150 decisions ship in the bundle,
sampled from the `group_stage` **test** fold — a model shown its training data is a memory test.

Two halves of that sample are written by scripts that never communicate: `build_pass_options.py`
knows the freeze frames, `train_pass_policy.py` knows the model. They agree only because both apply
`features.pass_options.sample_decision_ids`, and `DemoBundle.decision_inspector` asserts the
agreement rather than trusting it — a silent mismatch would pair one decision's frame with
another's probabilities and draw a picture wrong in no visible way.

**It does not rank the options and call the top one correct.** The reward is this project's own
model, so that framing is circular; the page shows what the model saw and predicted next to what
happened, and leaves the disagreements visible.

**The corpus switcher** is built. `load_bundle(corpus=...)` discovers every bundle on disk — the
primary at `demo_data/`, secondaries under `demo_data/corpora/<slug>/` — and the sidebar offers
whichever exist. Pages needed no changes, because they all read through `_shared`. Secondary
bundles are **gitignored**: a second full bundle is another 13 MB and a demo repo should not carry
two copies of the pipeline output, so `export_demo_bundle.py --corpus <slug> --secondary` is a
local step and the shipped repo offers one corpus.

That switcher invited a specific bug and did in fact ship it: `@st.cache_data` keys on arguments,
so a cached reader that calls `get_bundle()` internally has the corpus nowhere in its key and keeps
serving the first corpus after a switch. It hit six readers and surfaced only as an `IndexError`
inside a scatter plot when a Premier League projection met a Serie A mask. Fixed by giving every
cached reader `corpus` as its first parameter, and pinned by `tests/test_corpus_switch.py`, which
checks the rule statically rather than waiting for the symptom.

**Video-timestamp deep links are dropped, not deferred.** The original specification called for a
link into match footage; StatsBomb open data ships no video and no broadcast timecode, so the link
has nowhere to point. Stated on the page rather than left looking unfinished.

## Cross-cutting

- **Weights & Biases** in offline mode unless `WANDB_API_KEY` is set, so no run blocks on an
  account.
- **Kaggle**: Module 5 is set up for it. `scripts/build_pass_options.py` runs locally (it needs
  1.8 M raw freeze-frame objects) and writes a **6.2 MB** self-contained parquet;
  `scripts/train_pass_completion.py --table <path>` then runs anywhere with no `DATA_ROOT`,
  no corpus and no split machinery, because the fold assignment is a column in the table. That
  also means a Kaggle run and a local run provably score the same partition.
  `notebooks/kaggle/module5_pass_completion.ipynb` drives it. For Modules 1-4, cache the
  processed SPADL store as a Kaggle Dataset so notebooks never re-download 1.4 GB.
- Every module reports wall time and peak memory next to its metrics, via
  `eval.resources.ResourceMonitor`.
- Every predictive model uses `eval.splits.temporal_split` and calls `reject_random_split`.
  There is no sanctioned code path for a random split. `temporal_split` validates the split
  kind against the corpus, so asking for `cross_season` on a single-season corpus raises
  instead of returning empty folds.
