# Module 2 — team tactical roles, and the claim that did not survive

The brief calls this "the project's real center of gravity" and "the module to hold to the
highest bar". It asks for functional roles specific to a team's system, and a per-team
fingerprint naming who is **structurally load-bearing** and who is replaceable.

Built on **1,517 matches / 3,034 team-matches / 80 teams**, the four complete 2015/16 leagues
Module 0 identified as the only unconfounded panel in the open corpus.

**Two of the three deliverables do not survive their own tests, and this document leads with
that.** The load-bearing claim fails a well-powered pre-registered test. The role vocabulary
turns out to be the label it was supervised on, re-partitioned. What survives is a stable,
comparable description of how 80 squads distribute their players — and a measured account of
exactly why the other two failed.

---

## 1. Setup

| | |
|---|---|
| Corpora | `premier_league`, `serie_a`, `la_liga_2015_2016`, `ligue_1_2015_2016` |
| Season / provider | 2015-2016, StatsBomb — `serie_a` contributes **only** its StatsBomb partition |
| Split | pooled matchweek: **1,038 / 280 / 199** games (wk ≤26 / 27–33 / >33) |
| Nodes | 37,311 player-matches, 294,879 pass edges |
| Excluded from edges | `corner_short`, `freekick_short` |

**The two excluded pass types are the only reason Module 0 flags every pass metric on this
axis.** Across these four leagues `pass` runs 1.04×, `cross` 1.05× and `dribble` 1.03×, while
`freekick_short` runs 1.78× and `corner_short` 1.76×. They are set-piece restarts rather than
open-play structure, and dropping them costs **1.77%** of pass volume — the materiality Module 0
had already measured. `--open-play` writes to separate tables so the published `premier_league`
and `serie_a` numbers stay reproducible.

**How "team-specific role" is operationalised**, stated because the brief asks for this decision
rather than a silent choice: one vocabulary is learned across all teams, and what is
team-specific is *which players occupy which roles, in what proportion*. Per-team private labels
would be more literally team-specific and would make every downstream question unanswerable —
no shared axis to compare a team to the population, to compare a player across teams, or to name
an opponent role worth disrupting.

---

## 2. Capacity: the compute constraint, answered by measurement

The constraint asks for models at the upper end of the Kaggle budget, and for the
capacity-versus-GPU-hour trade-off to be stated rather than assumed. It is stated here as a
measurement:

| capacity | parameters | val acc | test acc | wall |
|---|---|---|---|---|
| small | 2,292 | **0.8889** | 0.8803 | 29.7 s |
| medium | 6,628 | 0.8885 | 0.8801 | 16.5 s |
| large | 75,652 | 0.8877 | **0.8807** | 25.1 s |
| xlarge | 282,372 | 0.8873 | 0.8773 | 60.3 s |

**A 123× increase in parameters moves test accuracy by −0.0030.** The spread across all four
rungs is 0.0034 — smaller than Module 2's own published seed spread (±0.0026 to ±0.0055), so the
ordering is noise. Validation prefers the *smallest* model. The whole sweep costs **0.037
GPU-hours**.

The reason is structural, not incidental: these graphs have **~12 nodes**. There is no capacity
for a larger model to use, and mixed precision on tensors this size costs more in overhead than
it saves. Spending the weekly GPU budget on model size would be spending it on nothing.

**Where the budget should go instead**, on this project's own evidence: seeds and configurations.
Module 3 measured that the validation-selected configuration *anti*-correlates with test
performance (ρ = −0.359 over 20 runs) and that pooling validation across seeds cut a spread 3.4×.
That is a real use for GPU-hours. Model size is not.

Checkpointing is implemented regardless, because a 12-hour session limit makes it a requirement
rather than a nicety: `--resume` writes optimiser state, best-so-far weights and epoch every
epoch. Weights alone would restart Adam with empty moment estimates and produce a *different*
trajectory from the uninterrupted run — a resumed model that is quietly not the model that
would have been trained.

---

## 3. The vocabulary, and what it actually is

`k` is selected on the **validation** matchweeks by chance-corrected role agreement — the
probability that two matches of the same player carry the same role, minus what the marginal
role distribution gives for free. The correction is not cosmetic: the uncorrected quantity is
exactly 1.0 at k=1 and would select the smallest grid point while measuring nothing.

The criterion has real discriminating power. On the trained embedding it returns 0.40–0.80; on
Gaussian noise and on the same embedding with player identity shuffled out, it returns
**−0.005 to +0.003** at every k.

| k | reliability | **coarse purity** | AMI vs coarse | AMI vs position-24 | split reproducibility |
|---|---|---|---|---|---|
| **4** *(selected)* | **0.8038** | **0.8716** | 0.6892 | 0.4688 | 0.8696 |
| 6 | 0.7020 | 0.8675 | 0.6071 | 0.5269 | **1.0000** |
| 8 | 0.6157 | 0.8609 | 0.5753 | 0.5165 | 0.9565 |
| 10 | 0.4849 | 0.8816 | 0.5512 | 0.5010 | 0.7391 |
| 12 | 0.4790 | 0.8822 | 0.5268 | 0.5272 | 0.8696 |
| 14 | 0.4390 | 0.8818 | 0.5099 | 0.5264 | 0.8261 |
| 16 | 0.4068 | 0.8773 | 0.4968 | 0.5175 | 0.6957 |

Reliability falls monotonically with k, so the rule selects k=4. The whole curve is reported
because the exchange rate is the useful part: **four reproducible roles or sixteen unreliable
ones**, and the reader can see that k=6 was close on reliability and perfect on split
reproducibility without that being claimed as the answer after the fact.

### The vocabulary is the label it was supervised on

| role | share | mean x | progression made | progression received | dominant nominal class |
|---|---|---|---|---|---|
| deep central progressor | 0.082 | 9.2 | **+27.3 m** | −18.5 m | **99.9% GK** |
| middle central progressor | 0.331 | 42.6 | +4.4 m | −1.2 m | **98.1% DEF** |
| middle central outlet | 0.349 | 54.9 | +2.0 m | +4.0 m | **77.1% MID** |
| advanced central outlet | 0.237 | 67.6 | −1.0 m | **+14.5 m** | **82.3% FWD** |

**Coarse purity sits at 0.86–0.88 at every k from 4 to 16.** Adding clusters subdivides *within*
GK/DEF/MID/FWD rather than escaping it. And AMI against the 24-class position never exceeds
0.53, while **the four-class label by itself scores 0.483** — the learned vocabulary carries no
more information about nominal position than the label it was trained on.

**`coarse_purity` was added after the first three measures misled me, and that is worth
recording.** AMI against a 24-class label is capped well below 1 for a 4-to-16-cluster
vocabulary, so 0.4688 read as "refines position" when the truth is the opposite. `mean roles per
position` (2.958) reads the same way and is equally cardinality-driven. Purity against the
supervised label has no such cap and answers the question directly. It is the fifth time in this
project that a plausible number survived until someone chased it.

### The supervision looked like the cause — and §7b shows it is not

> **Read this subsection with its conclusion already withdrawn.** The measurement below is
> sound and is kept because it is what motivated Fix 4. Its *interpretation* — that supervising
> on GK/DEF/MID/FWD is what makes the vocabulary position-shaped — was overturned when an
> encoder trained with no position label anywhere in the loss reached purity 0.868 against the
> supervised 0.872. What the contrast below actually measures is reliability, not supervision:
> the unsupervised partition is less position-shaped because it is less reproducible. See §7b.

Clustering the **same 18 features directly** — no GNN, no labels anywhere in the pipeline:

| features | k | coarse purity | AMI vs position-24 |
|---|---|---|---|
| supervised GNN embedding | 4 | **0.872** | 0.469 |
| `all` (18 raw features) | 4 | 0.540 | 0.199 |
| `all` (18 raw features) | 8 | 0.725 | 0.398 |
| `topology+direction` (no coordinates) | 4 | 0.519 | 0.185 |
| `topology+direction` (no coordinates) | 12 | 0.644 | 0.243 |

The reading at the time was that position-shapedness is caused by **supervising the encoder on
GK/DEF/MID/FWD** rather than by the data, since an unsupervised partition of identical features
is far less position-shaped. That motivated Fix 4 — and Fix 4 refuted it.

The clue that should have been read differently is in the same table: the unsupervised variants
are *less* informative about fine position too (AMI 0.185–0.398 against 0.469–0.527). They were
not escaping position; they were carrying less of everything. §7b measures that directly.

---

## 4. What does hold: the embedding is stable

| | matched cosine | shuffled cosine | lift | n |
|---|---|---|---|---|
| pooled role embedding, weeks 1–19 vs 20–38 | **0.9077** | 0.0845 | **0.8232** | 1,627 players |

A player's representation in the second half of a season is nearly identical to their own in the
first, and nothing like a random other player's. Players appearing in only one half are excluded
— that is a transfer window, not instability. Whatever the vocabulary is, it is not noise.

---

## 5. The load-bearing claim, and its well-powered null

This is the deliverable the brief cares most about, and it is the easiest thing in the project
to assert and never test. It is testable here: players miss matches, and **1,372 (team, player)
pairs** have ≥10 appearances *and* ≥5 absences — a median of 17 per team, every team at least
five.

**Three arms, declared together before any was scored**, because the graph score failed the
project's own volume-proxy bar on first measurement:

| arm | what it is | ρ vs `touches` |
|---|---|---|
| `touches` | the mandatory volume baseline | — |
| `disruption` | drop in the team's network global efficiency when the player's node is removed | **+0.805** |
| `disruption_excess` | the same, with volume fitted out inside each team-match | −0.006 |

**Volume explains R² = 0.875 of `disruption` within a team-match.** The graph-robustness score
is 87.5% "how much did this player have the ball" — the fifth graph metric in this project to
collapse that way, and the reason a volume baseline is mandatory rather than optional.

### The result

Spearman against the observed absence effect, block-preserving null:

| arm | development | p | **confirmation** | **p** |
|---|---|---|---|---|
| `touches` | +0.0053 | 0.889 | **+0.0031** | **0.935** |
| `disruption` | +0.0153 | 0.687 | **−0.0022** | **0.953** |
| `disruption_excess` | +0.0046 | 0.903 | **−0.0019** | **0.961** |

Under the pre-registered venue null the largest |ρ| is 0.0174. **Nothing predicts how differently
a team plays without a player** — not the graph score, not its residualised version, and not raw
volume either. At n = 679 in the confirmation half this is a well-powered null, not an
underpowered shrug. Nominal role does not predict it either (Kruskal-Wallis p = 0.489 and 0.702
on the two halves).

The confirmation half is fixed by `team_id` parity in the source, so it cannot be redrawn after
the answer is visible.

### The instrument failed its own check first, and fixing it changed a headline

The pre-registered permutation null drew absences at random within venue. Its **negative
control** — players with many absences but low predicted load, who should sit at z = 0 — came
out at **+0.21 to +0.29, p = 0.001 to 0.011**. Something was elevating everybody.

Real absences are **spells**: mean run length **3.88 matches**, and **8.51 for goalkeepers**. A
team's style drifts over a season, so any contiguous block sits further from the season mean
than a scattered draw of the same size. Every player scored high for a reason that had nothing
to do with them.

The block-preserving null rotates the real absence pattern around the fixture list, so a
four-match spell is compared against other four-match spells. Both nulls are reported; the
pre-registered one keeps its column rather than being quietly dropped.

| | venue null (pre-registered) | block null |
|---|---|---|
| mean z over 1,372 pairs | +0.318 | **+0.193** |
| significant at abs(z) > 1.96 | 9.0% | 7.7% |
| negative control, `touches` | +0.2116 (p 0.011) | **+0.0349 (p 0.670)** |
| negative control, `disruption` | +0.2716 (p 0.001) | **+0.0426 (p 0.581)** |

**This changed a result I would otherwise have published.** Under the venue null the absence
effect ordered cleanly by role — GK 0.503, FWD 0.415, DEF 0.318, MID 0.225 — which reads as an
obvious, satisfying finding: swap the goalkeeper and the passing network changes most. It is an
artefact. Goalkeepers' absences are the longest spells in the data, and the artefact removed is
largest for exactly them (0.339, against 0.088 for defenders). Under the corrected null the
ordering is not significant.

**The remaining +0.193 has a known cause, and it points the wrong way.** A season is not
circular, so rotations that carry a spell across the matchweek-38 boundary split it in two and
produce draws *less* contiguous than reality — biasing the null low and the z high, the
direction that manufactures significance rather than hiding it. Reported rather than patched:
excluding wrapping offsets would shrink an already small draw pool and trade a bounded bias for
an unbounded one.

### What is not controlled

Absence is not random. Players miss matches through injury, suspension and rotation, and
rotation correlates with opponent strength. Venue is controlled by construction in one null and
partially in the other. Opponent strength is **reported, not adjusted for** — the mean gap in
opponent season goal difference between a player's missed and played matches is **−0.011** over
all 1,372 pairs, so there is no population-level rotation-toward-easier-fixtures effect, though
individual players vary widely (SD 8.8). Adjusting on a proxy this coarse would trade a visible
confound for an invisible one.

**The absence effect bounds a player's importance. It does not identify it.**

---

## 6. The fingerprint — what a manager can actually be told

With the load-bearing ranking withdrawn, what remains is descriptive, and it is honest about
being descriptive: how a squad is *arranged*, with an interval, against 79 others.

**Role mix against the population.** 80 teams × 4 roles, each share carrying a 95% interval
resampled **by match**. 51 team-roles sit above the population share and 59 below by
non-overlapping interval:

| team | role | share | 95% interval | population |
|---|---|---|---|---|
| Chelsea | middle central outlet | 0.426 | [0.406, 0.446] | 0.349 |
| Chelsea | advanced central outlet | 0.161 | [0.138, 0.187] | 0.237 |
| Saint-Étienne | advanced central outlet | 0.320 | [0.299, 0.339] | 0.237 |
| Paris Saint-Germain | middle central outlet | 0.420 | [0.404, 0.437] | 0.349 |

**Role concentration.** The Herfindahl index of how a role's occupancy divides among the squad —
1.0 means one player owned it outright, and its reciprocal reads as "effective players":

| team | role | effective players |
|---|---|---|
| Genoa | middle central outlet | **11.71** |
| Bordeaux | middle central outlet | 10.85 |
| Napoli | middle central outlet | **6.01** |
| Tottenham Hotspur | middle central outlet | 6.02 |

Seven of 80 teams played the same goalkeeper in all 38 matches (Herfindahl 1.0).

**This describes the squad. It makes no claim about what happens when a player is missing** —
that claim is §5's, and §5 returns a null. A concentration figure is a fact about who played;
reading it as fragility would be re-asserting exactly what the test refused.

---

## 7. What the corpus cannot support

**How a player's role changes across teams** — the brief's scouting/transfer framing — is **not
computable on this panel.** Within one season players do not change teams. The only route is
Serie A 2015/16 → 2017/18 through the existing 199-player bridge, where the team change and the
*provider* change are the same event. It is left to the cross-provider study rather than
reported here as if the confound were absent.

**"Which opponent roles to disrupt"** is not delivered. It requires the load-bearing ranking,
and that ranking failed its test. Presenting the concentration table under that heading would
mean shipping the withdrawn claim under a different name.

---

## 7b. Four repairs, attempted in a fixed order, and what they found instead

Both failures above were then attacked directly, in a sequence declared before the first ran:
the within-match substitution test, a minimum-detectable-effect bound, phase-split networks, a
contrastive encoder. Stopping at the first that produced a result. **None did** — and the
pattern across all four turned out to be the more useful finding.

Raw and Holm-adjusted p-values are reported together, and the attempt number with the result,
because "run tests until one is significant" is exactly what this module exists to avoid.

### Fix 1 — the within-match substitution test

The absence test's admission rule was the problem: requiring ≥5 absences excludes **265**
players with ≥10 appearances who average **35.5** appearances against 21.8 for the admitted,
and who score *highest* of any group on the model-side load measure (0.0154 vs 0.0126). Managers
do not rest load-bearing players. The rule selects for rotatability, close to the inverse of the
property being tested.

Substitutions fix that: **5,302 usable events** against 1,372 absence pairs, and nearly every
regular is substituted eventually. Style is computed only over the **stayers** — players on the
pitch for the whole of both windows — so the departing and arriving players are absent from all
four networks and the question is precisely "did the other ten reorganise". The estimator is a
difference-in-differences against the **opponent over the same two windows of the same match**,
so fatigue, game state, referee and opponent quality cancel.

**The instrument works, and this is the first validity check in the module to pass outright:**

| | mean DiD | n |
|---|---|---|
| real substitutions | **6.545** | 5,299 |
| placebo (no change within ±5′) | 5.653 | 5,302 |

Mann-Whitney p = **5×10⁻⁶⁹**. When a team makes a substitution, the other ten measurably
reorganise. The absence test never had a check like this.

**But which player left still does not predict how much.**

| arm | development ρ | confirmation ρ | p (conf.) |
|---|---|---|---|
| `touches` | −0.0296 | −0.0071 | 0.712 |
| `disruption` | −0.0240 | −0.0077 | 0.690 |
| `disruption_excess` | +0.0145 | −0.0459 | 0.018 |

The single p < 0.05 cell has the **wrong sign** and **flips between halves**, and does not
survive Holm across the family. Adjusting the effect for window mechanics — it tracks
`n_stayers` at ρ −0.174 and `minute` at +0.173, both far larger than any arm — changes nothing
(largest |ρ| 0.045).

The pre-registered **interaction** is the one encouraging line in the sequence, and it is a
faint one. The effect is larger when the replacement occupies a different role than the player
who left, and the sign is **correct in both independent halves**:

| half | n changed / like-for-like | difference | p | difference, window-adjusted | p |
|---|---|---|---|---|---|
| development | 1,000 / 1,609 | +0.097 | 0.526 | +0.147 | 0.231 |
| confirmation | 1,086 / 1,571 | +0.108 | 0.392 | +0.117 | 0.318 |

The left pair is the pre-registered quantity and the one to quote. The right pair fits out the
window mechanics above, and is reported beside it precisely because that adjustment was decided
*after* seeing that `n_stayers` and `minute` dominate the effect — it makes the numbers look
better and is therefore secondary by construction, never the headline.

Consistent direction in two independent halves, significant in neither, under either treatment.
Reported as that and nothing more.

### Fix 2 — bounding the nulls

Not a repair; a description of what the nulls already establish. Simulated minimum detectable
Spearman at 80% power, α = 0.05 (analytic Fisher-z check in brackets):

| test | n | MDE ρ | variance explained |
|---|---|---|---|
| absence, confirmation half | 679 | **0.110** [0.107] | 1.20% |
| substitution, confirmation half | 2,677 | **0.055** [0.054] | 0.30% |
| substitution, both halves | 5,299 | **0.041** [0.038] | 0.17% |

So the claim is not "we found nothing". It is that any relationship between a graph-derived load
score and how a team reorganises without a player explains **under a third of one percent** of
the variance. That is a falsifiable statement; a bare null is not.

### Fix 3 — phase-split networks

A full-match network gives a player one mean position, which averages away the thing a role is.
Three networks per team-match, split by pitch third, 48 columns instead of 18 — scored
**unsupervised**, against the unsupervised full-match baseline, because the diagnosis at that
point blamed the supervision.

**Failed, and in the opposite direction to the hypothesis.** At k = 4 coarse purity **rose**
from 0.540 to 0.653. Splitting by pitch third is itself spatial, so it encodes location more
finely rather than escaping it. It did improve reliability markedly (0.368 → 0.604): a better
description of *where* players act, not a route out of position.

### Fix 4 — a contrastive encoder

Train for the one property that did validate. Positive pairs are the same player in two
different matches; negatives are everyone else in the batch; batches are N teams × 2 matches so
positives exist by construction. **No position label enters the loss at any point.**

**Purity 0.868 at k = 4** — against the supervised encoder's 0.872. Essentially identical, with
no label anywhere.

### What the sequence actually found

Fix 4 overturns the diagnosis in §3. Supervision was never the cause. Every representation tried
sits on a single trade-off:

| representation, k = 4 | reliability | coarse purity |
|---|---|---|
| `topology+direction` only, unsupervised | 0.349 | 0.518 |
| raw 18 features, unsupervised | 0.368 | 0.540 |
| phase-split, unsupervised | 0.601 | 0.652 |
| supervised on coarse role | 0.804 | 0.872 |
| **contrastive on player identity** | **0.815** | **0.868** |

Across all 25 (representation, k) points measured, k in {4, 6, 8, 10, 12}:
**Spearman(reliability, purity) = +0.7485, p = 1.7×10⁻⁵**.

> **In passing-network terms, what is reproducibly true about a player is their position.** A
> vocabulary can reproduce across matches, or it can be something other than position, but not
> both. Four attempts — different features, different objectives, supervised and unsupervised —
> all landed on the same curve rather than off it.

The earlier reading that unsupervised clustering "escaped" position at 0.54 purity was wrong in
an instructive way: it escaped position by being *unreliable* (0.368), i.e. partly noise. Low
purity was bought with low reproducibility, not with tactical insight.

This is the sharpest version of a result this project has now reached three times — passing
volume is a positional proxy, topology adds +1.00 pp over position, and most recoverable signal
at this granularity is spatial rather than structural. **The limit is the relation, not the
model.** A graph whose only edge is "passed to" describes ball circulation, and ball circulation
is where people stand. Escaping it needs a different relation — off-ball movement or defensive
positioning — which is what tracking data provides and event data does not.

---

## 8. Limitations

- **The vocabulary is 87% its own training signal.** It is a valid, stable, comparable
  description of position-plus-passing-direction. It is not "functional roles specific to that
  team's system", and this document does not call it that.
- **`disruption` is 87.5% volume** inside a team-match. The residualised version is not, and
  neither predicts anything measured here.
- Every role is `central` by the naming rule — no cluster's mean `y` sits more than 12 m from
  the centre line, because a full-match mean position averages a wide player's two flanks. The
  names describe the profiles printed beside them and **validate nothing**.
- The absence test needs ≥10 appearances and ≥5 absences, which admits 1,372 of 2,272 pairs.
  Ever-present players and fringe squad members are both outside it by construction.
- Four leagues of one season is the largest unconfounded panel available, and it is still one
  season. Nothing here separates a property of football from a property of 2015/16.
