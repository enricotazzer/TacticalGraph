# Module 3 (brief numbering) — the team playbook, and the multiplicity it survives

> **Superseded figures.** This analysis was written before the final review of version 1. Its counts
> (290 surviving claims in 70 teams, 198,441 chains) used chains that mixed both teams and tests that
> treated chains as independent. The current counts are in
> [RESULTS_V1.md](RESULTS_V1.md#team-playbook). The reasoning about multiple comparisons and the
> permutation control still holds, with one change: the control is now judged per kind of claim.

The brief asks for pattern usage compared by game state, venue and substitution timing, a
per-team playbook of recurring patterns, and event timestamps for video review. What makes this
different from Module 4's existing corpus-level clustering is not the analysis — clustering,
conditioning, comparing a rate against a population are all routine. It is the volume of
comparisons a *playbook* implies. Eighty teams, eight clusters, seven condition levels:
uncorrected, roughly 288 of 5,760 cells fire by chance alone. **A playbook shipped without a
stated correction is a list of coincidences with a coach's name on it**, and that risk is what
this document is organised around.

Built on the same four-league pool Module 2 uses — **1,517 matches, 80 teams, 198,441 chains**,
base shot rate 14.5%.

---

## 1. Setup

| | |
|---|---|
| Corpora | `premier_league`, `serie_a`, `la_liga_2015_2016`, `ligue_1_2015_2016` |
| Season / provider | 2015-2016, StatsBomb — `serie_a` contributes **only** its StatsBomb partition |
| Split | the pooled matchweek split Module 2 uses |
| Chains | 198,441, base shot rate **0.1452** |
| Clusters | **k = 8** — the value already published for the primary corpus, **not re-selected** |

**k is carried forward, deliberately.** Re-tuning k after this module's results are visible
would be a free parameter chosen with the answer in hand — the same trap Module 2's role
vocabulary selection was built to avoid, applied to a different knob.

**Conditions**, all derivable from data already in the corpus:

| condition | levels | source |
|---|---|---|
| game state at chain start | winning / drawing / losing | goals strictly *before* `start_minute` — a chain is never labelled by the goal it produces |
| venue | home / away | the fixture list |
| substitution timing | before / after the team's first change | the reconstruction Module 2 built and validated (median error −1.8′/+1.3′ against the action stream) |

---

## 2. The family, declared before any p-value existed

| block | question | tests |
|---|---|---|
| signature | does team T use cluster c more than the other 79 teams? | 80 × 8 = 640 |
| conditional | within team T, does usage of cluster c shift under one condition level vs the team's own other levels? | 80 × 8 × 7 = 4,480 |
| success | does cluster c's shot rate for team T differ from the population's on the same cluster? | 80 × 8 = 640 |
| **TOTAL** | | **5,760** |

Every test in the family is counted, including cells later excluded for size — excluding them
from the *count* rather than from the correction would understate how many chances the family
had to be wrong. Measured on the pooled data: **0 of 5,760 cells fall under the 30-chain
minimum** (the single-league estimate used in planning was 1 of 60; at four-league scale every
cell clears it comfortably).

**Benjamini-Hochberg at q = 0.05**, applied once over the whole family — not once per block,
which would let each block spend its own 5% budget and leave the effective rate across the
playbook higher than advertised. Every test uses a two-proportion z-test (pooled), vectorised
as team-by-cluster crosstabs rather than looped, since every tested cell clears the 30-chain
minimum where the normal approximation is standard.

**Result: 290 of 5,760 tests survive (5.0%), covering 70 of 80 teams.**

| block | surviving |
|---|---|
| signature | 148 |
| conditional | 130 |
| success | 12 |

---

## 3. The negative control, and the bug it caught

A shuffled corpus has no team signatures. If the surviving count after correction does not
collapse toward the nominal FDR rate on team-shuffled data, the family is measuring the
correction procedure rather than real structure.

### The first version failed this check by construction

`permute_team_labels`'s first implementation swapped team identity **for a whole season at
once** — team 24's entire 38-game record exchanged with team 31's, one mapping per league. This
is a bijection on labels. A bijective relabeling cannot change the *multiset* of p-values a
family produces; it only changes which team_id each p-value is attached to. Run 30 times with
30 different random seeds, it reproduced the real result — **290 of 5,760 surviving** — exactly,
every time. That is not a weak signal; it is definitive proof the permutation was not permuting
the thing the family actually tests.

### The fix, and what it changes

Team identity is now shuffled at **team-match granularity**: one game's worth of one team's
chains is the unit that moves, reassigned to a random label drawn from that league's own
team-match pool, never across leagues (which would manufacture a spurious league-identity
signal on top of any real team signal — the same season/provider confound Module 0 spent a
whole module guarding against).

This is not free of every artefact, and the one that remains is stated rather than hidden. A
uniform permutation of ~760 team-match slots can occasionally send both of one game's two slots
to the same new label — roughly a 1-in-20 chance per game, ~19 of 380 games in a league —
merging two team-matches into one larger group. Each real team_id's **total** chain count is
exactly preserved regardless (it is the same multiset of slots, only reordered); what can shift
is how many distinct groups that total is spread across. Measured on the real pool: **0 cells
excluded by the 30-chain minimum in every one of 50 permutation draws**, identical to the real
run, so this has no measured effect on validity.

### The result

| | real | permuted (50 draws) |
|---|---|---|
| surviving count | **290** | mean 67.5, max 117 |
| surviving fraction | 5.0% | mean 1.2% |

Real survival sits **above every single one of 50 permuted draws**. This is the check that
makes the 290 surviving claims a finding rather than an artefact of the correction procedure.

---

## 4. Coherence: do the clusters describe more than the coordinates that built them?

Clustering is fit on the 14 purely geometric `CHAIN_FEATURES` in `features.chains` — no action
identity, no sequence information. That makes a chain's **action-type sequence** a genuinely
held-out signal: if chains grouped by geometry also share action-type grammar more than chance,
the clusters carry information beyond the spatial aggregates that produced them.

**The first token of every chain is dropped before this check.** `started_with_set_piece`, one
of the fourteen clustering features, is a direct function of the first action's type — keeping
it would let a clustering input leak into a check meant to be independent of all of them.

Each chain is represented as a normalised action-type bigram profile (13 comparable types, 169
possible bigrams). Matched similarity is a chain's cosine to its own cluster's leave-one-out
centroid; shuffled similarity is the same chain against a random *other* cluster's centroid —
mirroring `eval.clustering.half_season_stability`'s matched-vs-shuffled design from Module 2.

| | value |
|---|---|
| matched cosine | **0.865** |
| shuffled cosine | 0.851 |
| lift | **0.014** |
| label-permutation null (150 draws) | mean ≈ 0, p = 0.0066 |

The lift is small in absolute terms — clustering on pure geometry recovers only a modest amount
of action-grammar structure — but it is statistically robust: every one of 150 label-permutation
draws produced a lift near zero, while the observed lift did not. **Reported as what it is: a
real but modest effect**, not oversold as strong evidence the clusters are tactically rich.

---

## 5. The playbook — descriptive only

**No counter-tactics are generated.** The playbook reports which patterns a team over-uses
relative to the 80-team population, under which conditions, and which of those carry an
elevated shot rate. Nothing in this corpus records whether a specific counter would have
worked, and generating one would be model output dressed as coaching advice with no way to
validate it — the same lesson Module 2 drew after its own load-bearing claim failed a
well-powered test.

Every row of the shipped `module3_playbook.parquet` carries the team, the pattern, which block
produced it, the condition and level (for conditional rows), the rate on both sides of the
comparison, the direction (`over`/`under`), the lift, and the raw and BH-adjusted p-values —
so a reader can audit the claim rather than take the label on trust.

**Video review.** `module3_pattern_timestamps.parquet` (built locally, not in the repository)
carries `corpus, game_id, team_id,
possession_id, period_id, start_minute, end_minute` for every chain instance behind a surviving
**signature** claim (conditional and success rows reuse the same instances, so shipping all
three would triple the table with no new chains). **Stated plainly:** StatsBomb open data ships
no video and no broadcast timecode, so these are match-clock timestamps for a coach's own
footage, not a deep link — the same admission Module 6's decision inspector already makes.

---

## 6. What this corpus cannot support

- **Pressing triggers.** Out-of-possession behaviour. `docs/ROADMAP.md` already measured that a
  defensive layer is not buildable from event data (median 3–4 out-of-possession events per
  player); this module does not repeat that attempt.
- **An era comparison.** Module 0's finding stands: exactly one complete men's league season
  exists in the open corpus. A **league-vs-league** comparison (4 leagues × 8 clusters = 32
  cells) is reported instead, and it carries Module 0's drift-gate verdict for cross-league
  claims on this data — not every metric on that axis survives Module 0's own comparability
  gate, and this module does not re-litigate that verdict.

---

## 7. Limitations

- The family's power depends on chain volume per cell; 0 of 5,760 cells were excluded at
  four-league scale, but a single-league playbook would exclude some (1 of 60 estimated for the
  Premier League alone on the game-state axis).
- BH controls the **expected** false-discovery rate among the 290 surviving claims, not a
  guarantee about any individual one — a q-value of 0.049 is a claim about the batch, not a
  certificate for that specific pattern.
- The substitution condition uses the reconstructed timing validated in Module 2 (median error
  under 2 minutes); a team-match with no substitution is coded "before" throughout, since there
  is no "after" state to assign.
- Coherence measures **grammar similarity**, not tactical sense. A human review sheet
  (`scripts/review_patterns.py --pool`) is prepared for the pooled clustering with the verdict
  column left blank — a coherence *rate* needs a person and is not fabricated here.
