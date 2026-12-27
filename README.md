# TacticalGraph

[![CI](https://github.com/enricotazzer/TacticalGraph/actions/workflows/ci.yml/badge.svg)](https://github.com/enricotazzer/TacticalGraph/actions/workflows/ci.yml)

What can the passes of a football match tell you about a team? TacticalGraph turns public event data
into passing networks, possession patterns and predictions, tests every model against a simple
baseline, and shows the result in an app.

**Status: version 1 is complete.** Its last step was a review that found errors no test had caught.
They are fixed, the affected results were recomputed, and several earlier claims were withdrawn:
see [the results](docs/RESULTS_V1.md). What comes next is in [the plan for version 2](docs/ROADMAP_V2.md).

## Open the app

```bash
pip install -r app/requirements.txt      # Python 3.11, no deep-learning libraries
streamlit run app/Home.py
```

It reads the small `demo_data/` bundle in this repository, so it needs no download. The views that
browse single possessions and passes need the pipeline, because that data may not be redistributed.
Before you host the app publicly, read [ATTRIBUTION.md](ATTRIBUTION.md): the data providers set
conditions.

| Page | Question it answers |
|---|---|
| League Baseline | How do 23 competitions differ, and which differences can be trusted? |
| Data and Harmonisation | Do two data providers describe the same game? |
| Player Roles | Who plays like this player? |
| Team Fingerprint | What does each of 80 teams look like? |
| Result Prediction | How do the odds move during a match? |
| Tactical Patterns | Which kinds of possession end in a shot? |
| Team Playbook | Which patterns does a team really use more than others, and where do I watch them? |
| Pass Choice, Decision Inspector | Which pass was available, and which one was played? |
| Limitations | What should I not conclude? |

## What we found

**Teams have recognisable patterns of play.** Eight kinds of possession, 80 teams, 5,760 comparisons
declared in advance and corrected together. To check the method, team names were shuffled between
matches and everything was run again. The first kind of claim is solid, the second is fragile, and
the changes seen under the third are shared by the whole league.

<!-- table:playbook -->
| Kind of claim | Survive correction | Shuffled teams, mean | Shuffled teams, max | Verdict |
| --- | --- | --- | --- | --- |
| Signature: uses a pattern more or less than other teams | 148 | 2.1 | 5 | supported |
| Success: reaches a shot more or less often | 29 | 17.1 | 26 | supported |
| Condition: changes with score, venue or substitutions | 85 | 13.7 | 30 | supported |
| Condition, beyond the league-wide effect | 0 | 0.2 | 3 | not supported |
<!-- /table -->

**Some possessions are far more dangerous than others.** With eight groups, hand-made features find
the dangerous ones better than a neural encoder; with ten or more groups the encoder does better
(Premier League, test matches).

<!-- table:patterns -->
| Representation | Shot rate, best cluster | Shot rate, all chains | Lift | Chains in the cluster |
| --- | --- | --- | --- | --- |
| Hand-made features | 77.7% | 16.0% | 4.86 | 193 |
| GRU encoder | 58.6% | 16.0% | 3.66 | 509 |
<!-- /table -->

**The graph model does not beat a simple regression at predicting the result**, on one league or on
four.

<!-- table:prediction -->
| Log-loss, lower is better | Premier League (10 seeds) | Serie A, across seasons (3 seeds) | Serie A, within season (3 seeds) |
| --- | --- | --- | --- |
| Class frequencies | 1.0913 | 1.0758 | 1.0268 |
| B0: score and minutes left | 0.7969 | 0.7485 | 0.7099 |
| B1: B0 + shots, passes, xT | 0.7916 | 0.7060 | 0.7275 |
| B2: B1 + form and network (boosting) | 0.7760 | 0.7649 | 0.7197 |
| GNN + Transformer, starting from B1 | 0.8054 ± 0.0273 | 0.7340 ± 0.0115 | 0.7495 ± 0.0264 |
| GNN minus B1 | +0.0138, significant in 0 of 10 seeds | +0.0280, significant in 2 of 3 seeds | +0.0219, significant in 0 of 3 seeds |
<!-- /table -->

**Seeing the other players helps to predict whether a pass succeeds, but less than we first said.**
When a pass fails, the data records where it was intercepted, which gives the outcome away. The true
gain lies between the two columns.

<!-- table:completion -->
| Gain from 360 data (log-loss) | Lower bound: before the pass only | Upper bound: with the recorded end point |
| --- | --- | --- |
| Group stage | -0.0086 [-0.0114, -0.0056], AUC 0.624 | -0.0572 [-0.0639, -0.0492], AUC 0.886 |
| Knock-out stage | -0.0081 [-0.0106, -0.0060], AUC 0.631 | -0.0508 [-0.0545, -0.0477], AUC 0.895 |
<!-- /table -->

**What a passing network says reliably about a player is mostly their position.** Four attempts to go
beyond it failed in the same way. The limit is the relation, "passed to", and not the size of the
model. Version 2 tests this with data on off-ball positions.

## Data

| Corpus | Matches | Source | Used for |
|---|---|---|---|
| Premier League 2015/16 | 380 | StatsBomb | Main corpus: roles, prediction, patterns |
| Serie A 2015/16 and 2017/18 | 760 | StatsBomb, Wyscout | Does a model survive a change of provider? |
| La Liga and Ligue 1 2015/16 | 757 | StatsBomb | Team fingerprint, playbook, pooled prediction |
| World Cup 2022 | 64 | StatsBomb with 360 frames | Passes |
| 18 more competition-seasons | 1,639 | StatsBomb | League baseline |

Only 22 of StatsBomb's 80 open competition-seasons are complete, which limits what can be asked:
[DATA_SOURCES.md](docs/DATA_SOURCES.md).

## Run the pipeline

```bash
conda env create -f environment.yml && conda activate tacticalgraph
python -m pip install -e .
cp .env.example .env                     # set DATA_ROOT to a folder with about 5 GB free

python scripts/ingest.py --all --corpus premier_league
python scripts/build_spadl.py --all --corpus premier_league
python scripts/build_networks.py --all --corpus premier_league
python scripts/train_outcome.py --corpus premier_league
python -m pytest -q
```

[REPRODUCE.md](docs/REPRODUCE.md) lists every command behind the published results, module by module.
`socceraction` requires Python below 3.13, NumPy below 2 and pandas below 3; `environment.yml` pins
them. Each report stores the commit that produced it.

## Documents

- [RESULTS_V1.md](docs/RESULTS_V1.md): current results, corrections and limits.
- [ROADMAP_V2.md](docs/ROADMAP_V2.md): the plan for version 2.
- [MODULE0_LEAGUE_BASELINE.md](docs/MODULE0_LEAGUE_BASELINE.md),
  [MODULE2_TEAM_ROLES.md](docs/MODULE2_TEAM_ROLES.md),
  [MODULE3_PLAYBOOK.md](docs/MODULE3_PLAYBOOK.md): the long analyses.
- [REPRODUCE.md](docs/REPRODUCE.md): all commands, in order.
- [LAB_NOTEBOOK.md](docs/LAB_NOTEBOOK.md) and [ROADMAP.md](docs/ROADMAP.md): how each version 1
  conclusion was reached, including the withdrawn ones.

Modules 3 and 4 have two numberings. In the code and in the app, 3 is prediction and 4 is patterns;
the files named `MODULE3_PLAYBOOK` and `outcome_pool` follow the numbering of the original brief,
which has them the other way round.

## Sources

StatsBomb Open Data; Wyscout data from Pappalardo et al. (2019), *Scientific Data* 6:236; SPADL from
Decroos et al. (2019); GraphSAGE from Hamilton et al. (2017).
