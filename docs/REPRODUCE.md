# Reproduce every published result

Set up the environment as in the [README](../README.md), with `DATA_ROOT` pointing to a folder
with about 8 GB free. Run the blocks in order. The commands work in bash and zsh.

## 1. Data and networks

```bash
for c in premier_league serie_a la_liga_2015_2016 ligue_1_2015_2016; do
  python scripts/ingest.py --all --corpus $c
  python scripts/build_spadl.py --all --corpus $c
  python scripts/build_networks.py --all --corpus $c
  python scripts/build_networks.py --all --windowed-only --open-play --corpus $c
  python scripts/run_centrality.py --corpus $c
done
python scripts/validate_harmonization.py
python scripts/tune_possession.py
```

The league baseline uses 19 more competition-seasons. `python scripts/audit_coverage.py` lists them;
each needs the `ingest.py` and `build_spadl.py` steps.

```bash
python scripts/audit_annotation_drift.py
python scripts/build_league_baseline.py
```

## 2. Roles and team fingerprint

```bash
for s in 0 1 2; do
  python scripts/train_roles.py --corpus premier_league --seed $s
  python scripts/train_roles.py --corpus serie_a --split cross_season --seed $s
done
python scripts/build_team_roles.py
python scripts/repair_team_roles.py
```

## 3. Result prediction

```bash
for s in 0 1 2; do
  python scripts/train_outcome.py --corpus serie_a --split cross_season --seed $s
  python scripts/train_outcome.py --corpus serie_a --split within_season --seed $s
done
for s in 0 1 2 3 4 5 6 7 8 9; do
  python scripts/train_outcome.py --corpus premier_league --seed $s
  python scripts/train_outcome.py --corpus premier_league --seed $s \
    --node-features volume+direction --tag direction
done
python scripts/compare_node_features.py --corpus premier_league
python scripts/estimate_ceiling.py --corpora premier_league serie_a
```

`compare_node_features.py --pooled-config` prints the options of the two secondary runs with a
configuration chosen over all seeds.

Four leagues together, about 8 CPU hours. The last run of the four is the negative control.

```bash
pool() { python scripts/train_outcome_pool.py --checkpoint-weights uniform "$@"; }
pool --seeds 0 1 2 3 4 5 6 7 8 9
pool --seeds 0 1 2 3 4 5 6 7 8 9 --corpora confirmation
pool --seeds 0 1 2 3 4 5 6 7 8 9 --corpora confirmation --node-features volume+direction
pool --seeds 0 1 --permute-labels
python scripts/aggregate_outcome_pool.py
```

## 4. Patterns and playbook

```bash
python scripts/train_patterns.py --corpus premier_league
python scripts/train_patterns.py --corpus serie_a --split cross_season
python scripts/train_patterns.py --corpus serie_a --split within_season
python scripts/build_playbook.py --family-permutations 50 --coherence-permutations 150
```

## 5. Passes with 360 data

```bash
python scripts/ingest.py --corpus world_cup_2022 --statsbomb
python scripts/build_spadl.py --corpus world_cup_2022 --provider statsbomb
python scripts/measure_360_coverage.py --corpus world_cup_2022
python scripts/build_pass_options.py --corpus world_cup_2022
for split in group_stage tournament_stage; do
  for s in 0 1 2; do
    python scripts/train_pass_completion.py --split $split --seed $s
    python scripts/train_pass_policy.py --split $split --seed $s
  done
done
```

The version 1 reports name commit `bac2c16`, with uncommitted changes. The history was rewritten in
December 2026 to remove event-level samples, and that commit is now `fc259df`.

## 6. App data and documents

```bash
python scripts/export_demo_bundle.py --corpus premier_league
python scripts/render_tables.py
python -m pytest -q
python scripts/check_app_pages.py
```

## 7. Tracking data (version 2)

Independent of the blocks above. About 5 GB of downloads and derived files; one match is processed
at a time.

```bash
python scripts/download_tracking.py --source all
python scripts/build_tracking.py --source all
python scripts/check_tracking_reader.py --match J03WOH
python scripts/audit_tracking.py
python scripts/render_tables.py
```

The local viewer of one or more matches, opened with a double click:

```bash
python scripts/build_tracking_viewer.py --source idsse --match J03WOH
python scripts/build_tracking_viewer.py --source skillcorner --match 1886347
```
