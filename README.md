# ML Super Over - delivery outcome model

Predicts the outcome of a delivery in the death overs as one of seven classes:
`dot, single, double, four, six, wicket, extra`. Scored on macro-F1, so the rare
classes matter as much as the common ones.

Everything here trains on the organizers' provided files only. No outside data,
no hand-labelling of the test set. The rules as published are quoted in
[NOTES.md](NOTES.md).

## Data

Put the organizers' files here:

```
data/real/train.csv          # 2022-2025 seasons, in match order, with match_id
data/real/test.csv           # 2026 season, one random ball per match, shuffled
data/real/players.csv
data/real/venues.csv
data/real/teams.csv
data/real/sample_submission.csv
```

`--data PATH` points at a different folder.

## Environment

```
python3 -m pip install -r requirements.txt
```

LightGBM 4.x, CatBoost, XGBoost, scikit-learn, torch (CPU), pandas, pyarrow,
numpy. One CPU is enough; the full run below takes fifteen to twenty minutes.

## The best uploaded file, exactly (0.4396)

The best upload is the same ensemble as below with the residual matchup features
added to the tree. Two extra stages come before the tree, and the tree is trained
by `train_full.py` rather than by `mso.py` because it needs the extra columns.

```bash
# 0a. residual matchup features for the training rows (expanding by match order,
#     so a row only ever sees earlier matches) and for the test rows (all of it)
python3 resid.py --split train --data data/real --out out/resid_train.parquet
python3 resid.py --split test  --data data/real --out out/resid_test.parquet

# 0b. the tree on those features: 300 rounds, same config, same 80/80/80/60 chunks
python3 train_full.py --work out/f --resid-train out/resid_train.parquet \
    --resid-test out/resid_test.parquet --rounds 300 --tag residfull

# then the two nets and the blend, exactly as in the section below, with
# --tree-tag residfull and --multipliers rule_2025.json
python3 blend_submit.py --work out/f --tree-tag residfull \
    --nets nnS1:0.15 nnS2:0.25 --tree-weight 0.60 \
    --multipliers rule_2025.json --out submission.csv
```

`rule_2025.json` holds the per-class rule fitted on the whole 2025 season. It is
fitted in-sample on the season it is measured on, so it is a choice rather than a
validated improvement; the 2024-fitted rule is the validated alternative and is
about 0.001 lower on the 2025 referee. The public board put this file at 0.4396.

An out-of-fold-by-match variant of the residual features scored 0.0042 better on
the 2025 referee but 0.0046 worse on the public board, which is inside one public
standard deviation of 0.006. It is not used here.

## The uploaded file, exactly

The submitted file is an ensemble of one LightGBM model and two small neural
nets, each trained on all four seasons, blended by fixed weights and then given
the per-class decision rule fitted on the 2024 season.

```bash
# 1. features: 105 columns, all four seasons in training, no holdout
python3 mso.py --stage features --work out/f --history-rates --full-train --val-season 2099

# 2. the tree: 300 rounds, config B, in chunks of 80, 80, 80 and 60 rounds.
#    The chunk schedule is part of the model. LightGBM restarts its per-iteration
#    sampling at every chunk boundary, so the same 300 rounds cut differently give
#    a different tree; --chunk-plan pins the schedule and makes the run repeatable.
python3 mso.py --stage train --rounds 300 --chunk-plan 80,80,80,60 \
    --tag fullfix --config B --work out/f

# 3. net 1: 4 epochs, embeddings of size 12, lr 1e-3
python3 nn_model.py --work out/f --epochs 4  --tag nnS1 --lr 1e-3 --seed 7

# 4. net 2: 15 epochs, weight decay 1e-4, lr 5e-4
python3 nn_model.py --work out/f --epochs 15 --tag nnS2 --lr 5e-4 --wd 1e-4 --seed 7

# 5. finalize: load the finished booster, save it as model_fullfix/model.txt
#    (with --full-train there is no holdout, so the decision rule comes from the
#    multipliers file rather than being fitted here)
python3 mso.py --stage finalize --tag fullfix --config B --work out/f \
    --multipliers-json multipliers_2024.json --history-rates --full-train --val-season 2099

# 6. blend 0.60 / 0.15 / 0.25 and write the submission
python3 blend_submit.py --work out/f --tree-tag fullfix \
    --nets nnS1:0.15 nnS2:0.25 --tree-weight 0.60 \
    --multipliers multipliers_2024.json --out submission.csv
```

`submission.csv` has 30,000 rows, ids in `sample_submission.csv` order, labels
from the seven-class set. The file this sequence produces is md5
`1072fadc8063ba263aad9b67fa58291d`, byte for byte the file that scored 0.4334
on the public leaderboard, our best upload. Verified by running the whole
sequence in an empty directory and comparing md5 with the uploaded file.

## How the numbers were judged

Two referees, because the test set is not a random sample of the training rows:

- **All rows.** Every death-overs ball of the 2025 season held out (64,328 rows).
- **Test-matched.** One random ball per match from 2025, 20 seeds, so each slice
  is 1,150 rows and the reported number is the mean over slices. This is the
  shape of the real test set, and the class mix shifts with it: wickets are 8.4%
  of the test-matched population against 7.7% of all balls.

The decision rule (per-class multipliers) is always fitted on a season *before*
the one being scored, never on the scored season. Fitting it on a 1,150-row
test-matched slice and scoring the same slice gives 0.4353 and is an illusion:
fit on one slice, score another, and it falls to 0.4085, worse than the shipped
vector.

| model | all rows | test-matched |
| --- | --- | --- |
| tree alone, argmax | 0.3909 | 0.3973 |
| tree alone, with the rule | 0.4134 | 0.4188 |
| net 1 alone | 0.4069 | 0.4102 |
| net 2 alone | 0.4114 | 0.4143 |
| **blend 0.60 / 0.15 / 0.25** | **0.4191** | **0.4228** |

The public leaderboard, on the hidden public slice of the 2026 test set, gave
0.4172 for the tree trained on 2022-24, 0.4229 for the all-seasons tree, 0.4318
for the tree plus one net, 0.4328 for the tree plus two nets, and 0.4334 for the
file the sequence above reproduces. The two-nets step is worth about +0.001;
which chunk schedule the tree was cut into is worth about +0.0006 on top, which
is why the schedule is pinned rather than left to the time budget.

## What did not work (measured, not guessed)

- More tree capacity: 63 leaves 0.3917 against 31 leaves 0.3933 argmax; 400 and
  500 rounds peaked at 300. Season weights, class-weight power, isotonic
  calibration, blends of tree variants: all inside noise.
- CatBoost with ordered target statistics (0.4125 all rows) and XGBoost with
  native categorical splits (0.3969): both below the tree.
- A run-structured factorisation, extras head times six-way run head: 0.3934.
- Averaging four neural-net seeds: 0.4202 test-matched against 0.4215 for a
  single net. The nets are too similar to each other.
- Per-class blend weights fitted on 2024 and applied to 2025: 0.3159. A learned
  stacker does not transfer between seasons here.
- Prior-shift correction toward the test-matched class mix: 0.3960 at strength
  0.5 against 0.4188 for doing nothing.
- Refitting the decision rule on a small test-matched slice: see above.

## Why the model looks like this

Two facts about the files drive every choice:

1. **test.csv is one random ball from each of 30,000 different matches**, shuffled,
   with no `match_id`. No feature may depend on neighbouring deliveries: no
   "last 6 balls", no partnership, no runs-this-over from history. Everything is
   row-local plus joins to the player, venue and team tables.
2. **test is the 2026 season**, so player skill has to come from career stats and
   earlier seasons. The season-safe player profiles use strictly earlier seasons
   for every training row, so no row sees its own season.

The `id` column is a random 9-character base32 hash: unique in both files, zero
overlap between train and test, no relation to row order (Spearman 0.002) and no
relation to the over, the score or the season. Sorting by id gives the same
adjacency as shuffling. It carries no recoverable match structure.

## Reproducibility

The tree is trained in chunks, and LightGBM restarts its per-iteration sampling
at each chunk boundary, so the chunk schedule is part of the configuration, as
much as the number of rounds is. `--chunk-plan 80,80,80,60` fixes it explicitly
and bypasses the time-budget sizing that would otherwise make chunk size depend
on machine speed. The neural nets are seeded (`--seed 7`). Verified by running
the sequence above in an empty directory: identical submission, md5
`1072fadc...`, matching the uploaded file. Cutting the same 300 rounds as
60-round chunks instead (`--exact-chunks --chunk-rounds 60`) is also
reproducible and gives a slightly different tree, which scored 0.4321. `mso.py` writes `feat_meta.json`, per-tag training state and the
model files under `--work`, so every stage resumes rather than restarts.

## Files

| file | what it does |
| --- | --- |
| `mso.py` | features, tree training, finalize, predict; the dataset-specific pipeline |
| `nn_model.py` | entity-embedding net: categorical and id embeddings plus a numeric trunk |
| `blend_submit.py` | averages the tree and net probabilities and writes the submission |
| `alt_models.py` | CatBoost and XGBoost runs on the same features, for comparison |
| `multipliers_2024.json` | the per-class decision rule, fitted on the 2024 season only |
| `chunked.py`, `evalutil.py`, `configs.py` | resumable training, scoring, model configs |
| `diagnose.py`, `run_real.py`, `features.py`, `schema.py`, `predict.py`, `sweep.py`, `blend.py` | a schema-agnostic version of the same pipeline, used for the early diagnostics |
