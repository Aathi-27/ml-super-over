# ML Super Over - delivery outcome model

Predicts the outcome of a delivery in the death overs as one of seven classes:
`dot, single, double, four, six, wicket, extra`. Scored on macro-F1, so the rare
classes matter as much as the common ones.

Everything here trains on the organizers' provided files only. No outside data is
used, and nothing is hand-labelled.

## Data

Put the organizers' files here:

```
data/real/train.csv          # 2022-2025 seasons
data/real/test.csv           # 2026 season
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

LightGBM 4.x, scikit-learn, pandas, pyarrow, numpy. One CPU is enough.

## The uploaded submission, exactly

The file uploaded for this round was produced by `mso.py` with:

```bash
python3 mso.py --stage features --work out/p --history-rates
python3 mso.py --stage train --rounds 300 --chunk-rounds 80 --tag p --work out/p
python3 mso.py --stage finalize --tag p --work out/p --multipliers-json multipliers_2024.json
python3 mso.py --stage predict --tag p --work out/p
# -> out/p/submission_p.csv  (30,000 rows, ids in sample_submission order)
```

- `--stage train` is resumable: it trains in chunks and keeps the best round by
  validation log loss. The run above used **round 220** of 300 (best round
  1.475933 vs final 1.476702). The remaining rounds did not help.
- `--history-rates` adds the 24 season-safe player-profile columns: **99 features**
  in total.
- `multipliers_2024.json` is the per-class decision rule fitted on the **2024**
  season (from a model trained on 2022-23). It is not fitted on the 2025 holdout
  it is scored against, and `--multipliers-json` makes the code use it as given
  instead of tuning on the holdout.
- Training is deterministic: fixed seed, fixed rounds, no early stopping on the
  final model.

That command sequence reproduces the uploaded file byte for byte
(md5 `4380ea888c0172a18790c1a16eb642da`, 30,000 rows).

On the 2025 season holdout (64,328 rows):

| decision rule | macro-F1 |
| --- | --- |
| argmax, no rule | 0.3925 |
| the 2024 multipliers from `multipliers_2024.json` | **0.4136** |
| multipliers tuned on the holdout itself (upper bound, not usable) | 0.4140 |

Per-class F1 with the 2024 multipliers on the 2025 holdout: dot 0.584, single
0.513, double 0.227, four 0.391, six 0.480, wicket 0.405, extra 0.295.

Splitting the holdout in half, fitting the rule on one half and scoring the
other, gives 0.4161 and 0.4112 (mean 0.4136), so the rule is worth about +0.021
and the vector travels across seasons.

## Why the model looks like this

Two facts about the files drive every choice:

1. **test.csv is one random ball from each of 30,000 different matches**, shuffled,
   with no `match_id`. No feature may depend on neighbouring deliveries: there is
   no "last 6 balls", no partnership, no runs-this-over taken from history.
   Everything comes from what the row itself carries (score, wickets, balls
   remaining, target, batter/non-striker/bowler state, fielders out, pitch, dew,
   field plan, temperature, humidity, parsed `this_over` and `prev_ball`) plus
   joins to `players.csv`, `venues.csv` and `teams.csv`.
2. **test is the 2026 season**, so player skill has to come from career stats and
   from earlier seasons. Player profiles are built per season from strictly
   earlier seasons (smoothed with alpha=25, plus log1p of the count), never from
   the row's own season, and never from its own match.

Validation holds out the whole 2025 season rather than random matches, because
the test season is a future one.

## What did not help (all measured on the same 2025 holdout)

- More capacity: 270, 400, 464 and 500 rounds all landed at or below the 220-round
  model.
- Isotonic calibration before the multipliers: 0.4118 -> 0.4114.
- A doubles specialist with redistribution of its probability: 0.4132-0.4146,
  inside noise, and doubles sit at an information ceiling near 0.25 F1.
- Class-weight power 1.5 instead of 1.0: 0.4142, no change.
- Blending this model with variants trained on different feature sets: +0.0004 at
  best.
- Recency and this-over-history features: no gain.

## Checks before an upload

`predict` prints and enforces: `rows` equal to the sample's row count,
`rows_match_sample`, `nan` 0, `dup_ids` 0, and `labels_ok` (the emitted labels are
a subset of the training label set).

## The general pipeline

`diagnose.py` and `run_real.py` are a schema-agnostic version of the same idea,
kept because they run on any file with the same columns and print the diagnostics
(label share by over, train/test drift, id signal) that were used to decide the
features above:

```bash
python3 diagnose.py --train data/real/train.csv --test data/real/test.csv \
    --sample data/real/sample_submission.csv --work out/real
python3 run_real.py --train data/real/train.csv --test data/real/test.csv \
    --sample data/real/sample_submission.csv --work out/real \
    --config B --total-rounds 300 --budget 100
```

`--config` selects one of four settings in `configs.py`. `mso.py` is the model
that was actually submitted.
