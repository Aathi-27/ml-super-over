# ML Super Over - delivery outcome model

Predicts the outcome of a delivery in the death overs as one of seven classes:
`dot, single, double, four, six, wicket, extra`. Scored on macro-F1, so the rare
classes matter as much as the common ones.

Everything here trains on the organizers' provided files only. No outside data is
used, and nothing is hand-labelled.

## Environment

```
python3 -m pip install -r requirements.txt
```

One CPU is enough. A full run is a few minutes.

## Data

Put the organizers' files here:

```
data/real/train.csv
data/real/test.csv
data/real/sample_submission.csv
```

The code discovers the column names itself; nothing is hard-coded to a specific
header. Missing derivable fields (balls remaining, cumulative score, wickets,
legal balls before) are derived from what is present.

## Reproduce the submission

```bash
# 1. what is actually in the files: schema, label share by over, drift, id signal
python3 diagnose.py --train data/real/train.csv --test data/real/test.csv \
    --sample data/real/sample_submission.csv --work out/real

# 2. train + predict. Repeat the same command until it prints DONE; every stage
#    is recorded in out/real/state.json and resumes where it stopped.
python3 run_real.py --train data/real/train.csv --test data/real/test.csv \
    --sample data/real/sample_submission.csv --work out/real \
    --config B --total-rounds 300 --budget 100

# 3. the submission is out/real/submission_B.csv
```

The final upload was produced by exactly step 2 with `--config B`, `--total-rounds 300`,
`--val-frac 0.2`, seed 7 (the defaults in the code). Training is deterministic:
fixed seed, fixed number of rounds, no early stopping on the final model, and the
per-class multipliers are fitted on the validation slice only.

`--config` selects one of the four settings in `configs.py` (A, B, C, D).
`--drop-feature-groups career+form` runs the same pipeline without player-history
features.

## What the pipeline does

1. `diagnose.py` - schema discovery, label distribution by over, train/test
   drift, and whether the player/team/venue columns carry signal or look random.
2. `run_real.py`
   - **inspect**: maps the raw headers onto a canonical schema, saves the frame,
     infers the label encoding (class names or integer codes), checks ids against
     the sample submission.
   - **features**: filters training rows to the over/innings range the test file
     covers, splits by match (time-ordered when a date column exists), and builds
     76 features: match state, pressure, within-innings momentum, batter/bowler
     career rates shrunk toward priors, head-to-head, recent form, venue and team
     rates, and interactions. Every player-history feature is
     leave-one-match-out, so a training row never sees its own outcome.
   - **train**: LightGBM multiclass with class-balanced weights, trained in
     chunks, best round kept by validation log loss.
   - **finalize**: per-class multipliers tuned on the validation slice to
     maximise macro-F1.
   - **predict**: writes the submission in the sample's exact shape and prints
     the checks (row count vs sample, NaN labels, duplicate ids, label values,
     class counts).


## The model used for this dataset (mso.py)

`mso.py` is written for these files specifically:

```bash
python3 mso.py --stage all --rounds 300 --budget 100   # repeat until DONE
```

Why it exists: in this competition the test file is **one random ball from each of
30,000 different matches**, shuffled, with no `match_id`. So no feature may depend
on neighbouring deliveries - there is no "last 6 balls", no partnership, no runs
this over from history. Everything comes from what the row itself carries: score,
wickets, balls remaining, target, batter/non-striker/bowler state, fielders out,
pitch, dew, field plan, temperature, humidity, a parsed `this_over`, `prev_ball`,
and joins to `players.csv` (career strike rate, average, economy, bowling SR, role,
hand, style, debut season), `venues.csv` (boundary size, altitude, dew-prone) and
`teams.csv`. Career stats matter because the 2026 season has players who never
appear in the training seasons.

Validation holds out the 2025 season rather than random matches, because the test
season is a future one.

## Checks before an upload

`rows_match_sample` true, `nan_labels` 0, `dup_ids` 0, and the emitted label
values equal to the training file's label values.
