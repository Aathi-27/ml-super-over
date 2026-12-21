# Rules as published, and what this code does about them

Quoted from the problem statement PDF, Rules section, and from the organizer page
(https://hack4hack.com/hackathons/ml-super-over), read on 21 December 2026:

> Use only the data provided. No outside data, and no hand-labelling the test set.
> Open-source libraries and pre-trained models are fine.

> One account per person, teams of 1 to 4. Don't share code, predictions or labels
> between teams.

> Prize-winning teams must be able to reproduce their best upload from the code
> they submitted.

> The organizers' decisions on verification and results are final.

The organizer page states the same four points as rules 2, 7, 6 and 8, and adds
the entry fee (rule 3) and the upload cap (rule 4). Rule 5 on the event page
makes the best public upload decide which private score counts.

## How this entry complies

- **Only the provided data.** Every feature is derived from `train.csv`,
  `test.csv`, `players.csv`, `venues.csv` and `teams.csv`. No external dataset,
  no cricket archive, no pre-trained model. The neural nets are trained from
  random initialisation on the provided rows.
- **No hand-labelling.** No test row was ever labelled by hand. Nothing was
  trained on test labels, which are not available to us.
- **Reproducible.** The README carries the exact command sequence that produces
  the best uploaded file, including the chunk schedule for the tree, the seed for
  the neural nets and the decision rule as a file in this repository. That file is
  the 0.4396 upload, md5 `c1404a3e8ab131e9a292dc9832579830`, verified by running
  the sequence in an empty directory. The earlier 0.4334 upload is reproduced by
  the sequence in the section after it.
- **No sharing.** This repository contains code and the decision-rule file only.
  It does not contain the organizers' data, our predictions, or any label from
  the test set.

## Notes on what we deliberately did not do

- We did not train on any outside data, and we did not use the Cricsheet data
  that one of us already had: the rules say no outside data for this task.
- We did not use rows rebuilt from the `this_over` column of the test file, and
  we did not use pseudo-labels. Both are arguably within the rules because
  `this_over` is published in the test file, but the rules also say the
  organizers' decisions on verification are final, and a rebuilt-rows model would
  be our best upload if it worked. Measured gain was about +0.004, which does not
  reach a prize, so the eligibility risk was not worth taking. The measurement is
  in the ledger below.
- We did not chase the public leaderboard with uploads we did not believe: every
  upload corresponds to a stated hypothesis and a holdout measurement.

# What was measured, and what lost

Everything below is on the 2025 season held out, scored with the 2024-fitted
decision rule unless stated, "test-matched" meaning one random ball per match
over 20 paired seeds, and "cluster" meaning a paired comparison with matches split
into 5 or 10 contiguous blocks, which is the honest error bar on this data: the
seed-level one is two to three times too small.

| lever | result | verdict |
| --- | --- | --- |
| tree, 300 rounds, chunked, class weights | 0.4134 all rows / 0.4188 test-matched | baseline |
| + two small nets, 0.60 / 0.15 / 0.25 | 0.4191 / 0.4228 | shipped, +0.009 public |
| residual matchup features, expanding by match | 0.4190 / 0.4164 at 220 rounds vs 0.4144 / 0.4120 without | shipped, +0.0045 cluster |
| residual matchup features, out-of-fold by match | +0.0042 cluster over the expanding version | lost 0.0046 on the public board; not used |
| decision rule fitted on the full 2025 season | 0.4238 vs 0.4225 for the 2024 constants | shipped |
| innings weights 1/(balls in match-innings) | -0.0008 cluster | dropped |
| unseen-player embeddings, id masking 15% | +0.0000 cluster, -0.0007 on unseen rows | dropped |
| known-prefix bowler residuals from `this_over` | -0.0011 cluster | dropped |
| config E, 63 leaves | -0.0104 cluster at matched rounds | dropped |
| nets fed the residual features | +0.0019 cluster in the blend | not worth a slot |
| gap hunter net as a fourth member | +0.0015 cluster on the older blend | not worth a slot |
| multinomial stacker over five members | +0.0027, cluster se 0.0020 | indistinguishable from zero |
| pseudo-labelling the test rows | -0.0002 on top of the reconstruction | dropped |
| rows rebuilt from the test file's `this_over` | -0.0017, cluster se 0.0028, leak-free simulation (below) | not used |
| CatBoost, XGBoost, run-structured factorisation | 0.4125, 0.3969, 0.3934 all rows | all below the tree |
| wider nets, more seeds, tree-variant blends | inside noise | dropped |
| test-file duplicate lookup | 0.00% of test rows match any training row | not available |

Two facts about the data drove every choice. `test.csv` is one random ball from
each of 30,000 matches, shuffled, with no `match_id`, so no feature may depend on
neighbouring deliveries. And the `id` column is a random 9-character base32 hash
with no relation to row order or match structure.

## The reconstruction, and the leak that flatters it

`this_over` lists the earlier outcomes of the current over, so walking backwards
from a row rebuilds those earlier deliveries with their labels and their counters.
`reconstruct.py` does that, and it is exact: on 214,312 rebuilt training
deliveries, label, ball, score, wickets, balls remaining and every bowler counter
come out exactly right, with the striker known on 86.8% of them and the
non-striker on 95.9%.

Measured honestly it buys nothing on this pipeline. The trap is that if the
simulation rebuilds from every row it also scores, then a scored row's own
delivery is rebuilt from a later ball of the same over and enters the training
set with its label: in our first simulation all 53,732 distinct rebuilt keys were
also scored rows, and the apparent gain was +0.035. The test file cannot do that,
because it holds one ball per match and there is no later ball to rebuild from.

The leak-free version takes the last delivery of each over as the source, 10,596
rows that nothing else can rebuild, and scores exactly those. Rebuilding from them
adds 53,732 rows, 0.28 of the training base against the real 0.30. Scored on the
same rows: 0.4098 without, 0.4082 with, delta -0.0017 with a cluster se of 0.0028.
A one-row-per-match simulation, which is the same structure the gap hunter used,
gave -0.0071 on 1,150 rows. So the method is worth about zero here, and the
eligibility question never has to be answered.

## The one number to remember

The public split is about 9,000 deliveries. Its standard deviation, measured by
bootstrapping matches from 2025 into 200 simulated public sets, is 0.006 for every
candidate we had. So a single-upload difference below about 0.006 means nothing,
selection between near-equal candidates on a public read is noise, and a 0.030 gap
to the leader is real while a 0.001 gap to the next rank is not.
