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
the entry fee (rule 3) and the upload cap (rule 4).

## How this entry complies

- **Only the provided data.** Every feature is derived from `train.csv`,
  `test.csv`, `players.csv`, `venues.csv` and `teams.csv`. No external dataset,
  no cricket archive, no pre-trained model. The neural nets are trained from
  random initialisation on the provided rows.
- **No hand-labelling.** No test row was ever labelled by hand. Nothing was
  trained on test labels, which are not available to us.
- **Reproducible.** The README carries the exact command sequence that produces
  the uploaded file, including the seed for the neural nets and the chunk size
  for the tree, and the decision rule is a file in this repository.
- **No sharing.** This repository contains code and the decision-rule file only.
  It does not contain the organizers' data, our predictions, or any label from
  the test set.

## Notes on what we deliberately did not do

- We did not train on any outside data, and we did not use the Cricsheet data
  that one of us already had: the rules say no outside data for this task.
- We did not tune the decision rule on the scored season, and we did not refit it
  on small validation slices, because both produce numbers that do not survive
  the move to a different slice.
- We did not chase the public leaderboard with uploads we did not believe: every
  upload corresponds to a stated hypothesis and a holdout measurement.
