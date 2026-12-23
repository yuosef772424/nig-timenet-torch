# Round HOLDCOIN (2026-12-23, before any training): does MASTER earn on coins it was not trained on?

In the exam (`docs/results/masterens-exam-001.md`) the frozen MASTER earned +0.010 a day on the sealed coins, less than on all of 60 random open sets of the same size
(mean +0.037), and nothing on the long leg. The open coins were in its training up to half a year before each test quarter, the sealed coins never. Either having been
trained on matters, and then every earlier number on open coins is too high for a new coin, or the sealed coins are another kind of coin, or it is chance.
Only open coins and days before 2026-07-01 are used. The owner ordered the round on 2026-12-23.

## Design
- The 747 open coins are split into five fixed random folds (`fold_of`, seed 2026). Five trainings (seed 6), each without one fold: its coins are in no training row, no input
  scaling and no market column. All coins of a day are scored together, as in the exam. Otherwise Round MASTERENS word for word; 16 quarters, 80 in all.
- UNSEEN: each coin gets its rank from the one model that never saw it. SEEN: from a model that did (1, 2, 3, 4 folds on; the P&L of the four is averaged).
  Both come from the same five trainings, trade the same coins with the same book (10 % a side, 0.08 %, funding), and see training sets of the same size.
- Runner `lab/xs/xs_master.py --seed 6 --hold K`; reader `lab/xs/xs_hold.py`, once, when all 80 quarters are there.

## The rule (four years, net in % a day, 5-day blocks)
- **SEEN COINS PAY MORE:** the CI90 of SEEN - UNSEEN is above 0 and UNSEEN earns at most half of SEEN. Then earlier results on open coins are too high, and from here on a
  model is judged on held-out coins only.
- **UNSEEN COINS PAY:** the CI90 of UNSEEN is above 0 and the CI90 of the difference reaches 0 or below. Then having been trained on does not explain the exam.
- **UNDECIDED:** anything else.
Information only: both spans, the two legs, the rank IC, the four SEEN signals one by one.

A single model scores each coin here, not the mean of four, so both numbers should lie a little below +0.053. The four years have been read many times; this round compares
two readings of the same models and does not show again that MASTER earns.

## The lead's expectation
SEEN COINS PAY MORE one in four, UNSEEN COINS PAY one in two, UNDECIDED one in four. The inputs hold no coin name and are free of the price level, so I see no easy way to
remember a coin.

## Correction (2026-12-23 21:22 UTC, before any fold was finished)
Bitcoin is in fold 4 and Ether in fold 3, and MASTER's market columns use both as indices. They stay there in every fold; they are held out of the training rows, the scaling
and the market average like any other coin. Fold 4 had stopped at this before its first epoch. Folds 0 to 2 are not affected.
