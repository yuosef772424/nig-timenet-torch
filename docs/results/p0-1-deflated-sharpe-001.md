# P0-1: E5 maker is real before selection (PSR 0.996) but does not survive the number of trials (DSR 0.33 at N = 100, 0.60-0.68 at the effective N of about 20)

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, "Round P0-1" (2026-12-11 01:20 UTC, commit
6bd9043, before any of it was computed).
Status: FINAL. The reference fails its rule.

Runs:
- `readers/dsr.py` on the T4 runtime, CPU only, while Y365d trained; output `logs_night/p01_dsr.txt`.
- The sensitivity lines (net books only, effective N) were added by a scratch script (not in the repo) whose output is
  appended to the same file; they are counted for nothing.

## Pre-registered rules
| group (E5 maker, per day, 7 folds, T = 1246 days) | SR / day (year) | skew / kurt | DSR at N = 100 | verdict |
|---|---|---|---|---|
| q0123 (four seeds) | +0.0727 (+1.39) | +0.72 / 11.2 | 0.326 | fails (needs 0.95) |
| Y365x2 (two seeds) | +0.0673 (+1.29) | +0.15 / 6.5 | 0.262 | fails |

- V, the cross-trial variance: 24 day files x 72 books = 1728 books, SR / day mean +0.060, sd 0.0337, max +0.183.
- SR0, the expected best of N null trials, per day: 0.053 (N 10), 0.070 (30), 0.085 (100), 0.098 (300), 0.110 (1000).
- Every SE seed alone and pair fails too (DSR at N = 100: 0.20-0.32). K10 taker is far below (0.01-0.14).

Counted for nothing (sensitivity):
- Net books only (no gross): 1152 books, SR sd 0.0316.
  - The mean day correlation between books is 0.34. The effective N by eigenvalue entropy is 19.6 of 1092 books.
  - At that N the DSR of q0123 is 0.675 (N 20); of Y365x2 0.600.
- Without any selection (SR0 = 0, the probabilistic Sharpe): q0123 0.996, Y365x2 0.991.
- y128's day file holds only 324 days (an early partial reading), so its DSR (0.81) is not comparable. Not used.

## What the model learned
- E5 maker has an edge that estimation noise alone would rarely produce (PSR 0.996: a t-statistic of about 2.6).
- But we looked at about 1100 net book variants. Their SR spread (sd 0.032 per day) is almost exactly the spread that
  estimation noise gives on 1246 days (1 / sqrt(T) = 0.028). So the spread between our books and arms looks like noise,
  and the best of them is expected to sit near E5's level even if none had an edge.

## Where it is right and where it fails
- It is right on the level: every seed, pair and quad has SR / day 0.062-0.073, so the edge does not depend on the seed
  (the drawdown does; Round SE).
- It fails on the margin: to pass at N = 100 the book needs SR / day of about 0.13 (a yearly SR of about 2.5), about
  1.8 x what it has. At the effective N of about 20 it needs about 0.11.

## The samples it failed on
Not a per-sample reading: the failure is of the whole series against the selection bar. The tails (kurtosis 6-18)
lower the DSR further; a seed's kurtosis rises with its worst days (s4: 18.4).

## Bias
- V may be overstated: the books differ in design (rel / abs, E / K, horizons), so part of their spread can be real.
  Against that, the spread matches pure estimation noise, which is what the test assumes.
- N may be understated: the arms of the TF project and the forest are not counted.

## Selective use
Nothing to select: the verdict is about how much the past history can prove, not a rule to apply.

## Why it failed
One named cause: **the series is too short for its Sharpe after this many trials.** A yearly SR of 1.3 needs about
(1.645 / 0.07)^2 = 550 fresh days to show PSR 0.95 even with N = 1. The post-seal data since 2026-10-01 are about
70 days: they can catch a collapse, but they cannot confirm the edge.

## Next hypotheses
1. Raise the SR, not the mean: the ensemble (Round SE) lowers the variance. A second book with low correlation to E5
   (X3 crowding, K10) adds independent bets. The wider universe (more coins per bar) narrows the day's spread.
2. Count trials from now on: every new arm adds to N. An arm is adopted only if its DSR at the then current N, with this
   V, is >= 0.95, or if it beats the reference on fresh data.
3. P0-2 (the post-seal test) stays, read once, as a collapse check (mean > 0 and no drawdown beyond the history's
   worst), not as a proof.
4. Paper trading adds fresh days at no trial cost: start it early, because its value grows with every day.
