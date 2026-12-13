# AGEDECAY: no sign that the model ages inside a test window (FLAT); and the premise was wrong: validation grows with the expanding window, so the prod model's newest trained day is about 2025-09-18

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, "Round AGEDECAY" (commit 8ed2edd, before it
was computed). The owner's idea (2026-12-12): the market changes, but a model may know it for a while after training.
Status: FINAL. FLAT.

Runs: `readers/agedecay.py` (commit 40cd456), written and run by the Sonnet agent on the Colab CPU, reviewed by the
lead (month bucketing, fold fixed-effects slope, fold-cluster bootstrap). Output: `$D/logs_live/agedecay.txt`.

## Pre-registered rules
Folds 0-6 of the WD draw, by month m of the test window:

| m | E5 maker day mean | SR / day | folds > 0 | mean rank IC (margin vs rk) |
|---|---|---|---|---|
| 1 | +0.272 % | +0.161 | 6/7 | -0.020 |
| 2 | +0.061 % | +0.040 | 4/7 | +0.007 |
| 3 | -0.043 % | -0.029 | 2/7 | -0.011 |
| 4 | +0.065 % | +0.050 | 4/7 | -0.019 |
| 5 | +0.694 % | +0.191 | 5/7 | +0.005 |
| 6 | +0.357 % | +0.117 | 7/7 | +0.020 |

- Fixed-effects slope of the fold-month IC on m: **+0.0054 a month, CI90 [-0.0015, +0.0125]** (2000 fold resamples).
- m = 1 above the m = 4..6 mean in **1 of 7** folds.
- **Verdict: FLAT.** If anything the later months are better.

## What the model learned
The margin's skill does not wear off over a 6-month test window. The day P&L is noisy by month (m = 3 negative, m = 5
the best) with no order in m.

## Where it is right and where it fails
- The premise of the round was wrong, and the agent caught it. `val_share` 0.15 applies to the EXPANDING train window,
  not to a fixed 1095 days. The validation the model never trains on spans 156, 183, 210, 237, 264, 291 and 318 days in
  WD folds 0-6, 346 days in fold 7 and 359 days in the prod model.
- So the model's newest trained day is 5 to 10.5 months before its fold's first test day, and the age inside the
  folds 0-6 test windows runs from about 5 to 16.5 months. Over that range the reading shows no ageing.
- **The prod model** (`live_model/prod`, "train to 2026-09-14") trained on rows only to about 2025-09-18. On the sealed
  period it was 12.5 to 15 months old; fold 7's models were 12 to 15 months old. That is inside the range the history
  covers (fold 6's last month: about 16 months), where the edge still paid.

## The samples it failed on
Fold 7 and the sealed rows by month after their own train end (printed only): fold 7 -0.28, +0.31, -0.48, -0.70 % a
day; sealed -1.03, +0.01, -0.39 % a day. No month order.

## Bias
- It tests ages of 5 to 16 months only. A model under one month old is outside every run we have; only Round FRESH can
  test it.
- The months are pooled across folds of different market states; the fixed effects remove the fold level, not the
  market path inside a fold.

## Selective use
None.

## Why it failed
Not a failure of a model: the hypothesis "the edge wears off with the model's age" is not supported between 5 and 16
months. The break of August 2026 (`factattr-001.md`) is not explained by age.

## Next hypotheses
1. **Round FRESH stays pre-registered, priority lowered** (as the rule says), with its premise corrected (amendment in
   PREREGISTERED.md): `val_share` 0.03 gives 31-64 days of validation in folds 0-6.
2. **Deployment hygiene, whatever FRESH says:** the prod fit leaves its newest year untrained (359 days of validation).
   A production model should train through the recent months; RETRAIN6M needs this before any live use.
