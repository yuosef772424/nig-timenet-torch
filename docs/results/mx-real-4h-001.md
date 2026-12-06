# The modular model on the real 4 h panel, one fold, two seeds: ordered means turn the close mean upside down (a look, rule C5)

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md` (amendment: one fold, two seeds; round 2: R4).
Runs: commits e5cca98 (R0-R3) and 680578d (R4, no code change), Colab T4, artifact `preprocessing_output_1` (4 h,
input fingerprint b1b981d1...), fold 0 of the expanding walk-forward: train to 2022-07-24 / val to 2023-01-04 / TEST
2023-01-06 .. 2023-07-05 (24081 rows, 23 coins, 1047 timestamps, 175 days), 100000 rows per split cap (94619 train
windows), 8 epochs, `rank_ic` cross-section loss, selection `val_rank_ic_reg`. Every arm's best epoch is the last (8):
the runs were still improving on VAL. Outputs: `MyDrive/nig_timenet_runs/modular-rolling-r{0..4}-001/out`.

| arm | close rank IC TEST, seed 0 / 1 | close rank IC VAL (panel) | high / low rank IC TEST | metric 1 net, seed 0 / 1 | predicted up (realised 0.507) |
|---|---|---|---|---|---|
| R0 reference (v2, gru, relative) | 0.0726 / 0.0763 | 0.086 / 0.082 | 0.26 / 0.31 | -0.140 % / -0.148 % | 0.28 / 0.60 |
| R1 modular (relative, gru) | -0.0410 / -0.0461 | -0.053 / -0.052 | 0.42 / 0.48 | -0.185 % / -0.190 % | 0.52 / 0.57 |
| R2 = R1 + difficulty | -0.0441 / -0.0502 | -0.054 / -0.055 | 0.41 / 0.48 | -0.185 % / -0.197 % | 0.53 / 0.57 |
| R3 = R1 + moe4 + market | -0.0449 / -0.0482 | -0.054 / -0.057 | 0.42 / 0.49 | -0.182 % / -0.179 % | 0.53 / 0.52 |
| R4 = R1, `heads.ordered_means false` | 0.0677 / 0.0690 | 0.081 / 0.078 | 0.49 / 0.54 | -0.130 % / -0.146 % | 0.44 / 0.72 |

Baselines on the same TEST days: metric 1 net always_long -0.135 %, last_bar_asymmetry -0.130 %; the cross-sectional
rank IC of last_bar_asymmetry +0.058 (VAL +0.066), reversal_1d +0.040, momentum_1d -0.040. Cost 0.0008 per side.

## Pre-registered rules
- **Not worse than the reference (R1):** refuted. R1's close IC is 0.118 below R0's; twice R0's seed spread is 0.007.
- **A stage helps (R2, R3 against R1):** no. Both sit within R1's spread on close, high and low.
- **Round 2 (R4):** confirmed. Close is above zero on both seeds and 0.112 above R1, where twice R1's spread is 0.007.
  R4 also meets the "not worse" rule against R0: it is 0.006 below, inside 0.007.
- **Profit:** no arm. Every book is negative net of cost, and none beats the baselines with a CI that excludes 0.
  R0, R4 and last_bar_asymmetry are all near -0.13 to -0.15 % a day.

## What the model learned
- **High / low (the volatility ranking):** the modular model reads it far better than the reference. Rank IC is
  0.42 / 0.48 in R1 and 0.49 / 0.54 in R4, against 0.26 / 0.31 for R0, with a seed spread under 0.01.
- **Uncertainty:** the predicted sd ranks the absolute error at 0.33-0.45 pooled in every arm. The close 80 %
  coverage is 0.85-0.91.
- **Close, R1-R3:** the close mean ranks coins by the INVERSE of the known signal. Its rank IC inside the timestamp is
  -0.74 against last_bar_asymmetry (R0: +0.41) and +0.30 against momentum_1d (R0: -0.35). It is the same on VAL, so
  the selection metric saw it.
- **Close, R4:** with the ordered means off, the close mean follows the signal. Its rank IC is +0.43 / +0.49 against
  last_bar_asymmetry and -0.27 against momentum_1d, like the reference.
- **Difficulty head (R2):** its Spearman with the close |error| is 0.37 / 0.38. The aleatoric sd gives 0.35 / 0.36 on
  the same rows. It adds little, and it did not change the close.
- **Router (R3):** entropy 0.68 / 0.67.
  - Seed 0: row shares 0.13 / 0.37 / 0.31 / 0.18.
  - Seed 1: expert 2 takes 0.015 of the rows. It is nearly dead after 8 epochs.

## Where it is right and where it fails
- R1-R3 are wrong in the same place on VAL and TEST, on both seeds. The failure is systematic, not a regime: the close
  rank IC is -0.04 to -0.06 everywhere.
- R0 and R4 lean on the market: the share predicted up is 0.28 vs 0.60 for R0 and 0.44 vs 0.72 for R4. This is
  unstable across seeds, and the per-day correlation is negative (R4 -0.44 / -0.47). Their absolute book (metric 1)
  is a market bet that the seed decides.

## The samples it failed on
- R1: the top-20 % / bottom-20 % neutral book loses on the timestamps where last_bar_asymmetry wins most. Its 45.7 %
  winning days are against 62.9 % for that baseline, -17 pp [-28.6, -3.4] on seed 0.
- A selection rule does not rescue it. Every rule (top confidence, low sd, top |mu|, mu/sd) stays below 0 at the
  corrected CI.

## Bias
- R1-R3: the close direction follows the day's market (per-day correlation +0.53 to +0.72), but the hit rate is 0.47.
- R0 / R4: a level lean whose sign changes with the seed (see above).

## Selective use
None passes rule C4 in any arm (the CI at 1 - 0.05 / 5 never lies above 0).

## Why it failed (R1-R3): one named cause, confirmed by R4
- With `heads.ordered_means` on (the default), one Linear on one mean tower gives mu_close. It also gives the base of
  mu_high = mu_close + softplus and mu_low = mu_close - softplus.
- The rank-IC terms of high and low are large and easy (IC 0.4-0.5), and they move that shared base. The close term
  (IC < 0.1) loses the tug.
- The selection metric is the mean of the three targets' VAL rank IC, so a negative close hides behind the high and
  low gains.
- R4 removes only the ordering. Close comes back (+0.068), and high / low also improve.
- The gate A6 conflict (high vs low gradient cosine -0.76 to -0.96, `docs/results/mx-gates-001.md`) is the same tug
  seen from the trunk.
- The reference also orders its means and does not flip. Its offsets and close mean come from separate head layers,
  which is the difference to test if the mechanism matters.

## Next hypotheses
- **H10:** the modular default becomes `heads.ordered_means false`, a behaviour change recorded in a decision.
  - The gates are re-run on that default. If A6 passes, it confirms that the high / low conflict was the ordering.
  - Refuted if A6 still fails at cosine < -0.5.
- **H11:** a selection metric on close alone (`val_rank_ic_close_reg`) or a minimum of the three. Either would have
  rejected R1-R3 on VAL, where they were negative. To test as a switch on the R4 arm.
- **H12:** R2 and R3 are re-run on top of R4. Neither stage can be judged while close is inverted.
- The 7-fold walk-forward with R0 and R4 stays the test that decides. One fold is one market period.
