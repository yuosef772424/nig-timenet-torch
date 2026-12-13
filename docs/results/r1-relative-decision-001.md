# R1: the decision head trained on the relative move drops its long lean but fails on drawdown; the mean centre teaches it to short against single-coin pumps

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, "Round R1" (2026-12-08 23:09 UTC, before it
trained).
Status: FINAL. The arm fails its rule.

Runs:
- `readers/run_roundr1.sh` on a T4, 23:10-00:12 UTC:
  - `modular-rolling-y365r1s8-001` (seeds 0 / 1) and `-y365r1s8b-001` (seeds 2 / 3);
  - these are Y365s8 / Y365s8b with `decision_options.payoff.relative: true` and nothing else changed.
- Read as `r1x4` by `read_night.sh` (`logs_night/r1x4_*`), against `s8x4` (Y365s8 + Y365s8b).
- The failure reading: `readers/c1d_sides.py` on r1x4, s8x4 and Y365 → `logs_roundr1/c1d_{r1x4,s8x4,y365}.txt`.

## Pre-registered rules
| rule (E5 maker, four seeds, per capital: combo) | R1 | s8x4 | verdict |
|---|---|---|---|
| block CI > 0 | +0.162 % a day [+0.077, +0.261] | +0.166 % [+0.079, +0.266] | holds |
| >= 5 / 7 folds | 6/7 | 6/7 | holds |
| mean >= +0.166 % | +0.162 % | | **fails** |
| Calmar >= 1.48 | **0.85** (maxDD 69.2 %) | 1.14 (maxDD 53.0 %) | **fails** |

**Verdict: R1 fails.**

Printed, counted for nothing:
- E's gross per trade: +0.211 % against +0.226 %;
- K10 at taker: +0.593 % (ens scale) [+0.025, +1.161], 6/7, against +0.360 %, 4/7;
- E5 at taker: +0.045 %, 4/7, against +0.111 %, 4/7.

## What the model learned
- **The long lean is gone, as intended.** The argmax shares (four seeds' logits averaged):

  | model | long | short | flat |
  |---|---|---|---|
  | R1 | 31.1 % | 36.4 % | 32.5 % |
  | s8x4 | 45.9 % | 53.3 % | 0.8 % |
  | Y365 | 52.0 % | 39.2 % | 8.8 % |

  R1 learned to stand flat on a third of the rows.
- **The short leg now earns** (rel, maker, ens scale):
  - R1 short +0.581 % [+0.023, +1.134], gross per trade +0.117 %;
  - s8x4 short +0.397 %, gross +0.102 %;
  - Y365 short +0.130 %, gross +0.067 %.
- The long leg weakened: +0.982 % (5/7) against s8x4's +1.077 % (6/7).
- **The margin's rank IC with the centred 5-bar move is negative in every model:**
  - R1 -0.034;
  - s8x4 -0.019;
  - Y365 -0.005.

  The books still earn, because E5 takes only the top and bottom 2.5 %. The margin's tails are right; its middle
  ranks the wrong way. That is why the argmax books lose (C1c) and the extremes win.

## Where it is right and where it fails
E5 maker (ens scale) per fold:

| fold | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| R1 | +2.24 | +1.91 | +1.47 | +5.18 | **-3.38** | +1.38 | +2.14 |
| s8x4 | +1.66 | +1.20 | +0.33 | +2.31 | -1.71 | +3.11 | +2.74 |
| Y365 (stride 1) | +0.93 | +1.32 | +1.04 | +3.31 | +1.01 | +0.77 | +0.88 |

- R1 beats s8x4 in folds 0-3 and loses more in folds 4-6.
- Fold 4 (2025-H1) loses on both legs: long -1.54, short -1.85.
- The worst month is 2025-03 in both models (per-trade account: R1 -218.6 %, s8x4 -137.7 %).
- R1's margin IC is worst in fold 4 (-0.079).

## The samples it failed on
- Fold 4, in particular March 2025, on both sides.
- R1 also repeats the same coin and side more often:
  - netted turnover / per-trade 0.643 against 0.727;
  - mean gross exposure 10.55 units against 8.80.
- Its positions stack up, so a wrong coin costs more.

## Bias
- No long lean any more. R1's book is balanced: 7263 longs against 7273 shorts.
- The market's move on the trades nets out.
- **A bias toward the cross-section's skew.** Graded on the median-centred move instead of the mean, R1's E5 falls
  from +1.563 % to +0.717 % (-54 %). s8x4 falls -19 %, and Y365 rises +33 %. R1's trades lean on the gap between
  the mean and the median, so they earn on the mean centre's artefact.

## Selective use
What the pre-registered conviction rules keep on TEST (maker, ens scale):
- C5 (>= 3 of 4 seeds agree): +1.300 %, 6/7;
- K5 (|margin| above its trailing 30-day median): +1.371 %, 6/7.

Both keep fold 4 negative (-2.99, -3.22). Neither conviction rule removes the fold-4 loss. It is in the extremes the
book trades, not in its weak rows.

## Why it failed
**One named cause: the mean-centred payoff teaches the head the skew of the cross-section, not the coin's own
relative move.**
- When one or a few coins pump, the mean rises above the typical coin. Every other coin's label turns negative,
  and the head learns to short broadly at those timestamps.
- The median-graded P&L shows it: R1 loses 54 % of its P&L when the centre is the median.
- In 2025-H1, a period of sharp single-coin moves, those shorts and the stacked repeats lost on both legs.

## Next hypotheses
1. **R2 (the owner's question, 2026-12-08: a relative target where some coins do not affect the others):**
   - R1 with `payoff.relative: "median"`, which is now in `objectives._payoff`;
   - one change against R1, judged with R1's rule against s8x4;
   - if R2's median-graded and mean-graded P&L agree, the skew artefact is gone.
2. **R2 + `clip_mad`:** only if R2 passes. Single-coin outliers are rare (1.5 % of timestamps), so the clip is
   second.
3. **E5-long on Y365:** the long leg alone (C1d: Calmar 2.10 against 1.77), on a model trained after C1d, in the
   netted account with the basket hedge's cost.
4. **The margin's middle ranks the wrong way (IC < 0):** read a non-monotone use of the margin, e.g. the tails only
   with a bigger K, before any book that trades the middle.
