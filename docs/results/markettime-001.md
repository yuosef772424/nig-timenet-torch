# MARKETTIME: a model trained to say when to hold the market gains +0.039 a day over a flat holding, not proven, and no more than a 30-day trend rule

Pre-registration: `docs/audit/2026-12-24-markettime/PREREGISTERED.md`. Tables: `reading.txt` there. Step N9 of the November plan, never trained before. Tesla T4, two arms, two seeds, 16 quarters,
about 30 minutes in all. Read once on 2026-12-24 15:14 UTC. Scores: Drive `markettime-001`.

Status: UNDECIDED, by the registered rule: the interval of both arms holds 0. It is not a pass, and nothing here is ready for money.

## The numbers
Net in % of capital a day, 2022-07 .. 2026-06, long only, 0.08 % a side and funding. TIMING is the net less the same mean exposure held flat.

| | net | Sharpe | max DD % | TIMING, CI97.5 | 2022-24 / 2024-26 | moved copies beaten |
|---|---|---|---|---|---|---|
| own (the coin's data only) | +0.056 | 0.46 | 52.9 | **+0.039** [-0.015, 0.094] | +0.049 / +0.029 | 96 % |
| market (also BTC, ETH, basket) | +0.044 | 0.38 | 60.6 | **+0.028** [-0.023, 0.080] | +0.052 / +0.004 | 95 % |
| TREND (20 days) | +0.015 | 0.12 | 57.7 | -0.003 [-0.071, 0.068] | +0.004 / -0.009 | 57 % |
| DIP (5 days) | +0.014 | 0.12 | 54.3 | -0.002 [-0.057, 0.052] | -0.006 / +0.002 | 51 % |

Seeds: own +0.042 and +0.034, market +0.043 and +0.010. MASTER, for scale: +0.053, Sharpe 1.51, max DD 12.3 %.

## What the model learned
Mostly the trend of the past one to three months: the exposure of `own` follows the basket's last 60 days (rank correlation 0.54) and 20 days (0.47). This is the reverse of the old
8 h books, which bought after crashes. **A one-line rule does as well:** the 30-day trend gives +0.037 and the 60-day +0.028 under the same reading (seen after the verdict), and `own` less the
60-day rule is +0.010 [-0.046, 0.069]. The registered TREND, 20 days, was the weak member of that family, so beating it says little.

## Where it is right and where it fails
Right at avoiding: on the quarter of days with the lowest exposure of `own` the basket loses 0.35 % a day, on the highest it gains 0.22 %. By year `own` is -0.03, +0.07, +0.05, +0.07 and -0.04
(2022 to 2026); 10 of 16 quarters are above 0, and 2025Q1 alone gives 22 of its 57 points.

## The samples it failed on
Sudden falls inside a rise: 2024-12-09 (-8.5 % against the flat holding), 2022-11-08 (FTX, -4.2), 2025-10-10 (-3.9), 2026-02-05 (-4.0). A trend follower is fully invested on such days.

## Bias
Long only, so the market is most of the risk: the drawdown is over 50 %. The market columns did not help; the arm with them is lower and its seeds agree less (0.48 against 0.64).

## Selective use
Beside our six-seed daily book (after the fact): 20 % of capital in the timed basket gives +0.062 for +0.051, but Sharpe 1.46 for 1.51 and max DD 18.8 % for 12.8 %. More profit through more risk.
Without the 10 best days of 1,460 TIMING is +0.005; without the best and the worst 5 % it is +0.031.

## Why it failed
**One named cause: there are too few independent market moves.** 165 coins a day share one market, so four years are about 290 five-day periods. On the three half-years before 2022-07 the forecast was
worse than a constant at every number of epochs (-0.13 of the variance at best, mean of both arms), so the registered choice was one epoch: the choice itself had nothing to hold on to.

## Next hypotheses
- **TIMEPAPER:** `own` and the 30-day trend rule side by side on paper, registered before the first day. Refuted if `own` is not above the rule on the same new days. Costs nothing, answers slowly.
- **TRENDLS (answered the same day, `trendls-001.md`: worth a paper book):** the timing centred (long above its usual level, short below), 20 % beside the daily book: +0.059, Sharpe 1.65, max DD 13.0 % here, seen after the fact and centred with the mean of all
  four years. To be registered with a causal centre and the trend rule as its control; refuted if it does not raise the Sharpe of the daily book above the control's.
- Not proposed: more epochs, seeds or layers on the same target. They cannot add market moves.
