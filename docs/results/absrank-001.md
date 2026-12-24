# ABSRANK: the coin's own move as the target, with or without a loss weighted by rank, earns 0.03 % a day against 0.05 % for our model

Pre-registration: `docs/audit/2026-12-24-absrank/PREREGISTERED.md`. Tables: `reading.txt` there (the day's mean forecast of the nine nets: `market_level.csv`). 144 trainings (three arms, three seeds, 16 quarters) on two Colab T4 and one Kaggle machine with two T4,
2026-12-24; the market data of the Kaggle machine were checked to be the same (747 coins, equal hashes).

Status: NO BETTER, all three arms. The weight does not help either (REAL less NONE -0.001). The present target stays.

## The numbers
Net in % of capital a day, 2022-07 .. 2026-06, the mean of three seeds, 0.08 % a side and funding.

| | net, CI95 | Sharpe | max DD % | quarters above 0 | single seeds | rank IC | less NOW, CI95 |
|---|---|---|---|---|---|---|---|
| **NOW** (move less the day's mean) | +0.053 [0.024, 0.082] | **1.54** | 12.3 | 13 / 16 | .025 .061 .046 | 0.055 | |
| NONE (own move, no weight) | +0.032 [-0.001, 0.064] | 0.85 | 25.8 | 12 / 16 | .006 .034 .026 | 0.034 | -0.020 [-0.051, 0.011] |
| REAL (weight by the realised rank) | +0.031 [-0.002, 0.064] | 0.84 | 19.4 | 11 / 16 | .036 .029 .012 | 0.031 | -0.022 [-0.052, 0.008] |
| OWN (weight by the model's own rank) | +0.024 [-0.008, 0.057] | 0.64 | 22.5 | 12 / 16 | .016 .022 .017 | 0.026 | -0.028 [-0.059, 0.004] |

The weight: REAL less NONE -0.001 [-0.020, 0.017], OWN less NONE -0.008 [-0.026, 0.009], OWN less REAL -0.007 [-0.024, 0.011].
The nine rules of `xs_ens.py`: each arm fails the same one (2a, the CI90 of the four years above 0) and passes the other eight. At 0.15 % a side they keep +0.013 (NONE), +0.011 (REAL) and +0.005 (OWN).

Against what was expected: NONE no better than NOW (75 %) came true; OWN above NONE (55 %) did not. In seed 0 alone REAL led NONE by +0.030 [0.004, 0.053]; with three seeds nothing is left of it. An interval
over days of ONE seed does not hold the luck of the training.

## What the model learned
Two things at once. A weaker order of the coins (rank IC 0.03 against 0.055; its book correlates 0.6 with ours), and the state of the whole market: the day's mean forecast has a rank correlation of +0.105 with
the market's next 5 days, the same in the three arms. Our present model cannot hold the second, its target has the day's mean taken out.

## Where it is right and where it fails
Right in 2022 (NONE +0.109 a day against +0.024 for NOW) and level in 2024. It fails in 2023 (+0.005 against +0.060) and 2025 (+0.010 against +0.042). Both legs are weaker: long +0.039 against +0.047 over
the basket, short +0.034 against +0.049.

## The samples it failed on
The ordinary days of a market that moves as one: 39 % of the variance of the target is the same for every coin of a day, so that part of each step teaches no coin from another.

## Bias
No lean to wild coins in the score (rank correlation with volatility 0.00, 0.01, 0.03). REAL lifts all forecasts (+0.07 to +0.26 of a unit in every volatility fifth where NONE and OWN are below 0), as the
formula said before the run.

## Selective use
**The market timer inside it (information, found after the fact).** The place of the day's mean forecast in its own last 180 days, held 5 days, long only, against the same mean exposure held flat:
+0.058 % a day [0.003, 0.112] (NONE; REAL and OWN the same to 0.003), above 100 of 100 moved copies.
- It is not the trend: 5, 20 and 60 days of trend time +0.002, +0.007 and +0.040, none proven, and the exposures correlate -0.20 to -0.08.
- It is not the timer of N9: the exposures correlate +0.05. What is left after the trends and N9 is +0.052 [-0.001, 0.107].
- **It is weaker than N9 where it counts:** beside our book at a mean size of 5 % it lifts the Sharpe from 1.39 to 1.52, N9 to 1.76, half of each to 1.66 (2023-01 .. 2026-06).
- The three arms share one market path, so three equal answers are one answer.

Half of the capital in NOW and half in an arm is worse than NOW alone (Sharpe 1.23 to 1.35 against 1.53).

## Why it failed
One cause, named before the run: **the target mixes two questions.** The book is neutral to the market and is paid only for the order of the coins, and the absolute move spends the loss on the market. A weight by rank
does not take that part out: it only counts the ends more, and the ends of a day are where the noise is largest.

## Next hypotheses
- ABSTIME: ask each question in its own net or head (the order from the present target, the market from its own), never both in one loss. The timer above is a second witness for N9, not a replacement: to be tested on new
  days beside N9PAPER, at no cost in training.
- The weight on the ends with the PRESENT target is still untested (RANKLOSS). REAL and OWN less NONE say to expect little.
- Read a pair of arms on two seeds at least before its interval is quoted.
