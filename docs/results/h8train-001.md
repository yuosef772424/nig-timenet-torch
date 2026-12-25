# H8TRAIN: a net trained for the next 8 hours finds the signal, no more of it than a ridge, and the cost is twice its profit. Stopped at the look

Pre-registration: `docs/audit/2026-12-24-h8train/PREREGISTERED.md`. Tables: `reading.txt` there. MASTER without attention between coins on 4 h candles, 24 epochs, 16 quarters, seed 2, on the
owner's T4 (lost once after 8 quarters and resumed). Look taken once on 2026-12-24 14:00 UTC.

Status: STOPPED at the registered futility look. No way of holding has a net above 0 on both spans. Seeds 3 and 4 are not trained.

## The numbers
Net in % a day of capital, 10 % a side, 0.08 % a side and funding charged, CI90.

| held | gross | cost | net, four years | net 2022-24 | net 2024-26 | ridge, net |
|---|---|---|---|---|---|---|
| 8 h | 0.141 | 0.258 | **-0.139** [-0.180, -0.102] | -0.136 | -0.142 | -0.163 |
| 24 h | 0.049 | 0.105 | -0.075 [-0.108, -0.046] | -0.061 | -0.089 | -0.091 |
| 48 h | 0.034 | 0.056 | -0.036 [-0.062, -0.011] | -0.020 | -0.052 | -0.052 |
| 120 h | 0.028 | 0.024 | -0.006 [-0.025, 0.013] | +0.000 | -0.011 | -0.017 |
| band (leaves only outside the best 30 %) | 0.105 | 0.132 | -0.048 [-0.088, -0.009] | -0.038 | -0.059 | -0.077 |

The gate guessed that the net earns 1.82 times the ridge's gross, as on daily data. It earns 0.93 times (0.141 against 0.152). **The gate was kind to the net.**

## What the model learned
A real ranking, better than the ridge's by rank IC (0.057 against 0.045) and steady on both spans (0.055, 0.058). It leans to coins that fell in the last days (-0.18 with the last 24 hours)
and to calm coins (-0.22 with volatility), and it shares 0.56 of its ranks with the ridge.

## Where it is right and where it fails
The best tenth earns 0.038 % over the basket in 8 hours and the worst loses 0.068 %. Opening and closing one position costs 0.16 %. Between the ends there is almost no slope, so the higher
rank IC lies in the middle of the ranking, where no book trades. By the hour of the decision: 0.068 at 00:00, 0.066 at 08:00, 0.008 at 16:00.

## The samples it failed on
Every quarter but one of the 8 h book. Single coins do not explain it: the worst (BNXUSDT) costs 6.4 % of capital in four years against a gross sum of 208 %.

## Bias
It is calm-seeking and buys falls. Traded four hours later the gross goes from 0.141 to 0.040: most of it is the first hours after the decision, part of it a price that no order gets.

## Selective use
The band book halves the cost and keeps three quarters of the gross, the best trade of the two seen here, and still loses. It breaks even at 0.051 % a side. With orders that wait in the book
(0.02 % a side), as if all were filled at the same price, it would keep +0.051; that is too kind, because such orders are filled when the price runs against them.

Asked by the owner after the look, no rule (`readers/maker.py`, `readers/trim.py`):

| net a day, four years | 0.08 % a side | 0.05 % | 0.04 % | 0.02 % | 0.02 %, 4 h later |
|---|---|---|---|---|---|
| 8 h | -0.139 | -0.042 | -0.010 | +0.054 [0.01, 0.09] | -0.045 |
| band | -0.048 | +0.001 | +0.018 | +0.051 [0.01, 0.09] | +0.006 |
| daily MASTER | +0.053 | | | **+0.068** [0.04, 0.10] | |

- At 0.02 % the 8 h book pays on paper, with a fall of 26 to 30 % on the way (daily MASTER 11 %), and daily MASTER at the same cost still earns more.
- Without the best and the worst 5 % of the coins by SCORE (the next 10 % held) the gross falls from 0.141 to 0.086 and the 8 h book loses at 0.02 % too (-0.011); daily MASTER keeps
  +0.023 at 0.08 % and +0.041 at 0.02 %.
- Without the best and the worst 5 % of the DAYS the results hardly move (8 h at 0.02 %: +0.066; daily MASTER at 0.08 %: +0.048): the profit is not made of a few days.

## Why it failed
The move that can be known 8 hours ahead is smaller than the price of trading it. A better net does not change this: the profit before cost would have to nearly double.

## Next hypotheses
- None that needs a GPU at this horizon. The one open door is execution: whether waiting orders are filled, and at what loss, needs minute or trade data (idea MAKERFILL).
- The band book costs nothing to try on the DAILY models, where the edge is above the cost (idea BANDDAY).
