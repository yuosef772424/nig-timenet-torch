# Battery on H8TRAIN at the fees 0 and 0.16 %: a sound model with a real signal, worth 0.07 % a trade, so it dies at the usual fee

Rules: `docs/audit/2026-12-24-h8-battery/PREREGISTERED.md`. Tables there: `report.txt`, `battery.json`, `check_model.txt`, `classic_fee_0.txt`, `classic_fee_016.txt`. The owner's order of 2026-12-24.
Code: `lab/xs/xs_h8_battery.py`. Model: `h8train-001`, one seed, 2022-07 .. 2026-06. The fee is for one whole trade, opened and closed. Drive: `nig_timenet_runs/h8-battery-001`.

Status: fee 0 PROMISING (12 of 14 checks), fee 0.16 % WEAK (1 of 14). No training.

Failure reading: not applicable (a second look at one trained model; its failure reading is `docs/results/h8train-001.md`)

## The numbers
Net in % a day of capital, funding charged, CI90, traded at the moment of the decision.

| book | fee | net | Sharpe | max DD % | quarters above 0 | checks |
|---|---|---|---|---|---|---|
| all new every 8 h | 0 | **+0.119** [0.078, 0.157] | 2.53 | 18.7 | 13 of 16 | 12 of 14 |
| all new every 8 h | 0.16 % | **-0.139** [-0.180, -0.102] | -2.96 | 89.5 | 1 | 1 of 14 |
| band | 0 | +0.084 [0.043, 0.123] | 1.79 | 26.4 | 13 | 11 of 14 |
| band | 0.16 % | -0.048 [-0.088, -0.009] | -1.03 | 66.5 | 5 | 1 of 14 |
| daily MASTER | 0 | +0.073 [0.046, 0.101] | 2.08 | 10.6 | 14 | |
| daily MASTER | 0.16 % | +0.053 [0.026, 0.081] | 1.51 | 12.3 | 14 | |

- It breaks even at 0.074 % a trade (band 0.102 %). It turns over 3.2 times the capital a day, daily MASTER 0.25 times.
- The old battery (`eval/battery.py`, TEST 2024-07 .. 2026-06) says "not tradeable" at both fees; at 0 its best line is +0.089 % a trade.

## The model itself is sound
- The saved weights give the saved scores again in four quarters of four (rank correlation 0.99999 or more).
- With the data ended at the moment of the decision no feature, no market input and no coin of the universe changes (three moments). Training ends 6 months before the test.
- 721,737 labels equal the raw 15 min prices, but for 0.0014 %.
- Rank IC 0.057, above 0 in each year (0.042 .. 0.059), above all 200 random signals.

## The fill: a third of the profit at fee 0 is a price nobody gets
| traded | at the decision | mean of the first 15 min | mean of the first hour | 1 h late | 4 h late |
|---|---|---|---|---|---|
| all new every 8 h, fee 0 | +0.119 | +0.082 | +0.088 | +0.051 | +0.019 |
| band, fee 0 | +0.084 | +0.059 | +0.068 | +0.046 | +0.039 |

With the 15 min price and 0.04 % a trade (waiting orders on both sides, all filled) +0.017 a day is left of the first book. The model's signal and its cost are of the same size.

## What it uses
Inputs shuffled between the coins of a moment, mean of four quarters: rank IC 0.054 with all, 0.018 without the price of the last 5 to 10 candles, 0.028 without volume, 0.044 without the shape of the
candles, 0.052 without the 20 to 60 candle prices. It is mostly a fast reversal: the one-line rule "buy what fell in the last 8 hours" earns +0.093 a day at fee 0 and loses 0.267 at 0.16 %.
The model keeps +0.101 [0.065, 0.138] a day beside the simple rules at fee 0.

## Next hypotheses
- None that needs training. MAKERFILL (`docs/plans/IDEAS.md`) is the only open door, and the table of the fill says how narrow it is.
- One seed only. A second seed cannot turn -0.139 into a profit: the gross would have to nearly double.
