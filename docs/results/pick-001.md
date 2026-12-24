# PICK: the risk filter with a 3 ATR target raises the replay from 16 to 23 % a year and halves the fall; choosing filters honestly gives about 20 %, and the gain over the plain book is not shown

Pre-registration: `docs/audit/2026-12-24-pick/PREREGISTERED.md`; all rows in `reading.txt` beside it. MASTER's recorded trades, 2022-07 .. 2026-06, 198 books, marked every day, after 0.16 % a trade and funding.
Exploratory: these years have been read many times.

Status: FINAL. Rule 1 (WALK): NOT SHOWN. PICK runs on paper from 2026-12-25.

Failure reading: not applicable (filters and exits on recorded trades of one model; no model was trained or judged).

| four years | net, % a day | a year, % of capital | Sharpe | largest fall % | worst day % | mean gross |
|---|---|---|---|---|---|---|
| plain | +0.044 [0.009, 0.078] | 16.0 | 1.15 | 13.2 | -3.9 | 0.86 |
| SHORTS filter | +0.054 [0.020, 0.086] | 19.6 | 1.50 | 9.1 | -3.1 | 0.86 |
| **PICK: SHORTS and 3 ATR** | +0.063 [0.033, 0.091] | 23.0 | 1.88 | 7.5 | -3.5 | 0.86 |
| PICK x 1.5 | +0.095 | 34.5 | 1.88 | 11.1 | -5.2 | 1.29 |
| PICK x 2 | +0.126 | 46.0 | 1.88 | 14.6 | -6.9 | 1.73 |

| chosen on past days only, 2023Q3 .. 2026Q2 | net, % a day | a year | Sharpe | largest fall % |
|---|---|---|---|---|
| plain | +0.046 | 16.8 | 1.18 | 13.2 |
| WALK, the best book of the past | +0.054 | 19.8 | 1.48 | 8.1 |
| the ten best of the past | +0.051 | 18.7 | 1.59 | 6.8 |
| best in hindsight | +0.071 | 26.1 | 1.90 | 8.4 |

## Reading
- **WALK less plain is +0.008 [-0.019, 0.037]: NOT SHOWN.** About a third of the gain that hindsight shows (+0.026) is left when the choice sees only the past.
- **The risk is what the filter improves.** The choice took the SHORTS filter in all 12 quarters and the 3 ATR target in 9, so the parts of PICK are what the past itself points to.
- **PICK less plain: +0.019 [0.001, 0.037]**, chosen after it was seen. Five RANDOM books gain +0.014 [0.001, 0.027] from the same two steps: most of it is a better way to trade these coins and not skill of MASTER.
- **SIZE:** scaled to the plain book's volatility day by day, PICK gives +0.069, and its worst day is -6.4 %: the scaling adds little and makes single days worse. The expected gain at equal risk (30 to 50 %) was
  wrong; it is 9 %.
- **More capital at work multiplies the profit and the loss alike.** The sealed coins gave the plain book +0.010 a day and not +0.053, so a size chosen from this table would be too large if that is the truth.

## What was not verified
Real fills, slippage on the target and in jumps, margin and liquidation with more than 1 x, and the sealed coins (not opened).

## A small capital with leverage (information, for the phone desk `apps/xs-trader`; owner 2026-12-24)
PICK's trades with equal amounts, only the strongest `k` a side each day; rows in `docs/audit/2026-12-24-pick/small.txt`. Largest fall by the size of the whole book in multiples of the capital:

| trades a day | x1 | x3 | x5 | x10 |
|---|---|---|---|---|
| 6 | 31 % | 74 % | 93 % | liquidated |
| 10 | 19 % | 49 % | 72 % | liquidated |
| 20 | 11 % | 30 % | 47 % | 77 % |

The size of the whole book decides the risk, not the leverage number of a trade: with cross margin a high leverage only holds back less margin. So the desk takes the highest leverage and the smallest order, always with
cross margin, and caps the whole book at 3 times the capital (1 to 5 by the owner).

## Do the buys lose by nature? (information; owner 2026-12-24)
No: they follow the market. `docs/audit/2026-12-24-pick/sides.txt`, % of capital after cost, years from July; the basket is all judged coins, without cost.

| year | buys | sells | buys less basket | sells less basket |
|---|---|---|---|---|
| 2022 | +24.2 | -6.4 | +16.3 | +6.2 |
| 2023 | +20.1 | -3.7 | -5.0 | +24.6 |
| 2024 | +6.1 | +29.0 | +7.0 | +30.6 |
| 2025 | -12.6 | +35.7 | +7.9 | +18.3 |

The buys gained in 9 of 9 quarters with a rising basket and in 1 of 7 with a falling one. Against the basket the sells are the stronger side; the buys mainly pay for the hedge.

## The best model for buys alone (information; owner 2026-12-24, who asked for the top 5 %)
`docs/audit/2026-12-24-pick/buys.txt`: MASTER's highest-ranked coins, equal amounts, target 3 ATR, five days; % a trade after cost and funding, years from July.

| bought | net a trade | by year | less the basket, 90 % interval | largest fall at 1 x |
|---|---|---|---|---|
| all coins | -0.03 | +0.23 +0.41 -0.23 -0.56 | -0.16 | 64 % |
| top 10 % | +0.45 | +0.91 +0.73 +0.21 -0.07 | +0.32 [+0.05, +0.52] | 34 % |
| **top 5 %** | **+0.62** | +1.25 +0.94 +0.24 +0.03 | +0.49 [+0.13, +0.77] | 31 % |

Against it: arm IR (`ir-001.md`) loses 0.07 / 0.00 % a trade and 0.17 % against the market; the panel arms (`panel-001.md`) show +0.40 .. +0.63 % on their best cell of a grid on one split, with 13 to 16 winning weeks of 32 to 40, and their
whole book loses. So the phone desk offers MASTER's top 5 % (`strategy: buy5`: the stronger half of the day's buys) and not IR. It is not hedged: the size is capped at 1 x. MASTER was chosen on these years, so the number is optimistic.
