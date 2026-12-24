# Battery v2: MASTER, our six-seed model and the half-and-half book pass 14 of 15 checks; none passes the correction for the many signals tried

Pre-registration: `docs/audit/2026-12-24-xs-battery/PREREGISTERED.md`. All tables: `report.txt` there; the old battery on the same scores: `classic_MASTER.txt`, `classic_OURS6.txt`. Saved scores,
744 open coins (165 a day over the four years), 2022-07 .. 2026-06, CPU. Pictures for the owner: `crypto/nig_timenet_runs/xs-battery-001/charts` on Drive. The recorded nets came back exactly (+0.053, +0.051, +0.050, +0.031).

Status: PROMISING by the registered words, for four of the five. **These days have been read many times: this measures how the profit is built, not whether it will come again.**

| four years, % of capital a day | net [CI90] | Sharpe | max DD % | quarters | below the last top, days | deflated Sharpe | checks |
|---|---|---|---|---|---|---|---|
| HALF (half MASTER, half OURS6) | +0.054 [0.030, 0.078] | 1.80 | 10.5 | 15 / 16 | 242 | 0.92 | 14 |
| NOCOINS | +0.050 [0.026, 0.076] | 1.57 | 8.2 | 14 / 16 | 130 | 0.82 | 14 |
| OURS6 (LONGTRAIN, six seeds) | +0.051 [0.023, 0.080] | 1.51 | 12.8 | 12 / 16 | 258 | 0.79 | 14 |
| MASTER (four seeds) | +0.053 [0.026, 0.081] | 1.51 | 12.3 | 14 / 16 | 246 | 0.79 | 14 |
| OWNMSE | +0.031 [0.002, 0.061] | 0.85 | 15.6 | 12 / 16 | 311 | 0.30 | 11, WEAK |

**No model is shown to be better than another:** every paired CI95 holds 0 (HALF less MASTER +0.001 [-0.018, 0.018]). The registered order puts HALF first by its Sharpe, and HALF was found after the fact.

## What the model learned
An order of the coins that lasts: MASTER's rank IC is 0.042 for one day ahead, 0.063 for five and 0.062 for twenty. The lowest tenth falls 0.66 % behind the basket in five days, the highest gains 0.42 % (OURS6 0.63 %).
All 200 random signals with the same turnover are below every model (best random +0.018, mean -0.019). After REV5, MOM30, LOWVOL, CARRY and the basket +0.065 [0.038, 0.091] is left of MASTER.

## Where it is right and where it fails
- **A plateau, not a peak:** all 20 settings (5 to 30 % a side, held 1 to 20 days) are above 0 for MASTER, OURS6, NOCOINS and HALF. The strongest is 5 % a side held 3 days (+0.066 MASTER, +0.062 OURS6); it was seen after the fact.
- **Cost:** MASTER breaks even at 0.29 % a side, OURS6 at 0.27 %. One day late keeps 93 % of MASTER's net and 80 % of OURS6's.
- **Coins:** the middle third by turnover is the weak one (MASTER +0.008, HALF +0.013). Low, middle and high volatility and age all pay.
- **Days:** the net is made on days when the market rises (MASTER +0.114, on falling days -0.016) although beta is 0.02. OURS6 keeps +0.011 on falling days.

## The samples it failed on
2025Q4: MASTER -10.3 %, OURS6 -7.2 %. Shorts of coins that jumped: HIFI 2025-09-12 (x 5.9 in a day, MASTER -2.6 % of capital), HIPPO 2025-11-06 (-2.8 %). These jumps are real trades with hundreds of
millions of turnover, checked in the candles, not faults of the data.

## Bias
None to the market. Longs win 43 % of the time with +7.7 against -5.3 %; shorts win 62 % with +6.3 against -9.2 %. So the hit rate (52.5 %) says little, and the short leg carries the rare large loss (worst 1 %: -49 %).

## Selective use
Not tried here: the sureness of the model is the question of CONF158, the risk filter of the shorts that of SHORTRISK.

## Why it failed
**One named cause for check 13: four years are too short for a Sharpe of 1.5 after about 60 signals have been read on them.** The deflated Sharpe of MASTER passes 0.95 for up to about 7 trials and is 0.79 for 60. The
same daily results would have to go on for about 15 years in all (HALF: 6). No more reading of these days can repair that; new days or fewer choices can. It agrees with the exam: +0.010 on the sealed coins.
Also: without its 40 best days of 1,459 MASTER earns nothing (-0.002).

## Without the extremes (owner's question 2026-12-24, after the reading, no rule; `trim.txt`, `trim_ci.txt`)
Net without the best and the worst 5 %, each cut made in hindsight. In brackets the mean of 20 random signals under the same cut.

| | MASTER all | MASTER cut | OURS6 all | OURS6 cut |
|---|---|---|---|---|
| a trade, % (market left in) | +0.336 | **+0.506** (-0.169) | +0.423 | **+0.387** (-0.169) |
| long trades | +0.270 | **-0.329** (-0.850) | +0.497 | **-0.434** (-0.850) |
| short trades | +0.403 | **+1.313** (+0.511) | +0.349 | **+1.194** (+0.511) |
| coins, % of capital a day | +0.053 | **+0.042** (-0.014) | +0.051 | **+0.042** (-0.014) |
| days, % of capital a day | +0.053 | **+0.048** (-0.020) | +0.051 | **+0.047** (-0.020) |
| the largest 5 % of the winning and of the losing days | +0.053 | **+0.046** (-0.017) | +0.051 | **+0.043** (-0.017) |

- **The profit is not made by the extremes when both ends go:** trades, coins and days all stay above 0.
- **The two legs live on opposite tails.** The longs need their few large winners (cut on both sides they lose); the shorts earn steadily and pay it back in a few jumps. A near profit target on longs would take
  away what pays for that leg, as `takeprofit-001` found.
- **Cut only the best 5 % and nothing is left** (days -0.031, trades -1.384 for MASTER). That holds for almost any book, so it is no charge against this one.

## The same cut on every leading model since panel-001 (owner's question 2026-12-24, no rule; `trim_history.csv`, `trim_wide.txt`)
Net a day, %, before and after the best and the worst 5 % of days go. Each model has the book and the cost it was judged by, so the size of the numbers
is not comparable between rows (8 h, 20 h and 5-day holds); the sign, the interval and the distance to random coins are. `random` = the same sides and
counts at the same times on random coins, after the cut.

| stage | book | all | cut [CI90] | random | trades cut, % |
|---|---|---|---|---|---|
| panel-001 (99 days) | top / bottom 20 %, taker | -0.091 | -0.077 [-0.137, -0.034] | -0.160 | +0.013 |
| panel walk-forward | the same | -0.117 | -0.110 [-0.122, -0.096] | -0.160 | -0.043 |
| panel walk-forward | long, VAL top 10 %, taker | +0.296 | +0.304 [0.231, 0.373] | +0.242 | +0.186 |
| GRU one coin (R) | the same | +0.202 | +0.212 [0.127, 0.293] | +0.171 | +0.132 |
| IR | the same | +0.287 | +0.287 [0.220, 0.352] | +0.257 | +0.021 |
| V1 (beta rebuilt) | the same | +0.258 | +0.274 [0.172, 0.381] | +0.236 | +0.114 |
| daily panel pk-def | the same, 2 days | -0.084 | +0.008 [-0.342, 0.357] | -0.117 | +0.122 |
| W2 | top 5 % margin, maker | +0.101 | +0.025 [-0.033, 0.083] | -0.040 | -0.102 |
| Y365 | split, maker | +0.150 | +0.064 [0.003, 0.129] | -0.043 | -0.000 |
| e8 | E5, maker | +0.162 | +0.059 [-0.010, 0.130] | -0.046 | -0.000 |
| WD (production recipe) | E5, maker | +0.230 | +0.105 [0.034, 0.181] | -0.048 | +0.033 |
| WD, unread 2026-06-24 .. 09-25 | E5, maker | -0.203 | -0.224 [-0.524, 0.088] | -0.062 | -0.162 |
| production, sealed 2026-10 .. 12 | E5, maker, funding | -0.349 | -0.310 [-0.607, 0.011] | -0.018 | -0.293 |
| centred GQA (RW control) | top / bottom 20 %, 2 bars, taker | -0.141 | -0.141 [-0.153, -0.129] | -0.159 | -0.128 |
| DIRECT depth 2 | 1 + 1 a bar, taker | -0.105 | -0.089 [-0.130, -0.047] | -0.157 | -0.079 |
| DIRECTW depth 2 (2024-26) | wide book | -0.006 | +0.003 [-0.034, 0.042] | -0.021 | +0.428 |
| DIRECT158 | wide book | +0.020 | +0.035 [0.005, 0.062] | -0.02 | +0.469 |
| OWNMSE | wide book | +0.031 | +0.038 [0.010, 0.065] | -0.020 | not run |

- **The E5 line lived on its extremes:** the cut takes 54 to 75 % of its profit (WD 54, Y365 57, e8 64, W2 75), and at the taker cost of 0.16 % nothing is left
  (WD -0.015, Y365 -0.056, e8 -0.061, W2 -0.095). MASTER loses 9 %, OURS6 8 %. The unread days then lost with and without the extremes.
- **The long-only books pass, and most of it is not coin choice:** random coins at the same hours keep 80 to 90 % of the cut result. It is the time of
  buying (`n8-account-001.md`), in days that hold coins only; days without a trade are not counted.
- **The cut does not separate a real edge from a lucky one:** WD passed it on seven folds (+0.105, interval above 0) and lost on the next six months.
- Checked against the records: panel -0.117 (-0.118), IR +0.287 (+0.231 / +0.331), WD +0.230, -0.203 and -0.349 (the same), DIRECT158 +0.020, MASTER +0.064
  on 2024-26. V1 is +0.258 against +0.289 / +0.272, because its beta channel was lost and is rebuilt from other prices. Funding is charged only on the
  sealed row and the wide books.

## Can the long book of the panel walk-forward be trusted? (owner's question 2026-12-24, no rule; `panel_long_audit.json`, `panel_long_hour.txt`)
The numbers are right; the reading "+0.30 % a day" is not an account's profit. `panel-rolling-001`, seeds 0 / 1, 2023-01-07 .. 2026-06-14.

- **Data and leaks:** 654,487 labels equal the raw Binance prices, all but one row (PEOPLEUSDT 2024-01-03, the label is capped lower). VAL ends days before TEST in every fold.
- **As an account** (a slot a coin, 0.08 % a side on the turnover, funding): +16.6 / +17.0 % a year, Sharpe 0.95 / 0.99, max DD 15.6 / 14.8 %, +0.047 % a day
  [0.007, 0.085]. +0.30 % is the mean trade of a day, on 10 % of the capital. The seeds' daily returns correlate 0.97: they are one test, not two.
- **By year:** 2023 +14 / +18, 2024 +39 / +44, 2025 +8 / +4, 2026 (to June) -3 / -4 %. From 2025-01 the mean day is +0.009 % [-0.041, 0.065].
- **What it does:** it buys many coins after a crash. Hours with 31 coins or more earn +0.31 / +0.34 % a trade, the other hours lose 0.10 %. Without its best 10 days of 1,255
  +0.008 / +0.010 % a day is left.
- **Timing, not coins:** the same hours on the whole basket earn as much or more (+0.052 % a day); the same exposure moved in time loses 0.03 %, and the own hours beat all 100 moves.
  Random coins at its hours keep 85 % of it, and it beats all 40 draws.
- **A one-line rule is not beaten with proof:** buy a coin whose last day is under the VAL 10th percentile: +10.5 % a year. Model less rule +0.013 / +0.014 % a day [-0.017, 0.046].
- **It is fragile to the fill:** one hour late +9.8 / +9.3 % a year, four hours +5.7 / +3.9, eight hours -11.7 / -9.8. At 0.15 % a side +4.4 / +5.1 %.
- **Many trials:** it is one of 41 distinct seven-fold books of the N8 scan; the deflated Sharpe is 0.54 (0.95 asked).
- **99 later days** (2026-06-20 .. 09-26, the same arm trained on panel-001's flat split): +0.037 / +0.038 % a day, both seeds together [-0.014, 0.080]. Always long at the same mean
  exposure made +0.026, the one-line rule +0.070. In these days it beats 70 to 75 % of the random-coin draws, so the choice of coins is not confirmed.

The saved battery says "tradeable" on 10 of 14 fold-seeds, "marginal" on 2 and "no" on 2 (both on the last fold). That verdict is too kind: it takes the best of its lines on TEST, and its
"top 5 %" is the strongest 5 % of the WHOLE test window, which nobody knows on the day. Its own strict line (T-PROFIT, every row by `p_dir`) has no CI above 0 on any of the 14.

## A small part of the panel's timing beside MASTER: PANELMIX (registered `PREREGISTERED_PANELMIX.md`; `panel_mix.txt`)
**PROMISING, not a pass** (rules 1, 3, 4, 5, 6 hold, rule 2 does not). 1,224 days, 2023-01-08 .. 2026-06-14.

| | net a day % | Sharpe | to 2024-06 | after | last year | volatility % | max DD % |
|---|---|---|---|---|---|---|---|
| MASTER | 0.056 | 1.60 | 1.22 | 1.84 | 1.06 | 0.670 | 11.2 |
| **80 % MASTER + 20 % PANEL** | 0.054 | 1.80 | 1.48 | 2.01 | 0.95 | 0.576 | 8.9 |
| HALF (no panel) | 0.055 | 1.82 | 1.83 | 1.84 | 1.02 | 0.578 | 9.6 |

- **Not proven:** Sharpe +0.20 over MASTER's, CI90 [-0.065, 0.448]; one hour late +0.10 [-0.171, 0.356].
- **No gain in net:** it steadies, it does not add. Part of the lower drawdown is only less MASTER: at MASTER's volatility it is 10.3 against 11.2 %.
- **The timing is real:** the basket at the book's own hours gives 1.82, the hours moved in time 1.32 (95 % of them under 1.51).
- **It helps by being unrelated** (daily correlation 0.06), not by protecting: on MASTER's worst 5 % of days PANEL loses 0.115 % a day.
- **It hurt in the last year:** 0.95 against 1.06, since PANEL itself lost.
- Not in the numbers: slippage and the cost of the daily rebalancing between the two books. All days were read before for each part.

## The old battery beside it
It judges single five-day trades of 2024-26: MASTER MARGINAL (best line: shorts, 5 %, Sharpe a trade 0.069), OURS6 NOT TRADEABLE (0.037). It is not a fair judge here: it picks its best line on TEST, its Sharpe is of one
trade in a market where a coin can rise 28 times in five days, and it does not know the hedge. Its sections on size, sigma and take-profit judge numbers that were derived from the order and are no opinion of the model.
What it adds: accuracy rises with the distance from the middle of the order (50.3, 51.4, 51.7, 52.6, 54.1 %), and the long-short 20 % portfolio is above 0 in its VAL-chosen form (+0.76 % a five-day period).

## Next hypotheses
- **HALFHALF** on paper beside MASTER, registered before its first day. Refuted if its Sharpe is not above MASTER's on the same new days. It gains by smaller swings and not by more profit.
- **TIGHT:** 5 % a side held 3 days, on paper from the same scores. Refuted if it does not beat the 10 % and 5-day book on new days. It trades more, so real slippage decides.

## What was not verified
Real fills and slippage, margin, and any new day. The number of 60 trials is an estimate.
