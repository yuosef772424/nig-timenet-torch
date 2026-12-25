# BADDAYS: one side of MASTER or MANY loses many days in a row because the whole market moves, and the ranking cannot see that

Pre-registration: `docs/audit/2026-12-25-bad-days/PREREGISTERED.md`. Full tables: `reading.txt` beside it; readers in `readers/`. Saved scores, 1439 days of 2022-07-01 .. 2026-06-08, every day scored by a
fold that had not seen it, about 164 coins a day. These years have been read many times: **nothing here shows that a model earns.**

Status: FINAL, a reading. No arm was judged and no default changed.

## The owner's question
The desk's past test lost almost every day when it sold everything (December 2026) and when it bought everything (October and November 2026). The cause was looked for on the validation days, not on those.

**A trade** is the desk's: in at 04:00 UTC, out after five days or at 3 ATR, 0.16 % cost, funding; the riskiest fifth of the sells is dropped. A day is the mean of the trades entered on it. All in % a trade.

| | net | days lost | variance that is the market's | lost days: result = market + choice | lost days in runs of 5+ | longest run |
|---|---|---|---|---|---|---|
| all coins, no model: buys / sells | -0.05 / -0.06 | 49 / 51 % | 100 % | | 78 / 77 % | 23 / 27 |
| MASTER buys 10 % | +0.42 | 47 % | 95 % | -6.25 = -6.50 + 0.25 | 75 % | 23 |
| MASTER sells 10 % | +0.50 | 49 % | 87 % | -6.67 = -6.43 - 0.24 | 74 % | 16 |
| MANY buys 10 % | +0.34 | 47 % | 99 % | -5.96 = -6.37 + 0.40 | 70 % | 23 |
| MANY sells 10 % | +0.58 | 48 % | 85 % | -6.85 = -6.42 - 0.42 | 71 % | 21 |

- **At 100 % there is no model:** every coin is bought or sold, and the two models give the same result. Buys and sells of all coins are mirror images (correlation -0.98).
- **The runs come from the five-day hold.** Trades of neighbouring days share four days of five. In random order 14 to 17 % of the lost days would lie in runs of five or more. With every fifth day only, runs of
  two or more hold 70 to 71 %, and random order gives 71 to 73 %: nothing is left to explain.

## What the model learned
The order of the coins inside a day, on bad days too. Rank IC is +0.051 (MASTER) and +0.060 (MANY) on all days, and +0.087 and +0.111 inside long runs of lost buy days. It did not learn the direction of the
market: the label has each day's mean removed, and the mean raw score of a day says nothing about the next five days (MASTER and MANY: every interval holds 0).

## Where it is right and where it fails
Buys and sells together, equal amounts, 10 % a side, by what the coins did in the five days (known only afterwards):

| coins moved | days | MASTER | days lost | MANY | days lost |
|---|---|---|---|---|---|
| fell more than 10 % | 163 | +1.36 | 24 % | +1.79 | 21 % |
| fell 4 to 10 % | 257 | +0.82 | 31 % | +0.87 | 29 % |
| fell 0 to 4 % | 300 | +0.55 | 38 % | +0.84 | 33 % |
| rose 0 to 4 % | 273 | +0.34 | 40 % | +0.07 | 48 % |
| rose 4 to 10 % | 280 | +0.20 | 48 % | -0.11 | 51 % |
| rose more than 10 % | 166 | -0.51 | 56 % | -0.57 | 58 % |

- **In a long fall the ranking works and still loses:** inside those runs even the best fifth of the buys loses 6.9 (MASTER) and 6.7 (MANY), the worst fifth 7.9.
- **In a long rise the ranking itself nearly stops:** rank IC +0.023 and +0.012, both sides together +0.02 and -0.27. Every fifth of the sells loses 7 to 8.
- **True failures** (both sides together lose): 39 and 40 % of the days, 38 and 41 % of them in runs of five or more (random order 8 and 9 %), longest 13 and 15. The two models' days correlate +0.52.

## The samples it failed on
Single days, the middle of the longest runs of each side in each half (a rule, not a choice by eye):

| side | day | coins that rose | all coins | MASTER side / both | MANY side / both |
|---|---|---|---|---|---|
| buy | 2023-02-28 | 3.7 % | -9.9 | -9.2 / +1.4 | -12.4 / -1.5 |
| buy | 2023-06-03 | 4.8 % | -11.5 | -8.5 / +2.4 | -9.4 / +1.2 |
| buy | 2025-03-31 | 19.9 % | -5.9 | -0.2 / +1.8 | -4.5 / +1.4 |
| buy | 2026-01-25 | 8.7 % | -9.6 | -12.2 / -0.7 | -13.8 / +0.1 |
| sell | 2023-10-28 | 93.6 % | -9.0 | -6.0 / +0.2 | -6.8 / +0.4 |
| sell | 2024-02-16 | 58.4 % | -5.2 | -3.4 / +0.8 | -0.1 / +2.1 |
| sell | 2024-09-20 | 91.5 % | -7.3 | -9.0 / -0.8 | -4.0 / +0.2 |
| sell | 2024-11-26 | 94.3 % | -10.3 | -13.2 / -1.3 | -6.3 / +1.3 |

The worst true failures are sells that jumped: MASTER 2023-03-12 (MASK, IMX, TOMO), 2025-05-06 (ALT, PIXEL, DEGEN); MANY 2025-04-20 (ALPACA), 2025-11-02 (HIPPO), 2026-04-08 (ENJ).

## Bias
Both models sell volatile coins and buy calm ones; MANY more so. Place of the coin's volatility in its day: bought 0.45, sold 0.61 (MASTER); bought 0.39, sold 0.67 (MANY). Beta: bought 0.91 and 0.87, sold 1.03 and
1.02. So equal amounts on both sides are still a small bet on a fall: correlation with the market -0.21 and -0.26.

## Selective use
- **The desk's balanced book** (both sides, equal beta, 1 / volatility) takes the bet out: correlation with the market -0.00 and -0.03, net +0.36 for both, +0.08 and +0.22 when coins rise more than 10 %. The spread
  of a day's result is 1.96 and 2.16, against 7.7 to 9.2 for one side. It still loses on 41 and 39 % of the days, longest run 13 and 14.
- **No warning was found.** Fifteen conditions known at 00:00 UTC (trend, BTC, volatility, dispersion, jumps, funding, turnover, breadth, the mean raw score, results already closed) against the market, MASTER and
  MANY: 0 of 45 count. A small effect would not be seen.

## Why it failed
**One named cause: a one-sided book is a bet on the direction of the whole market, and these models only rank coins against each other.** 85 to 99 % of its variance is the market's; the five-day hold turns one
move into many lost days. Second and smaller: the sells lean to volatile coins, which costs in a strong rise.

## Next hypotheses
1. **BALDESK:** the desk opens on the balanced book, and says on the screen that one side alone, or 100 % of the coins, is a bet on the market and not on the model. Code only, no training.
2. **RISELEAN:** hold the volatility place of the sells equal to that of the buys and read the days on which coins rise. Refuted if rises of more than 10 % still lose, or if the net of all days falls. The balanced
   book already does most of this, so the prior is low.

## What was not verified
- The screenshots' own days and settings. About 155 sells and 194 buys a day fit a share of 100 %, but the desk's settings were not seen.
- MANY's recorded scores were not kept. It was trained again (seeds 20 and 21, 24 epochs; the last eight quarters of seed 20 on a CPU, the rest on a T4). It matches the record: rank IC 0.071 against 0.071, net +0.061 against
  +0.058 % a day (`docs/results/arch-001.md` on `claude/zealous-hamilton-c9i3m3`).
- Intervals of the means by market state were not computed; the tables by fifths, by market state inside the balanced book and of single days were added after MASTER's first tables had been seen.
