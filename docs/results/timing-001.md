# TIMING-L: a long-only timing model on the 30 most traded coins has real skill for 3.5 years and none in the last 12 months. FAIL by its registered rule; with a stop switch it is a candidate for unread data

Pre-registration: `docs/audit/2026-12-25-timing/PREREGISTERED.md` (written before any number; amendment 1 and round 2 each before theirs).
Status: FINAL for 2024-01 .. 2026-06. Bars from 2026-07-01 on and the 183 sealed coins were not read. Code `lab/timing/`, tests
`tests/lab/test_timing.py`. Trained on the session's CPU, about 3 minutes in all.

## The model
Every 4 hours: buy the equal-weight basket of the 30 most traded perpetuals, or stay in cash. The score is the mean of three forecasts of the
basket's next 8 h: a ridge and a small LightGBM on 62 market inputs, and SET, the panel arm (one encoder shared by the coins, averaged). It buys when the
score is in the top 20 % of its last 365 days; signals overlap, so a trade lasts 19 hours on average. Refit every quarter.
Cost 0.08 % a side, real funding, no leverage.

## Verdict on JUDGED (2024-01 .. 2026-06, read once)
| line | % a day [block CI90] | Sharpe | CAGR | max drawdown | quarters > 0 |
|---|---|---|---|---|---|
| **judged: ENS, 8 h, top 20 %, sized** | **+0.063 [-0.015, +0.150]** | **+0.81** | +21 % | 45 % | **4 / 10** |
| at 0.15 % a side | +0.031 | +0.40 | +7 % | 51 % | 4 / 10 |
| every trade 4 h late | +0.026 | +0.33 | +6 % | 43 % | 4 / 10 |
| always long the basket | -0.013 | -0.06 | -30 % | 76 % | 5 / 10 |
| rule REV24 / TREND | -0.000 / +0.008 | -0.00 / +0.06 | -7 / -8 % | 48 / 50 % | 3 / 10, 4 / 10 |
| BTC held | +0.048 | +0.36 | +6 % | 54 % | 5 / 10 |
| (information) the same, not sized | +0.129 [+0.036, +0.238] | +1.31 | +50 % | 47 % | 5 / 10 |

**FAIL**: rule 1 (the CI holds 0) and rule 4 (4 quarters of 10). Passed: 2 (above 99 % of its own time-shifted copies), 3, 5 and 6.
The size rule added by amendment 1 cost money here: it helped on DEV through one event and did not repeat. That was the lead's error.

## What the model learned
When the market is about to rise over 8 hours. IC of the score by half-year from 2022H1: +0.04, +0.05, +0.09, +0.15, +0.12, +0.11, +0.11, then **-0.01, -0.02**.
All three arms show it. It buys heavy turnover after a fall (correlation with the 24 h turnover +0.50, with the 24 h move -0.43), yet the
plain rule "buy after a fall" earns nothing on JUDGED: the skill is in the combination.

## Where it is right and where it fails
- Gross per 8 h signal: +0.27, +0.04, +0.47, +0.37, +0.30, +0.79, +0.50 % by half-year to 2025H1, then -0.12 and -0.30 %.
- Until 2025-06 the signals beat their half-year's mean in every group read (after a fall, flat or rise; any trend; any hour; weekend or
  not), most in wild weeks (+0.74 % a hold). From 2025-07 most groups are below it.
- Not the basket's fault: against ten fixed majors and against BTC the IC stops at the same date (0.108 and 0.129 in 2025H1; 0.002 and 0.000 in 2025H2).
- Not a wrong choice of variant: all 36 cells lose from 2025-07 on.

## The samples it failed on
Market falls it was long in: 2026-02-05 (book -12.3 %, basket -15.1 %), 2024-12-09 (-8.4 / -13.8), 2024-12-19 (-7.7 / -9.1),
2026-06-05 (-7.6 / -8.3), 2025-04-02 (-7.2 / -7.1).

## Bias
Long only by design, 15 % of the capital in use on average. The threshold keeps firing when the skill is gone (exposure 0.10 and 0.16 in the
last two half-years): the model does not know that it stopped working.

## Selective use
The stronger the score, the better the hold, until 2025-06: the top 5 % of scores earned +0.58 % (2022-23) and +1.10 % (2024 to 2025H1) gross
per 8 h. After that the same rows lost 0.42 %. No threshold saves the last year.

## Why it failed
**The market-wide relation the inputs describe stopped in the middle of 2025.** It fails on every arm, horizon, threshold and basket at the
same date. Older runs of the panel faded in 2026 too (`n8-account-001.md` section 4). What ended it was not found.

## Round 2 (exploratory, on data already read), 2022-01 .. 2026-06
| book, not sized | Sharpe | % a day [CI90] | CAGR | max drawdown | from 2025-07, % a day |
|---|---|---|---|---|---|
| plain | +1.47 | +0.138 [+0.068, +0.210] | +56 % | 47 % | -0.112 |
| guard 60 / **120** / 180 days | +1.74 / **+1.60** / +1.73 | +0.123 / **+0.130 [+0.067, +0.195]** / +0.141 | +52 / **+54** / +60 % | 28 / **30** / 30 % | -0.048 / **-0.021** / -0.030 |
| trained on the last two years only | +1.33 | +0.137 [+0.059, +0.214] | +54 % | 46 % | -0.011 |

- **GUARD is kept:** trade only while the book's own paper result of the last L days is above 0. It meets its rule at all three L, sized or not. It
  does not bring the skill back; it stops trading without it. It rests on ONE long failure, so its value is a hypothesis.
- **RECENT is refuted:** its IC from 2025-07 on is -0.009 (needed 0.02).
- The guard-120 book: 393 trades, 63 % won, mean +0.67 % net a trade (win +2.41 %, loss -2.24 %), 19 h a trade. By year: -8, +126,
  +158, +29 and 0 %. Two years make nearly all of it. **The guard has been off since 2025-09-05**: today's answer of this model up to 2026-06 is "do not trade".

## Next hypotheses
1. **TIMGUARD:** the guard-120 book, frozen, on 2026-07-01 onward, read once (owner's yes needed). Refuted if it trades and loses, or if its paper book
   stays below 0: then the timing line on candles is closed.
2. **TIMFLOW:** inputs that are not candles: open interest, long / short ratios, basis, stablecoin supply. Refuted if the IC of 2025-07 .. 2026-06 stays
   below 0.02 when trained on earlier data. Cheapest test: the archive's `metrics` files from 2021-12 on, CPU.
3. **TIMSHORT:** the bottom 20 % of the score as a short or an exit. Its rows still fell in the last year (-0.13 % per 8 h), less than a round
   trip costs. Refuted if a short held 24 h does not pay its cost on 2022 .. 2025H1.

## What was not verified
Slippage and order-book depth; fills inside the 4 h bar; the last bars' funding. The protocol gates (rule C6) belong to the package's trainer and were not
run; the lab's own checks were (CAUSAL, SHUFFLE, PLANT). Trials so far: 42 on DEV, 8 in round 2.
