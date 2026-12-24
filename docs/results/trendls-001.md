# TRENDLS: the trained market timer, long and short at 20 %, is worth a paper book beside our daily model; the plain trend rule is not

Pre-registration: `docs/audit/2026-12-24-trendls/PREREGISTERED.md`. Table: `reading.txt` there. CPU, saved scores, read once on 2026-12-24.

Status: MODEL is WORTH PAPER, TREND is NOT WORTH IT, by the registered rule. **Not proven:** the CI95 of the rise holds 0, and the number of MODEL was nearly known before the round.

Failure reading: not applicable (a book test on saved scores, no model was trained; the timer itself is read in `markettime-001.md`)

## The numbers
Net in % of capital a day, 2022-07 .. 2026-06, one account, 0.08 % a side and funding. The overlay is at most 10 % long or 10 % short of the basket.

| | net | Sharpe | rise, CI95 | 2022-24 / 2024-26 | max DD % | moved copies beaten |
|---|---|---|---|---|---|---|
| our six seeds alone | +0.051 | 1.51 | | | 12.8 | |
| with MODEL | +0.059 | 1.66 | **+0.147** [-0.120, 0.421] | +0.217 / +0.088 | 13.0 | 96 % |
| with TREND (mean of four rules) | +0.055 | 1.52 | +0.005 [-0.305, 0.337] | -0.024 / +0.025 | 12.7 | 73 % |
| MASTER alone | +0.053 | 1.51 | | | 12.3 | |
| MASTER with MODEL | +0.061 | 1.63 | +0.122 [-0.137, 0.384] | +0.197 / +0.060 | 11.8 | not run |
| MASTER with TREND | +0.056 | 1.50 | -0.006 [-0.302, 0.308] | -0.017 / +0.003 | 11.2 | not run |

## What it says
- **It adds to both daily books,** which were trained apart from it, at no larger drawdown. It adds a second source of profit and does not improve the first.
- **The model does something the trend family does not:** MODEL less TREND is +0.142 of Sharpe [-0.065, 0.344], likely and not proven. `markettime-001.md` found that the 30-day rule alone does as
  well as the model. That rule was the best of four; the mean of the four does not.
- **The effect fades:** the rise is +0.22 in the first two years and +0.09 in the last two, and 2026 is worse with it (+0.077 against +0.086 a day).
- **It lives in the small coins.** Held in BTC alone the rise is +0.015. A small account that cannot hold about 165 coins at 0.06 % each does not get it.
- The size does not matter much: 10 % gives +0.095 and 30 % gives +0.161.

## Next
- Paper, registered before its first day: our six-seed book with and without the overlay, on the same days (row TIMEPAPER). It needs a frozen `own` net: the round saved scores and no weights.
- Not for the trial with real money: the gain is unproven, fades, and needs a basket that a trial account cannot hold.
- To try on saved scores first: a basket of the 20 to 30 most traded coins (row FEWCOINS), between BTC alone and all 165.
