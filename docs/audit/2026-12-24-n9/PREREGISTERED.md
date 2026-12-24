# N9 (2026-12-24, before any number of the new target): the old model that earned from timing, trained on timing

Ordered by the owner on 2026-12-24: MARKETTIME (`docs/results/markettime-001.md`) asked the question of our newest net, on daily bars, five days ahead and another universe. The step N9 was written for
the November model, whose money was timing. **The owner is right: that round does not answer N9.** This one changes the target and nothing else.

## The model
- Arm R of `rolling-r23-001`: the single-coin GRU, 32 bars of 4 h (high, low, close), the 100 longest-listed coins, 400,000 rows a fold, 8 epochs with patience 3, chosen by the raw loss on VAL, 7
  expanding folds of 180 days, TEST 2023-01 .. 2026-06, seeds 2 and 3 (the fresh seeds N9 asked for). It runs on the code of that day (tree 00524fb), with the same torch version.
- **The data had to be built again:** the artifact `c572b1b36960` was overwritten in November. `lab/n9/old_art.py` builds it from its own candle cache (535 coins, 2,519,843 rows; the 1,070 missing ones
  are the last two bars of every coin). The weights saved in November give, on the rebuilt inputs, the forecasts saved with them: correlation 1.000000 on folds 0 and 6, largest gap 0.002 sd
  (`lab/n9/check_old.py`). So the saved tables of R are a fair control and are not trained again.
- Two arms, the two ends of "the next 8 h - 3 d move of the equal-weight basket": **m2** (8 hours) and **m18** (3 days). The close label of every coin becomes the market's move: log(1 + the mean simple
  return of the 100 coins listed longest at that time). The labels of the high and the low, and their losses, stay the coin's own. For m18 the purge between TRAIN, VAL and TEST uses 3 days.

## The book (`lab/n9/read_n9.py`), the one of the N8 account
Long only. Exposure = the share of the coins whose forecast is in the best 10 % of the fold's VAL. It holds the equal-weight basket of the fold's coins, in two sub-books of 8 hours, 0.08 % a side on the
change of the exposure, compounded; for m18 a decision is held 3 days (nine sub-decisions). As in the record: no funding, and the cost of keeping the basket at equal weights is not charged. TIMING is
the daily return less that of the same mean exposure held flat. The exposures of the two seeds are averaged.
Simple timers through the same rule: DIP (the share of coins whose last day is in the worst 10 % of VAL) and TREND (last 20 days, best 10 %).

## The rule, once, for each arm
- **IT TIMES THE MARKET:** TIMING has its CI97.5 above 0 (10-day blocks), is above 0 on both seeds, in 2023-24 and in 2025-26, beats 95 % of 200 moved copies, and its Sharpe is above DIP's and TREND's.
- **NO TIMING:** TIMING at or below 0, or less than 80 % of the moved copies. **UNDECIDED:** anything else.
- **Does the target help?** The Sharpe less R's on the same days: PROVEN BETTER if its CI95 is above 0, NOT BETTER if it is at or below 0, else BETTER, NOT PROVEN.
- **The look** (futility only), after seed 2 of both arms is whole: an arm whose TIMING is at or below 0 stops. A good number there is not a pass.

## Checks of the reader, before the run
R's own tables put in the place of m2 give R's numbers and a difference of 0; a forecast that knows the next 8 hours gives +55.6 % a year, Sharpe 3.83. R, seeds averaged: +18.7 % a year, Sharpe 1.01,
TIMING +0.048 [0.003, 0.094] a day, so R passes the first rule itself. DIP: Sharpe 0.62, TREND: 0.52, the basket always held: 0.16, BTC always held: 1.06.

## What is known, and expected
R itself (known from N8): +19.3 % and +17.4 % a year, Sharpe 1.24 and 1.09, its skill falling to about 0 in 2026. These days have been read many times, so a pass leads to paper and not to money.
Times the market: m2 15 %, m18 12 %. Better than the old target: likely for one arm 45 %, proven 5 %. A reason for doubt: the 100 coins share one label, so the 400,000 rows of a fold hold only about 4,000
different answers, and the coin's own move no longer teaches the net anything.
