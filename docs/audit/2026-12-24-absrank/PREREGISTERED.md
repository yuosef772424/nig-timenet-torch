# Round ABSRANK (2026-12-24, before any number of its trainings): the coin's own move, and a loss weighted by its rank

The owner's idea: train on the ABSOLUTE move of a coin and multiply or divide the loss by the coin's rank, so that the ends, which the book trades, count more than the middle. The owner confirmed this
reading and the three arms on 2026-12-24.

## The arms
Our daily model of LONGTRAIN (158 inputs over 8 days, 24 epochs, the last weights, 16 quarters) with another loss on the close mean (`lab/xs/xs_loss.py`, `abs_mse`; `wide158.py --loss abs_*`).
**NOW** (LONGTRAIN, already trained): the squared error against the 5-day return less the day's mean, over the day's spread. The three arms use the coin's own 5-day return in units of 10 %, the same unit
on every day. All four leave out the 2.5 % highest and lowest returns of a day.
- **NONE:** no weight. It separates the change of the target from the weight.
- **REAL:** the weight by the place of the REALISED return in its day (the owner's version, for both ends).
- **OWN:** the weight by the place of the model's OWN forecast in its day, without a gradient through it (the lead's change).
The weight is 0.25 + 1.5 |2u - 1| with u the place in 0..1: an end counts seven times the middle, the mean is 1. Dividing by the raw rank is not trained: it puts 52 % of a day on ten coins and its best
constant forecast is +8.9 % for calm coins and +33.7 % for wild ones (`rank_weight.py`).

## The reading (`lab/xs/xs_absrank_read.py`), seeds 0, 1, 2 against the same seeds of NOW
The XS1 book: beta-neutral, 10 % a side, five overlapping fifths, 0.08 % a side and funding, 2022-07 .. 2026-06. Paired by day, 5-day blocks, CI95.
- **BETTER THAN OURS:** the paired net against NOW has its CI95 above 0, and the nine rules of `xs_ens.py` pass. **BETTER, NOT PROVEN:** above 0 only. **NO BETTER:** at or below 0. **WORSE:** the CI95
  below 0.
- **Does the weight help?** REAL less NONE and OWN less NONE, by the same words. **Which rank?** OWN less REAL.
- Information: rank IC, the link of the score with volatility, the mean forecast by volatility fifth, the share of forecasts above 0, and whether the mean forecast of a day knows the market's next move.
- **The look** (futility only), after seed 0 of the three arms is whole: an arm whose net is at or below 0 stops. A good number there is not a pass.

## Check before the run
`wide_many.py` trains the three losses side by side on a T4. With a planted linear signal (strength 0.2, one quarter, 8 epochs) the forecasts hold it with a rank correlation of 0.70 (NONE) and 0.65
(OWN); REAL is noted in the results. By hand and by known answer: `tests/lab/test_xs_dev.py`.

## Expected
NONE no better than NOW 75 %: 39 % of the variance of the absolute move is the whole market, which tells no coin from another, and wild days count more. REAL leans to wild coins on the long side, OWN does
not. OWN above NONE 55 %, REAL above NONE 35 %. Any arm better than NOW 25 %, proven 3 %. These years have been read many times, so a win leads to paper and not to money.

## A look at the finished parts (2026-12-24 18:00 UTC, asked for by the owner; it changes no rule and stops nothing)
Seed 0, the seven quarters all arms had (2022Q3 .. 2023Q3, 2026Q1, 2026Q2; 638 days), against NOW seed 0 on the same days. Net % a day: NOW +0.026, REAL +0.018, OWN +0.008, NONE -0.013; every paired
CI95 holds 0. Rank IC: NOW 0.055, NONE 0.029, REAL and OWN 0.021. REAL's profit is one quarter (2026Q2, +17.7 %). The mean forecast of a day has a rank correlation of 0.16 to 0.18 with the market's next
5 days in all three arms: overlapping days, no control yet, to be read with moved copies at the end.
