# MARKETTIME (2026-12-24, before any number of it): a model trained to say WHEN to hold the market

Ordered by the owner on 2026-12-24 ("the training whose target was timing: review the documents, then run it"). It is step N9 of the November plan and row TIMING of `docs/plans/IDEAS.md`: named as
the larger edge by `independent-review-001.md`, `n8-account-001.md` and `dy1-daily-001.md`, put off, and never trained. Those books bought after crashes at 8 h and on 40 coins; their timing
IC fell from about +0.10 in 2023 to +0.01 in 2026. H8TIMING was another question (when to place the trades of the daily book).

## The model (`lab/xs/xs_time.py`, T4)
- The net of NOCOINS (MASTER, each coin alone), its optimiser and its MSE loss. Every model of XS1 removes the market from its target. This one keeps it: the coin's own 5-day return from the
  traded price, over its usual 5-day move (60 days, known at the decision), clipped at 4. No normalisation within the day, which would remove what is asked for.
- Two arms that differ in one thing: `own` sees the coin's 158 features; `market` also sees the 63 market columns (BTC, ETH, the basket), as inputs and in the gate. In `own` they are zero.
- 16 quarters, 2022-07 .. 2026-06, walk-forward, on the open coins; training ends 180 days before each quarter, and those 180 days (VAL) only set the scale of the exposure.
- Epochs: one number for both arms, of 1, 2, 4, 8, 12, 16 and 24, by the mean share of variance explained over three half-years that end before 2022-07-01 (`--pick`, seed 0, both arms averaged).

## The book (`lab/xs/xs_time_read.py`, CPU)
Long only. The level of a day is the mean forecast over the coins of the universe. The exposure is the share of the VAL days with a level not above it, 0 to 1, each decision held five days. It holds
the equal-weight basket, traded at 04:00 UTC, 0.08 % a side and funding. Two seeds, their exposures averaged.
**TIMING** is the net less the net of the same mean exposure held flat. A moved copy is the same exposure shifted in time by a random 30 days or more (200). TREND (the basket's last 20 days)
and DIP (the last 5 days, sign turned) go through the same rule as trivial timers.

## Checks before the run
- The reader gives +0.45 a day for a forecast that knows the future, and +0.005 [-0.019, 0.027] for noise (made-up scores).
- A planted market signal must be learned: level and signal correlate above 0.5 in the first two quarters, else the round does not start.

## The rule, once, four years, 10-day blocks, CI97.5 (two arms)
- **IT TIMES THE MARKET:** for an arm TIMING has its CI97.5 above 0, is above 0 on 2022-24 and on 2024-26, beats 95 % of the moved copies, and is above TREND's and DIP's.
- **NO TIMING:** for both arms TIMING is at or below 0, or beats less than 80 % of the moved copies, or is not above the better trivial timer.
- **UNDECIDED:** anything else.
- **The look** (futility only), after seed 0 of both arms is whole: STOP if TIMING is at or below 0 for both. A good number there is not a pass.
Information only: each year, each seed, Sharpe, drawdown, the exposure's rank correlation with the next five days.

## What it cannot show
Four years hold about 290 separate five-day periods. An edge below about 0.05 a day will not leave the interval, so UNDECIDED is likely even if a small one is there. These days have been read many
times by other rounds. A pass leads to a paper book, not to money.

## Expected
Times the market 7 %, no timing 63 %, undecided 30 %.
