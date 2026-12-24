# H8TIMING (2026-12-24, before any number): can the 8 h forecast choose when the daily model trades?

Ordered by the owner on 2026-12-24. The 8 h forecast is real and too dear to trade alone (`docs/results/h8-gate-001.md`). The daily model trades anyway; here the forecast only delays.

## The test (`lab/xs/xs_timing.py`, CPU)
- The daily book is that of Round MASTERENS, decided at 00:00 and traded at 04:00 UTC. BASE makes every trade at 04:00.
- TIMED has three slots a day, 04:00, 12:00 and 20:00. A forecast made four hours before the slot covers the eight hours after it (the `--late` ridge: nothing is traded at a price the
  forecast was made on). A buy waits while the coin's forecast is below the median of its moment, a sale while it is above. After three slots of waiting (24 hours) the trade is made anyway.
- Same prices, funding and 0.08 % a side for both. Books: MASTER (mean of four seeds), which decides, and LONGTRAIN (seeds 0 to 2) as a second reading.
- PLACEBO: the same rule with the forecasts of each moment shuffled among its coins, 40 draws. It has the same delays and no knowledge.

## The rule, once, four years, paired by day, 5-day blocks, CI95
- **TIMING PAYS:** for MASTER the CI95 of TIMED less BASE is above 0, the difference is above 0 on 2022-24 and on 2024-26, it beats at least 38 of 40 placebos, and it is above 0 for
  LONGTRAIN too.
- **NOT WORTH IT:** the upper end of the CI95 for MASTER is below +0.010 a day, or the difference is at or below 0.
- **UNDECIDED:** anything else.
Information only: the share of trades delayed, the cost, beta, and the kind form (slots 00:00, 08:00, 16:00, each at the moment of the forecast).

## Expected
The book trades only a quarter of the capital a day, and the 8 h forecast is worth about 0.02 % of what is traded. So the gain can hardly be above +0.005 a day, a tenth of the profit.
Timing pays 15 %, not worth it 60 %, undecided 25 %.
