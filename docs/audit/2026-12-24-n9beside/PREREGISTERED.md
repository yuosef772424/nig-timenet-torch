# N9BESIDE (2026-12-24, before its run): does the 3-day timer of N9 improve our daily book?

Ordered by the owner on 2026-12-24. CPU, saved forecasts (`lab/n9/beside.py`). It repeats the rule of TRENDLS (`docs/audit/2026-12-24-trendls/PREREGISTERED.md`) with another timer.

**What is already known:** the timer alone has Sharpe 1.46 on 2023-01 .. 2026-06 and the daily book about 1.5. Not known: how the two move together. So a pass is likely, and it leads to paper.

## The books
- DAILY: the beta-neutral book of our six seeds (LONGTRAIN), which decides. MASTER (four seeds) is the second reading.
- THE TIMER: arm m18 of N9, seeds 2 and 3 averaged. Its exposure is the mean of its decisions of the last 72 hours up to midnight, traded with the daily book at 04:00 UTC, so it is four hours
  older than in N9. Long only, on the equal-weight basket of the daily universe.
- **Size 0.5:** half of the exposure, about 5 % of capital on the mean. At size 1 the timer carries about the risk of the daily book itself.
- One account: the weights are added, then traded at 0.08 % a side, with funding. Days: 2023-01-11 .. 2026-06-13, where both have forecasts.
- Moved copies: the exposure shifted in time by 30 days or more, 200 draws.

## The rule, once, on our six-seed book
- **WORTH PAPER:** the Sharpe rises by 0.05 or more, it rises on 2023-24 and on 2025-26, the max drawdown is not more than 1 point larger, the rise beats 90 % of the moved copies, and it is above 0 with
  MASTER too. If the CI95 of the rise (paired, 10-day blocks) is also above 0, it is **PROVEN ON THESE DAYS**.
- **NOT WORTH IT:** the Sharpe does not rise, or beats less than 80 % of the moved copies. **UNDECIDED:** anything else.
- It takes the place of the TRENDLS timer in the paper book if it is worth paper and its Sharpe with the daily book is the higher one on the same days.
Information only: each year, sizes 0.2 and 1, each seed, the 100 oldest coins (its own target), BTC alone, the 8-hour target, both timers together, 0.15 % a side.

## Expected
Worth paper 60 %, undecided 30 %, not worth it 10 %; proven 20 %. Better than the TRENDLS timer 65 %.
