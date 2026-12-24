# Round ENTRYFILTER (2026-12-24, before any number exists): eight entry filters on MASTER's trades

Owner, 2026-12-24: apply filters of your own choice, for example SuperTrend. Exploratory: 2022-07 .. 2026-06 on unsealed coins has been read many times. No training. Trades, weights, cost and funding as in
Round TAKEPROFIT; held five days, no target and no stop.

## The filters (all known at 00:00 UTC, four hours before the entry; usual settings, none tuned)
1. **TREND:** SuperTrend(10, 3) of the coin on daily candles: longs only in an uptrend, shorts only in a downtrend.
2. **TREND4H:** the same on four-hour candles.
3. **MARKET:** daily SuperTrend(10, 3) of BTC: in an uptrend only the longs are entered, in a downtrend only the shorts; the other leg stays in cash. This book bets on the market.
4. **STRETCH:** no long with RSI(14) above 70, no short with RSI(14) below 30.
5. **FUNDING:** without the fifth of each leg that paid the most funding in three days (ended a day before the decision).
6. **SEEDS:** without the fifth of each leg on which MASTER's four seeds disagree most.
7. **SECOND:** only coins that OWNMSE, our own model, puts on the same half of its list.
8. **LIQUID:** without the fifth of each leg with the lowest 30-day turnover.

What is left of a leg is scaled back to its gross, by at most three times; if one leg would need more, both legs are made smaller by the same factor, so that the book stays neutral (not for MARKET).

## The rule
Filtered book less plain book, % of capital a day, blocks of 10 days.
- **HELPS:** the CI at 1 - 0.05 / 8 is above 0 and the difference is above 0 on both halves. **HURTS:** that CI is below 0. Otherwise **NO DIFFERENCE SHOWN.**
- A filter that helps is MASTER's own gain only if it is also better than the same filter on ten RANDOM books (CI95 of the difference above 0). SEEDS and SECOND have no RANDOM twin.
- Printed, not judged: the net of the trades left out, and each filter on top of the SHORTS risk filter.

## Expected by the lead
No filter passes (80 %). TREND leaves out about half of the trades and does not help: MASTER sees the trend already in its 158 features. The best chance is SECOND.
