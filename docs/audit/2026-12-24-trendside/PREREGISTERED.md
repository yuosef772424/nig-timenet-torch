# TRENDSIDE (2026-12-24, before its run): MASTER leans to its longs when the market rises and to its shorts when it falls

The owner's idea of 2026-12-24. CPU, saved scores. The model: MASTER (`masterens-001`, seeds 2 to 5, the one on paper), 5-day target, daily decision, 10 % a side.

**Known already:** TRENDLS (`trendls-001.md`, branch `claude/blissful-hawking-h5k0h6`) laid a trend position in the whole BASKET over the daily book and gained nothing with trend rules (Sharpe 1.50
against 1.51). MASTER earned less after 30 days of rise (+0.027 a day) than after a fall (+0.076). New here: the model's own legs are leaned, not the basket, and the trades are read by side and trend.

## The trend
Sign of the basket's return over the last 20, 30, 60 and 90 days, known at the decision. The judged trend `s` is the mean of the four signs, from -1 to +1, so the best one is not picked; each is printed.

## The books (same gross capital as the plain book when both legs are equal)
- PLAIN: long leg x 1, short leg x 1.
- **LEAN** (judged): the day's new longs x (1 + 0.5 s), its new shorts x (1 - 0.5 s): up to 75 % on one side. Held five days as they were entered.
- ONLY: x (1 + s) and x (1 - s): in a full trend only one side.
Fees 0.16 % and 0 for a whole trade; funding always.

## The rule, once, for LEAN at 0.16 %, 2022-07 .. 2026-06
- **HELPS:** the CI95 of the paired daily difference (10-day blocks) is above 0, the Sharpe rises on 2022-24 and on 2024-26, and the rise beats 95 % of 200 copies with `s` moved in time by 30 days or more.
- **PROMISING:** the Sharpe rises on both spans, beats 90 % of the copies, and rises for our six seeds (LONGTRAIN) too.
- **NO:** the Sharpe does not rise over four years, or beats less than 80 % of the copies. **UNDECIDED:** anything else.
Printed only: ONLY, each trend, the lean AGAINST the trend, always more longs, always more shorts, each year, and the five-day trades by side and trend (own return, not over the basket).

These days were read many times. A pass leads to a paper book, not to money. Expected: no 65 %, undecided 25 %, promising 8 %, helps 2 %.
