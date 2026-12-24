# Round TAKEPROFIT (2026-12-24, before any number exists): MASTER's trades with a profit target of 0.5, 1, 1.5, 2 and 3 ATR

Owner, 2026-12-24: test again with a take-profit at 0.5, 1, 1.5, 2 and 3 ATR. Exploratory: the four years 2022-07 .. 2026-06 on unsealed coins have been read many times. No training.

## Design
- Trades of MASTER as recorded: the traded tenth a side, and ALL coins (long above the middle of the day's score, short below). Entry at the open of the 04:00 candle, as in XS1. One RANDOM signal beside it.
- ATR: the mean true range of the last 14 daily candles, known at the decision. Target: entry plus (long) or less (short) k x ATR.
- Path: the 30 four-hour candles of the hold. If a candle's high (long) or low (short) reaches the target, the trade ends there at the target price. If not, it ends after five days as today.
- Returns with the market left in. Cost 0.16 % a round trip; funding up to and with the day of the exit. A target does not make the cost lower here, though a resting order might.
- **Beside it, the lead's addition:** a stop-loss alone at the same five distances. A stop fills at its price, or at the candle's open if that is worse. Inside one candle no slippage is counted, so in a jump
  the stop looks better than it would be.

## The rule
For each level, the traded trades with the book's own weights: net with the level less net without, % of capital a day, blocks of 10 days.
- **HELPS:** the CI99 is above 0 (five levels are tried) and the difference is above 0 on 2022-24 and on 2024-26.
- **HURTS:** the CI99 is below 0. Otherwise **NO DIFFERENCE SHOWN.**
The stops are read by the same rule with their own five levels. The hit rate is printed and is not evidence: a near target raises it by construction.

## Expected by the lead
The hit rate rises to 70 % or more at 0.5 ATR and the mean falls. No target helps (85 %). Stops: none helps (75 %).

# Part 2 (2026-12-24, after part 1, before any number of this part exists): the same with dangerous trades left out

Owner, 2026-12-24: test again and add a filter that does not enter the dangerous trades.
- **Filters**, each day, by the walk-forward risk of part 2 of WHENFAILS (refitted every quarter on earlier days only): SHORTS drops the riskiest fifth of the shorts (the rule of SHORTRISK); BOTH drops
  the riskiest fifth of each leg. The rest of the leg is scaled up to the same gross.
- Exits: none, the five targets, and the five stops of part 1. Weights, cost, funding and days as in part 1. Ten RANDOM signals get the same filters.
- **What is already known:** on these same days SHORTS alone gave +0.010 a day and BOTH alone -0.004 against random drops (`docs/results/whenfails-001.md`). Seeing the filter help again is therefore no
  new evidence. The new question is whether a target adds something **once the filter is on**.
- **Rule:** SHORTS with a target less SHORTS without one, book, CI99 (five levels): HELPS, HURTS or NO DIFFERENCE SHOWN as in part 1. The filter less no filter is printed with a CI95 for MASTER and for the
  mean of the RANDOM books.
- Expected: no target helps (85 %); the filter helps the RANDOM books about as much as MASTER (60 %), because the danger belongs to the coins and not to the signal.
