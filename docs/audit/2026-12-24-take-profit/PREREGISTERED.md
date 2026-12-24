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
