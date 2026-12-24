# PICK on paper (2026-12-24, before any day of the book exists): the filtered shorts with a target of 3 ATR

From `docs/results/pick-001.md`. Owner 2026-12-24: apply the filters you find suitable. The combination was chosen after its result had been seen, so only new days can judge it. **No money. No order is sent anywhere.**

## What runs
- The trades of the second paper book (`docs/audit/2026-12-24-shortrisk-paper/PREREGISTERED.md`), all coins, frozen MASTER and frozen risk model, nothing retrained. That book and its rules do not change.
- Each day's trades are one fifth of the book. Each trade is entered at the 04:00 open and closed at entry plus (long) or less (short) 3 x ATR(14 daily candles) if a four-hour candle reaches it, else after
  five days. Gross about 0.86 of capital. No leverage.
- Cost 0.08 % at each end of every trade, funding as paid until the exit. Trades of the same coin on two days are not netted, so the cost is a little too high.
- `lab/xs/xs_pick.py`, called by `lab/xs/xs_short.py`; ledger `docs/paper/pick/`: `entries.csv` (never changed once recorded), `days.csv` and `trades.csv` (computed from it). Books: `pick`; `short`, the same
  trades without a target; `plain`, without filter and target.
- First day **2026-12-25**. Only final days (their funding is published) are judged.

## The rules
1. **Does it earn? Day 365 and day 730:** PASS if the net of `pick` has a block CI95 above 0 (95 and not 90, because three books now run). FAIL if the net is at or below 0. Otherwise it goes on; what has not
   passed by day 730 is closed as NOT SHOWN.
2. **At any time:** closed if its fall from the highest point passes 20 %.
3. `pick` less `plain` and `pick` less `short` are information.

If MASTERPAPER or SHORTRISK is closed as FAIL, the owner is asked whether this one goes on. A PASS is a reason to talk about a small trial with real orders, not a start of one.

## How likely, said beforehand
If the true Sharpe were the 1.88 of the replay, rule 1 passes on day 365 in about 47 % of cases and by day 730 in about 76 %. At half of that, about 15 and 26 %.

## Checks of the runner before the first day
The replay of the four years through `xs_pick.py` gives the reading's numbers (plain +0.0439, short +0.0538, pick +0.0631 % a day). With the data cut in the middle of open trades, every known day is the same as with
all the data. The files of the second book are byte for byte the same as before this change (2026-11-20 .. 11-30, positions only). No result of a day after 2026-06-30 was computed.
