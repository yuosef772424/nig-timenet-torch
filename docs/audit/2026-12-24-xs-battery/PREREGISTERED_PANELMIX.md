# PANELMIX: does a small part of the panel's long timing steady MASTER? (owner 2026-12-24)

Written before any number of the mix. No training. All these days were read before for each part alone, so a pass is a reason for a paper book and nothing more.

- **MASTER:** the daily net of `masterens-001` in `daily.parquet` of battery v2 (costs and funding in it).
- **PANEL:** the long book of `panel-rolling-001` as the account of `panel_long_audit.py` (a slot a coin, 0.08 % a side, funding), mean of seeds 0 and 1.
- **Days:** the days both have, 2023-01-08 .. 2026-06-14. A row of either is about 04:00 to 04:00. The sealed coins and the days from 2026-07-01 are not read.
- **The one judged mix:** 80 % MASTER + 20 % PANEL, rebalanced daily. The share is fixed here because the owner was offered "a small part"; 90 / 70 / 50 % are printed only.

| # | rule |
|---|---|
| 1 | Sharpe above MASTER's alone in both halves (to 2024-06-30, and after) |
| 2 | the paired difference of the two Sharpes over all days has a CI90 above 0 (10-day blocks) |
| 3 | scaled to MASTER's volatility, the largest drawdown is smaller than MASTER's |
| 4 | Sharpe above MASTER's when PANEL enters and leaves one hour late |
| 5 | Sharpe above 95 % of 100 mixes in which PANEL's hours (the basket at its breadth) are moved in time by 30 days or more, for the same basket mix at its own hours |
| 6 | Sharpe above the 80 / 20 mix with the one-line rule (buy a coin whose last day is under the VAL 10th percentile) |

**PASS** all six: register a paper book. **PROMISING**: 1, 3 and 5 hold. Otherwise **NO**. Printed only: other shares, the last year, the correlation (all days, MASTER's worst 5 % of days), the net a day.
