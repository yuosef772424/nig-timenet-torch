# ENTRYFILTER: SuperTrend and seven other entry filters are not shown to help MASTER; following BTC's trend is by far the worst

Pre-registration: `docs/audit/2026-12-24-entry-filters/PREREGISTERED.md`; all rows in `reading.txt` beside it. 48,056 recorded trades of MASTER, 2022-07 .. 2026-06, held five days, after 0.16 % and funding, the market
left in. Exploratory: these years have been read many times. Usual settings, none tuned.

Status: FINAL. Eight filters, all NO DIFFERENCE SHOWN.

Failure reading: not applicable (entry rules on recorded trades of one model; no model was trained or judged).

| filter | trades | net a trade % | net of those left out % | book, % a day | largest fall % | less plain [CI99.4] | halves |
|---|---|---|---|---|---|---|---|
| plain | 48,056 | +0.313 | | +0.0439 | 12.5 | | |
| TREND, daily SuperTrend | 24,607 | +0.405 | +0.216 | +0.0478 | 15.5 | +0.004 [-0.042, 0.049] | -0.029, +0.037 |
| TREND4H | 22,089 | +0.180 | +0.425 | +0.0382 | 6.9 | -0.006 [-0.046, 0.036] | -0.002, -0.010 |
| MARKET, SuperTrend of BTC | 24,028 | -0.434 | +1.059 | -0.0302 | 51.7 | -0.074 [-0.179, 0.022] | -0.032, -0.116 |
| STRETCH, RSI | 46,314 | +0.327 | -0.067 | +0.0391 | 13.4 | -0.005 [-0.015, 0.004] | -0.007, -0.003 |
| FUNDING | 37,183 | +0.352 | +0.180 | +0.0509 | 10.0 | +0.007 [-0.013, 0.029] | -0.005, +0.020 |
| SEEDS | 37,183 | +0.282 | +0.418 | +0.0433 | 16.7 | -0.001 [-0.013, 0.014] | +0.004, -0.005 |
| SECOND, OWNMSE agrees | 41,989 | +0.289 | +0.480 | +0.0452 | 12.5 | +0.001 [-0.010, 0.013] | +0.003, +0.000 |
| LIQUID | 37,183 | +0.330 | +0.254 | +0.0477 | 15.9 | +0.004 [-0.014, 0.021] | +0.008, -0.001 |
| for comparison: SHORTS risk filter | 42,619 | +0.418 | | +0.0539 | 7.1 | +0.010 (takeprofit-001) | |

## Reading
- **TREND** uses 0.60 of the plain book's capital and earns about the same, but not steadily: its Sharpe is 0.12 on 2022-24 and 4.20 on 2024-26 (plain: 1.85 and 2.50; added after the reading). The RANDOM books gain +0.032
  [0.017, 0.048] from it, MASTER +0.004. Trend following paid on these coins, mostly late; MASTER already holds part of it.
- **The trades against the trend earn too** (+0.216 daily, +0.425 on four-hour candles), so leaving them out costs money.
- **MARKET** turns a neutral book into a bet on BTC's direction: it loses and falls by 51.7 %. Turning the rule round (+1.059 a trade) would be picked after the reading, on few independent moves of the market.
- **SEEDS and SECOND:** agreement between seeds or models does not mark the better trades. The lead's best guess (SECOND) was wrong.
- **On top of the SHORTS risk filter** none of the eight is shown to add: the best is LIQUID, +0.009 [-0.004, 0.022].
- The risk filter stays the only one worth paper trading. It works on the size of the rare loss and not on the direction.

## Checks
The SuperTrend code equals a textbook loop on made-up candles (25 flips). The filters of 2024-08-28 are the same when the data end on that day. The profit of a trade is booked on its entry day here, so falls and
Sharpe ratios are a little kinder than those of the daily book.

## What was not verified
Other settings of SuperTrend (none tried, on purpose), the four-hour SuperTrend as an exit, and the filters with a target.
