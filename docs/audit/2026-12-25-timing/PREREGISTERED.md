# Round TIMING-L (2026-12-25, written before any signal or return was computed): a long-only market-timing model, held 8 to 24 hours

Owner task 2026-12-25: "a model that chooses the trades by timing, like the panel model; the panel's timing is good but not
enough; one good version in one direction is enough; 8 hours to a day to the target". This is row TIMING of
`docs/plans/IDEAS.md` (old step N9): no model here was ever trained on the timing itself.

## Why long, and why the basket
- `n8-account-001` section 4: the panel's money is its breadth times the market: the timing beat 100 % of time-shifted placebos,
  and the whole basket held at that breadth beat every book of a few coins.
- `short-side-001`: shorts lose the convexity part and fight the drift. So one direction: LONG or cash.
- Known weakness: that timing faded in 2026 (IC 0.00 to 0.03). A pass has to survive it.

## Data (`lab/timing/tm_data.py`)
4 h candles and funding of Binance USDT perpetuals (public archive, `lab/xs/xs_fetch.py`), 2020-01 .. 2026-06, delisted ones
included. Basket: the 30 coins with the highest 30-day median turnover among those at least 60 days old and trading on
weekends like a crypto coin, chosen at each month's start by what was known then, equal weights. Decision at the close of each 4 h bar, traded at
the open of the next one. **Closed and not read here:** the 183 sealed coins and every bar from 2026-07-01 on (O-6).

## Target and inputs
Target: the basket's log return over the next H bars, divided by its trailing volatility; H = 2, 3 or 6 bars (8, 12, 24 h).
Inputs, all known at the decision: moves of the basket, BTC and ETH over 1 to 180 bars in volatility units, breadth, dispersion, short over
long volatility, distance from the highs, turnover surge, taker-buy share, funding level and change, hour and weekday.

## Arms
| arm | model |
|---|---|
| RIDGE | ridge on the market inputs (the bar a network has to beat, idea RIDGEGATE) |
| LGB | small LightGBM on the same inputs, 5 seeds averaged |
| SET | the panel arm: one shared encoder reads each basket coin's last 32 bars, the coins are averaged, and a head on that average plus the market inputs forecasts all three horizons; 5 seeds averaged |
| ENS | the mean of the three forecasts, each in units of its own trailing spread |

Refit every quarter on all earlier data (labels that end before the quarter only), first forecasts 2021-07.

## The book
Long when the forecast is in the top q of its own last 365 days of out-of-sample forecasts (q = 10, 20 or 30 %), else cash. Each
signal buys 1/H of the capital and holds H bars, so consecutive signals overlap and net. No leverage. Cost 0.08 % a side on the netted turnover per
coin; funding at its real rates.

## Two periods, two uses
- **DEV 2022-01 .. 2023-12:** choose ONE configuration among 4 arms x 3 horizons x 3 q (36 variants). Rule: the (arm, H) with the
  highest net Sharpe averaged over the three q (a plateau, not a peak), then its best q.
- **JUDGED 2024-01 .. 2026-06 (10 quarters):** read once, for that configuration. The other cells are printed afterwards as
  information and cannot replace it. This span was read by other rounds of the project, so a pass is exploratory (C5).

## Accept rule on JUDGED (all of them)
1. mean day after cost and funding above 0, 5-day block CI90 above 0;
2. Sharpe above the 95th percentile of 500 time-shifted copies of its own exposure;
3. Sharpe above every reference: always long, and the rules REV24 (long after a 24 h fall, same q), TREND (basket above its 30-day
   mean), and BTC held;
4. at least 6 of 10 quarters above 0;
5. mean day above 0 at 0.15 % a side, and when every trade is one bar (4 h) late;
6. mean day above 0 without the best and worst 5 % of days.

Health checks before the read: CAUSAL (changing later candles moves no earlier input), SHUFFLE (labels permuted in 30-day blocks: IC near
0), PLANT (a planted forecastable part is found by every arm). A pass may go to 2026-07-01 onward once, only if the owner says so.

## The lead's expectation
IC of 0.03 to 0.06 on JUDGED, gross positive, Sharpe 0.5 to 1.0 against about 0 for always long on alts; one chance in four of a
full pass, with rule 1 the likeliest to fail (2.5 years need a Sharpe near 1.05).

## Amendment 1 (2026-12-25, after DEV was read, before any number of JUDGED): the configuration that is judged
- The registered rule picks **ENS, H = 2 bars (8 h), q = 20 %** on DEV: net Sharpe 1.71, +0.149 % a day, max drawdown 36 %; always long
  -0.25. By family over the three q: ENS H2 1.63, ENS H3 1.51, LGB H3 1.30, SET H2 1.19, RIDGE at most 0.41.
- The drawdown is one event (2022-04-04 .. 05-12, LUNA): the model buys panics, and that one went on. So one size rule is added, tried on DEV
  only: **a signal's size = min(1, the basket's usual 7-day volatility / its present one)**, "usual" = the median of the last 365 days. On DEV it
  raises the Sharpe and cuts the drawdown at each of the three q (at 20 %: 1.79 and 26 %). A slower version (the 30-day volatility) changed nothing
  and is dropped. This makes 42 variants looked at on DEV.
- **Judged: ENS, H = 2, q = 20 %, with that size rule**, by the six rules above. The same book without it is printed beside it.
- Checks: CAUSAL passed (inputs move by 3e-12, windows and weights by 0); SHUFFLE IC between -0.019 and +0.012; PLANT (oracle 0.10): RIDGE
  0.03 to 0.06, LGB 0.06 to 0.08, SET 0.04 to 0.06.

## Outcome of the judged read (2026-12-25): FAIL, rules 1 and 4; see `docs/results/timing-001.md`

## Round 2 (2026-12-25, written after JUDGED was read and before any number below): why did it stop, and would a guard have seen it?
JUDGED is spent. **Everything here is exploratory on read data; it can only name a candidate for bars from 2026-07-01 on.**
What was seen: IC 0.04 to 0.15 in the seven half-years 2022H1 .. 2025H1, about 0 in the two after, for every arm.
1. **BASKETCHECK (a fault first):** the same forecasts against BTC and against ten fixed majors, by half-year, and the age of the basket's coins. If
   the majors kept the skill after 2025-07, the basket's composition is the cause, not the signal.
2. **GUARD:** skill that lasts years and stops for a year can be watched. Trade only while the book's own paper result (it is always kept on
   paper, net of cost) over the last L days is above 0; L = 60, 120, 180, all three printed. Refuted if two of three L do not beat the plain book's Sharpe
   over 2022-01 .. 2026-06, or if they do not cut the loss of 2025-07 .. 2026-06 by half.
3. **RECENT:** fit on the last two years only instead of all data (LGB, SET, RIDGE; same settings). Refuted if the IC of 2025-07 .. 2026-06 of the
   mean forecast stays below 0.02.
Book in all: ENS, H = 2, q = 20 %, not sized and sized, both printed.

## Round 3, frozen and NOT run (2026-12-25): the one read of new data, only on the owner's yes
Book: ENS, H = 2, q = 20 %, not sized, `guard(look=120)`, everything else as in `lab/timing/` at the commit of this line, refit each quarter.
Data: 2026-07-01 to the last complete month. Printed: the traded book, its paper book (always on), the IC, always long, the time-shifted copies.
- CONFIRMED: paper mean above 0, IC above 0.03, and the traded book not below 0. Next step: paper trading.
- CLOSED: paper mean at or below 0. The timing line on candle inputs ends.
- Otherwise UNDECIDED, and paper trading goes on without money.
