# N9BESIDE: the 3-day market timer lifts our daily book from Sharpe 1.32 to 1.70, and misses one bar of the rule (drawdown) by a tenth of a point

Pre-registration: `docs/audit/2026-12-24-n9beside/PREREGISTERED.md`. Table: `reading.txt` there. CPU, saved forecasts, read once on 2026-12-24 17:46 UTC.

Status: UNDECIDED by the registered rule. Every bar passes but one: the max drawdown grows by 1.1 points (12.8 % to 13.9 %) and the rule allows 1. The rule stands as it was written.

Failure reading: not applicable (a book test on saved forecasts, no model was trained; the timer itself is read in `n9-001.md`)

## The numbers
Net in % of capital a day, 2023-01-11 .. 2026-06-13, one account, 0.08 % a side and funding. The timer at half size: 4.8 % of capital in the basket on the mean, 27 % at the most, long only.

| | net | Sharpe | rise, CI95 | 2023-24 / 2025-26 | max DD % | moved copies beaten |
|---|---|---|---|---|---|---|
| our six seeds alone | +0.045 | 1.32 | | | 12.8 | |
| **with the N9 timer** | +0.066 | **1.70** | **+0.385** [0.003, 0.686] | +0.591 / +0.134 | 13.9 | 100 % |
| with the TRENDLS timer | +0.056 | 1.54 | +0.224 | | 13.0 | |
| with the same mean held flat | +0.047 | 1.30 | -0.017 | | 15.6 | |
| MASTER alone | +0.052 | 1.48 | | | 12.3 | |
| MASTER with the N9 timer | +0.072 | 1.82 | +0.337 [-0.030, 0.625] | +0.467 / +0.145 | 12.4 | 100 % |

## What it says
- **The two do different work.** Their daily returns correlate +0.04 (MASTER +0.08): one picks coins and is neutral to the market, the other holds the market a tenth of the time.
- **It is the timing and not the market:** the same mean exposure held flat takes 0.02 off the Sharpe.
- **It carries a dearer trade:** at 0.15 % a side the daily book falls to Sharpe 0.77, with the timer to 1.19.
- Both seeds of the timer add (+0.29, +0.46). The 100 oldest coins give +0.32, **BTC alone +0.19**: half of the gain is left for an account too small for a basket.
- **The drawdown** is the same fall, 2025-09 to 2026-04, a little deeper because the book carries 12 % more risk. Scaled back to the risk of the daily book it is 12.4 %, below the 12.8 % of the daily
  book. This was looked at after the verdict and does not change it.
- **2026 again:** the timer adds nothing there (+0.044 a day with it, +0.046 without). Its four best quarters give about 20 of the 25 points it adds.
- Against the TRENDLS timer: +0.16 of Sharpe [-0.22, 0.48], likely and not proven. Both together give 1.84.

## Next
- N9PAPER: paper books side by side, registered before their first day. The weights of the folds are on Drive (`n9-001/weights`), but the
  last one ends its training in 2025, so the timer should be trained once more on all days and frozen.
- Not for real money: the lower end of the interval is 0.003, these days have been read many times, and 2026 is empty.
