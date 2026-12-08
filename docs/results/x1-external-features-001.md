# X1: funding and the top traders' long / short ratio predict a coin's relative move, beyond the model's margin

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, "Round X1" (2026-12-08 20:16 UTC, before any
feature was computed).
Failure reading: not applicable (a screen of inputs, no trained arm; the X1 arm gets its own reading)
Status: FINAL for S1 and S2. The training arm is not run yet; it is pre-registered on its own before it runs.

Runs:
- Data: `docs/audit/2026-12-08-external-features/fetch_vision.py` (data.binance.vision, USD-M) for the 23 coins:
  - funding from 2020;
  - the 5-minute metrics from 2021-11-01.
- S1: `screen_x1.py`, run here at 20:17 UTC.
- S2: `screen_x1_s2.py`, run on Colab on the four seeds' test tables (Y365s8 + Y365s8b).

## Pre-registered rules
S1 is the rank IC with the next 5-bar (20 h) relative return, over the seven fold TEST windows:

| feature | pooled IC | t | same sign | S1 | 2022 (information) |
|---|---|---|---|---|---|
| **FUND** (last funding rate) | **-0.0187** | -5.26 | 7/7 | **PASS** | -0.024 |
| **TOP_LS** (top traders' position long / short, log) | **-0.0256** | -3.58 | 7/7 | **PASS** | -0.040 |
| TAKER_4H | -0.0076 | -4.52 | 7/7 | fail (size) | +0.002 |
| OI_CHG_4H | -0.0047 | -2.18 | 5/7 | fail (size) | -0.010 |
| ACC_LS | -0.0094 | -1.46 | 5/7 | fail | -0.034 |
| OI_CHG_24H, FUND_CHG, TOP_LS_CHG_24H, ACC_LS_CHG_24H, TAKER_24H | \|IC\| <= 0.007 | | <= 5/7 | fail | |

S2 is the IC left after removing the rank of the four-seed margin within each timestamp:

| feature | IC on the model's rows | partial IC | per fold | same sign as S1 | S2 |
|---|---|---|---|---|---|
| FUND | -0.0172 | -0.0144 | -0.033 -0.021 -0.031 -0.008 -0.001 -0.009 +0.002 | 6/7 | **PASS** |
| TOP_LS | -0.0259 | -0.0269 | -0.014 -0.004 -0.046 -0.025 -0.043 -0.011 -0.044 | 7/7 | **PASS** |

**Both features go into one training arm** (pre-registered separately).

## What the data say
- **Both signals are contrarian.**
  - A coin with a high funding rate (longs paying shorts) underperforms the others over the next 20 h.
  - So does a coin whose top traders hold a high long / short ratio.
  - Crowded longs fall behind.
- **TOP_LS is about as strong as the model.**
  - Its |IC| of 0.026 is on a par with the model's own close rank IC (+0.027).
  - It holds in every fold and in 2022.
- **The margin barely knows them.** Its correlation with FUND is -0.01 to +0.16, and with TOP_LS -0.10 to +0.01.
  Removing the margin leaves almost the whole IC.
- **FUND weakens in the last three folds** (2025-2026): -0.009, +0.002 partial.

## Where it is right and where it fails
- TOP_LS holds in every fold. Fold 1 is the weakest (-0.004).
- FUND's partial IC fades after 2024. If it is a crowding premium that the market has learned, it may keep fading
  (the TF project's on-chain lesson, H15).

## Bias and limits
- 23 large coins only. The wide universe has more crowded small coins and is the place to check next.
- The metrics start on 2021-11-01. Earlier rows of the training data have no value, and the arm must mask them.
- The mark-price proxy (open-interest value / open interest) is not the candle close. The target is close to the
  model's, not equal to it.
- About 11 features were screened. Two passing at |t| >= 3.5 with 7 / 7 folds, and the 2022 period agreeing, is
  unlikely to be luck.

## Found along the way (information)
**The decision head's margin ranks the whole cross-section backwards** on most folds:
- its IC with the 5-bar relative return is -0.05 to +0.03 per fold-seed;
- 24 of 28 fold-seeds are negative;
- the run's own close mu IC is positive on all 28.

The E5 book trades only the margin's tails, which earn (momentum, `mx-real-4h-015.md`). Its body bets the wrong way.
This is the same split the forest found between the panel (reversal over the body) and our tails.

## Next hypotheses
1. **X1 arm:** Y365s8 plus FUND and TOP_LS as two input channels. They are masked before 2021-11 and scaled by train
   statistics. It is judged against s8x4 (round 19b) on E5 maker, with the same rule as round 19b.
2. **A contrarian sleeve without training:** short the top and long the bottom of TOP_LS per timestamp, at maker and
   taker. It is read beside E5 for correlation, since both feed one book.
3. The market-wide mean FUND has a time-series IC with the basket of -0.14 .. +0.08 by fold, negative in 6 of 7. It
   is an input of the market-timing model (`docs/audit/2026-12-08-external-features/PLAN.md`).
