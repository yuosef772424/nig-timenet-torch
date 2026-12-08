# TF-1: the reference TF project's chicks report — a rising curve, no proven skill

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, "Round TF-1", written 2026-12-08 15:19 UTC
before any result was seen.
Status: FINAL for the report the owner sent (2026-12-08); a market-neutral, taker-cost rerun is asked for.

Runs:
- The owner ran `crypto-signal-prediction` `main.ipynb` (Colab, CPU, TF 2.21) on
  `preprocessing_output_latest.pkl.gz`. The data are 511 coins, 4 h bars, a 32-bar window, horizon 2 bars and
  3 features.
- One time split: train <= 2026-05-06, val <= 2026-08-16, test > 2026-08-22.
- The model is checkpoint ckpt-19 of the `..._scaled_am_d-model-16_..._transformer_...` run (d_model 16, 2 layers).
- Two sources:
  - Battery: `run_battery`, cells 33 and 35 of the notebook as saved on Drive at 15:52 UTC, read through the Drive
    connector.
  - Chicks: the `run_chicks` tearsheet, pasted by the owner. Its test is strided by 16 bars, so 35 periods (one every
    64 h over the test) and 17,832 trades.

## Pre-registered rules
| rule (TF-1) | reading | verdict |
|---|---|---|
| out of sample, more than one fold | one split; the test is 35 strided periods | weak: one fold |
| cost at maker (0.04 % RT) and taker (0.16 % RT) | chicks: 0.08 % RT only; battery: 0.16 % RT | taker: loses (battery) |
| all coins, universe fixed before the test | all 511 coins, every strided row, no selection | holds |
| market-neutral line decides | chicks ran with `market_neutral` off | not read yet |
| net CI above 0 | chicks: Sharpe 1.71, 95 % CI [-2.17, +5.90], t 0.86, p 0.197 | **fails** |
| skill over shuffled directions | permutation test: +0.1710 % a period against +0.1703 % for shuffles, p 0.478 | **fails** |

**The TF recipe does not beat ours:**
- At 0.08 % a round trip the chicks book makes +5.92 % over 35 periods (Sharpe 1.73, max DD -6.86 %).
- The profit is not separated from luck (p 0.197), and it is not separated from a random choice of the same up / down
  mix (p 0.478).
- At 0.16 % (the battery) every book loses: model -0.13 % a trade, CI [-0.19, -0.06].

## What the model learned
- **A weak ranking.** IC(mu, y) is +0.033 on TEST and +0.033 on VAL. Direction accuracy is 52 % on all rows.
- **A down bias.** P(p_dir > 0.5) is 0.36, against P(y > 0) 0.48.
- **The magnitude is near zero:**
  - mean |mu| / |y| is 0.038;
  - 99.9 % of predictions are under a quarter of the median move.

## Where it is right and where it fails
- The chicks profit sits in the second half of the test: half 1 -1.09 %, half 2 +7.08 %.
- The battery's weekly line is positive in 44 of 96 weeks.

## The samples it failed on
- Calm rows lose most at cost. The battery's smallest-move quintile has an accuracy of 0.506 and a net of -0.157 % a
  trade.
- The wildest quintile has an accuracy of 0.516 and a net of -0.199 %.

## Bias
- The model is short about 64 % of the time. The permutation result (shuffled directions within each period earn
  the same) says the curve is the up / down mix meeting a falling second half, not a choice of coins or times.

## Selective use
- **Confidence carries no information about being right.** The correlation of confidence with accuracy is -0.008,
  and close accuracy falls from 57.5 % in the lowest confidence bucket to 54.7 % in the highest.
- The battery's VAL-chosen confidence thresholds lose on TEST.
- **The high / low hit rates (57-68 %) are range mechanics, not tradeable** (B-004, and the TF note on the same-type
  reference).

## Why it failed
- **One named cause: the profit is direction mix times the market, not skill** (permutation p 0.478).
- Contributing factors:
  - a low cost (0.04 % a side);
  - a short, strided test (35 periods; the report says about 188 would be needed for t >= 2 at the same mean).

## Next hypotheses
1. The owner reruns `run_chicks` with `pnl_market_neutral=True` and `trade_cost_pct=0.16`. If the market-neutral
   curve still rises and beats the shuffles, TF-1 is read again.
2. The owner's observation that volatile coins are predicted more accurately is read on our battery tables (no
   training):
   - per-coin accuracy and net per trade against the coin's trailing volatility;
   - judged against 17n, where the DK20 profit was unrelated to calmness.

## Addendum (2026-12-08, the owner's second battery: the chicks model on the stride-16 test)
`run_battery` on the same 35-period strided split: VAL 18,040 rows, TEST 17,832 rows. Reading:
- **VAL contradicts TEST.**
  - VAL: IC -0.014, accuracy 0.509, and every confidence slice chosen on VAL loses on VAL (-0.24 % .. -0.31 % a trade).
  - TEST: IC +0.126, accuracy 0.560.
  - A ranking that is absent on VAL and strong on TEST is a test-period effect, not learned skill.
- **The model is a short book:**
  - P(p_dir > 0.5) is 0.12, so it is short 88 % of the time;
  - the market fell (P(y > 0) 0.43 on TEST);
  - the model makes +0.077 % a trade against +0.049 % for "always down" and -0.022 % for shuffled directions, CI
    [-0.35, +0.54].
- **Two weeks carry it:**
  - 2026-11-08 (accuracy 0.92, +1.19 %) and 2026-11-13 (0.97, +3.61 %);
  - 4 of 9 weeks are positive.
  - An accuracy of 0.97 over 179 trades is the whole market falling together under a short book.
- **The verdict "tradeable" is the best of the grid chosen after the fact:**
  - SHORT top 5 %, 777 trades, +0.56 %;
  - the market-neutral portfolio could not be computed (n < 50 periods);
  - suggestion row 228 already notes that this verdict reads one post-hoc cell.
- **Unchanged conclusion:**
  - no skill separated from the market's direction;
  - TF-1 fails.
- **The test that would decide:** the same model on all test rows (stride 1, about 570 periods, so the
  market-neutral section is computed), and on a test period where the market rose. A short book loses there.

## Addendum 2 (2026-12-08, the same chicks model on the full test, stride 1)
`run_battery` on all rows: VAL 287,949, TEST 288,325, 566 periods, 509 coins. **The strided curve was a sampling
accident.**
- The ranking is gone: IC is -0.013 on VAL and +0.002 on TEST. The model is still short 88 % of the time.
- On all rows after cost, the model ties the shuffled and "always down" rows:
  - model -0.113 % a trade, CI [-0.25, +0.04];
  - shuffled directions -0.113 %;
  - always down -0.107 %.
- **The market-neutral portfolio loses at every q** (-0.30 % .. -0.31 % a period, VAL choice q 30 %). The 41 / 95
  positive weeks are no better than chance.
- The per-coin table is spread both ways. With 56 trades a coin, its standard error is about 6.7 points of accuracy,
  so the top coins are the tail of noise.
- **The one consistent thread: the confident slice.**
  - Confidence >= Q75(VAL) has accuracy 0.561 on VAL and 0.561 on TEST.
  - Its net at 0.16 % is -0.016 % on VAL and +0.089 % on TEST.
  - At maker cost (0.04 %) that is about +0.10 % and +0.21 % a trade.
  - It is mostly short, so it carries the market's beta. It is not adopted. If it is ever read, it needs the
    market-neutral split and our marked account.
- TF-1 verdict unchanged: the TF recipe does not beat ours.
