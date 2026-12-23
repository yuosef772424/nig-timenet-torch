# Round XS1 (2026-12-22, written before any signal or return was computed): open-source financial models on a wide, market-neutral book

Owner task 2026-12-22: hold for days is acceptable if the market risk is handled; train open-source models made for
financial data with their default loss and objective; widen the universe toward 500 coins; an independent audit runs
beside this round (its findings are not known at the time of writing).

## What was refused or changed, and why
- **500 at once does not exist.** 930 USDT perpetuals are in the archive; 183 are sealed for the final exam and stay
  closed; many new ones are stocks, funds and metals. What remains is about 445 coins over the years, 170 to 195 of
  them tradable on a given day under the rules below. Lowering the turnover floor to reach 500 would fill the book with
  coins that cannot be traded at the cost charged.
- **Kronos before July 2024 is not evidence.** Its paper says the pre-training data extend to June 2024. Every arm is
  therefore judged from 2024-07-01.

## Data (`lab/xs/xs_data.py`)
Daily bars built from 4 h candles; decision at 00:00 UTC, traded at the open of the 04:00 candle. Universe by what was
known on the day: 90 days old, 30-day median turnover >= 3 M$, moves on weekends (weekend / weekday mean absolute
return > 0.45 over 90 days, which removes stocks), delisted coins kept while they traded.
- **Judged:** 2024-07-01 .. 2026-06-30 (8 quarters). **Printed only:** 2022-07 .. 2024-06, for models trained here.
- **Holdouts, both closed:** 2026-07-01 on, and the 183 sealed coins. The code cuts the first off before any feature.

## The book, the same for every arm
Each day long the top 10 % and short the bottom 10 % of the signal, inverse 60-day volatility inside a side, at most 5 %
a coin, half of the capital a side; the side with the larger beta to the basket is scaled down until the betas cancel.
Held 5 days as five overlapping fifths. Cost 0.08 % a side on the netted turnover; funding charged at its real rates.

## Arms
| arm | source | objective (its default) | trained on |
|---|---|---|---|
| LGB | Microsoft Qlib, Alpha158 + LightGBM with the benchmark's parameters (MIT) | MSE on the label's cross-sectional z-score | walk-forward by quarter, validation = last 180 days |
| MASTER | SJTU-DMTai, AAAI 2024, official module (MIT) | MSE on the z-score, extreme 5 % of labels dropped | the same |
| KZ | Kronos-small with its tokenizer (MIT), as published | none (zero-shot) | nothing here |
| KF | Kronos-small fine-tuned with its official recipe | next-token cross entropy | days before 2024-07 less a validation half-year |

The label of LGB and MASTER is the 5-day return, traded price to traded price. Seeds 0 and 1 for each trained arm.
References, not arms: ridge on Alpha158; the rules REV5, MOM30, LOWVOL (minus the 60-day volatility) and CARRY (minus the
7-day funding). LGB and the references run on the CPU now; MASTER, KZ and KF need the GPU.

## Accept rule (each seed)
1. day mean after cost and funding above 0, 5-day block CI90 above 0;
2. at least 6 of 8 quarters positive;
3. Sharpe a day above every reference's on the same days;
4. absolute beta of the book's days to the basket below 0.10;
5. the audit: CAUSAL (future candles do not move features or signal), SHUFFLE (rank IC within +-0.01 on shuffled
   labels), COST (still above 0 at 0.15 % a side), TAIL (above 0 without the best and worst 5 % of days), CROWD (no coin
   above 15 % of the summed P&L), LIQUID (above 0 on the more liquid half of the universe).
A pass goes to the two holdouts once, frozen. Printed for the owner's question about entry timing: the same book traded
0, 4, 12 and 24 hours later.

## The lead's expectation
LGB has a rank IC of 0.03 to 0.05 and a positive gross; after cost and funding the CI holds 0; one chance in four of a
pass. MASTER about equal to LGB. KZ near 0. KF below LGB: the published comparison arXiv 2511.18578 finds that fine-tuned
time-series foundation models do not beat tree ensembles on daily returns. A reference rule (LOWVOL or CARRY) may be the
hardest line to beat.

## Amendment 1 (2026-12-22, before any arm's or rule's number was read): details of the GPU arms
- **MASTER:** official `master.py` and `base_model.py`, look-back 8, d_model 256, 4 and 2 heads, dropout 0.5, gate beta 5
  (its value for the smaller universe), Adam 1e-5, gradient values clipped at 3, one day a step, stopped when the train
  loss reaches 0.95 (its own rule) or after 60 epochs. The 63 market inputs are its recipe on three indices: BTC, ETH and
  the equal-weight basket (return and turnover; now, and mean and sd over 5 to 60 days).
- **Kronos:** look-back 90 daily bars, 5 bars ahead, T 0.6, top-p 0.9, five samples averaged, window z-score clipped at 5,
  all from its configuration. Fine-tuning runs its two stages (tokenizer, then predictor) with its optimiser and batch,
  for 6 epochs instead of 30, the best validation loss kept.
- **One deviation, on purpose:** the published signal is (predicted close - last close) in units of the window's price sd.
  Across coins that is not a return. The judged signal is the predicted RETURN; the published one is printed.

## Amendment 2 (2026-12-22, before any number was read): a leak in a reference rule
The first CPU run was started with CARRY reading funding of row d - 1, which runs to 04:00 of day d, up to four hours
after the decision. The rule now reads row d - 2 and older. CARRY of that first run is discarded and computed again;
ridge, LGB and the other rules do not read funding, so their numbers stand.

## Amendment 3 (2026-12-22 19:00 UTC, before any GPU arm's P&L was computed): faster forecasts for KF
KF's forecasts run the predictor in bfloat16; its training and all of KZ stay in full precision. Measured on 400 made-up windows:
1.9 times the speed; forecasts of the two precisions correlate 0.991, two sets of random draws at the same precision 0.992.

## Amendment 4 (2026-12-22 20:20 UTC, after MASTER seed 0 was read, before seed 1 and before any number named here)
MASTER seed 0 meets the numeric rules (`docs/handoff/2026-12-22-xs1-gpu-runs.md`). Because the judged span has been read for many signals, two runs are
added, and **the holdouts are opened only if all of these hold**, on top of the accept rule on both seeds:
1. EARLY: MASTER trained the same way for the eight quarters 2022-07 .. 2024-06 (never read for it) has a mean net above 0 on each seed.
   That span has fewer coins and shorter training histories, so no CI is asked for; a loss there means "works in one regime".
2. SHUFFLE: seed 0 on labels permuted inside each day has a net at or below 0 or a CI90 that holds 0, and a rank IC inside the 5 to 95 % band of
   random signals (`lab/xs/xs_null.py`); the old limit of +-0.01 was shown to be wrong.

Why: 37 simple signals were compared with MASTER on the judged span today. The best of them, the 30-day mean funding rate, made +0.142 % a day there
and +0.005 % a day in 2022-24. A good result on this span alone is therefore weak evidence.
