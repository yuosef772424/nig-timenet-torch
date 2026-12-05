# train-val-gap-reading-001: why does training improve while validation does not?

Owner question 2026-11-30. This is a **reading of recorded runs**, not a new experiment: no model was trained for it.

Failure reading: not applicable (a reading of recorded runs, no new arm was trained; the arms' own failure readings are in the notes it cites).
Sources: `docs/results/baseline-001.md` section 8, `docs/results/rolling-memorisation-001.md`,
`docs/results/staged-cpu-smoke-001.md`, `docs/results/more-data-flat-001.md`, the bottleneck rows B-038 / B-041 / B-057 /
B-058 / B-075, and the hypotheses H-M1 .. H-M9 of `docs/MODEL_DEV_PROTOCOL.md` section 5.

## Short answer

There is not one cause. The recorded runs show three different things that the sentence "train improves, validation
does not" can mix:

1. **The training number is not the same measurement as the validation number.** The logged train loss is computed in
   `train()` mode (dropout 0.25, input noise 0.1, feature dropout, label smoothing, rising lambda schedules) while the
   validation loss is `eval()` mode. H-M8 in the protocol says the gap must first be re-measured in `eval()` mode on a
   train subset with the same metric.
2. **A lower average loss is not skill.** The model can improve the average NLL by learning volatility, level and an
   unconditional mean while the direction (rank IC) or the profit after cost stays at zero. The project's own readings
   say the high / low heads mostly tie a HAR volatility baseline (B-057), and the close rank IC is around 0.05-0.11 at
   best (the panel results). A validation loss can therefore improve while nothing tradeable improves.
3. **Validation is a later, different regime, not a random sample of the training rows.** In the rolling study the
   newest 15 % of each window is validation only (5-11 months before the test half-year), and the model trains on older
   months. Part of the "no generalisation" is distribution shift, not memorisation (H-M4).

In the single-split baseline the train **total** loss is in fact *above* the validation total loss at every epoch
(`train -5.75 -> -6.12`, `val -6.149 -> -6.034`); the per-head validation NLL rises after epoch 1 while the selection
number improves. That is not the classic "train down, val up" curve at all, and it is why the first step must be to
re-measure the gap correctly.

By contrast, the panel walk-forward (`rolling-memorisation-001`) found the opposite of over-fitting: in all 55 fold x
seed runs the validation loss improved or flattened and the training loss stayed ABOVE the validation loss — the models
*under-fit*. The staged CPU smoke is the one place where the classic sign appears: the eval-mode train probe keeps
falling while validation stops improving, and the gap grows (0.83 -> 0.07 over the stages). So the phenomenon exists,
but it depends on the objective, the split and what is logged.

## Mechanisms, ranked by the evidence this repository already has

| Mechanism | Status in this repo | What it would explain |
|---|---|---|
| Evaluation mode / metric mismatch (H-M8) | not measured on the real runs yet | the logged train curve is optimistically different from validation; the first cheap check |
| Low signal-to-noise of a financial label | verified: close rank IC ~0.05-0.11, high / low mostly volatility (B-057) | training can keep fitting noise after the signal is exhausted |
| Effective sample size far below the row count (H-M1) | the protocol lists it; not measured on the real artifact | overlapping windows, autocorrelated labels and a 40-60 % common market factor (B-075) make 2.5 M rows much fewer independent moves; a small model can still store timestamp / coin noise |
| Non-stationarity / regime change (H-M4) | verified in the rolling design: train ends 5-11 months before the test period; more data does not buy skill (more-data-flat-001) | a validation period from a new regime stops improving even if the fit is not memorising |
| Weak regularisation (H-M6 / B-041) | verified: AdamW decay per step = `lr x wd = 1e-3 x 1e-4 = 1e-7`, effectively a no-op | nothing strongly opposes fitting the train period's idiosyncrasies |
| Date / coin identity leaks (H-M2 / H-M3) | open hypotheses; `level_passthrough` and BatchNorm paths exist | the model can recognise a date or a coin and recall its move, which does not transfer |
| Selection metric is not the goal (B-043) | verified | the best epoch by `val_raw_loss` can improve calibration while direction / profit does not |
| Capacity is too small to memorise | contradicted by the staged smoke (d_model 32, 1 layer still shows the sign) and by the panel under-fit | "the model is not huge" is not a reason it cannot fit noise; the relevant ratio is capacity to *signal*, not absolute size |

## What is *not* the explanation

- It is not simply "the model is too big": the panel runs under-fit and the staged sign appears with a tiny model.
- It is not simply "more data will fix it": adding 700 k older rows changed the close rank IC by less than the seed
  spread and did not improve the books (`more-data-flat-001`).
- It is not a proof of leakage: the leakage canary passes on E2 in the recorded gate runs; a suspicious gap must be
  localised with the H-M1 .. H-M9 tests before it is called a leak.

## The cheap order to test it (before changing the model)

1. **Measure the gap in `eval()` mode**, on a fixed train subset of the validation size, with the same metric as
   validation (H-M8). Compare that number, not the train-mode log.
2. **Measure what the extra train loss is made of**: timestamp fixed-effects R² of the labels, and the same
   decomposition of train / val error (H-M2). If the gap is the timestamp-mean part, the model is recalling dates.
3. **Effective sample / duplicates**: count distinct timestamps, label autocorrelation per lag, near-duplicate
   windows, and the per-timestamp cross-coin label correlation (H-M1 / H-M9).
4. **Coin identity probe** on the raw input, the tokens and the final embedding (H-M3), next to a shuffled-id control.
5. **Separate over-fit from regime shift**: hold out a random time block inside the training era (same regime) and
   score it. If same-period validation works and the later period fails, the lever is recency / walk-forward, not
   capacity.
6. Read rank IC and T-profit next to their trivial baselines, never the raw loss alone (rules C1, D).

## Where the per-step learning rate fits

Changing the lr after every optimizer step (owner task 2026-11-30) changes *how* the optimiser moves, not the amount of
signal in the label. A decaying per-step lr can reduce the late-epoch noise-fitting part of the gap and is worth an arm,
but it is not expected to create generalisation by itself. It should be read with the eval-mode gap, rank IC, and
T-profit, at the same seed count and with early stopping, not by "train loss went lower".
