# TOKDEPTH + TOKPANEL: depth and width add nothing to the DeepSeek LM (a bigger one is worse); the panel's relative target lifts the 1-bar IC a little, its extra inputs add nothing, and the book still loses on the short leg

Pre-registration: `lab/README.md`, "TOKDEPTH" (with its D12W64 addition) and "TOKPANEL" (all written before the runs).
Status: FINAL. No candidate (bar: SR / day >= 0.087, folds > 0 >= 5 / 7).

Runs (seed 0, folds 0-6, the V3 recipe of toklm-001, 120 training coins, the 23-coin lab book at h = 5, k = 1):
`toklm_v3.py --width 16 --layers 12|6`, `--width 64 --layers 12` (TOKDEPTH); `toklm_panel.py --feats all|z`
(TOKPANEL: the old panel model's `RelativeInputs` as tokens, target the next bar's z = (r - mkt) / disp). Logs
`$D/logs_lab/tokdepth_*.txt`, `tokpanel_*.txt`; weights and predictions in `$D/lab_runs/`. The owner asked for 8 k
parameters at 12 layers; R1's per-layer cost makes 51.5 k the smallest at 12 layers (width 16, the smallest the
kernels accept), so D12 is that, with D6 as its depth control.

## Pre-registered rules
| arm | width x layers | active params | IC1 | IC5 (folds > 0) | SR / day | folds > 0 |
|---|---|---|---|---|---|---|
| V3-SCALE (toklm-001, reference) | 32 x 6 | 82 k | +0.020 | +0.037 (7 / 7) | -0.002 | 3 / 7 |
| D6 | 16 x 6 | 28 k | +0.020 | +0.037 (6 / 7) | -0.020 | 3 / 7 |
| D12 (owner) | 16 x 12 | 52 k | +0.020 | +0.039 (6 / 7) | -0.019 | 4 / 7 |
| D12W64 (owner) | 64 x 12 | 578 k | +0.006 | +0.009 (5 / 7) | -0.086 | 0 / 7 |
| PANEL-Z | 32 x 6 | 82 k | **+0.030** | +0.039 (7 / 7) | -0.039 | 2 / 7 |
| PANEL-ALL | 32 x 6 | 82 k | +0.027 | +0.030 (6 / 7) | -0.052 | 2 / 7 |
No candidate.

## What the model learned
- **Depth is neutral, size above the scaling law's pick is harmful.** D6 / D12 / V3-SCALE agree fold by fold
  (IC5 +0.062 / +0.066 / +0.062 in fold 0, +0.080 / +0.087 / +0.083 in fold 2). D12W64, seven times V3-SCALE's
  size, learned little in folds 0-1 (spread correlation +0.08 / -0.02, against +0.29 / +0.38) and lost in every fold:
  one pass of about 0.5-1.2 M tokens is 158-284 steps for it, at the law's peak lr of about 0.008.
- **The relative target (the panel's market residual) lifts the next-bar ranking**: IC1 +0.030 against +0.020, and
  IC5 stays positive in all 7 folds (+0.005 .. +0.060).
- **The panel's other inputs add nothing on top of z**: PANEL-ALL (z + own return + deviation + market mean +
  dispersion) is below PANEL-Z on IC1, IC5 and SR. The dispersion is already inside z.
- **Not the momentum bet any more:** the panel arms' longs sit in the top momentum decile 7 % of the time (chance
  10 %; V3-SCALE 25 %); like the old panel model they lean to reversal.

## Where it is right and where it fails
PANEL-Z per fold, IC5 / SR: 0 +0.005 / -0.119, 1 +0.031 / -0.189, 2 +0.060 / +0.088, 3 +0.041 / -0.022,
4 +0.036 / +0.063, 5 +0.052 / -0.035, 6 +0.047 / -0.022. The ranking is right on average in every fold; the book
on its single extreme coin a side is right in 2.

## The samples it failed on
The short leg: PANEL-Z's shorts lose 0.114 % a trade, PANEL-ALL's 0.141 % (longs -0.010 / -0.029 %). The coin
ranked lowest on its expected next relative move rises against the market over the next 5 bars: the bottom tail
mean-reverts, as it did for the lab's C1 / C2 in fold 7 (labf7-001).

## Bias
Toward the short leg's losses (long share of the summed P&L 0.08-0.17 of a negative sum). The low-volatility tilt
remains (score~vol42 -0.06 .. -0.50 per fold).

## Selective use
Not tried: a long-only or a quintile book would be chosen after seeing this; it is a hypothesis below.

## Why it failed
One named cause: **the next-bar relative move is ranked a little (IC1 0.03), but a one-coin-a-side book trades the
extremes of that ranking, and the bottom extreme reverses within the 5-bar hold.** Capacity is not the limit (depth
and width are neutral or harmful at this data size); the target's horizon (1 bar) and the book's horizon (5 bars)
differ.

## Next hypotheses
1. **TOKRANK** (TOKCRYPTO step 2): a rank-IC term over whole timestamps on the expected z (batches of one
   timestamp's coins), the panel's +0.03.
2. **TOKH5** (step 3): the 5-bar relative move as the target token (the book's horizon), PANEL-Z otherwise.
3. **TOKBOOK:** PANEL-Z's saved predictions in a long-only top-k or a quintile-spread book (a book choice, judged on
   the sealed period after LABREFRESH, not on folds 0-6 again).
