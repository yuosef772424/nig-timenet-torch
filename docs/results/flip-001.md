# Flip the chart on real data: the model-and-mirror mean removes the lean but loses a fifth of the IC; the model reads the mirror as a different chart (a look, rule C5)

Owner idea 2026-12-17 ("flip the chart: one sample normal, the next mirrored"). Pre-registration
`docs/audit/2026-12-17-flip/PREREGISTERED.md` (written before the real numbers; the E4 look in `README.md` there came
first). Script `flip_real.py`, raw `real_results.jsonl`. Real 4 h artifact, small modular model (transformer d_model
32, stem relative, rank_ic term), one split (top 100 coins, 100 000 rows, lr 3e-4, best epoch 8 of 8 on every run),
seeds 0-2, arms A (absolute label) and R (relative label), Colab L4, commit e4e7df7. No change to training: TEST is read
with the close mean of the window, of its mirror (negated) and their mean.

## Results

| arm | seed | plain: up (label) / IC / long-short gross | mirror negated: up / IC / LS | symmetrised: up / IC / LS | agreement corr(mu, -mu(mirror)) |
|---|---|---|---|---|---|
| A | 0 | 0.52 (0.49) / 0.0564 / +0.014 % | 0.49 / 0.0196 / +0.035 % | 0.51 / 0.0454 / +0.017 % | 0.55 |
| A | 1 | 0.55 (0.49) / 0.0553 / -0.010 % | 0.47 / 0.0140 / +0.035 % | 0.53 / 0.0430 / +0.010 % | 0.35 |
| A | 2 | 0.62 (0.49) / 0.0493 / -0.017 % | 0.38 / 0.0158 / +0.040 % | 0.51 / 0.0441 / +0.007 % | 0.26 |
| R | 0 | 0.54 (0.48) / 0.0522 / +0.008 % | 0.45 / 0.0157 / +0.041 % | 0.50 / 0.0425 / +0.008 % | 0.13 |
| R | 1 | 0.48 (0.48) / 0.0521 / -0.006 % | 0.52 / 0.0118 / +0.049 % | 0.51 / 0.0436 / +0.036 % | 0.19 |
| R | 2 | 0.58 (0.48) / 0.0499 / -0.031 % | 0.44 / 0.0137 / +0.051 % | 0.52 / 0.0425 / +0.016 % | 0.19 |

Against the rules: the lean part holds (symmetrised |up - label| 0.02-0.04 on every seed of both arms), the skill part
fails on every seed (symmetrised IC 0.043-0.045 against plain 0.050-0.056; the plain IC's seed sd is 0.004 (A) and
0.001 (R)). The agreement is below 0.3 on 4 of 6 runs, so by the pre-registered rule no conclusion about the market's
asymmetry is drawn before the per-feature mirror is checked.

## What the model learned
A cross-section ranking (IC 0.050-0.056 plain) of which only a part is mirror-symmetric: the negated mirror still ranks
coins the right way (IC 0.012-0.020 on every run), so the model holds a symmetric signal, but most of its skill lives
in what changes when the chart is mirrored.

## Where it is right and where it fails
Not split by groups in this look. One reading stands out and is not covered by the rules (so it is a hypothesis, not a
result): the long-short gross of the NEGATED MIRROR is above the plain model's on all 6 runs (+0.035 .. +0.051 %
against -0.031 .. +0.014 %), although its IC is a third. Its tails are better while its middle is worse. All are far
below the 0.32 % a full-turnover round trip of both legs costs.

## The samples it failed on
Not read row by row: the result is per run.

## Bias
Plain up-share 0.48-0.62 against 0.48-0.49 (A seed 2 +0.13, R seed 2 +0.10); symmetrised 0.50-0.53 on every run. The
mirror removes the lean on real data as it did on E4.

## Selective use
Not tried; the tail observation above is the candidate for a pre-registered rule.

## Why it failed
On real data the model's prediction is not mirror-symmetric (agreement 0.13-0.55, against 0.61-0.89 on E4), so the
average of the two cancels skill along with the lean. Two causes cannot be told apart yet: (a) the market is not
mirror-symmetric (crashes and rallies differ, volume and volatility rise on falls), so the model rightly reads a
mirrored chart as another chart; (b) the mirror of some of the 18 engineered features is wrong (a feature reflected
around its median that is not centred, or one kept that carries a sign, e.g. MKT_BETA or VOLZ on falling bars).

## Next hypotheses
- H1 (per-feature mirror check): mirror ONE feature group at a time and measure how far mu moves; a feature whose
  mirror moves mu more than its own permutation importance would is mis-mirrored. Refuted if no single feature moves
  the agreement above 0.5. Cost: CPU / GPU minutes on the saved weights (rerun these seeds).
- H2 (the tails): the negated mirror's long-short gross above the plain one on every run is a tail effect: a
  pre-registered top / bottom 10 % book of -mu(mirror) against mu on the walk-forward tables. Refuted if it is not
  above on 2 of 3 folds x seeds. Cost: a reader over a new walk-forward with the mirror saved.
- H3 (training-time mirror): mirrored windows with mirrored labels in training make the model symmetric by learning,
  not by averaging: the lean goes and the IC is kept if (a) holds; lost if (b) does not. Only after H1.

## Not verified
The walk-forward (one split only), day-block CIs, the GRU trunk, the per-feature mirror (H1).
