# Competitive experts, round 10: H12 on the real panel, experts assigned by an observable market-volatility regime keep the model calibrated but add nothing over the model without experts (a look, rule C5)

Pre-registration: `PREREGISTERED.md`, "Round 10" and its amendment (before the numbers). The hard assignment of H12 with an
observable regime: presets `relative` + `market` + `fixed3` (router `fixed_regime`: three experts, each row to the tercile of the
market's recent volatility, edges fitted on TRAIN; regime channel `NATR_14`; no competition, no router loss), transformer
(`fx3_t`, 30 epochs) and GRU (`fx3_g`, 60 epochs: owner's instruction, and the runtime was replaced mid-run, both resumed from their
Drive checkpoints). Fold 0, seeds 0 / 1, d_model 128, lr 5e-5, `rank_ic` term. Raw: `real/results_fx3.md`, `real/results_fx3_diag.jsonl`.

| TEST, seed 0 / 1 | A0 transformer 30 ep | fx3 transformer 30 ep | A0 GRU 30 / 50 ep | fx3 GRU 60 ep |
|---|---|---|---|---|
| close rank IC | 0.0629 / 0.0645 | 0.0585 / 0.0530 | 0.0595 / 0.0667, 0.0580 / 0.0654 | 0.0621 / 0.0697 |
| close 80 % coverage | 0.865 / 0.840 | 0.862 / 0.861 | 0.862 / 0.851 | 0.847 / 0.853 |
| std of the close mean | 0.185 / 0.207 | 0.217 / 0.221 | 0.159 / 0.161 | 0.190 / 0.256 |
| book net a trade (always up -0.133 %) | -0.152 / -0.154 % | -0.143 / -0.148 % | -0.141 / -0.118 %, -0.161 / -0.136 % | -0.136 / -0.150 % |
| train / val loss at the best epoch | 8.80 / 7.65 | 8.81 / 7.66 | 8.84 / 7.59 | 8.79 / 7.54 |
| best epoch | 19 / 19 | 19 / 20 of 30 | 30 / 29, 49 / 50 | 39 / 51 of 60 |

Pre-registered rule "holds" (IC >= same-trunk A0's mean minus twice its seed spread on both seeds, and the book not below):
transformer: 0.0585 and 0.0530 are about 0.005-0.01 below the bound (about 0.060): **does not hold on IC** (the books are a little
above A0's); GRU: both seeds above the bound (0.0529 against the 30-epoch A0, 0.0513 against the 50-epoch one): **holds on IC**, the
books are mixed (above the 50-epoch A0's on seed 0, below both on seed 1). "Helps": no (nowhere above by twice the spread on both
seeds). The GRU arm had 60 epochs against A0's 30 / 50: an unequal budget.

Second condition of the pre-registration (per-regime IC above A0's POOLED IC in at least 2 of 3 bins on both seeds): met by the GRU
(0.104 / 0.060 / 0.056 and 0.112 / 0.073 / 0.061), not by the transformer on seed 1. **Added after the numbers (post hoc)**: the
pooled A0 is a weak comparator, because A0 itself has more IC in calm bins; the same rows scored with A0's own predictions give
(table in `real/results_fx3.md`): low volatility bin A0 0.083-0.108, mid 0.060-0.071, high 0.048-0.063. Against the same bins the
transformer experts are at or below A0 in 5 of 6 bin-seed pairs (-0.003 .. -0.023, one +0.003), and the GRU experts are within +-0.01 on seed 0 and
+0.02 / +0.01 / -0.003 on seed 1: no consistent gain, seed 1 only, inside what the seed spread can produce (0.005 pooled, more in a bin).
So H12's second condition as written is met by an artefact of the comparator, and the same-bin reading does not support it.

## What the model learned
With the regime given by an observable proxy and no competition, the experts behave: they are calibrated (coverage 0.85-0.86, the
no-expert level; C4NB had 0.28), the mean is no more dispersed than A0's (std 0.19-0.26) and the train / val loss gap is the
no-expert one (8.8 against 7.6). The IC has the same shape across volatility as A0's: highest when the market is calm (0.07-0.11),
lowest when it is volatile (0.05-0.06), so the IC depends on the regime for every model, expert or not.

## Where it is right and where it fails
Right most in the lowest-volatility third of the test rows (13.6 % of them: IC 0.07-0.11), weakest in the highest third (65 % of them:
0.050-0.061): the test period is mostly high-volatility by the TRAIN edges (VAL 57 %, TEST 65 %). The experts do not change this ranking
across bins; the transformer's experts are weaker than A0 in the mid and high bins on seed 1.

## The samples it failed on
Rows of the volatile third, which carry most of the test and have the lowest IC. Per coin / per day not read.

## Bias
Share predicted up: 0.48 / 0.54 (transformer), 0.49 / 0.55 (GRU), realised 0.51: no lean, unlike A0 GRU (0.37 / 0.72) and C4NB.

## Selective use
Not tried (the sd is calibrated here, so a rule on it is possible: the next look if the experts are kept).

## Why it failed
Not a failure of the pathologies: with an assignment that does not depend on the label the collapse of coverage, the dispersion
and the train / val gap of round 4 / 5 / 7 vanish, so those came from the competition (the winner is the best-fitting expert, not a
market state), not from having experts. But the gain H12 hoped for (experts that read the regime better than one model) does not
appear: same-bin IC is at or around A0's, the books are inside the noise, and the extra epochs of the GRU arm do the rest of the
difference. The regime used (market volatility terciles) is also one proxy; whether an assignment by another observable (trend,
breadth, funding) would help is untested.

## Next hypotheses
- A same-budget A0 GRU at 60 epochs (the one missing comparator) before reading the GRU's small gain as anything.
- Other observable regimes for the same hard assignment: market trend sign over the last day, breadth (`MKT_BREADTH_24`), the
  mix of both (2 x 2 experts): one change at a time, fold 0 then more folds.
- More folds (1-6) for the pair A0 / `fx3`: one fold and two seeds cannot separate +-0.01.

## Not verified
One fold of seven, two seeds; the GRU budget differs from its baselines; the same-bin comparison is post hoc; no per-expert
read beyond the rank IC; `close_step --check` and the full test suite were not run after the last commits.
