# Competitive experts, round 11: against a GRU without experts trained for the same 60 epochs, the volatility-assigned experts are a little above on the close rank IC and not clearly above on the book (a look, rule C5)

Pre-registration: `PREREGISTERED.md`, "Round 11" (before the numbers). The comparator missing in `competitive-experts-009.md`: `gru_a0`
(`relative` + `gru`, no experts) continued from its 50-epoch checkpoints to 60 epochs (patience 30, resume restores weights,
optimizer state and counter, so epochs 51-60 are the only ones trained), fold 0, seeds 0 / 1, d_model 128, lr 5e-5. Against `fx3_g`
(`relative` + `market` + `fixed3` + `gru`, regime channel `NATR_14`, 60 epochs).

| TEST, seed 0 / 1 | A0 GRU, 60 ep | fx3 GRU, 60 ep |
|---|---|---|
| close rank IC | 0.0593 / 0.0620 | 0.0621 / 0.0697 |
| best epoch (of 60) | 54 / 57 | 39 / 51 |
| close 80 % coverage | 0.848 / 0.844 | 0.847 / 0.853 |
| std of the close mean | 0.187 / 0.194 | 0.190 / 0.256 |
| share predicted up (realised 0.51) | 0.50 / 0.49 | 0.49 / 0.55 |
| book net a trade (always up -0.133 %) | -0.153 / -0.143 % | -0.136 / -0.150 % |
| IC in the volatility bins low / mid / high (same rows) | 0.101 / 0.066 / 0.051 ; 0.081 / 0.060 / 0.059 | 0.104 / 0.060 / 0.056 ; 0.112 / 0.073 / 0.061 |
| fx3 minus A0 per bin | +0.003 / -0.006 / +0.005 ; +0.031 / +0.013 / +0.002 | |

Rule of round 10, now with the same budget: A0 mean 0.0607, seed spread (sd) 0.0019. "Holds" (IC >= mean minus twice the spread on both seeds, and the
book not below): the IC yes (0.0621 and 0.0697 are above 0.0569), the book not on seed 1 (-0.150 against -0.143): **holds on IC only**.
"Helps" (above by more than twice the spread on both seeds): seed 1 yes (+0.0077 against 0.0038), seed 0 no (+0.0028): **not met**.

## What the model learned
Both read the same thing: the close IC falls from calm to volatile markets in both runs. The experts add +0.003 / +0.008 to the pooled IC
over the same-budget baseline; on seed 1 the gain is in every bin and largest in the calm one (+0.031), on seed 0 it is within +-0.006.

## Where it is right and where it fails
Right in the calm third (IC 0.08-0.11 for both), weak in the volatile third (0.05-0.06, 65 % of the test rows) where the experts add
at most +0.005: the experts do not help where the model is weakest and most used.

## The samples it failed on
Rows of high market volatility (the bin with 65 % of TEST). Not read per coin or day.

## Bias
Neither leans (up 0.49-0.55 against 0.51); the fx3 seed 1 mean is more dispersed (std 0.256 against 0.194).

## Selective use
Not tried.

## Why it failed
Not "failed": a small positive difference that two seeds cannot separate from noise, concentrated in one seed and in the calm bin; the
book (the quantity that pays) does not follow it (+0.017 on seed 0, -0.007 on seed 1). The assignment by market volatility keeps the model
calibrated but gives the experts no more to read than the one model has in the volatile market, where it matters.

## Next hypotheses
- More folds (1-6) for this one pair (same-budget A0 GRU 60 against `fx3_g`): the only way to separate +0.005.
- A different observable regime for the same hard assignment (market trend sign, `MKT_BREADTH_24`, or both), since volatility terciles did not help the volatile third.
- Selective use of the calibrated sd (coverage 0.85 here), for example trading only the confident rows of each bin.

## Not verified
One fold, two seeds; the seed spread of A0 (0.0019) is from two values; books are inside their own noise (CIs of earlier rounds are about +-0.07 %).
`close_step --check` and the full tests were not run after the last commits.
