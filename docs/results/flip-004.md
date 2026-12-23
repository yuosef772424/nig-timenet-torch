# FLIPTWIN (flip round 6): the even part trains when it has its own network, but the split model still ranks below the plain model (IC -0.005, 2 of 9); training with the mirror does not improve the direction part (a look, rule C5)

Pre-registration `docs/audit/2026-12-17-flip/PREREGISTERED.md` round 6, written before any number. Arm T of
`docs/audit/2026-12-17-flip/flip_decomp.py`: arm D with ONE change, the even (mirror-invariant) part on its own
network h (odd = (g(x) - g(mirror x)) / 2, even = (h(x) + h(mirror x)) / 2 minus its timestamp mean), up to 80 epochs,
folds 0-2 x seeds 0-2, paired with P (`decomp_P.jsonl`) and with D80 (`decomp_D80.jsonl`). Raw: `decomp_T80.jsonl`
(the runtime was replaced twice; folds resumed from their Drive checkpoints).

## Results

| fold, seed | P IC | D80 IC | T80 IC | T80 lean | T80 even (own net) | D80 even | P even | T80 odd | P odd | best epoch T80 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0, 0 | 0.0431 | 0.0236 | 0.0424 | +0.057 | +0.023 | -0.022 | +0.021 | 0.039 | 0.044 | 14 |
| 0, 1 | 0.0347 | 0.0280 | 0.0280 | +0.108 | +0.003 | -0.020 | +0.009 | 0.042 | 0.045 | 15 |
| 0, 2 | 0.0331 | 0.0345 | 0.0283 | +0.088 | +0.010 | -0.007 | +0.023 | 0.037 | 0.030 | 15 |
| 1, 0 | 0.0212 | 0.0269 | 0.0212 | +0.030 | +0.001 | -0.004 | -0.002 | 0.025 | 0.029 | 36 |
| 1, 1 | 0.0180 | 0.0105 | 0.0214 | +0.111 | +0.002 | -0.007 | -0.009 | 0.024 | 0.026 | 35 |
| 1, 2 | 0.0247 | 0.0206 | 0.0245 | +0.043 | +0.005 | -0.006 | +0.016 | 0.031 | 0.025 | 46 |
| 2, 0 | 0.0367 | 0.0432 | 0.0355 | +0.034 | +0.009 | +0.004 | +0.017 | 0.037 | 0.036 | 45 |
| 2, 1 | 0.0342 | 0.0256 | 0.0195 | +0.111 | +0.008 | -0.011 | +0.015 | 0.024 | 0.036 | 44 |
| 2, 2 | 0.0387 | 0.0272 | 0.0201 | +0.050 | +0.007 | +0.016 | +0.029 | 0.032 | 0.032 | 51 |

Mean IC: P 0.0316, D80 0.0267, T80 0.0268. T80 - P = -0.0048 (above P on 2 of 9); T80 - D80 = +0.0001 (4 of 9).
Mechanism: T80's even part ranks above D80's on 8 of 9 (+0.014). Odd part T80 - P = -0.0012 (4 of 9). Median |lean|
P 0.075, T80 0.057; largest 0.111. Quintile long-short gross: P -0.5 bp, T80 +0.3 bp a bar (not tested).

Against the rules: rule 1 (IC) FAILS (2 of 9, -0.0048); rule 2 (lean) FAILS (0.111 on two fold-seeds); rule 3 (odd
part better than P's) FAILS (4 of 9); the mechanism HOLDS (8 of 9). By the pre-registered reading: "the mechanism holds
but rule 1 fails: the split costs IC even with a live even part, and the test-time split of P stays the lean fix".

## What the model learned
With its own network the even part learns the volatility effect again (xs IC up to +0.023, positive on 9 of 9), but
weaker than P's even part (mean +0.009 against +0.012), and the odd part is no better than P's: the mirror-trained
direction part has not learned more than the plain model's odd part. The sum ranks like D80 and below P.

## Where it is right and where it fails
Close to P on 0/0, 1/0, 1/2, 2/0; far below on 2/1 and 2/2 (-0.015, -0.019), where P's even part is strongest
(+0.015, +0.029): T's even network picks up only part of it.

## The samples it failed on
Not read row by row (a part of the model fails, in every fold).

## Bias
Lower than P's on 6 of 9 but not inside 0.10 everywhere: the odd part's own timestamp level remains (an antisymmetric
market call), as in D80.

## Selective use
Not read here; the battery of D, D80 and T80 (`battery_rerun-001/flipdecomp-001_*`) and the mirror-consistency
reading (MIRRORAGREE) are running.

## Why it failed
One named cause: constraining the model to an odd + even form costs ranking skill whatever the parametrisation (D, D80,
T80 all lose 0.004-0.005 IC), and the mirror training brings no new direction skill (odd part T80 = P on average). The
plain model already uses its inputs as well as the split form, and the split only removes freedom. The lean the split
removes can be removed for free at inference (XSCENTER, running) or by the test-time split of P (round 4: IC unchanged).

## Next hypotheses
- Close the FLIP training family: FLIPDECOMP and FLIPTWIN answered (no IC gain); mirror training (FLIPTRAIN) is now
  predicted harmful by three rounds. The mirror stays useful as a READING (consistency, MIRRORAGREE) and as the
  test-time lean fix.
- XSCENTER (running, 15 pairs) is the candidate default for the relative model.
