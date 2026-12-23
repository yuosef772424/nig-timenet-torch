# FLIPDECOMP (flip round 5): training the odd + xs-even split end to end lowers the lean but loses IC; its even (volatility) part learns nothing, and it stops at the epoch cap (a look, rule C5; D80 pending)

Pre-registration `docs/audit/2026-12-17-flip/PREREGISTERED.md` round 5 (+ amendments 1, 2), written before any number.
Runner `docs/audit/2026-12-17-flip/flip_decomp.py`: arm P = the small modular model of `bc-wf-sr-003.json`
(relative label, rank-IC cross-section loss, 40 epochs, patience 5), seeds 0-2 NOT stacked; arm D = the same model
wrapped so that its close mean is odd(x) + [even(x) minus its timestamp mean], odd = (mu(x) - mu(mirror x)) / 2,
even = (mu(x) + mu(mirror x)) / 2. Same seed = same init and batch order; the wrapper is the only difference.
Raw: `decomp_P.jsonl`, `decomp_D.jsonl` (TEST per fold x seed; P also has fold 3).

## Results

Folds 0-2 x seeds 0-2, TEST, paired:

| fold, seed | P IC | P lean | D IC | D lean | D - P | odd P / D | even_xs P / D | best epoch P / D |
|---|---|---|---|---|---|---|---|---|
| 0, 0 | 0.0431 | +0.116 | 0.0304 | +0.044 | -0.0128 | 0.044 / 0.045 | +0.021 / -0.011 | 28 / 37 |
| 0, 1 | 0.0347 | +0.109 | 0.0317 | +0.064 | -0.0029 | 0.045 / 0.051 | +0.009 / -0.013 | 26 / 40 |
| 0, 2 | 0.0331 | +0.063 | 0.0345 | +0.054 | +0.0013 | 0.030 / 0.047 | +0.023 / -0.007 | 27 / 39 |
| 1, 0 | 0.0212 | +0.075 | 0.0257 | +0.007 | +0.0046 | 0.029 / 0.030 | -0.002 / -0.001 | 26 / 39 |
| 1, 1 | 0.0180 | -0.004 | 0.0202 | +0.022 | +0.0023 | 0.026 / 0.026 | -0.009 / -0.003 | 35 / 37 |
| 1, 2 | 0.0247 | +0.036 | 0.0197 | -0.021 | -0.0050 | 0.025 / 0.029 | +0.016 / -0.008 | 39 / 40 |
| 2, 0 | 0.0367 | +0.144 | 0.0384 | +0.038 | +0.0017 | 0.036 / 0.034 | +0.017 / -0.000 | 35 / 40 |
| 2, 1 | 0.0342 | +0.043 | 0.0237 | +0.111 | -0.0105 | 0.036 / 0.039 | +0.015 / -0.014 | 29 / 40 |
| 2, 2 | 0.0387 | +0.143 | 0.0215 | +0.111 | -0.0172 | 0.032 / 0.020 | +0.029 / +0.002 | 35 / 40 |

Mean IC P 0.0316, D 0.0273 (paired -0.0043; D above P on 4 of 9). Median |lean| P 0.075, D 0.044; D's largest 0.111.
P read with the test-time split (round 4): the same IC, lean +0.029 .. +0.105.

Against the rules: rule 1 (IC) FAILS (4 of 9, mean -0.0043); rule 2 (lean) FAILS narrowly (median lower, but 0.111 on
two fold-seeds against the 0.10 limit); rule 3 (D's odd part ranks better than P's test-time odd part) HOLDS
(+0.0020, 7 of 9). Folds 3-6 of D were stopped (amendment 2); D80 (up to 80 epochs) runs to test under-training.

## What the model learned
The wrapped model puts its ranking into the odd part (slightly better than P's odd part: 0.034 against 0.032 on
average) and almost nothing into the even part: D's xs-demeaned even part ranks at -0.014 .. +0.002, where P's ranks at
-0.009 .. +0.029 (the volatility effect of flip-002). So the decomposition kept the direction signal and lost the
volatility signal, which is why the total IC falls.

## Where it is right and where it fails
D is at or above P on fold 1 (the weakest fold for both) and on 0/2 and 2/0; it loses most where P's even part is
largest (0/0: P even 0.021, 2/2: 0.029): the loss is the missing even part, fold-seed by fold-seed.

## The samples it failed on
Not read row by row: the failure is a part of the model (the even part) and shows in every fold-seed.

## Bias
Lower than P's in 6 of 9 fold-seeds (median |lean| 0.044 against 0.075). The remaining lean is the odd part's
timestamp level (a market-direction call that is antisymmetric, so not an init offset); two fold-seeds keep 0.11.

## Selective use
Not tried: the total ranks below P.

## Why it failed
One named cause, to be confirmed by D80: the even part did not train. D stopped at the 40-epoch cap on 6 of 9
fold-seeds (P stopped early at 26-39), so the wrapped model learns more slowly. Its even part is ALSO demeaned within the
timestamp, which removes the part's gradient along the market level, and the rank-IC term sees only the sum; a
mirror-invariant feature (NATR) can still enter the odd part only through interactions. If D80 still shows an even part
near 0, the cause is the parametrisation (one network shared by both parts), and the next design is two separate
towers (an odd tower trained with the mirror, an even tower on the mirror-invariant features only).

## Next hypotheses
- D80 (running): the same D with up to 80 epochs; rules 1-3 unchanged.
- FLIPTWIN: two towers: odd = g(x) - g(mirror x) with g on all features, even = h(invariant features) demeaned; the even
  tower cannot be starved by the odd one.
- The test-time split of P (round 4) stays the free lean fix: same IC, lean 0.03-0.10.

## Amendment: D80 (amendment 2 of round 5; read 2026-12-17 23:10 UTC)
D with up to 80 epochs (best epochs 39-62: it no longer stops at the cap). Raw: `decomp_D80.jsonl` (one line per
fold-seed; the runtime was replaced mid-run and the folds resumed from their Drive checkpoints).

| fold, seed | P IC | D80 IC | D80 lean | D80 even_xs | D80 odd | P odd |
|---|---|---|---|---|---|---|
| 0, 0 | 0.0431 | 0.0236 | +0.040 | -0.022 | 0.041 | 0.044 |
| 0, 1 | 0.0347 | 0.0280 | +0.015 | -0.020 | 0.051 | 0.045 |
| 0, 2 | 0.0331 | 0.0345 | +0.054 | -0.007 | 0.047 | 0.030 |
| 1, 0 | 0.0212 | 0.0269 | +0.003 | -0.004 | 0.030 | 0.029 |
| 1, 1 | 0.0180 | 0.0105 | +0.047 | -0.007 | 0.020 | 0.026 |
| 1, 2 | 0.0247 | 0.0206 | -0.004 | -0.006 | 0.029 | 0.025 |
| 2, 0 | 0.0367 | 0.0432 | +0.043 | +0.004 | 0.035 | 0.036 |
| 2, 1 | 0.0342 | 0.0256 | +0.058 | -0.011 | 0.041 | 0.036 |
| 2, 2 | 0.0387 | 0.0272 | +0.070 | +0.016 | 0.012 | 0.032 |

Mean IC P 0.0316, D80 0.0267 (paired -0.0049, above P on 3 of 9): rule 1 FAILS. Lean: median |lean| 0.043, largest
0.070: rule 2 HOLDS. Odd part: +0.0003, 5 of 9: rule 3 no longer clearly holds. The even part is still dead (negative
on 7 of 9). The quintile long-short gross is slightly better (mean +0.2 bp against P's -0.5 bp a bar; not tested).
Verdict on the cause: NOT under-training (more epochs did not revive the even part or raise the IC). The named cause
moves to the parametrisation: one network serving both parts starves the even (volatility) part. Round 6 (T80, the even
part on its own network) tests exactly that.
