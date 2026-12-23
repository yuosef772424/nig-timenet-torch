# CAUSALLAST: causal attention + the last token alone ranks like the plain trunk (IC +0.0010 on 15 pairs, 9 of 15: "no worse"), with a lower lean and a better quintile spread on 14 of 15 (not pre-registered: under confirmation on folds 3-6) (a look, rule C5)

Pre-registration `docs/audit/2026-12-18-causal-last/PREREGISTERED.md` (+ amendment: 15 pairs), written before any
number. Arm L = `docs/jobs/bc-wf-srl-001.json` (the relative model + preset `causal_last`: `trunk.causal` and
`trunk.readout: last`, owner 2026-12-17) run by `flip_decomp.py` arm P; paired by fold-seed with P (same seeds, init
and batch order), folds 0-2 x seeds 0-4. Raw: `docs/audit/2026-12-18-causal-last/decomp_L_s04.jsonl`.

## Results

| fold, seed | P IC | L IC | L - P | P lean | L lean | quintile gross P / L (bp a bar) |
|---|---|---|---|---|---|---|
| 0, 0 | 0.0431 | 0.0432 | +0.0001 | +0.116 | +0.089 | +1.4 / +1.8 |
| 0, 1 | 0.0347 | 0.0290 | -0.0057 | +0.109 | +0.087 | -1.1 / +2.0 |
| 0, 2 | 0.0331 | 0.0347 | +0.0015 | +0.063 | +0.163 | +1.8 / +3.0 |
| 0, 3 | 0.0421 | 0.0288 | -0.0132 | +0.071 | +0.023 | +2.7 / -0.2 |
| 0, 4 | 0.0372 | 0.0464 | +0.0091 | +0.108 | +0.056 | -0.9 / +0.5 |
| 1, 0 | 0.0212 | 0.0283 | +0.0071 | +0.075 | +0.060 | -5.2 / -5.0 |
| 1, 1 | 0.0180 | 0.0294 | +0.0115 | -0.004 | +0.054 | -6.0 / -1.2 |
| 1, 2 | 0.0247 | 0.0203 | -0.0044 | +0.036 | +0.078 | -5.5 / -2.8 |
| 1, 3 | 0.0298 | 0.0267 | -0.0031 | +0.139 | +0.066 | -3.8 / -1.7 |
| 1, 4 | 0.0159 | 0.0324 | +0.0165 | +0.121 | +0.035 | -4.6 / -3.4 |
| 2, 0 | 0.0367 | 0.0386 | +0.0019 | +0.144 | +0.055 | +6.9 / +8.0 |
| 2, 1 | 0.0342 | 0.0284 | -0.0059 | +0.043 | +0.046 | -0.2 / +1.4 |
| 2, 2 | 0.0387 | 0.0387 | +0.0000 | +0.143 | +0.111 | +3.4 / +6.2 |
| 2, 3 | 0.0372 | 0.0346 | -0.0026 | +0.117 | +0.110 | +4.9 / +5.0 |
| 2, 4 | 0.0478 | 0.0502 | +0.0024 | +0.091 | +0.073 | +7.2 / +7.7 |

Mean IC P 0.0330, L 0.0340: paired +0.0010 (median +0.0001, L > P on 9 of 15, sd 0.0076, t 0.5). Median |lean| P
0.108, L 0.066. Quintile long-short gross: L above P on 14 of 15, mean +1.4 against +0.07 bp a bar.

Against the rule: "NO WORSE" (within +-0.002), not a gain (needs >= +0.002 and 10 of 15). Kept as an option.

## What the model learned
The same coin ranking as the plain trunk overall; the extremes of its ranking separate more (the quintile spread),
and its output level drifts less (lower lean). The volatility (even) part is as strong as in P (mean +0.016 vs +0.016).

## Where it is right and where it fails
Better on fold 1 (the weak fold for both: 4 of 5 seeds up); worse on 0/3 (-0.013).

## The samples it failed on
Not read row by row.

## Bias
Lower than P on 11 of 15 (the last token alone carries less of the window's mean level); not zero (use with
`xs_center` for zero).

## Selective use
The quintile spread is the selective reading; 14 of 15 in favour of L is the one striking number, but it was not the
pre-registered measure and its size (+1.4 bp a bar gross) is far below the 32 bp of 4 sides.

## Why it failed
It did not fail its rule; it gains no rank IC because the readout layer it removes was small and the trunk's last
token already carried most of what the mean token added (the causal mask mostly matters for a decoder that predicts
every step).

## Next hypotheses
- Confirm the quintile-spread effect out of sample: L on folds 3-6 (seeds 0-2) against P's folds 3-6 (amendment 2 of
  the pre-registration, written before those numbers).
- L + `xs_center` (lean 0) as the candidate relative trunk if the spread holds.

## Amendment: the spread effect is NOT confirmed out of sample (folds 3-6, amendment 2 of the pre-registration)
L on folds 3-6 x seeds 0-2 against P's fold-seeds there (11 pairs; P has no fold 6 seed 2), raw
`docs/audit/2026-12-18-causal-last/decomp_L_f36.jsonl`: quintile gross L > P on 5 of 11 (the rule needed 8), mean
difference -0.8 bp a bar; IC L > P on 6 of 11, mean +0.003. The 14 of 15 on folds 0-2 was luck of those folds.
Verdict: CAUSALLAST stays "no worse" (an option, not a default); LC (with xs_center) is read as information only.
