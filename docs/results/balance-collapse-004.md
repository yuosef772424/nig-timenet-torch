# XSCENTER: centring every mean on its timestamp's median, in training and inference, makes the relative model's lean exactly 0 at no IC cost (15 pairs: -0.0009, 7 of 15); adopted as the preset `xs_center` for relative-target runs (a look, rule C5)

Pre-registration `docs/audit/2026-12-17-balance-collapse/PREREGISTERED.md` section XSCENTER + its amendment (15
pairs), written before any number of C. Arm C = `docs/jobs/bc-wf-src-001.json` (`bc-wf-sr-003` + `heads.mean_center:
group_median`) run by `docs/audit/2026-12-17-flip/flip_decomp.py` arm P; paired by fold-seed with the plain P (same
seeds, init and batch order), folds 0-2 x seeds 0-4. Raw: `docs/audit/2026-12-17-flip/decomp_P_s04.jsonl`,
`decomp_C_s04.jsonl`. The runtime was replaced three times; folds resumed from their Drive checkpoints.

## Results

| fold, seed | P IC | P lean | C IC | C lean | C - P |
|---|---|---|---|---|---|
| 0, 0 | 0.0431 | +0.116 | 0.0462 | 0.000 | +0.0030 |
| 0, 1 | 0.0347 | +0.109 | 0.0404 | 0.000 | +0.0058 |
| 0, 2 | 0.0331 | +0.063 | 0.0234 | 0.000 | -0.0097 |
| 0, 3 | 0.0421 | +0.071 | 0.0398 | 0.000 | -0.0023 |
| 0, 4 | 0.0372 | +0.108 | 0.0325 | 0.000 | -0.0048 |
| 1, 0 | 0.0212 | +0.075 | 0.0251 | 0.000 | +0.0039 |
| 1, 1 | 0.0180 | -0.004 | 0.0203 | 0.000 | +0.0023 |
| 1, 2 | 0.0247 | +0.036 | 0.0224 | 0.000 | -0.0024 |
| 1, 3 | 0.0298 | +0.139 | 0.0272 | 0.000 | -0.0026 |
| 1, 4 | 0.0159 | +0.121 | 0.0234 | 0.000 | +0.0075 |
| 2, 0 | 0.0367 | +0.144 | 0.0357 | 0.000 | -0.0009 |
| 2, 1 | 0.0342 | +0.043 | 0.0376 | 0.000 | +0.0033 |
| 2, 2 | 0.0387 | +0.143 | 0.0364 | 0.000 | -0.0023 |
| 2, 3 | 0.0372 | +0.117 | 0.0373 | 0.000 | +0.0000 |
| 2, 4 | 0.0478 | +0.091 | 0.0329 | 0.000 | -0.0149 |

Mean IC P 0.0330, C 0.0320: paired difference -0.0009 (median -0.0009, C > P on 7 of 15, sd 0.0059, t -0.6).
|lean| of C: 0.000 on every fold-seed (P: median 0.108, up to 0.144). Quintile long-short gross: P +0.06 bp, C +0.21 bp a
bar (not tested).

Against the rule: ADOPT (mean difference >= -0.002 and |lean| <= 0.05 everywhere); not an IC gain (needs >= +0.002 and
10 of 15). Folds 3-6 of C are read later as a check, not as part of this decision.

## What the model learned
The same ranking as P (the paired differences scatter around 0 with the seed-to-seed spread of one model), with no
market level in its output: the level the plain relative model carried was not information (removing it costs
nothing), only an unanchored drift (balance-collapse-003).

## Where it is right and where it fails
C is above P on 7 of 15; its two worst pairs (0/2 -0.010, 2/4 -0.015) are single seeds where P's own IC is among its
highest, the usual seed noise of one run.

## The samples it failed on
Not read row by row: the arm changes a level, which a within-timestamp IC cannot see.

## Bias
None by construction: every timestamp's median mean is 0, so the share of mu > 0 is 0.5 in every timestamp, the
share of the relative label up. This answers the owner's original goal for the relative model (a balanced model
without a penalty and without forcing an output distribution: the output is put in the label's own reference).

## Selective use
Not read here (the battery on C's tables runs in `battery_rerun-001/flipdecomp-001_C`).

## Why it failed
It did not fail its rule. Why it gains no IC: the level it removes was a drift, not a signal, and the rank-IC term
never used it.

## Next hypotheses
- Use `xs_center` in every relative-target panel run from now on (the reference job is `bc-wf-src-001`); it is not
  vmappable yet (a per-group loop): a vectorised group median would let the stacked trainer use it.
- The 5-seed mean of C (BCSEEDBOOK) on the saved tables.

## Amendment: the out-of-sample check (folds 3-5) does NOT look neutral (read 2026-12-18 02:20 UTC)
C's folds 3-6 were run as a check after the decision (not part of it). Before runtime A was lost, 7 fold-seeds of
folds 3-5 were on disk (`flipdecomp-001/C`, seeds 0-2; P's same fold-seeds from `flipdecomp-001/P`):

| fold, seed | P IC | C IC | C - P |
|---|---|---|---|
| 3, 0 | 0.0279 | 0.0189 | -0.0090 |
| 3, 1 | 0.0189 | 0.0195 | +0.0006 |
| 3, 2 | 0.0199 | 0.0138 | -0.0061 |
| 4, 0 | 0.0331 | 0.0181 | -0.0150 |
| 4, 1 | 0.0201 | 0.0244 | +0.0043 |
| 4, 2 | 0.0290 | 0.0140 | -0.0150 |
| 5, 0 | 0.0374 | 0.0370 | -0.0004 |

Mean -0.0058 (C > P on 2 of 7, t about -2.3); |lean| 0.000 everywhere. On these later folds (larger training sets)
the centring costs IC beyond the -0.002 the rule allowed. The adoption stands as decided on folds 0-2, but it is
FLAGGED: before `xs_center` becomes a default anywhere, finish C's folds 5-6 (a new runtime: `colab_restart.sh`) and
decide on folds 0-6 together. A test-time centring of P's output (lean 0 by construction, IC unchanged by
construction) is the safe alternative meanwhile.
