# RANKTARGET: a skew-free label (the normal score of the move inside the timestamp) lowers the lean on 8 of 9 fold-seeds but keeps +0.14 on one fold and gives up 0.001 of IC; the lean that is left is a level drift of the output, not the label (a look, rule C5)

Pre-registration `docs/audit/2026-12-17-balance-collapse/PREREGISTERED.md` section RANKTARGET, written before any number.
Arm G of `docs/audit/2026-12-17-flip/flip_decomp.py`: the model and walk-forward of arm P (`bc-wf-sr-003.json`, seeds
0-2 not stacked, the same init and batch order per seed) trained on the TRAIN and VAL close label replaced by its
normal score inside the timestamp (times the pooled TRAIN sd). TEST read against the plain return. Raw:
`docs/audit/2026-12-17-flip/decomp_G.jsonl`, `decomp_P.jsonl`.

## Results

Folds 0-2 x seeds 0-2, TEST, paired with P:

| fold, seed | P IC | P lean | G IC | G lean | G - P | best epoch P / G |
|---|---|---|---|---|---|---|
| 0, 0 | 0.0431 | +0.116 | 0.0415 | +0.092 | -0.0016 | 28 / 28 |
| 0, 1 | 0.0347 | +0.109 | 0.0440 | +0.054 | +0.0093 | 26 / 25 |
| 0, 2 | 0.0331 | +0.063 | 0.0201 | +0.030 | -0.0131 | 27 / 26 |
| 1, 0 | 0.0212 | +0.075 | 0.0214 | +0.046 | +0.0002 | 26 / 26 |
| 1, 1 | 0.0180 | -0.004 | 0.0184 | -0.027 | +0.0005 | 35 / 31 |
| 1, 2 | 0.0247 | +0.036 | 0.0245 | +0.019 | -0.0002 | 39 / 39 |
| 2, 0 | 0.0367 | +0.144 | 0.0382 | +0.139 | +0.0015 | 35 / 35 |
| 2, 1 | 0.0342 | +0.043 | 0.0335 | +0.011 | -0.0007 | 29 / 29 |
| 2, 2 | 0.0387 | +0.143 | 0.0306 | +0.130 | -0.0081 | 35 / 37 |

Mean IC P 0.0316, G 0.0302 (paired -0.0013; G >= P on 4 of 9). Median |lean| P 0.075, G 0.046; G's |lean| is lower
than P's on 8 of 9; G's largest 0.139 (fold 2).

Against the rule: FAIL on both parts: the lean exceeds 0.10 on two fold-seeds of fold 2, and G >= P on 4 of 9 (5
needed). Not "a lean fix at a small cost" either, since the lean part fails. Folds 3-6 of G (and of P) were stopped.

## What the model learned
The same ranking as P (median paired difference -0.0002; 6 of 9 fold-seeds within +-0.002), with two seeds that move
by +0.009 and -0.013: the label's scale (which the normal score removes) carries little that the rank-IC term did not
already use. The volatility (even) part is still there (xs IC 0.010-0.021 on fold 0 and 2), unlike FLIPDECOMP.

## Where it is right and where it fails
The lean falls most on fold 0 and fold 2 seed 1; fold 2 seeds 0 and 2 keep +0.13 / +0.14, as in P (+0.14 / +0.14).

## The samples it failed on
Fold 2's test half-year: both P and G put mu > 0 on about 64 % of rows when 50 % of the labels are up.

## Bias
The decisive reading. G's training label has NO skew and NO level (its mean and median are 0 in every timestamp), yet
on fold 2 the model leans as much as P. So the lean that is left is not learned from the label: it is a drift of the
output's level between the train and the test period (the features' distribution moves; the model never saw a
timestamp-level target, so nothing anchors its level). The label's skew explains only the part G removed (median
|lean| 0.075 -> 0.046).

## Selective use
Not read.

## Why it failed
One named cause: for a relative target the raw output level is unanchored (the label is zero-centred per timestamp,
the features are not), so any period shift in the features moves every coin's mu together. A symmetric label cannot
fix that; only the timestamp's own reference can.

## Next hypotheses
- XSCENTER: for a relative-target model, read (and trade) mu minus its timestamp median at inference. It is the target's
  own definition, not a penalty: the lean becomes 0 by construction and the within-timestamp IC is unchanged. It
  answers the owner's original goal (a balanced model without a forcing penalty) for the relative model.
- RANKTARGET as a label: no gain worth a default (IC -0.001, lean lower but not inside the rule).
