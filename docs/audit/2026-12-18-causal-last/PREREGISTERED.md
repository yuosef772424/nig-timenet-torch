# CAUSALLAST pre-registration (written before any number; owner 2026-12-17)

Owner: remove the layer after the transformer that mixes all cells, let only the last cell pass to the outputs, and
make the attention causal. Implemented as `trunk.causal` + `trunk.readout: last` (preset `causal_last`, D-060).
Arm L = `docs/jobs/bc-wf-srl-001.json` (the `bc-wf-sr-003` relative model + `causal_last`) run by
`docs/audit/2026-12-17-flip/flip_decomp.py` arm P, folds 0-2 x seeds 0-2 (seeds 3-4 too if a slot is free), paired by
fold-seed with the runner's P (`docs/audit/2026-12-17-flip/decomp_P.jsonl` + `P34`), read on TEST: IC, lean, slope,
quintile gross; the battery and the mirror-consistency reading follow on its tables.
- L is the better trunk if the mean paired IC difference >= +0.002 with L > P on at least 6 of 9 (or 10 of 15).
- L is "no worse" (keep as an option, not a default) if the mean difference is within +-0.002.
- Expected by the lead: within +-0.002 (the readout layer is small; causality mostly matters for a decoder that
  predicts every step, which this trunk does not); a gain would mean the mean-token path was diluting the last bars.
Amendment (before any L number was read; 8 of 9 fold-seeds on disk, unread): the decision uses 15 pairs (folds 0-2 x
seeds 0-4; L seeds 3-4 run in the slot C34 freed), thresholds as written (gain: mean >= +0.002 with L > P on 10 of 15;
no worse: within +-0.002).
Amendment 2 (after the 15 pairs of folds 0-2 were read; before any fold 3-6 number of L): the quintile long-short
gross was better for L on 14 of 15 pairs (not a pre-registered measure). Confirmation on folds 3-6 x seeds 0-2 (L run
now; P's are on disk): the effect holds if L's quintile gross is above P's on at least 8 of the 11-12 pairs and the
mean difference is > 0.
Arm LC (before any number): `docs/jobs/bc-wf-srlc-001.json` = L + `xs_center`, folds 0-2 x seeds 0-2, paired with L
and with C (XSCENTER): expected lean 0 and the IC of L (within +-0.002 of L); kept as the candidate relative trunk
only if amendment 2's spread effect is confirmed.
