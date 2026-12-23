# LONGHORIZON pre-registration (written before any number; lead 2026-12-18, owner asleep, "continue the work")

Every 1-bar (4 h) book of this project loses ~30 bp a rebalance after 4 sides (sigma-check-001, mirror-agree-002,
causal-last-001), whatever the signal or filter: the 1-bar spread (about +1 to +2 bp gross) is far below the cost.
Arm H6 = `docs/jobs/bc-wf-src-h6-001.json`: the XSCENTER relative model (`bc-wf-src-001`) trained and read on a 6-bar
label (`make_horizon.py`, artifact `/content/art1_h6`; purge horizon 7 bars), run by `flip_decomp.py` arm P, folds 0-2
x seeds 0-2. Read per fold-seed from its `decomp.jsonl`: the within-time IC with the 6-bar return and the quintile
long-short gross (`ls_gross`, mean over every TEST time of the 6-bar spread; a non-overlapping 6-bar book has the same
mean). Baseline: the 1-bar XSCENTER model's ranking held 6 bars (sigma-check-001, book mu_equal h6: gross -7 / -8 /
+23 bp a 6-bar hold on folds 0 / 1 / 2).
- H6 pays if the seed-mean quintile gross exceeds the 4-side cost (32 bp a 6-bar hold) on at least 2 of the 3 folds,
  with the mean over folds > 32 bp.
- H6 learns more than holding the 1-bar signal if its seed-mean gross is above the baseline on every fold.
Expected by the lead: the IC on the 6-bar label lower than the 1-bar IC (0.03) but the spread several times larger;
paying 32 bp is unlikely but this is the first arm that can.
Arm H24 (added before any H6 or H24 number): the same model on a 24-bar label (`bc-wf-src-h24-001`,
`/content/art1_h24`, purge 25 bars; embargo 2 days = 12 bars < 25: the fold geometry's own purge by label end covers
it). Pays if the seed-mean quintile gross exceeds 32 bp a 24-bar hold on at least 2 of 3 folds with mean > 32 bp;
baseline: the 1-bar model held 24 bars (sigma-check-001 book mu_equal h24: gross +29 / -187 / +22 bp).
