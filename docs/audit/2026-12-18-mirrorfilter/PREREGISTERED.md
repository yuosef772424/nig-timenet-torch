# MIRRORFILTER pre-registration (written before any number; mirror-agree-001 next hypotheses)

Data: `mirror_rows-001/P_fold<f>_seed<s>.parquet` (P = the plain relative model, folds 0-2 x seeds 0-4; per row of
VAL and TEST: mu, mu_m = the model on the mirrored window, sigma, y = the relative label, ret = the 1-bar return).
Filters, each applied per stage: CONS = rows with sign(mu) != sign(mu_m); TOPMU = the same number of rows with the
largest |mu| inside each timestamp (the same share as CONS in that timestamp); BOTH = CONS and TOPMU; ALL = no filter.
Readings per fold-seed and stage: accuracy of sign(mu) against sign(y); within-time rank IC of mu with y on the kept
rows; a per-time book on the kept rows (long the top fifth by mu, short the bottom fifth), gross bp a bar and net of 4
sides at 0.08 %.
Rule: the mirror filter is useful if CONS beats TOPMU on accuracy AND on IC in the mean over the 15 fold-seeds, on
BOTH VAL and TEST, with CONS > TOPMU on at least 10 of 15 for each of the two; BOTH is reported as the combination.
Expected by the lead: CONS and TOPMU overlap a lot (a consistent row is often a strong row); CONS keeps an edge in
accuracy (it removes rows whose sign comes from the even part), TOPMU in IC; no 1-bar book pays 4 sides.
Amendment (after the alignment check, before the rule was read): rows whose relative label is exactly 0 (3-4 %: the
coin's return equals the timestamp median) are left out of the accuracy for every filter (they have no direction; the
first run counted them as misses for all filters alike).
