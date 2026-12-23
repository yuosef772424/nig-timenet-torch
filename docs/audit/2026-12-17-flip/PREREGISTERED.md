# Flip the chart on the real 4 h artifact (owner 2026-12-17), written before any real number

Question: does the test-time mirror symmetrisation mu_sym = (mu(x) - mu(mirror x)) / 2, which removed the lean and
raised the IC on every E4 seed (`README.md`), do the same on real data, where up and down are not mirror images and the
mirror of the 18 engineered features is approximate (`flip_real.py`: DMP / DMN swapped; close, RSI, MFI, POS_50,
Supertrend stretch, breadth and orthogonal momentum reflected around their TRAIN median; the rest kept)?

Runs: small modular model (transformer d_model 32, stem relative, rank_ic term), one split (the probe's real settings:
top 100 coins, 100 000 rows, lr 3e-4, up to 8 epochs, patience 3, best epoch by val_rank_ic_reg), seeds 0-2, arms A
(absolute label) and R (relative label). TEST read: share up of mu against the label's, close rank IC against the
realised return, calibration slope, the top / bottom 20 % long-short gross, and the agreement corr(mu, -mu(mirror)).

Accept (per arm): the symmetrised mean has |up - label up| <= 0.10 on every seed AND its IC is at least the plain
mean's minus the plain IC's seed sd on every seed. "Better" if, in addition, its IC is above the plain one on at least
2 of 3 seeds. Better on A or R -> the mirror enters training as augmentation (IDEAS FLIPTRAIN) and the walk-forward.
A mirror agreement below 0.3 means the model reads the chart and its mirror as different things (the real asymmetry,
or a wrong mirror of a feature): then the per-feature mirror is checked before any conclusion.

## Round 2 (written after flip-001 was read, before any round-2 number): which feature breaks the mirror, and the tails
Script `flip_check.py`, NEW seeds 3-5 (flip-001 used 0-2), arms A and R, the same model and split.
1. Mirror check, on TEST: the agreement corr(mu, -mu(mirror)) with the full mirror, and with ONE change at a time:
   (a) a mirrored group left as it is ("unmirror g", for every reflected feature and the DMP / DMN swap), (b) a kept
   feature reflected around its TRAIN median as well ("reflect k", for every kept feature). A change that raises the
   agreement by more than 0.10 on 5 of 6 seed-arms names a feature whose mirror is wrong (or the feature that carries
   the market's asymmetry; the two readings are told apart by the feature's meaning, written in the note).
2. The tails, on VAL (never read in flip-001): per timestamp, top 10 % long / bottom 10 % short by the score; gross per
   timestamp averaged. H2 holds if the negated mirror's book is above the plain model's on at least 5 of the 6
   seed-arms; otherwise it is refuted. TEST is reported, not judged (flip-001 already read it).

## Round 3 (owner 2026-12-17: remove or strengthen the loss's softening of large moves, for the model and its mirror)
The NIG loss is a Student-t likelihood: it weighs a volatile row's error by about 1 / its variance and grows only
logarithmically in a large error, so large moves count little. Two arms on the relative label, seeds 0-2 as flip-001 R
(`flip_real.py`): `RB` harder (beta-NLL 1, normalised: the 1 / variance weighting undone) and `RC` softer (the label
clipped at +-5 %). Read as flip-001 (plain, negated mirror, symmetrised). An arm improves on R if its symmetrised IC is
above R's symmetrised IC (flip-001, same seeds) on 2 of 3 seeds with |lean| <= 0.10 on every seed; the plain IC is
reported next to it.

## Round 4 (written after the round-2 check was read, before any round-4 number)
Round 2 found that reflecting NATR_14 (volatility) as well raises the agreement by +0.26 .. +0.64 on 6 of 6 seed-arms:
the model's mean has a large EVEN part (the same for a chart and its mirror) that rises or falls with volatility, the
low-volatility effect already seen in the lab (IDEAS LOWVOL). A mirror-invariant signal is not a lean, but the
symmetrised mean (mu - mu_m) / 2 cancels it, which explains flip-001's IC loss. Round 4 reads
`odd_plus_xs_even` = (mu - mu_m) / 2 + [(mu + mu_m) / 2 minus its timestamp mean]: the odd part plus the even part
without its market level. Arms A and R, seeds 0-2 (the flip-001 seeds; the read is new, the training repeats).
Accept: |lean| <= 0.10 on every seed AND IC not below the plain IC minus its seed sd on every seed (flip-001's rule).

## Round 5: FLIPDECOMP (written before any number of it)
flip-002: the model's mean is an ODD part (changes sign with the chart's mirror; IC about 0.043) plus an EVEN part
(mirror-invariant: the volatility effect, IC about 0.03); round 4 split them only at test time, so its IC equalled the
plain IC by construction. Round 5 TRAINS the split: `flip_decomp.py`, arm D wraps the model so that its close mean is
odd(x) + [even(x) minus its timestamp mean], with odd = (mu(x) - mu(mirror x)) / 2 and even = (mu(x) + mu(mirror x)) / 2
(the evidence outputs: the mean of the chart's and the mirror's); arm P is the same model unwrapped. Both on the
rolling walk-forward of `docs/jobs/bc-wf-sr-003.json` (relative label, small transformer, 40 epochs, patience 5,
rank-IC cross-section loss), folds 0-2 x seeds 0-2, seeds NOT stacked (P and D share the code path, the init and the
batch order of each seed; the only difference is the wrapper). The mirror is flip-001's (centres = the fold's TRAIN
medians). Read on TEST per fold x seed: IC, lean (share mu > 0 minus the label's share up), calibration slope,
top-minus-bottom quintile gross, for the official mean and for its parts (odd, xs-demeaned even).

What would make D the better model (all three):
1. IC: D above P on at least 7 of the 9 paired fold-seeds, and the mean paired difference above +0.002.
2. Lean: |lean| of D <= 0.10 on every fold-seed and its median |lean| below P's.
3. Not by construction only: D's odd part ranks better than P's test-time odd part (mean paired difference > 0), i.e.
   training for the split improved the part that carries direction.
If 1 fails but 2 holds, D is a lean fix at no IC cost (the same as the test-time round 4) and the training adds nothing.
If 1 holds, run folds 3-6 (the owner's rule: the rest of the folds only after an improvement on 3).
Expected by the lead before the run: IC about equal (the decomposition is a constraint, not new information), lean
lower; an odd part that ranks better is the only way D can win.
Amendment (before any number, owner 2026-12-17: the GPU must not idle, the cost is by time): each arm runs folds 0-6
in one process (fold-major, so folds 0-2 finish first); folds 3-6 are READ only if rule 1 holds on folds 0-2, else
they stay unread on Drive.
Amendment 2 (after folds 0-2 of P and D were read, before any D80 number): D stopped at the 40-epoch cap on 6 of 9
fold-seeds (P at 26-39), so D's failure may be under-training. D80 = arm D with up to 80 epochs (patience 5 as
before), folds 0-2 x seeds 0-2, paired with the same P; rules 1-3 unchanged. D's folds 3-6 are stopped (rule 1 failed).

## Round 6: FLIPTWIN (written before any number of it; D80 not yet read)
flip-003: in arm D the even (mirror-invariant) part learns nothing (xs IC -0.014 .. +0.002). Arm T of
`flip_decomp.py` is D with ONE change: the even part comes from its own network h (a copy of the model made after the
scalers are fitted; its parameters join the optimizer), so the odd network cannot starve it. Same walk-forward,
folds 0-2 x seeds 0-2, up to 80 epochs (`/content/cfg/sr003_e80.json` = `bc-wf-sr-003.json` with epochs 80), paired
with P (same seeds) and with D80 (same epochs). Rules 1-3 of round 5 against P, plus the mechanism: T's own even part
(`even_net_xs`) ranks above D80's even part (`even_xs`) on at least 7 of 9 fold-seeds. If the mechanism holds but rule
1 fails, the split costs IC even with a live even part, and the test-time split of P stays the lean fix.
