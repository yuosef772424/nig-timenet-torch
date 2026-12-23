# Walk-forward of the no-penalty lean fixes: the median-relative label halves the lean and keeps the IC; no arm meets the lean rule; the mean centre flips the lean (a look, rule C5)

Pre-registration: `docs/audit/2026-12-17-balance-collapse/PREREGISTERED.md` ("Walk-forward", amendments 1-3, written
before any number of the round read here). Jobs `docs/jobs/bc-wf-{sa0,sr,srs,srm}-003.json`, commit 6eb5790, Colab T4
(fold 0) then L4 (folds 1-6, resumed from the Drive checkpoints). Small modular model (transformer trunk d_model 32,
2 layers, stem `relative`, rank_ic term), Kendall off, up to 40 epochs, patience 5, best epoch by `val_rank_ic_reg`
(best epochs 20-37 on fold 0: trained, unlike the stopped 001 round), top 100 coins, train_stride 8, 7 expanding folds,
seeds 0-4 stacked per fold (they share the batch order). Reader `read_wf.py`, raw output `real/wf003_final.json`.
Arms differ in one thing each: sa0 absolute label -> sr relative label (timestamp median removed) -> srs (+
`heads.mean_scale own_sd`); srm = sr with the timestamp MEAN removed (`split.target_center mean`, owner).

## Results

TEST, 35 fold-seeds per arm; lean = share of mu > 0 minus the arm's own label share > 0; IC = close rank IC inside the
timestamp against the realised return (mean over the 7 folds, per seed):

| arm | lean median / max | fold-seeds with \|lean\| <= 0.10 | seeds with every fold <= 0.10 | IC mean (per seed) | IC paired vs sa0 | IC of the 5-seed mean mu | slope median (5-seed mean) |
|---|---|---|---|---|---|---|---|
| sa0 | +0.136 / 0.32 (always up) | 10 / 35 | 0 / 5 | 0.0286 (0.0293 0.0257 0.0296 0.0294 0.0291) | - | 0.0332 | 0.02 (0.03) |
| sr | +0.075 / 0.14 | 23 / 35 | 1 / 5 | **0.0307** (0.0356 0.0252 0.0285 0.0305 0.0339) | +0.0063 -0.0005 -0.0012 +0.0011 +0.0048 | 0.0366 | 0.04 (0.08) |
| srs | +0.080 / 0.18 | 22 / 35 | 1 / 5 | 0.0280 | +0.0013 +0.0020 -0.0034 -0.0036 +0.0007 | 0.0341 | 0.03 (0.06) |
| srm | -0.142 / 0.30 (always down) | 7 / 35 | 0 / 5 | 0.0297 | +0.0041 +0.0011 -0.0060 +0.0041 +0.0021 | 0.0372 | 0.03 (0.05) |

Long-short look (top 20 % long, bottom 20 % short by the 5-seed mean mu, per timestamp): gross between -0.07 % and
+0.04 % per timestamp in every fold of every arm, below the 0.32 % a full-turnover round trip of both legs costs.

Against the pre-registered rules: the lean rule (every fold <= 0.10 on 4 of 5 seeds) is met by NO arm (sr and srs 1 / 5).
The skill guard (mean IC not below sa0 by more than sa0's seed sd 0.0017) holds for sr (+0.0021), srs (-0.0006) and
srm (+0.0011). H2 (the 5-seed mean's slope >= 0.3) is refuted (0.03-0.08). H-mean (srm leans less than sr on 4 of 5
seeds) is refuted: srm leans more, and the other way.

## What the model learned
A small ranking skill that holds across the 7 folds: close rank IC 0.018-0.043 per fold in every arm, a little lower
than the one-split looks (0.05) because the folds include the hard 2022-2023 periods. Averaging the 5 seeds' mu raises
the IC in every arm (sa0 0.0286 -> 0.0332, sr 0.0307 -> 0.0366): the seeds make partly independent errors.

## Where it is right and where it fails
The lean is worst in folds 1, 4 and 5 for sa0 (+0.13 .. +0.32), the falling or choppy periods: the absolute label
carries the training years' rising market into a test period that does not rise. sr removes most of it (fold 4: +0.00
.. +0.14). No fold has a book that pays after cost.

## The samples it failed on
Not read row by row in this round: the failure is a shift of whole folds (the lean) and a gross edge per timestamp an
order below the cost, not a group of rows. The single-split notes already list the worst rows (`balance-collapse-001.md`).

## Bias
- sa0 leans up in 35 of 35 fold-seeds (median +0.136): the training period's market level, as named in round 001.
- sr leans up less (median +0.075) and in 4 fold-seeds slightly down: the median centre leaves a right-skewed label
  with a positive mean, and the remaining up-lean is of that size (single split: +0.07).
- srm leans DOWN in 35 of 35 (median -0.142): the NIG loss is a Student-t likelihood whose location is robust (near
  the median), so a mean-centred, right-skewed label has a negative "typical" value and the head follows it. The centre
  that matches the loss is the median, not the mean.
- No correction fitted on VAL was tried here (a per-fold re-centring would remove the lean by construction; it is a
  post-hoc offset, which the owner asked not to rely on).

## Selective use
Not tried beyond the long-short look: with a gross edge of -0.07 .. +0.04 % per timestamp no selection rule written
before the numbers was pre-registered for this round.

## Why it failed
The lean rule failed because the median-relative label removes the market's level but not the label's own skew: the
model's location estimate of a right-skewed relative move is slightly positive, so it calls "up" on more rows than the
label is positive. This is a property of the target, not an initialisation or a training artefact. The mean centre
moves the gap to the other side because the loss estimates a robust location, not a mean.

## Next hypotheses
- H1: a symmetric target removes the remaining lean without a penalty: the median-relative label divided by its
  timestamp's dispersion and winsorised (or ranked to a symmetric score), so its location and its sign share agree.
  Refuted if the lean rule still fails on 3 of 5 seeds with the IC kept. Cost: one walk-forward arm (stacked seeds).
- H2: the 5-seed mean is a cheap gain in rank IC (+0.005 in every arm); a book on the seed mean against a single seed,
  read on these saved tables, tells whether it reaches the gross edge. No training.
- H3: the direction model (DIR round, owner 2026-12-17: the first of 5 bars that passes the cost names the direction)
  answers the lean differently: its label is two-sided by construction. Running now.

## Not verified
Day-block CIs (only fold means and paired seed differences); the stacked seeds share the batch order, so the seed
spread here is that of init and dropout only; the transformer trunk (the GRU cannot be stacked) is not the one of the
single-split looks; costs at 4 h full turnover only.
