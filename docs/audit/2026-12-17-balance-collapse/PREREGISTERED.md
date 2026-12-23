# Direction lean at the start of training and the collapse of the mean (owner task 2026-12-17)

Owner: fix the model's direction bias at the start of training and its collapse toward the mean, WITHOUT a term that
penalises the lean (no `direction_balance`) and WITHOUT forcing a distribution on the outputs (no variance-matching
term). Script: `probe.py` (one JSON line per arm x seed, a trace per epoch, epoch 0 = the weights before any step).

Honesty note: the first look (A0, Z and R on E5, 3 seeds, 4 epochs) was read BEFORE this file was written; it named
the causes below. Everything after it (E4 arms, the diagnostic `diagnose`, arms ZRD / ZRB) is registered here first.

## Question and metrics (VAL rows; label sd units)
- Lean: `up` (share of rows with mu > 0) against `up_true` and the oracle's share; `level` = mean(mu) / sd(y).
- Collapse: `disp` = sd of mu inside the timestamp / the oracle mean's; `slope` = OLS slope of the oracle mean on mu
  inside the timestamp (1 = calibrated; > 1 = mu shrunk; < 1 = mu noisier than its information).
- Skill guard: rank IC of mu with the label inside the timestamp, `corr` with the oracle.

## Causes named by the first look (E5)
1. Start: the mean head's random last layer gives every row the same offset; the seed picks the side (up 0.95 / 0.00
   / 1.00 at epoch 0 on seeds 0 / 1 / 2).
2. After training: the raw close label carries the market move, unpredictable by construction, and its TRAIN mean is
   +0.096 sd; the head learns that level (0.07-0.17 sd), larger than the coin-specific spread, so 92-100 % of rows are
   predicted up. The level is a fact of the training sample, not of the rows.

## Arms (small modular model, `small relative market`, rank_ic term, 8 epochs, seeds 0-2, CPU)
- A0 (default), Z (`heads.mean_init zero`), R (`split.target_mode relative`: the label minus its timestamp median),
  ZR (both), ZRD (ZR + `towers.mean.dropout 0`), ZRB (ZR + `train.beta_nll 1`, normalised).

## Accept rules (written before the E4 and diagnostic numbers)
- Lean fixed: |up - up_true| <= 0.10 at EVERY epoch >= 1 on every seed, with the IC not lower than A0's by more than
  the seed spread.
- Collapse: an arm fixes it if its last-epoch slope is within [0.85, 1.15] on every seed (E4, where the model reads the
  signal) with the IC kept. The diagnostic localises it first: `slope_refit` near 1 while `slope` > 1.15 = the
  shrinkage sits in the mean head's last layer (dropout dilution / loss weighting); a slope that rises with the oracle
  sd tercile = the NLL's 1 / variance weighting (beta-NLL is then the candidate).

## Walk-forward (H1 of balance-collapse-001; written 2026-12-17 before any of its numbers)
Owner 2026-12-17: run the next step on a SMALLER model so more seeds fit. Jobs `docs/jobs/bc-wf-{sa0,sr,srs}-001.json`
(smoke `bc-wf-smoke-001`): the small modular GRU (d_model 32, 2 layers, towers 32; 29 k parameters against the 0.5 M
of the real rounds), stem `relative`, rank_ic term, lr 3e-4, up to 10 epochs (patience 3, best epoch by
`val_rank_ic_reg`), top 100 coins, train_stride 8, 7 expanding folds x seeds 0-4. Arms differ in one thing each:
sa0 (absolute label) -> sr (relative label) -> srs (+ `heads.mean_scale own_sd`).

Read on the TEST tables of every fold x seed (close mean), per seed pooled over folds and per fold:
- Lean: |share of mu > 0 - realised share| on TEST. Accept for an arm: <= 0.10 in every fold on at least 4 of 5 seeds.
- Skill guard: pooled close rank IC per seed (timestamp-grouped); sr / srs keep it if their mean over seeds is not
  below sa0's by more than the seed sd of sa0 (paired by seed, the 5 differences reported).
- Calibration slope of the realised label on mu inside the timestamp (`stats.metrics.calibration_slope`), per seed:
  reported; H2 (over-dispersion) reads it on the mean of the 5 seeds' mu per row against the single seeds (refuted if
  the 5-seed mean's slope stays < 0.3).
- The book (top 20 % long-short by mu inside the timestamp, realised returns from `last_candles`, cost 0.0008 per
  side) is computed by the reader from the TEST tables (the job's day metrics refuse a relative target, smoke
  2026-12-17), reported per arm and seed, and judged only as a look (rule C5): no claim of profit from this round.

### Amendment 1 (2026-12-17, after the 001 jobs were stopped; their numbers are NOT read as a result)
`bc-wf-*-001` was stopped at 12-13 of 35 fold-seeds per arm: every finished fold-seed picked its LAST epoch (10 of
10; stride 8 leaves 23 batches an epoch on fold 0), so the models were still learning and any lean or IC read from them
is of an under-trained model. A health look at the cut tables (`real/wf001_cut_interim.txt`) was taken only to see that
(IC 0.014-0.028 per fold, |lean| up to 0.31, slope near 0). The round reruns as `bc-wf-{sa0,sr,srs}-002`: the same arms,
seeds and folds, up to 40 epochs, patience 5; the accept rules above are unchanged.

### Amendment 2 (2026-12-17, owner: add the relative label with the MEAN subtracted; written before any 002 number)
Arm `srm` (`docs/jobs/bc-wf-srm-002.json`): sr with `split.target_center mean` (one difference from sr). Why: a median
centre leaves a right-skewed relative label with a positive mean, so a calibrated mean leans up by construction (single
split: sr / srs TEST up 0.55-0.57 against 0.48 positive labels). Its lean is read against its own label's share > 0;
H-mean: srm's |up - label share| is smaller than sr's on at least 4 of 5 seeds with the IC kept (same skill guard as
above). Same seeds, folds and budget as the 002 arms; it runs beside them from its own checkout.

### Amendment 3 (2026-12-17, before any 002 / 003 number was read)
002 was stopped after 1-2 fold-seeds per arm: the T4 runtime has 2 CPU cores, three processes held them at ~190 % while
the GPU sat at 50 %, so a run of 4 arms x 35 fold-seeds would take most of a day, and more parallel processes would not
add throughput (and a fifth would run out of RAM: 2.3 GB each of 12.7). 003 trains the 5 seeds of a fold stacked in one
vmapped step (`rolling.stack_seeds`): the seeds then share the batch order and differ in init and dropout, which is the
variation this round is about (the init lean). Arms, folds, budget and accept rules unchanged; srm joins as amendment 2.
Found by the 003 smoke: the stacked trainer refuses Kendall uncertainty weighting (the trainer default), so every 003
arm runs with `train.uncertainty_weighting false` (the same for all arms; the baseline sa0 is then today's model without
Kendall weights).
Found by the second 003 smoke: the GRU trunk cannot be stacked (torch.func vmap over nn.GRU fails in cuDNN
`flatten_parameters`). 003 therefore uses the small model's DEFAULT trunk, the transformer (d_model 32, 2 layers),
in every arm; the single-split GRU looks stay what they are, and the walk-forward is read on its own.

## RANKTARGET (written before any number of it)
balance-collapse-002: the median-relative label (sr) still leans +0.075, from the label's skew. Arm G of
`docs/audit/2026-12-17-flip/flip_decomp.py`: the same model and walk-forward as its arm P (`bc-wf-sr-003.json`, seeds
0-2 not stacked, folds 0-6, folds 0-2 read first), trained on a symmetric label: the TRAIN and VAL close label
replaced by its normal score inside the timestamp (times the pooled TRAIN sd), so the label has no skew, no level and
no per-timestamp dispersion. TEST is read against the plain return (IC, lean, slope, quintile gross), paired with P.
G is the better label if (both): median |lean| below P's with |lean| <= 0.10 on every fold-seed, AND the mean paired
IC difference >= 0 with G >= P on at least 5 of 9 fold-seeds (folds 0-2). If the lean holds and the IC falls by at
most 0.002, it is a lean fix at a small cost. Folds 3-6 are read only if the first rule holds (the round-5 amendment).
Expected by the lead: lean near 0; IC within +-0.003 (rank IC is blind to the label's scale; the NIG term will
weigh volatile timestamps less, which may help).

## XSCENTER (written before any number of it; owner 2026-12-17: the earlier "no forcing" meant not forcing an
## output distribution the model does not understand; the lead decides)
balance-collapse-003: with a skew-free label the relative model still leans +0.14 on fold 2: its output level drifts
with the features. New option `heads.mean_center: group_median` (every NIG mean minus its timestamp's median, in
training and inference). Arm C = `docs/jobs/bc-wf-src-001.json` run by `flip_decomp.py` arm P (folds 0-6 in one
process, seeds 0-2 not stacked), paired by fold-seed with the runner's P (`decomp_P.jsonl`), folds 0-2 read first.
Expected by construction: |lean| near 0. The question is the IC: does removing the level from training free capacity?
- Adopt as the relative model's default if the mean paired IC difference >= -0.002 (no real loss) AND |lean| <= 0.05
  on every fold-seed.
- Call it an IC gain only if the mean paired difference >= +0.002 with C > P on at least 6 of 9.
Folds 3-6 are read only if the adoption rule holds on folds 0-2.
Amendment (before any C number was read; 2 of C's 9 fold-seeds existed on disk, unread): the decision uses 15 pairs,
folds 0-2 x seeds 0-4 (P and C also run seeds 3-4 in the slot D80 freed), with the same thresholds (mean paired IC
difference >= -0.002, |lean| <= 0.05 on every fold-seed; an IC gain needs >= +0.002 with C > P on at least 10 of 15).
