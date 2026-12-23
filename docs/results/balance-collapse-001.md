# Direction lean at the start of training and the collapse of the mean: causes, and two fixes that force nothing (a look, rule C5)

Owner task 2026-12-17: make the model balanced in direction from the start of training, and stop its mean collapsing
toward the average, WITHOUT a penalty on the lean (no `direction_balance`) and WITHOUT forcing a distribution on the
outputs. Pre-registration and script: `docs/audit/2026-12-17-balance-collapse/` (`PREREGISTERED.md`, `probe.py`, raw
lines in `e5/`, `e4/`, `real/`). Model: the modular model (`small relative market`, rank_ic term) on E5 / E4 (CPU,
seeds 0-2, 4-8 epochs); on the real 4 h artifact the GRU of the real rounds (d_model 128, top 100 coins, 100 000 rows,
lr 3e-4, 8 epochs, seeds 0-1, one split, Colab T4, commit bf2477c). All numbers are on the LAST epoch's weights unless an
epoch is named. `up` = share of rows with mu > 0; `slope` = OLS slope of the oracle mean (real data: the realised label)
on mu inside the timestamp: 1 = calibrated, > 1 = mu shrunk (collapse), < 1 = mu noisier than its information.

## Results

| env | arm | change | up at init | max \|up - realised\| epochs 1-8 | TEST up / realised | IC VAL | IC TEST | slope VAL |
|---|---|---|---|---|---|---|---|---|
| E4 | A0 | none | 0.96 / 0.00 / 1.00 | 0.38-0.46 | 0.77-0.88 / 0.51 | 0.093-0.099 | 0.106-0.113 | 1.05-1.23 |
| E4 | Z | `heads.mean_init zero` | 0 (exact) | 0.50-0.52 | 0.78-0.88 / 0.51 | 0.097-0.100 | 0.109-0.114 | 1.42-1.74 |
| E4 | ZR | Z + `split.target_mode relative` | 0 | **0.05-0.08** | 0.47-0.54 / 0.50 | 0.090-0.092 | 0.103-0.108 | 1.11-1.34 |
| E4 | RS | relative + `heads.mean_scale own_sd` | 0.96 / 0.00 / 1.00 | 0.06-0.13 | 0.47-0.50 / 0.50 | 0.093-0.099 | 0.106 (x3) | **0.99-1.07** |
| E4 | ZRS | Z + RS | 0 | 0.07-0.28 | 0.48-0.56 / 0.50 | 0.090-0.099 | 0.103-0.107 | 0.83-1.07 |
| E4 | ZV | Z + `volnorm+relative` | 0 | 0.06-0.10 | 0.43-0.50 / 0.50 | 0.085-0.091 (return units) | 0.089-0.094 | 0.94-1.10 in its own units, 0.54-0.78 in return units |
| real | GA0 | none | 0.18 / 0.00 | 0.29-0.41 | 0.56-0.57 / 0.49 | 0.050 / 0.058 | 0.052 / 0.056 | 0.05 / 0.20 |
| real | GR | relative | 0.18 / 0.00 | 0.12-0.14 | 0.45 / 0.55 vs 0.48 | 0.054 / 0.054 | 0.050 / 0.049 | 0.12 / 0.14 |
| real | GS | own_sd | 0.18 / 0.00 | 0.21-0.31 | 0.56-0.58 / 0.49 | 0.053 / 0.052 | 0.054 / 0.055 | 0.07 / 0.08 |
| real | GRS | relative + own_sd | 0.18 / 0.00 | 0.12-0.14 | 0.49 / 0.51 vs 0.48 | 0.054 / 0.054 | 0.052 / 0.049 | 0.06 / 0.13 |

E5 (the first look, 4 epochs): A0 up at init 0.95 / 0.00 / 1.00, after training 0.92-1.00 with the level at +0.07-0.17
sd (the TRAIN label mean is +0.096 sd); Z 0.99-1.00; R and ZR 0.41-0.64 from epoch 1 on. E4 extra arms: dropout 0 before
the mean head (ZRD) leaves the slope where ZR has it (1.14-1.34); beta-NLL (ZRB, beta 1, normalised) 1.05-1.31.

Against the accept rules of the pre-registration: the lean rule (|up - realised| <= 0.10 at every epoch, every seed)
is met by ZR (and ZV) on E4; RS misses it on one seed at one epoch (0.13); on real data no arm meets it at every epoch
(GR / GRS 0.12-0.14, against GA0's 0.29-0.41), while every relative arm is within 0.08 on TEST. The collapse rule (slope
in [0.85, 1.15] on every seed, E4) is met by RS only.

## What the model learned
On E4 every arm reads the planted coin-specific signal (corr with the oracle 0.81-0.87, ZV 0.71-0.79 in return units; IC 0.09-0.10 of the oracle's
0.116); the arms differ in the level they put under it and in the scale of the mean, not in the ranking. On real data
the close IC is 0.049-0.058 in every arm (the R4 recipe gave 0.068 at 4 h, `mx-real-4h-001.md`); the relative target
neither gains nor loses beyond the two-seed spread.

## Where it is right and where it fails
By the oracle's sd tercile on E4 (VAL), A0's slope is 0.77-0.94 / 0.92-1.08 / 1.33-1.54 and ZR's 0.89-1.03 / 1.02-1.23 /
1.28-1.58: the shrinkage sits in the volatile third. A least-squares refit of the mean head's last layer on the same
features has slope 0.89-0.98: the trunk and the tower hold the scale, the head's unit loses it. RS flattens the
terciles (0.82-0.87 / 0.92-1.00 / 1.05-1.20). On real data the slope by the model's own sd tercile is 0.5-0.6 in the
calm third (0.48-0.59) and -0.14 .. 0.06 in the volatile third for the relative arms: there the volatile rows' mean is noise.

## The samples it failed on
The lean's rows: on E5 / E4 every row of a timestamp whose market fell is a wrong call for A0, because A0 puts the TRAIN
drift (+0.07-0.10 sd) under every coin; the coin-specific spread around it is smaller, so 77-100 % of rows say up. On
real data GA0 swings between 9 % and 75 % up from one epoch to the next (seed 1: 0.09 -> 0.75): the level follows the
market of the last batches, not a row. No single-row table is given: the failure is a constant shift of all rows.

## Bias
Two separate causes, both measured. (1) At the start: the mean head's random last layer gives every row the same
offset, so the seed picks the side before any step (up at init 0.95 / 0.00 / 1.00 on E5, 0.96 / 0.00 / 1.00 on E4,
0.18 / 0.00 on real data). `heads.mean_init zero` removes it exactly, but alone it changes nothing after epoch 1 (Z
leans 0.78-0.88 on TEST) and it makes the shrinkage worse (slope 1.42-1.74). (2) During training: the absolute close
label carries the market move, which no row can predict, and its training mean; the head learns that level. The
relative target (the label minus its timestamp median, `split.target_mode relative`, already in the code) has no level
to learn, so the lean goes without any term pushing it: E4 TEST 0.47-0.54 against 0.50, real TEST 0.45-0.55 against
0.48, real per-epoch range 0.36-0.62 instead of 0.09-0.75. The absolute direction of a coin is then relative mean plus
a market forecast, which this model does not make (the market is unpredictable on E4 / E5; on real data no model here
has shown a market forecast).

## Selective use
Not read: this round measures the lean and the scale of the mean, not a book. The battery and the day P&L were off
(`evaluation.battery.enabled false`); a book is the walk-forward's job (next hypotheses).

## Why it failed
Two named causes, each with its fix; one part of the request is not a failure of this model on real data.
- The lean at the start is the init offset; the lean after training is the market level of the absolute label. Both
  go with a neutral start (optional) and the relative label, with no penalty.
- The collapse on E4 is the unit of the mean head: a volatile row's move is larger, but the head's one linear unit is
  fitted mostly to the calm rows. `heads.mean_scale own_sd` (mu = layer x the row's own detached predictive sd) puts
  the move per unit of risk in the layer and brings the slope to 0.99-1.07 with the IC kept. It forces no spread: the
  layer is free, the sd is the model's own and is not moved by the mean's loss (test).
- On real data the mean is NOT collapsed: the slope of the realised label on mu is 0.04-0.26 in every arm, so mu is
  already 4-25 times more spread than its information supports (IC 0.05). A term that widened the outputs would add
  noise. The real-data problem of the mean is over-dispersion (noise), not shrinkage; `own_sd` is neutral there.

## Next hypotheses
- H1 (walk-forward): relative + own_sd (GRS) against GA0 on the 7 expanding folds x 3 seeds keeps the IC within the seed
  spread and keeps |up - realised| <= 0.10 on TEST in every fold. Refuted if the pooled IC falls by more than the seed
  spread or one fold leans beyond 0.10. Cost: one GPU walk-forward of two arms.
- H2 (over-dispersion on real data): mu's noise is the variance of one seed's weights; the mean of 3 seeds (or the
  EMA weights, `train.ema_decay`) raises the calibration slope toward 1 and the IC. Refuted if the 3-seed mean's slope
  stays < 0.3. Cheapest test: the saved tables of H1, no training.
- H3: zero init matters only for short or low-lr runs (the GRU rounds at lr 5e-5 that ended at epoch 30). Refuted if a
  5e-5 run of GA0 leaves the init side within 2 epochs on both seeds. Cost: one short GPU run.

## Not verified
One real split (not the walk-forward), two real seeds, 8 epochs, last-epoch weights (not the selected epoch); no book
or day P&L; the transformer trunk and the big lr 5e-5 recipe only started on E5 (stopped for CPU time); E5's regime
reading not repeated with the new arms; `own_sd` with `ordered_means` and the Bayesian mean layer is refused, not built.
