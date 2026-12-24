# Round ARCH (2026-12-24, before any number of its trainings): an architecture of ours that beats MASTER's

Owner's task: find why MASTER is better than our model and improve OUR architecture until it is better, on this session's CPU, with small runs that grow only when they show a gain.
Known at the start: MASTER (mean of 4 seeds) +0.053 % a day, Sharpe 1.51; ours (LONGTRAIN, 6 seeds) +0.051, Sharpe 1.51 (`docs/results/moreseeds-001.md`). MASTER computed again here from its saved
scores: the same numbers to the last digit.

## What stays fixed
Inputs (MASTER's 158 features, 8 days, same scaling), rows, label, objective (`day_mse`), folds, training recipe of LONGTRAIN (24 epochs, last weights) and the XS1 book. Only the network changes.
The score of LONGTRAIN depends on one tower alone (the close mean), so only that tower is trained here (`lab/arch/arch_train.py`); arm `base` must land at LONGTRAIN's level, or the harness is wrong.

## Suspects in our network (read from the code, not from results)
1. **Too many free inputs.** 8 days x 158 features x 4 blocks = 5056 inputs into 128 units (647 thousand weights) for 35 to 240 thousand rows that overlap five-fold. The features already look back 60 days.
2. **A level it need not learn.** A quarter of the inputs is the market's mean, the same for every coin of a day, while the label has no level.
3. **Weak regularisation.** Dropout 0.1 and none on the inputs; MASTER has 0.5.
4. **No weight sharing over the days.** MASTER reads the eight days with one encoder.
5. **One net is one draw.** Our single seeds spread from +0.025 to +0.061, MASTER's from +0.046 to +0.054.

## The arms of stage 1, each `base` with one change
`last` (1: only the last day), `centre` (2), `indrop` (3: half of the inputs dropped), `token` (4), `many` (5: sixteen nets that share their matrices, TabM, on the last day; to be compared with `last`).

## Stages
- **Stage 1, small:** the eight quarters 2022Q3 to 2024Q2 (E) only, seeds 0 and 1. The quarters of 2024-26 (J) are not computed for any arm. An arm goes on when the net of its two-seed mean is above
  `base` AND its rank IC or its single-seed mean is above `base` too. Otherwise it stops, with its reason.
- **Stage 2, grow:** combinations of what went on, still on E, seed 2 added.
- **Stage 3, judge, once:** at most TWO finalists, all 16 quarters, FRESH seeds 10 to 13 (four, as MASTER). Judged on J and on the four years, paired by day with MASTER, 5-day blocks, CI95.
  - **BETTER THAN MASTER:** the paired net on the four years has its CI95 above 0 and the nine rules of `xs_ens.py` pass. **BETTER, NOT PROVEN:** net and Sharpe above MASTER's on J AND on the four years,
    nine rules pass. **LEVEL:** nine rules pass, net or Sharpe not above. **WORSE:** a rule fails.

## What this cannot show
These years have been read by many rounds and the choice of stage 1 uses E, so a win is a better candidate for a paper book, not proof that it earns. Days from 2026-07-01 on and the sealed coins stay
closed. The paired CI95 of two different nets is about +-0.035 a day, so a proven win needs a gain of two thirds of MASTER's whole profit: expected chance below 5 %.

## Amendment 1 (2026-12-24 19:00 UTC, no number of any arm read)
The owner lent a T4. Stage 1 is trained there from the start with FOUR seeds (0 to 3) in the place of two; the unfinished CPU run was stopped unread. Stage 2 keeps the same four seeds. The
stages, the spans and the rules are unchanged; the judged seeds stay 10 to 13.
The T4 is shared with the running Round ABSRANK, so seeds 0 and 1 train there and seeds 2 and 3 on this session's CPU. All arms of a seed share one device and one order of batches, so every
comparison with `base` stays inside a device.

## Amendment 2 (2026-12-24 20:35 UTC, no P&L of any arm read)
The T4 went away with 78 of the 96 score files of seeds 0 and 1 written; seeds 2 and 3 are complete. Seeds 0 and 1 are trained again from the start on this session's CPU, and the T4's files are not
used or read, so all four seeds come from one device. Nothing else changes.

## Stage 1, read once (2026-12-24 21:45 UTC; E only, mean of seeds 0 to 3, net % a day; `less_ref` = less `base`)
```
E ('2022-07-01', '2024-06-30') change from base
         net    lo    hi  sr_year  maxdd     q    ic  long  short   jump  turn  seeds  least  most  less_ref   d_lo  d_hi  corr
base   0.053 0.017 0.088    1.794  6.423 6.000 0.052 0.047  0.045  0.004 0.269  0.039  0.026 0.052     0.000  0.000 0.000 1.000
last   0.061 0.022 0.100    1.938  9.737 7.000 0.053 0.040  0.052  0.007 0.239  0.055  0.048 0.060     0.009 -0.032 0.051 0.573
centre 0.062 0.028 0.097    2.095  6.885 5.000 0.053 0.048  0.048  0.001 0.263  0.048  0.044 0.051     0.010 -0.011 0.031 0.842
indrop 0.044 0.008 0.080    1.476  8.735 6.000 0.060 0.044  0.040 -0.006 0.253  0.049  0.038 0.060    -0.008 -0.033 0.016 0.791
token  0.051 0.015 0.086    1.646  7.963 7.000 0.049 0.038  0.041 -0.005 0.219  0.036  0.016 0.052    -0.002 -0.039 0.038 0.590
many   0.075 0.033 0.116    2.299  7.954 6.000 0.055 0.033  0.060  0.004 0.212  0.074  0.070 0.081     0.022 -0.025 0.071 0.431
MASTER 0.041 0.006 0.077    1.330  6.650 7.000 0.054 0.031  0.038  0.002 0.240  0.043  0.036 0.054    -0.011 -0.058 0.038 0.328
```
`base` lands on LONGTRAIN's E level (+0.052), so the harness is right. **Go on:** `many` (+0.075, single seeds 0.074), `centre` (+0.062, 0.048), `last` (+0.061, 0.055). **Stop:** `indrop` (+0.044) and
`token` (+0.051), both under `base`. No paired change has its CI95 off 0: this is a choice of what to grow, not a finding.

## Stage 2, registered before it is trained
The three that went on, combined, on E with seeds 0 to 3: `last_centre` (last day, blocks own and z, centred score), `many_centre` (the same with 16 members), `many_days` (16 members, centred, all
eight days: does the last day alone still suffice when the members average the noise away?).
- A combination replaces its best parent only when its net is above the parent's AND its rank IC or single-seed mean is above too; otherwise the simpler parent stays.
- **Finalist 1** is the arm with the highest net on E left after that rule; the verdict of the round is its verdict. **Finalist 2** is the next highest and is reported as secondary.
- `many` holds 16 members in one training, so its single seeds are steadier by construction; it is judged with four seeds as MASTER is, and its single seeds are reported beside.

Device note (22:03 UTC, nothing of stage 2 read): the owner gave a Kaggle machine with two T4; its inputs carry the same fingerprints as the CPU's and a quarter takes half a minute there against ten.
All of stage 2 and stage 3 trains on it; what the CPU had finished of stage 2 (2024Q2) is set aside unread.

## Stage 2, read once (22:08 UTC; E only, seeds 0 to 3; `less_ref` = less `many`)
```
E ('2022-07-01', '2024-06-30') change from many
              net    lo    hi  sr_year  maxdd     q    ic  long  short   jump  turn  seeds  least  most  less_ref   d_lo  d_hi  corr
base        0.053 0.017 0.088    1.794  6.423 6.000 0.052 0.047  0.045  0.004 0.269  0.039  0.026 0.052    -0.022 -0.071 0.025 0.431
last        0.061 0.022 0.100    1.938  9.737 7.000 0.053 0.040  0.052  0.007 0.239  0.055  0.048 0.060    -0.014 -0.039 0.011 0.848
centre      0.062 0.028 0.097    2.095  6.885 5.000 0.053 0.048  0.048  0.001 0.263  0.048  0.044 0.051    -0.013 -0.059 0.032 0.508
many        0.075 0.033 0.116    2.299  7.954 6.000 0.055 0.033  0.060  0.004 0.212  0.074  0.070 0.081     0.000  0.000 0.000 1.000
last_centre 0.067 0.028 0.105    2.133  6.754 7.000 0.051 0.038  0.053  0.008 0.230  0.055  0.046 0.063    -0.008 -0.029 0.013 0.864
many_centre 0.069 0.029 0.108    2.120  7.071 5.000 0.052 0.034  0.053  0.002 0.209  0.062  0.058 0.067    -0.006 -0.019 0.007 0.959
many_days   0.058 0.019 0.095    1.745  7.825 6.000 0.055 0.035  0.048 -0.004 0.218  0.057  0.054 0.060    -0.017 -0.048 0.013 0.784
MASTER      0.041 0.006 0.077    1.330  6.650 7.000 0.054 0.031  0.038  0.002 0.240  0.043  0.036 0.054    -0.033 -0.077 0.009 0.512
```
`many_centre` (+0.069) and `many_days` (+0.058) are under their parent `many` and stop. `last_centre` (+0.067) is above both parents (its single seeds 0.055 against 0.048 and 0.055 for `last`; the rank
IC is not above) and replaces `centre`, its best parent. **Finalist 1: `many`. Finalist 2: `last_centre`.**

## Stage 3, before it is trained
As registered: both finalists, 16 quarters, seeds 10 to 13, on the Kaggle T4s, read once with `arch_read.py` and `xs_ens.py`. `base` is trained beside with the same seeds as a reference (is a gain ours or
the seeds'?); it is no finalist. The verdict is that of `many` against MASTER.
