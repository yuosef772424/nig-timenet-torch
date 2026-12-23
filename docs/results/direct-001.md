# Round DIRECT: the repaired model on the 23 coins. Depth 2 is right and it ranks coins on new data, but it does not pay. FAIL

Pre-registration: `docs/audit/2026-12-22-direct/PREREGISTERED.md` (parts 1 and 2 are read there). This note reads part 3: depths 0, 1, 2, 4 x seeds
0, 1, 2 x 7 folds, 84 trainings on CPU cores of the owner's Colab, commit 57bf343, reader `lab/direct/depth_read.py`.

Status: FINAL.

## Pre-registered rules
Validation rank IC, mean of the folds: depth 0 0.0308, depth 1 0.0426, **depth 2 0.0474**, depth 4 0.0470. The limit (best less one standard error) is
0.0434, so **depth 2 is chosen**. The planted signals of the wide panel gave the same answer (`PREREGISTERED_WIDE.md`, step 1).

| depth 2, 0.08 % a side | seed 0 | seed 1 | seed 2 | verdict |
|---|---|---|---|---|
| test rank IC (ridge -0.002, its shuffled 95 % point 0.012) | 0.034 | 0.033 | 0.034 | |
| gross a leg, bp | 8.1 | 6.8 | 9.3 | |
| 1. net a leg, bp, above 0 with its CI90 | -13.1 [-20.2, -5.6] | -14.8 [-21.6, -7.9] | -13.0 [-19.7, -6.0] | **fails** |
| 2. above the ridge (-8.2) | no | no | no | **fails** |
| 3. at least 5 of 7 folds above 0 | 0 | 0 | 0 | **fails** |

Information: no depth pays (net -9.4 to -18.9 bp on all twelve arms).

## What the model learned
The order of the typical coin. The test rank IC is 0.033 to 0.034 on every seed, the seeds agree (rank correlation 0.75 to 0.78), and 0.033 is left after
volatility is taken out of the score. A ridge finds nothing on the same inputs, so what is read is not linear.

## Where it is right and where it fails
By quintile of the score (three seeds together), the 5-bar move less its timestamp mean:

| quintile | 1 (short) | 2 | 3 | 4 | 5 (long) |
|---|---|---|---|---|---|
| median, bp | -28.1 | -22.9 | -16.9 | -14.3 | -7.4 |
| mean, bp | -0.5 | -4.5 | -2.0 | 1.9 | 4.5 |

The medians are in perfect order, 21 bp apart. The means are 5 bp apart, and a round trip costs 16 bp.

## The samples it failed on
The lowest quintile: most of its coins fall, and the few that jump give all of it back (mean -0.5 against a median of -28.1). Not read by coin or date.

## Bias
A tilt to calm coins: rank correlation 0.30 with low volatility.

## Selective use
Not read. The book already takes only the first and the last of 23 coins.

## Why it failed
**One named cause: the loss teaches the median and the book is paid the mean.** Three rounds now show it: LGB on the wide universe, LOWVOL there, and
this one. That a loss on the mean would fix it is not shown; the mean's spread here is below the cost whatever the loss.

## Next hypotheses
1. **SQUEEZE** (open): a model of the jump risk that only removes shorts. This table is the second independent reason for it.
2. The inputs of 23 coins at 4 h give 5 bp between the outer quintiles: by the registered rule no larger network is trained on them.
3. Round DIRECTW asks the same of about 197 coins a day (running).

## What was not verified
The quintile table was read after the result and is a diagnosis. The ridge's net is the mean of its fold means. Funding is not charged here.
