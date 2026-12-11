# Round GRU0: on fold 0 the GRU trunk is not more stable across seeds than the transformer (E5 day sd 1.61 x e8's, rank IC sd 0.84 x); its 8-seed ensemble is not worse (SR / day 0.093 against 0.079, both CIs straddle 0)

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, "Round GRU0" (2026-12-11, before the arm
trained) and its amendment (15:50, owner: the 2-seed x 7-fold arm GRU7, read in its own note).
Status: FINAL for fold 0 (a screen; GRU7 answers the fold-to-fold question).

Runs:
- GRU0 (`docs/jobs/modular-rolling-y365gru0-001.json`): the e8 recipe with `trunk.kind` gru (4 layers, d_model 128),
  fold 0, seeds 0-7, each solo with its own batch order, one process on a T4 (`readers/run_roundgru0.sh` from 90cf4fa),
  15:42-16:40 UTC, about 7 minutes a seed (a GRU epoch is under a minute).
- Reference: e8's fold 0 (Round SE, transformer, seeds 0-7 from the four Y365 jobs).
- Reader: `readers/gru0.py` (`logs_roundgru0/gru0.txt`). E5 = the maker split book (top 2.5 % long, bottom 2.5 %
  short of the decision margin, relative 5-bar move, model sizing, cost RT); "day" is the book's day sum in its own
  units (not the per-capital % of Round SE).

## Pre-registered rules
| | rule | e8 (transformer) | GRU0 | holds |
|---|---|---|---|---|
| more stable | seed sd <= 0.7 x e8's, rank IC | 0.00958 | 0.00806 (0.84 x) | no |
| | seed sd <= 0.7 x e8's, E5 day mean | 0.00390 | 0.00630 (1.61 x) | no |
| not worse | ensemble SR / day >= e8's - 0.010 | 0.0788 | 0.0933 | yes |

Per seed (E5 day mean): e8 0.0071-0.0174; GRU 0.0025-0.0226. Ensemble E5 day: e8 0.0105 (CI90 -0.0062, 0.0269), GRU
0.0137 (CI90 -0.0045, 0.0323).

Verdict by the rule: not more stable, not worse. The rule's "neither" branch applies to the stability question: on
this fold the seed spread is not the trunk's. The full 8-seed x 7-fold GRU arm is NOT started from this screen; GRU7
(2 seeds x 7 folds against Y365's same seeds) is already running and decides it.

## What the model learned
Both trunks earn in the margin's tails and not in its full ranking: the rank IC of the margin against the centred
5-bar move is about 0 for e8 (mean -0.002) and negative for GRU (mean -0.016, all 8 seeds below 0), while every seed
of both has a positive E5 day mean. The decision head is a tail selector; the middle of its ranking carries no
(transformer) or a slightly inverted (GRU) order.

## Where it is right and where it fails
One fold (test 2023-01 to 2023-06); both ensembles' CIs include 0, so neither is shown to earn on this fold alone.
Per-fold and per-regime reads wait for GRU7.

## The samples it failed on
Not read here (one fold; the per-sample read belongs to the arm that is adopted, if any).

## Bias
GRU's spread is driven by one weak seed (seed 5: 0.0025) and one strong (seed 4: 0.0226); without seed 5 its sd is
close to e8's. With 8 seeds one outlier moves the sd a lot: the 0.7 x bar is strict on purpose.

## Selective use
The ensemble is what we trade (Round SE); the GRU ensemble is at least as good on this fold, so the trunk choice is
open, not settled toward the transformer.

## Why it failed
Named cause for "not more stable": the seed spread is not a property of the attention trunk. A smaller, recurrent
function class over the same 32 bars spreads as much (more in E5), so the spread comes from what both share: the
data (the 100k-row cap, Round FULL), the noise in the payoff loss / tail selection (Round WD), or the init and order.

## Next hypotheses
1. GRU7 (running): is the transformer unstable ACROSS folds (owner's reading), and is GRU steadier there?
2. FULL / WD (running, stacked): if the spread is the data's or the noise's, one of them narrows it.
3. If GRU7 is not worse across folds, GRU is a cheaper trunk (an epoch under a minute on a T4): an 8-seed GRU ensemble
   costs about a third of the transformer's.
