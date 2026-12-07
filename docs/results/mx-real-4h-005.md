# Round 6 (interim, 3 of 7 folds): M2's fixed selective decision book is positive in every fold read so far, on both seeds, and above the random and top-risk placebos; not yet judged (the accept rule needs 7 folds)

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, round 6, written before W1 / W2 ran.
Status: INTERIM. Folds 0-2 of both arms finished on 2026-12-06. Resumes on new Colab runtimes stopped twice:
- the tunnel went down at about 00:10 UTC;
- on 2026-12-07 at about 12:30 UTC both resumed jobs exited 1. The cause was a bug, not the runtime: a resumed EMA kept
  the checkpoint's CPU copy beside the CUDA model, so the first update after the resume failed (fixed in a29db80, with
  a test).
- Folds 3-6 then ran at code sha 9e69f1c with that one fix in the working tree (`readers/resume_round6.sh`). The fix
  changes only where the EMA copy lives after a resume, and switches.py differs from 9e69f1c by the fix alone.
Folds 3-6 are still to run, and the accept rule is applied only to all 7.

Runs:
- Commit 9e69f1c, Colab T4, artifact `preprocessing_output_1` + path labels K = 5.
- Jobs `docs/jobs/modular-rolling-w{1,2}-001.json`; outputs `MyDrive/crypto/nig_timenet_runs/modular-rolling-w{1,2}-001/out`.
- Reader: `docs/audit/2026-12-06-mx-real-4h/readers/read_r6.py`.

The three TEST windows are 2023-01-12 .. 2024-07: all in a rising market (mean 5-bar move +0.15, +0.33, +0.09 %).

## Pre-registered rules (the book: top 5 % per timestamp by |p_long - p_short|, risk-sized, 5-bar, maker 0.0004 x w)

Relative book, net per trade, by fold (0 / 1 / 2):

| | W1 seed 0 | W1 seed 1 | W2 seed 0 | W2 seed 1 |
|---|---|---|---|---|
| relative book | +0.150 / +0.096 / +0.145 % | +0.119 / +0.020 / +0.127 % | +0.091 / +0.079 / +0.072 % | +0.055 / +0.061 / -0.024 % |
| folds above 0 | 3 / 3 | 3 / 3 | 3 / 3 | 2 / 3 |

Pooled per-day P&L (the sum of the day's positions), mean [90 % bootstrap over days], 522 days:

| | W1 seed 0 | W1 seed 1 | W2 seed 0 | W2 seed 1 |
|---|---|---|---|---|
| relative book | **+1.56 % [+0.47, +2.69]** | +1.06 % [-0.14, +2.25] | +0.96 % [-0.07, +2.04] | +0.37 % [-0.53, +1.35] |
| top-risk long placebo (relative) | +1.08 % | +0.77 % | +1.08 % | +0.77 % |
| random, same size and long share (relative) | -0.56 % | -0.96 % | -0.17 % | -1.11 % |
| absolute book (unhedged) | +0.84 % | +0.37 % | **+3.15 % [+1.36, +5.06]** | **+2.95 % [+1.09, +4.99]** |

- **W1 so far:** above 0 in every fold on both seeds, above both placebos on both seeds. The 90 % interval is above 0 on
  seed 0 only. Nothing is decided until folds 3-6 (later periods, which should include falling ones).
- **W1 against W2 (does market-neutral training matter?):** so far yes for the relative book: W1 > W2 on both seeds
  (+1.56 / +1.06 against +0.96 / +0.37 % a day).
- **W2's absolute book** is the largest number, but it is 56-71 % long in a market that rose in all three windows. The
  placebo it must beat is a random absolute book with the same long share (market beta). That placebo is now in the
  reader (`randA`) and has not been read yet. Until it is, W2's absolute number is not evidence of skill.

## What the model learned
- The top-risk placebo has the same value in W1 and W2. The trunk and the difficulty head are the same in both arms
  (the trunk learns only from difficulty, same seed, same best epochs): the branch isolation holds across arms, and
  the decision loss does not change what the trunk learns.
- **A linear surrogate of the margin** is not the model (a description, not pre-registered).
  - The surrogate is fitted on the fold's own rows from inputs known at t: within-timestamp ranks of ret_1d, the
    last 4 h return, sigma, s and ret_1d x sigma.
  - It explains 34-43 % of W1's margin (R2) and 10-18 % of W2's.
  - Its book shares only 25-34 % of trades with W1's book, and makes less: +0.08 / +0.57 % a day against W1's
    +1.56 / +1.06 %.
  - So W1's edge, if it holds, is not the simple momentum x risk rule that round 5 suggested.

## Where it is right and where it fails
- Right: every fold read, on both seeds, for W1's relative book; spread over days (51-52 % winning days).
- Fails: fold 1 on seed 1 is about 0 (+0.020 %).
- Its hit rate is 49-50 %: the edge is a win / loss ratio a little above 1, not a high hit rate (owner guidance: that is
  fine if it holds after cost and across seeds).

## The samples it failed on
Not read yet (after folds 3-6).

## Bias
W1's book is 50-62 % long: about balanced. W2's is 56-71 % long.

## Selective use
- The book without its fold's 5 most traded coins (`no5`) falls to +0.60 / -0.03 % a day (W1 seed 0 / 1).
- Like round 5, a large part of the edge sits in a few coins per fold. Which coins, and whether they change between
  folds, is the next reading.

## Why it failed
Not judged yet (interim).

## Next hypotheses
- Finish folds 3-6, then apply the accept rule as written, and read W2's absolute book against `randA`.
- H23 (round 7, pre-registered, ready: `docs/jobs/modular-rolling-j{1,2}-001.json`): does a trunk that also learns from
  the ranking (J1) or from the payoff (J2) give the decision head a better h?
- From the owner's 1 h -> 4 h model report (2026-12-07; 516 coins, TEST Aug-Nov 2026, taker cost):
  - its rank IC (0.035-0.05) is ours;
  - its edge sat in the rare long calls (top 5 % |mu| long: +0.29 % a trade after 0.16 % cost) and in the volatile rows
    (a low-sigma filter and 1 / sigma sizing both made it worse);
  - with about 25 coins selected per bar out of 500, a book does not hang on 5 coins.
  - Three checks follow, added to `read_r6.py` as descriptions:
    - a maker book that fills only when the next bar trades through the limit (adverse selection: are the winners the
      ones that run away unfilled?);
    - a unit-size book (does our 1 / s sizing cut the edge?);
    - the side split.
  - One proposal (a data rebuild, not started): a wider universe than our about 23 coins a timestamp, against the
    concentration seen in rounds 5-6.
- Coin concentration: if W1 holds, a book capped at k trades per coin per week, to see whether the edge survives
  diversification.
