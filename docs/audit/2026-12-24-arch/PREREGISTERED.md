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
