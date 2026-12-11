# Plan: what comes next, in order (after reading the Manus reports)

Written 2026-12-11 by the lead, at the owner's request. Inputs:
- the Manus reports in `MyDrive/crypto/manus/` (read 2026-12-11; summarised and judged in section 1);
- the open proposals of 2026-12-10:
  - the seed ensemble (Round SE);
  - the candle encoding;
  - the rank loss on ranks;
  - XV, WTA / WTAN and XL (`docs/plans/2026-12-10-noise-experts.md`);
- the results so far (`docs/results/`).

The goal does not change: a book that pays after cost, stably across folds and seeds, that can be trusted with money.

## 1. The Manus reports: what holds, what is already done, what is wrong

The folder holds:
- an analysis of the repository and of two runs, `ce1-real-a0` / `ce1-real-c4nb`;
- research notes on generalisation, uncertainty and the router;
- toy experiments.

### Holds, and is new to the plan
1. **Selection bias across many trials.**
   - We have read dozens of arms, books, filters and holds on the same 7 folds.
   - Rounds 9, 17h and 19b each reversed on fresh seeds, which is the symptom.
   - The verdict on an adopted book needs a correction for the number of trials: the Deflated Sharpe ratio, or a
     block-bootstrap reality check over the books read.
   - It also needs a final test that nothing was tuned on. See P0-1 and P0-2.
2. **`max_rows = 100000` thins the later folds.**
   - The cap keeps evenly spaced whole timestamps.
   - 23 coins at 6 bars a day give about 50k rows a year, so the later folds (4+ years of TRAIN) are cut to
     roughly half or less. This is an estimate, to be counted from the run logs.
   - The seeds may disagree partly because each fold sees a thin sample. One config change answers it (P1-2).
3. **Regularisation is weak.**
   - AdamW with weight decay 1e-4 at lr 1e-4 shrinks the weights by about 1e-8 a step.
   - With noisy labels and a best epoch anywhere from 1 to 33, a stronger decay or SWA is a cheap arm (P2-5).
4. **VAL is used both to pick the checkpoint and to calibrate the uncertainty.**
   - This is true, but it matters only when the uncertainty sizes positions.
   - The adopted book sizes by the 1 / difficulty weight; it does not size by NIG coverage.
   - Low priority (P3-3).

### Already done in our line (the report read older material)
- **The account curve, netted and marked to market, with turnover and fees, is the judged measure since round 17i**
  (`readers/account.py`, `combo.py`). The battery's dropped `dir_true == 0` rows and the scorecard's one-sided trim
  are not used in any verdict since then.
- **7 folds, at least 2 seeds per arm, and pre-registration.** Round SE now fixes the seed count.
- **Concentration, unseen coins and taker cost** are standing readings (rounds 13 and 15, C1b, C1d).

### Not about our line, or not shown
- **`ce1-real-a0` / `c4nb` are not our adopted recipe.** They use one fold, GRU and a rank-IC loss.
  - Their router collapse (`gate_entropy` 0, the top expert changing with the seed) agrees with XE's lesson.
  - The coverage and IC numbers say nothing about the book.
- **The toy experiments test mechanisms only**, as the report says itself. They show:
  - an 8-row fixture;
  - a synthetic router;
  - a synthetic conformal run.
- **"Fix the evaluation before growing the model" is only half right.** The evaluation is mostly fixed. What it lacks
  (P0-1, P0-2) is cheap, and runs beside the model work rather than blocking it.

## 2. Priorities

**Done 2026-12-11 (read before the table):**
- P0-1 failed: DSR 0.33 at N = 100. Small arms cannot be proven; the target is SR, not the mean.
  (`docs/results/p0-1-deflated-sharpe-001.md`)
- P0-3 / P0-3b / P0-3c: the tail is the book's beta, and the causal beta hedge is adopted. DSR at N = 101 is 0.556.
  (`docs/results/p0-3-seed4-drawdown-001.md`, `docs/results/p0-3c-beta-hedge-001.md`)
- Every arm from now on is judged hedged, on SR / Calmar / DSR as well as the mean.

P0 needs no GPU and changes how every later result is judged. P1 is GPU work that fixes the reference. P2 is the model
arms, each judged at Round SE's seed count against the ensemble reference. P3 is useful work that waits.

| # | step | GPU | why this place |
|---|---|---|---|
| P0-1 | Trial registry + Deflated Sharpe of the adopted E5 maker book | no | Does E5 survive the dozens of trials it was picked from? If not, everything below is judged against a mirage. |
| P0-2 | The final test: the bars after the seal (2026-10-01 onward), fetched and frozen, read once per adopted model | no | The only data nothing was tuned on. |
| P0-3 | Seed 4's drawdown: the periods where it lost and the others did not | no | Free; names what averaging removes (Round SE). |
| P2-0 (new, 2026-12-11; lowered from P1 the same hour) | Beta-residual payoff: centre each coin's move by b_coin x market (trailing 30 days, causal) in training, judged against the hedged E5 | yes, after a per-row beta label | P0-3c: E5 is short beta (b -0.21, t -13). But the adopted recipe trains the payoff on the ABSOLUTE move (relative false): the beta comes from ranking an absolute-move margin, and the hedge removes it at book level. R1-R3 trained on centred moves and all failed the book (the mean centre teaches the cross-section's skew), and a beta-residual label keeps that mean centre. So the book-level hedge is the reference, and this arm waits. |
| P1-1 | Round SE: Y365d (seeds 6 / 7), then the 8-seed groups | yes, about 1.5 h | Fixes the seed count N for every arm below. |
| P1-2 | FULL: the same recipe with `max_rows` lifted (all rows), N seeds | yes | Config only. If the thin sample is a cause of the seed spread, it beats every model change below. |
| P2-1 | XV: experts by the coin's own volatility (fixed terciles) | yes | Config only; fixes XE's named cause. |
| P2-2 | WTA / WTAN: winner-takes-all experts, capacity band, noise expert | yes | The owner's design. The code is written while P1 trains. |
| P2-3 | Candle encoding (piecewise-linear bins of each candle's return and volume) | yes | Small input-stage code; also isolates the outliers. |
| P2-4 | Rank loss on ranks, weighted to the tails | yes | Small objective code; the training target matches the book (E5 trades the tails). |
| P2-5 | Regularisation: weight decay 1e-3 / 1e-2, or SWA over the last epochs | yes | Config mostly; the noise argument. |
| P3-1 | XL: experts by liquidity tier (trailing dollar volume, ranked per timestamp) | yes | Needs a data column; its real test is the 100-coin universe. |
| P3-2 | L128 seed 0 (to close Round W128) | yes, 1 h | Y128 already failed; the scaling question at window 128 no longer steers anything. |
| P3-3 | A calibration split apart from checkpoint selection; rolling conformal | yes | Only matters once uncertainty sizes positions. |
| track | Paper trading of E5 (+ X3) at maker fills on live data | no | The only check of fills and queue. It is engineering, not model work, and runs beside the above. |

Order inside P2:
1. **XV first.** It needs no code.
2. **WTA / WTAN, as two parallel jobs.**
3. **The candle encoding and the rank loss, as two parallel jobs.** Each changes a different end of the model
   (input / objective), so both can run at once against the same reference.
4. **Regularisation last.** It is a training setting, and if it helps, it helps every arm, so it is re-applied to the
   winner.

How a winner is used:
- An arm that passes its pre-registered rule becomes the new reference.
- The later arms are then judged against it, and are not re-run on the old one.

## 3. What each step needs before it runs
- **P0-1:** count the books read on the 7 folds from `PREREGISTERED.md` and the results notes. Deflated Sharpe
  (Bailey and Lopez de Prado 2014) on the E5 maker day series, with that count and the series' skew and kurtosis.
- **P0-2:** the raw 1 h candles from 2026-10-01 to the fetch date, for the 23 coins, fed through the feature store
  with the same settings.
  - Kept out of every TRAIN / VAL and out of every reader until a model is adopted.
  - Written down in a pre-registration before the first read.
- **P1-2:** a job `modular-rolling-y365f-001` with `max_rows` null. The step time grows with the rows, so the epochs
  are counted per fold.
- **P2-2:** the code and tests of `docs/plans/2026-12-10-noise-experts.md` section 4.5.
- **P2-3:**
  - `stem.encode: "ple"` with `encode_bins` (8-16), the bin edges fitted on TRAIN rows (quantiles);
  - each listed channel becomes a vector holding the value in its bin's slot (the owner's [0, value, 0]).
- **P2-4:**
  - `rank_ic_weight` > 0 on the decision / mean branch;
  - the labels as ranks within the timestamp;
  - a tail weight that up-weights the top and bottom quintile.
