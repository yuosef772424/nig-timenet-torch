# Round 19 (Y365s8): training on every 8th timestamp gives the best E5 maker book so far, but DK20 loses its edge

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, "Round 19" (17:29 UTC) and its amendment
(17:35 UTC, stride 8 instead of 16). Both were written before any of it ran.
Status:
- FINAL for Y365s8.
- Y365ws8 (the wide half of round 19, and the deciding model of 17q) is still training.
- Round 19b (Y365s8 seeds 2 / 3) was pre-registered after this reading (18:37 UTC) and is running.

Runs:
- **Y365s8** (`modular-rolling-y365s8-001`) is Y365 with `split.train_stride` 8, `max_rows` null, epochs 40 and
  patience 6. It has seeds 0 / 1 on the 23 coins.
- It trained from 17:39 to 18:29 UTC on a T4, eager (`readers/run_round19.sh`), next to H20.
- It was read by `read_night.sh s8` into `logs_night/s8_*`.
- The train set per fold is about 1 / 8 of the rows before Y365's cap:
  - fold 0 has 11 864 windows against 94 852;
  - the later folds have 22-25 k against Y365's 100 k cap.
- Validation and test keep every row: 36-40 k and 24 k windows.

## Pre-registered rules
| line (Y365s8, two-seed ensemble) | reading | rule: block CI > 0, >= 5 / 7, Calmar >= Y365c's | verdict |
|---|---|---|---|
| E5 rel maker | +0.208 % a day [block90 +0.124, +0.307], 6/7, maxDD 36.4 %, Calmar **2.08** | Calmar >= 1.14 | **passes** |
| DK20 rel maker | +0.109 % a day [+0.002, +0.239], 6/7, maxDD 67.6 %, Calmar **0.59** | Calmar >= 1.62 | **fails** (Calmar) |

**By the pre-registered rule, stride 8 is not kept as the default sampling:** the rule asks both lines to hold.
- The code default of `split.train_stride` stays 1 (D-057). The owner's instruction for new jobs is unaffected: they
  keep using 8.
- The E5 maker result is strong enough to confirm on fresh seeds. That is round 19b, pre-registered before it ran.

Printed beside the rules, counted for nothing:

| line | Y365s8 (2 seeds) | references |
|---|---|---|
| E5 rel maker | +0.208 % a day, Calmar 2.08; V(E5) Calmar 2.60 | Y365 four seeds +0.149 %, Calmar 1.95 (V 2.06); Y365c +0.129 %, 1.14; six seeds +0.133 %, 1.60 |
| E gross per trade, 5 bars | **+0.273 %** | Y365c +0.182 % |
| E5 at taker (per trade, `ens_filters`) | +0.515 % [-0.21, +1.30], 6/7 | Y365 -0.08 %, 1/7 (`mx-real-4h-016.md`) |
| D0 rel taker (hold while the sign holds) | +0.053 % a day [block +0.004, +0.110], 6/7, Calmar 0.79 | — |
| DK20 gross per notional | +0.188 %, hold 8.6 bars, 1 620 trades | Y365c +0.329 %, 11.2 bars, 1 294 trades |
| close rank IC by timestamp, test, mean of 14 fold-seeds | +0.027 | Y365 seeds 0 / 1: +0.035 |
| close rank IC, val (best epoch) | +0.032 | Y365: +0.043 |

## What the model learned
- **A weaker ranking overall with stronger extremes.**
  - The rank IC over all coins is lower than Y365's: on val in 6 of 7 folds, on test in 5 of 7.
  - The trades E5 takes (the top and bottom of each timestamp's ranking) earn half again as much gross: +0.273 %
    against +0.182 %.
  - So the stride model ranks the middle of the cross-section worse and the tails better.
- **Its margin is less persistent.** The exits that hold while the margin stays strong (D20, DK20) hold 8-9 bars
  against Y365c's 11.
  - DK20's gross per notional falls from +0.329 % to +0.188 %.
  - The trades the margin keeps for longer no longer earn more than the plain 5-bar trade.

## Where it is right and where it fails
- **E5 at maker is positive in 6 of 7 folds.** Per trade: +1.82 +1.42 +1.97 +4.13 **-0.98** +2.58 +2.14 %.
- **Fold 4 is the losing fold.** It is also Y365's weakest fold (test rank IC +0.009).
- **The best epoch is spread from 1 to 33** (median 10 of 40), so the 40 epochs do not bind. Fold 2 seed 1 and fold 6
  seed 0 stop at epoch 1.

## The samples it failed on
- Fold 4, on every line.
- The long-held trades: DK20 and D20 have drawdowns of 59-68 %, against 36 % for E5.

## Bias
- No new bias read. The split book hedges each side, as on Y365.
- The per-side reading (`books_side.py`) was not run on Y365s8. It is printed for round 19b.

## Selective use
- K10 earns less than E5 at both costs:
  - at maker per trade it is +0.662 % [+0.26, +1.06], 5/7, against E5's +1.870 %;
  - at taker per day it is +0.082 % [block -0.017, +0.201], Calmar 0.45.
- DK20 adds nothing on this model: the selection rule found on Y365 does not carry over to a model trained on strided
  rows.
- E5, the unselected book, is the line that improves.

## Why it failed
This reading is of DK20 only; E5 passed.
- **One named cause: a model trained on 1 / 8 of the timestamps has a noisier margin from one bar to the next.**
  - The hold-in-band exit fires sooner (8.6 against 11.2 bars).
  - The persistence that made DK20 pay on Y365 is gone.
  - The evidence:
    - the shorter holds;
    - the lower gross per notional;
    - D20, the other in-band exit, also holds only 8.2 bars.
  - Y365c's D20 hold was not read here.
- **Not the cause: too few gradient steps.**
  - The best epoch is the last in no fold-seed.
  - The pre-registered naming "less information" (an early best epoch and a lower val IC) fits the ranking.
  - Yet the E5 book gains, so the information lost is in the middle of the ranking, not the tails.
- Not separated here: the stride itself, against the longer training (40 epochs, patience 6) that came with it.
  Y365 ran with 8 epochs and patience 3 on 100 k rows. A stride-1 arm at 40 / 6 would separate them; it is not
  proposed while round 19b is open.

## Next hypotheses
1. **Round 19b (running): does the E5 maker gain hold on seeds 2 / 3, and on four seeds?** If it does, the E5 maker
   book is trained on strided rows.
2. **Y365ws8 (running)** decides 17q (DK20 maker) and the wide half of round 19. After this reading, expect DK20 to
   be weak there too, since it is also strided. That expectation does not change the rule.
3. If round 19b holds: a shorter margin smoothing (the mean margin over the last 2-3 bars) as DK20's band input.
   That would return the persistence without retraining. It is a reader change, judged on Y365s8 + Y365s8b.

## Addendum: round 19b (2026-12-08 20:17 UTC): the stride-8 gain does not hold on fresh seeds
Pre-registration: "Round 19b" (18:37 UTC, before Y365s8b ran).
- Y365s8b trained from 18:37 to 20:13 UTC. It was interrupted by the runtime loss at about 19:00 and resumed by
  `run_round19c.sh` at the saved commit.
- Read as `s8b` (seeds 2 / 3) and `s8x4` (seeds 0-3).

| line | reading | rule | verdict |
|---|---|---|---|
| Y365s8b E5 maker | +0.105 % a day [block90 +0.023, +0.210], 6/7, maxDD 61.2 %, Calmar **0.63** | CI > 0, >= 5 / 7, Calmar >= 1.14 | **fails** (Calmar) |
| s8x4 E5 maker (four seeds) | +0.166 % a day [+0.079, +0.266], 6/7, maxDD 53.0 %, Calmar **1.14** | Calmar >= 1.95 (Y365's four seeds) | **fails** |

**Stride 8 is not the training sampling of the E5 maker book.** Y365's four seeds stay the reference:
- they have a lower day mean (+0.149 % against +0.166 %);
- but about half the drawdown (28 % against 53 %).

Seeds 0 / 1's Calmar of 2.08 was the luck of two seeds. The same thing happened in 17h, when DK20 was found on four
seeds and failed on two fresh ones.

Printed, counted for nothing:
- s8x4 E's gross per trade is +0.226 % (s8b alone +0.158 %);
- s8x4 E5 at taker per trade is +0.111 % [-0.63, +0.85], 4/7;
- DK20 rel maker on s8x4 is +0.159 % a day, Calmar 0.81.

**Reading:**
- The stride model's day mean is a little higher, but its drawdown doubles.
- Fewer train rows give seeds that disagree more (Calmar 2.08 against 0.63).
- The ensemble of four does not recover the drawdown.
- The owner's instruction that new trainings use stride 8 stands. Every result read on stride-8 models is to be
  compared with these four seeds, not with Y365.
