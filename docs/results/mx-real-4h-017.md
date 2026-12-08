# Rounds 17h / 17o: the taker books do not hold on fresh seeds; maker books do, and DK20 beats E5 at maker

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, "Round 17h" and "Round 17o", both written
before Y365c was trained. Disclosure (in 17o): Y365c's fold 0 was read once as a dry run of `dynamic.py`.
Status: FINAL for 17h / 17o. Round 18 (H10 / H20) is not read here:
- H10 finished training (14 / 14 fold-seeds);
- H20 stopped at 7 / 14 when the runtime's bridge went down on 2026-12-08 at about 13:55 UTC.

Runs:
- Y365c (`modular-rolling-y365c-001`, Y365 with seeds 4 / 5), trained in two parts:
  - 2026-12-07 23:33 to 2026-12-08 01:33 UTC on the owner's CPU runtime;
  - 12:52 to 13:47 UTC on a T4 runtime (`readers/run_night2.sh`), resumed from the fold checkpoints from a checkout
    at the commit they were saved at. `src/` is identical, and compile and the device are not part of the study.
- Read by `readers/night_watch.sh` -> `read_night.sh`. Outputs in `MyDrive/crypto/nig_timenet_runs/logs_night/`:
  - `y365c_*` (Y365c, two seeds);
  - `y365x6_*` (the six seeds of Y365 + Y365b + Y365c).
- The files were read through the Drive connector after the bridge went down.

## Pre-registered rules
| rule | reading on Y365c (two seeds) | verdict |
|---|---|---|
| 17h: K at taker holds round 6's rule (>= 5 / 7, CI > 0) at 10 or 20 bars | K10 +0.171 % [-0.31, +0.66] 4/7; K20 +0.015 % [-0.35, +0.40] 4/7 | **fails** |
| 17o: DK20 rel taker: block CI > 0, >= 5 / 7, Calmar per capital > 1.12 | +0.083 % a day [block -0.007, +0.209] 5/7, Calmar 0.83 | **fails** (CI and Calmar) |
| 17h reproduction: E5 at maker, against Y365's | +1.114 % [+0.31, +1.97] 6/7 (Y365's ensemble +1.324 %, 7/7) | the recipe reproduces; round 6's rule holds |

- **K is not adopted, and DK20 is not adopted as the taker book.**
- 17o also needed a transfer to round 18's arms, which are not read yet. A failure on Y365c is enough to withdraw the
  candidate.

Printed, not counted:
- **Six seeds (Y365 + Y365c):**
  - DK20 rel taker +0.126 % [block +0.040, +0.242], 7/7, Calmar 1.69. It mixes the four seeds DK20 was found on.
  - K10 taker +0.413 % [-0.06, +0.90], 5/7.
  - E5 maker +1.152 % [+0.32, +1.99], 7/7.

## What the model learned
- **K's selection is real but smaller than it looked.** The gross-per-trade ratio K10 / E10 is:
  - 1.79 on Y365, where K was found;
  - 1.55 on Y365c;
  - 1.59 on W2.

  The ratio is about 1.55-1.6 on the models that did not find it. On Y365 the strongest base and the strongest lift
  met, and only that combination cleared the taker cost.
- **The base is about the same on fresh seeds:**
  - E's gross per trade is +0.182 % on Y365c against +0.191 % on Y365.
  - At 10 bars it is +0.221 % against +0.264 %.
  - So Y365c is not a broken run. Y365's four seeds were a favourable draw, and the filters found on them inherited
    it.
- **Holding while the view lasts (DK20) keeps its edge over the fixed hold at maker.** Per capital, marked, maker:

  | model | E5 maker Calmar (17k's combo) | DK20 rel maker Calmar | DK20 maker day [block90], folds |
  |---|---|---|---|
  | Y365 (found there) | 1.95 | 3.29 | +0.224 % [+0.128, +0.338] 7/7 |
  | W2 | 0.90 | 2.01 | +0.174 % [+0.084, +0.277] 7/7 |
  | **Y365c (fresh)** | **1.14** | **1.62** | +0.142 % [+0.053, +0.269] 7/7 |

  On all three, DK20 at maker has a higher Calmar than the adopted E5 maker book, with the same entries' model. This
  was not a pre-registered rule; it is the next pre-registration (below).

## Where it is right and where it fails
- DK20 taker on Y365c wins 5 of 7 folds. Fold 4 (2025-01 .. 06) loses, as in every book.
- K10 taker on Y365c loses folds 1, 4 and 6: +0.68 -0.65 +0.12 +1.39 -1.58 +1.34 -0.01.
- E5 maker on Y365c loses fold 4 only (-0.53 %).

## The samples it failed on
- At taker, the trades K keeps on Y365c earn +0.342 % gross at 10 bars, against a cost of 0.16 % (0.13 % netted). That
  margin is too thin to survive fold 4 and the weaker folds.

## Bias
- None new. The long side still carries the unhedged books: DK20 abs maker +0.247 % against rel +0.142 %.

## Selective use
- The selection that worked on Y365 (K, then DK20) keeps half the trades and multiplies the gross per trade by about
  1.55-1.8. At maker it improves the account on all three models. At taker it needs a base model with a larger gross
  than these models have.

## Why it failed
- **One named cause: selection on the seeds the filter was found on.**
  - Filters were read five to six times on Y365's four seeds.
  - The one that passed was fitted to their favourable draw (the strongest K lift of the three model sets).
  - On fresh seeds the lift is smaller, and the taker cost absorbs it.
- The pre-registered confirmation step did its job: the candidate was never adopted.

## Next hypotheses
1. **DK20 at maker as the judged maker book (to pre-register, then test on models that did not see it):**
   - round 18's H10 (trained, unread) and H20 (half trained);
   - Y365w when it is trained.
   - The rule: DK20 rel maker Calmar per capital above E5 maker's on the same model, block CI > 0, >= 5 / 7.
   - It is a change of the exit, and of nothing that was fitted on Y365's seeds beyond the 20 % band and the K entry
     (17m: stable at 15 / 25 %).
2. **Taker trading needs a larger base gross.** The candidates, each a training arm:
   - the longer-hold training (round 18: read H10 next);
   - a wider universe (Y365w);
   - a decision target trained for the split book.
3. **Round 18:**
   - finish H20 (7 / 14; `run_night2.sh` resumes it);
   - then `read_night.sh h10 / h20` and the pre-registered `books_side` readings (17g's round-18 part, 17o's
     transfer).
