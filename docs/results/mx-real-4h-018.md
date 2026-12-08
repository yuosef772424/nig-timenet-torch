# Round 18: training for the longer hold does not pay; DK20 at maker passes on H10 only

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`. The rounds are:
- "Round 18" (written 2026-12-07);
- the round 18 parts of "Round 17g", "Round 17o" and "Round 17q";
- "Round 17q amendment" (18:14 UTC, written after this reading and before any of Y365ws8 was read).

Status: FINAL for round 18, 17g (round 18 part) and 17o. 17q waits for Y365ws8.

Runs:
- **H10** (`modular-rolling-y365h10-001`, `payoff.bar` 10 on `y365_23_path10`) and **H20** (`-y365h20-001`,
  `payoff.bar` 20 on `y365_23_path20`). Both have seeds 0 / 1, embargo 4D, and are otherwise Y365.
- H20 finished on 2026-12-08 at 18:04 UTC (T4, `readers/run_round19.sh` phase A). It resumed from its fold checkpoints
  in a worktree at 4310e91, the commit they were saved at.
- Readers:
  - `books_side.py` writes `logs_round18/split_*.txt`;
  - `read_night.sh` writes `logs_night/h10_*` and `h20_*`.
- Y365's seeds 0 / 1 were re-read at holds 10 and 20 with the same reader, so the comparison is like for like.

## Pre-registered rules
| rule | H10 | H20 | verdict |
|---|---|---|---|
| 18: tradable at taker (avg2 split rel 0.0016, >= 5 / 7, CI > 0, above random) | -0.089 % [-0.90, +0.69] 3/7 | +0.250 % [-0.35, +0.85] 4/7 | **fails** both |
| 18: beats Y365 at its own hold, both seeds (taker split) | seeds -0.260 / +0.082 against Y365 +0.178 / +0.464 | +0.085 / +0.414 against +0.218 / +0.527 | **fails** both |
| 17g: K at the arm's hold holds round 6's rule at taker | K10 +0.304 % [-0.38, +0.98] 5/7 | K20 +0.535 % [-0.03, +1.10] 5/7 | **fails** (CI) |
| 17o: DK20 rel taker: block CI > 0, >= 5 / 7, Calmar per capital > 1.12 | +0.108 % a day [+0.008, +0.226] 7/7, Calmar 0.82 | +0.061 % [-0.057, +0.187] 5/7, Calmar 0.39 | **fails**: DK20 does not transfer |
| 17q: DK20 rel maker: block CI > 0, >= 5 / 7, Calmar above the same model's E5 maker | +0.148 % [+0.049, +0.265] 7/7, Calmar 1.25 (E5 0.85) | +0.097 % [-0.021, +0.223] 5/7, Calmar 0.67 (E5 1.35) | H10 **passes**, H20 **fails**: 1 of 2, Y365ws8 decides |

**What follows:**
- No hold-trained arm is adopted, and no taker book is a candidate. 17o is closed: DK20 failed on Y365c (17h) and does
  not transfer.
- E5 maker stays the adopted book until Y365ws8 is read for 17q.

Printed beside the rules, counted for nothing:

| line (avg2 split) | H10 | H20 | Y365 at hold 10 | Y365 at hold 20 |
|---|---|---|---|---|
| rel maker 0.0004 | +0.758 % [-0.06, +1.53] 5/7 | +0.679 % [+0.08, +1.28] 5/7 | +1.072 % [+0.40, +1.75] 7/7 | +0.749 % [+0.25, +1.26] 6/7 |
| rel taker no5 | -0.509 % [-0.88, -0.14] | -0.445 % [-0.69, -0.20] | -0.146 % [-0.51, +0.23] | +0.057 % [-0.22, +0.34] |
| abs taker (no hedge) | +0.072 % 3/7 | +0.168 % 5/7 | — | — |

## What the model learned
- **A longer label does not raise the gross of the most confident trades; it lowers it:**
  - K's gross per trade is +0.324 % for H10 at 10 bars and +0.370 % for H20 at 20 bars;
  - Y365's K, trained for 5 bars and held 10 / 20, was +0.473 % / +0.684 % (four seeds, `mx-real-4h-015.md`).
- **The ranking that lifts that gross sits on a few coins.** Without the five best coins of each fold (no5), the
  split book loses at taker on both arms (-0.51 %, -0.45 %, CI below 0). Y365 at the same holds is about 0.
- **The long side carries it**, as on Y365:
  - long5 beats split on every line;
  - short5 loses at taker (H20 -0.404 %, 3/7).

## Where it is right and where it fails
- **The arms swing more by fold than Y365.** Split rel taker per fold:

  | model | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 | fold 6 |
  |---|---|---|---|---|---|---|---|
  | H20 | +0.52 | -1.85 | +0.73 | -1.73 | +3.09 | +1.26 | -0.27 |
  | Y365 at hold 20 | +0.98 | -0.21 | +2.06 | -1.00 | -0.31 | +0.75 | +0.34 |

- **H10 has the same shape:** folds 1 and 3 lose -1.05 and -1.90, and fold 4 makes +2.57.
- **The profit is in fold 4.** Without it, both arms are negative at taker.

## The samples it failed on
- The 18 coins outside each fold's best five, at every cost read (the no5 lines above).
- The short trades.
- Folds 1 and 3:
  - In fold 3 even the maker split loses (H10 -0.95, H20 -1.23).
  - In fold 1 it loses on H20 (-1.46).

## Bias
- **Long-led**, as Y365.
- The ranking that remains sits on a few coins (no5 above).
- **The unhedged abs base line looks good, but it is market exposure:**
  - H20 abs base at taker is +1.02 % [+0.22, +1.81] 6/7;
  - the hedged split at the same cost is +0.17 %.

## Selective use
- K and DK20 select the confident trades.
- **DK20 at maker passes on H10** (Calmar 1.25 against E5's 0.85, 7 / 7).
- On H20, DK20 at maker trails E5 (Calmar 0.67 against 1.35).
- So the selection rule's value does not grow with the label's hold. Its verdict as the maker book waits for Y365ws8,
  as pre-registered.

## Why it failed
- **One named cause: a 10- or 20-bar label overlaps 10 / 20 times on 4 h bars.**
  - The arms see the same train windows with far fewer independent targets.
  - They fit the few coins whose trends ran longest.
  - Those coins carry fold 4 and fail to repeat in folds 1 and 3.
- The evidence:
  - no5 turns from about 0 (Y365) to clearly negative (H10 / H20);
  - the per-fold swing is larger than Y365's at the same hold.
- What is not the cause:
  - the hold itself: Y365, trained for 5 bars and held 10 or 20, keeps its no5 near 0 and 4 / 7 to 7 / 7 folds;
  - the cost: the arms lose to Y365 at maker too (split +0.76 / +0.68 against +1.07 / +0.75).

## Next hypotheses
1. **Keep the 5-bar label and let the exit set the hold.** DK20 and the hold-in-band exits already do this. No more
   label-hold arms unless (2) says the overlap is the cause.
2. **The overlap test is one change, and cheap:** H20 with `split.train_stride` 20, so the labels do not overlap. It
   becomes worth running only if round 19 shows that the stride does not cost Y365 its edge (Y365s8 against Y365).
3. **Y365ws8 (running) decides 17q.** If DK20 rel maker passes there, DK20 is the judged maker book. Otherwise E5
   maker stays.
