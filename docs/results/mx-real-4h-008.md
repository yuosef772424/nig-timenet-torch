# Round 8: H24 (close heads on the 20 h label) is not better than W2, because it barely changes the book's margin; H25s (16 bars) is worse than W2 and fails, so the 96-bar window is next

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, "Round 8 and the owner's delegated decisions"
and "Round 8 as run" (written before H24 / H25s ran).
Status: FINAL. H24 and H25s: 7 folds x seeds 0 / 1; finished 2026-12-07.

Runs:
- Colab T4, the owner's account, artifact `preprocessing_output_1` (fingerprint `b1b981d1...`) + path labels K = 5.
- Jobs `docs/jobs/modular-rolling-h24-001.json` (W2 + `target_options.close.path_bar` 5) and
  `modular-rolling-h25s-001.json` (W2 on the last 16 of the 32 bars, `readers/crop_window.py`).
- Outputs `MyDrive/crypto/nig_timenet_runs/modular-rolling-{h24,h25s}-001/out`; readings
  `logs_round8/{read_r6,streak_r6,conc_r6}_{h24,h25s}.txt`.
- The margin / close-head comparison below was computed once on the test tables. It is an inline script against
  `readers/read_r5.load` and is not kept.

## Pre-registered rules
Pooled day P&L of the relative book (round 6's book), mean [90 % bootstrap over days], folds above 0:

| | seed 0 | seed 1 |
|---|---|---|
| W2 (round 6) | +1.19 % [+0.30, +2.05], 6/7 | +0.99 % [+0.16, +1.81], 6/7 |
| H24 | +1.19 % [+0.28, +2.03], 6/7 | +0.99 % [+0.15, +1.83], 5/7 |
| H25s | +0.21 % [-0.58, +0.95], 5/7 | +0.72 % [-0.09, +1.54], 5/7 |

- **H24 is not better than W2.** It holds round 6's rule on both seeds (above its placebos: risk +0.21 / +0.29 %, random
  -0.40 / -0.91 %), but its pooled book is equal to W2's, not above it on both seeds. The base stays W2.
- **H25s: the older bars carry signal.** W2 is above H25s on both seeds, and H25s fails the rule (both intervals reach
  below 0). As pre-registered, the 96-bar artifact is built next.
  - Caveat 1: W2's own pass on seeds 0 / 1 was partly seed luck (round 9: +0.78 % [+0.004] on four seeds).
  - Caveat 2: H25s's test spans 1232 days against W2's 1218.
  - So "W2 > H25s" rests on two seeds. The 96-bar arm is judged on four.

## What the model learned
- **H24 changed the close heads, not the decision.**
  - H24's decision margin correlates +0.999 with W2's on the same rows (fold 0 seed 0; +0.997 on fold 5 seed 1).
  - Its largest logit difference is 0.28-0.57.
  - The book trades on the margin, so the book cannot differ. The arm tested the close heads, which the book does not
    read.
- **The close head on the 20 h label ranks the 20 h relative move a little better on seed 0 only.**
  - The measure is the rank IC of `mu` against the relative 5-bar move, mean of 7 folds (reported, not judged).
  - W2: +0.039 / +0.038. H24: +0.047 / +0.035 (seeds 0 / 1).
- **A finding outside the arms:**
  - The margin's rank IC against the relative 5-bar move over the whole cross-section is about 0 on every arm-seed
    (-0.003 .. -0.006).
  - The close mean `mu` has +0.035 .. +0.047, and is above 0 in all 7 folds on 3 of the 4 arm-seeds (W2 seed 1 fold 3:
    +0.001).
  - The book earns from the margin's tails only. The head that ranks the whole cross-section is not traded.

## Where it is right and where it fails
- H24 per fold (relative, % a trade): the same pattern as W2.
  - Fold 4 (2025-01 .. 2025-06, falling market, 83-100 % long) loses on both seeds.
  - Folds 5-6 carry the result.
- H25s fails mostly in folds 2 and 4 (-0.12 / -0.25 and -0.14 / -0.24 % a trade). The folds W2 wins, it wins less.

## The samples it failed on
- Fold 4 again, as on every arm since round 6. It is long-biased in a falling market.
- H25s's short side loses (-0.57 / -0.16 % a day). Without the older bars, the model's shorts are worse than W2's.

## Bias
- Long share by fold: H24 0.60-1.00 (fold 4 seed 0 is 100 % long); H25s 0.57-0.86.
- The edge is on the long side. H24 short is +0.57 / -0.04 % a day.

## Selective use
- **no5** (without the fold's 5 most traded coins) is below 0 on both arms: H24 -0.30 / -0.17, H25s -0.91 / -0.57. The
  concentration found in round 6 holds.
- **streak >= 1** is above new entries on both arms and seeds (H24 +1.03 / +1.01 % a day against +0.17 / -0.01; H25s
  +0.30 / +0.56 against -0.09 / +0.17). This is the same direction as rounds 6-9, still not a rule.

## Why it failed
- **H24:** the change did not reach what the book trades. The decision head is trained on its own objective, and the
  20 h close label only moved the close heads (margin correlation +0.999).
- **H25s:** a shorter window loses information the model uses. This is not a fault; it is the answer the arm was built
  for.

## Next hypotheses
- **The 96-bar artifact** (pre-registered consequence of H25s). The 18 features are rebuilt from raw candles (the
  current artifact was converted from the TF project's data). W2 on it is the only change, read on four seeds.
- **A book on `mu`** (top / bottom 5 % by the close mean, the same sizes and hold). It is a book choice with no
  training. The margin ranks nothing over the cross-section while `mu` does on 7 of 7 folds. Pre-register before
  reading it.
- If the 20 h label should reach the book, the decision head's own target must change, not the close heads'. That is a
  different arm.
