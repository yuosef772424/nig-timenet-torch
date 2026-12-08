# Round 15: no short model needed; a separate cut for each side (split) beats the base book and is far more stable

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, "Round 15" (written before any side book was
computed). Owner question 2026-12-07: would separate long and short models be better?
Status: FINAL. Run 2026-12-07 19:05-19:10 UTC on W2's four seeds (0 / 1 `modular-rolling-w2-001`, 2 / 3
`modular-rolling-w2b-001`) and on round 13's old / new groups; no training.

Runs:
- `readers/books_side.py`, output `MyDrive/crypto/nig_timenet_runs/logs_round15/books_side_{w2,old,new}.txt`.
- The base book reproduces rounds 9 / 11 exactly (+0.775 %), so the books are read on the same rows.

## Pre-registered rules
avg4 pooled day P&L, mean [90 % CI], folds above 0, per-fold avg4, seed spread:

| book | avg4 | folds > 0 | per fold 0..6 | seeds 0 / 1 / 2 / 3 | sd | random |
|---|---|---|---|---|---|---|
| base (top 5 % \|margin\|) | +0.78 % [+0.004, +1.54] | 5/7 | +0.49 +0.67 -0.35 +0.93 -0.54 +2.45 +1.78 | +1.19 +0.99 +0.67 +0.25 | 0.41 | -0.47 |
| long5 | +0.93 % [+0.08, +1.77] | 5/7 | -0.07 +0.15 +0.93 +1.68 -0.12 +2.05 +1.91 | +0.96 +1.22 +1.02 +0.57 | 0.27 | -0.67 |
| short5 | -0.05 % [-0.59, +0.46] | 3/7 | +0.83 +0.32 +1.41 -0.74 -1.80 -0.27 -0.35 | -0.11 +0.02 -0.15 +0.03 | 0.09 | -0.46 |
| **split** (2.5 % long + 2.5 % short) | **+0.95 % [+0.26, +1.67]** | **6/7** | +1.25 +1.41 +1.42 +1.76 -1.32 +0.70 +1.41 | +1.02 +0.82 +0.97 +0.98 | **0.09** | -0.62 |

- **The short side has no edge of its own:** short5 fails (3 / 7 folds, CI across 0). So no short model or head is
  worth an arm.
- **long5 passes** (5 / 7, CI > 0, above random, above base).
- **split passes** with the best numbers of any book so far:
  - 6 / 7 folds;
  - the highest CI lower bound (+0.26, against base's +0.004);
  - a seed spread of 0.09 against base's 0.41. Round 9's cause (the seed spread) shrinks by a factor of 4-5.
- Both pass the rule. split is taken as the new base book: its mean is higher, its CI is narrower, it has one more
  winning fold and a smaller seed spread. The pre-registration did not name a tie-break; this choice is written here.
- **Control (round 13's old group, wide build):** the same order. split +0.93 % [+0.22, +1.64], 6 / 7 folds, sd 0.17;
  long5 +0.84 %; short5 -0.09 %; base +0.67 %.
- **Unseen coins (round 13's new group):** every book loses. split loses least (-1.26 %), long5 most (-2.62 %).
  Round 13's conclusion does not change.

## What the model learned
- **The edge is in the most extreme tail of each side, not in |margin|.**
  - split's top 2.5 % long earns more than long5's full 5 % in folds 0 / 1 (split +1.25 / +1.41, long5 -0.07 / +0.15).
    The same holds for the short tail. This is round 11's "only the top tail" finding, side by side.
- **The two sides earn in different periods.**
  - The short tail earns in folds 0-2 (2023 .. mid-2024), when the long side is flat.
  - The long side earns in folds 2-6.
  - The base book's |margin| cut is long-biased (long share 0.6-1.0), so it lost the short tail's periods. split keeps
    both sides, so each seed's book is hedged across regimes. That is why the seed spread falls.

## Where it is right and where it fails
- split loses only fold 4 (2025-01 .. 2025-06): -1.32 %. Both sides lose there (short5 -1.80, long5 -0.12). It is the
  fold where every book in rounds 6-15 lost.

## The samples it failed on
- Fold 4's rows on both sides (above). The short tail fails in folds 3-6 (2024-07 .. 2026), when it is taken alone.

## Bias
- split is balanced by construction (half the positions long and half short, when both tails exist; 1.6-1.9 positions
  a timestamp, base 2.0).

## Selective use
- Not read here (no5 and the streak split were not computed for the side books).

## Why it failed
Why the short side failed alone and base was weaker than split. One named cause: **the |margin| cut mixes the two sides on one scale; the margin is long-biased, so the cut keeps
mostly longs and loses the short tail, which earns in other periods than the long one.**

## Caveats
- Four books were compared on the same test folds. The rule was fixed before, but choosing the best of four on the
  same data favours it. The confirmation is out of sample: every later arm (Y365, W2w-002) is read with both base
  (as pre-registered) and split.
- The answer to the owner's question is "separate cuts", not "separate models": one model, one margin, a cut per side.

## Next hypotheses
1. Read Y365 and W2w-002 with split beside base. If split leads on both, make it the judged book in the next
   pre-registration.
2. Train for the split book: give the decision loss a per-side target (the top tail of each side), so the model
   is trained for the book that is read. Only after (1).
