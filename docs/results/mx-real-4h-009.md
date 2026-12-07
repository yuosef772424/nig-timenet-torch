# Round 11: no book choice beats the base book; W2's profit sits only in the top 5 % of the decision margin

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, "Round 11" (written before the reader ran).
Status: FINAL. Run 2026-12-07 on W2's four seeds (0 / 1 `modular-rolling-w2-001`, 2 / 3 `modular-rolling-w2b-001`); no
training.

Runs:
- `readers/books_r11.py`, output `MyDrive/crypto/nig_timenet_runs/logs_round11/books_r11.txt`.
- The base book reproduces round 9's avg4 exactly (+0.775 %), so the books are read on the same rows as before.

## Pre-registered rules
avg4 pooled day P&L, mean [90 % CI], folds above 0, and the per-seed pooled mean with its spread:

| book | avg4 | folds > 0 | seeds 0 / 1 / 2 / 3 | sd | top-risk | random |
|---|---|---|---|---|---|---|
| base (margin, 5 %) | +0.78 % [+0.004, +1.54] | 5/7 | +1.19 +0.99 +0.67 +0.25 | 0.41 | +0.29 | -0.63 |
| mu5 | -0.25 % [-0.97, +0.51] | 2/7 | -0.03 -0.34 -0.07 -0.54 | 0.24 | +0.29 | -0.49 |
| m10 | +0.32 % [-0.18, +0.79] | 5/7 | +0.60 +0.40 +0.35 -0.08 | 0.28 | +0.11 | -0.36 |
| m20 | +0.02 % [-0.31, +0.34] | 2/7 | +0.11 +0.06 +0.01 -0.11 | 0.09 | -0.07 | -0.36 |
| mu10 | -0.24 % [-0.71, +0.24] | 2/7 | -0.06 -0.30 -0.20 -0.40 | 0.15 | +0.11 | -0.42 |

- **No book replaces the base book.**
  - mu5 and mu10 lose on every seed.
  - m10 / m20 fail the CI and fall below the base's pooled mean.
  - Their smaller seed spread comes with a smaller mean (m10: sd 0.28 on a mean of 0.32, against the base's 0.41 on
    0.78).
- mu10 is not judged (mu5 and m10 both failed).

## What the model learned
- **The close mean `mu` ranks the cross-section and still loses as a book.**
  - Its rank IC against the relative 5-bar move is above 0 on all 28 fold-seeds (+0.001 .. +0.06).
  - Its extreme 5 % or 10 % loses after cost on every seed.
  - It learned an average ordering whose tails are wrong. They may be the most volatile coins, whose moves go against
    a mean prediction; not checked.
- **The decision margin is the opposite.**
  - Its IC over the cross-section is about 0 (-0.04 .. +0.02).
  - Its top 5 % earns, its top 10 % earns half as much, and its top 20 % nothing.
  - The payoff objective taught the decision head to find a few extreme cases, not to rank.

## Where it is right and where it fails
- In the base book, as in round 9: folds 5-6 carry it, and folds 2 and 4 lose on average.
- Per fold and seed lines are in `books_r11.txt`.

## The samples it failed on
- mu's extremes. On fold 4 (2025-01 .. 2025-06), mu10 loses on all four seeds (-0.35 .. -1.21 % a day). The margin's
  IC is the lowest there (-0.03 .. -0.04).

## Bias
- mu's books are short-leaning (long share 0.43-0.49). The margin's books are long-biased (60-100 %).
- This is part of why they differ: the margin book's edge is on its long side, as in every round.

## Selective use
- no5 stays below 0 for every book (-0.14 .. -0.28 %). Concentration in a few coins is not a property of the 5 % cut;
  it is in what the model scores.

## Why it failed
One named cause: **the edge is the top tail of the decision margin and nothing below it.**
- Widening the cut dilutes it: +0.78, +0.32, +0.02 for 5, 10, 20 %.
- The other head's tails carry no edge.
- So the seed spread (round 9's cause) cannot be fixed by the book. It has to be fixed in the scores: more seeds
  averaged at training time, a wider universe (round 10), or a training target that makes the tail stable.

## Next hypotheses
- Round 10 (W2w, running) is now the main test: more coins means more candidates for the same top tail.
- With the fast path (speed plan), train more seeds per arm. A study of 8 seeds costs what 2 cost today, and an
  8-seed average is the cheapest way to make a tail-only edge stable or show it is not real.
