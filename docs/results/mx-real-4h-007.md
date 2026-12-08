# Round 9: W2 fails on two new seeds; on four seeds pooled it holds round 6's rule only at the edge (+0.78 % a day, 90 % CI from +0.004); unit-sized training (W3) is not better

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, "Round 9" (written before W3 / W2b ran) and
"Round 9 follow-up" (written after W2b's reading, before `readers/seeds4.py` ran).
Status: FINAL. W3: 7 folds x seeds 0 / 1; W2b: 7 folds x seeds 2 / 3; finished 2026-12-07.

Runs:
- Commit bd8b055 (no `src` change since round 6's fix), Colab T4, the owner's account. Artifact
  `preprocessing_output_1` (fingerprint `b1b981d1...`, the same as rounds 6-8) + path labels K = 5.
- Jobs `docs/jobs/modular-rolling-w3-001.json` (W2 with `risk_scaled` false) and `modular-rolling-w2b-001.json` (W2 on
  seeds 2 / 3). Outputs `MyDrive/crypto/nig_timenet_runs/modular-rolling-{w3,w2b}-001/out`.
- Readings: `logs_round9/{read_r6,streak_r6,conc_r6}_{w3,w2b}.txt` and `logs_round9/seeds4.txt`.
  - The readers looped over seeds 0 / 1 only; they now read the seeds present under each run (the first W2b reading
    found 0 folds and was run again).

## Pre-registered rules
Pooled day P&L of the relative book (round 6's book: top 5 % per timestamp by |margin|, 1 / s size, 5-bar hold, maker
0.0004 x w), mean [90 % bootstrap over days], folds above 0:

| | seed 0 | seed 1 | seed 2 | seed 3 |
|---|---|---|---|---|
| W2 (round 6) | +1.19 % [+0.30, +2.05], 6/7 | +0.99 % [+0.16, +1.81], 6/7 | | |
| W3 | +0.86 % [+0.06, +1.65], 6/7 | +0.76 % [-0.01, +1.48], 6/7 | | |
| W2b | | | +0.67 % [-0.10, +1.48], 5/7 | +0.25 % [-0.54, +1.06], 4/7 |

- **W3 is not better than W2:** below it on both seeds, and seed 1's interval reaches below 0. The unit-sized payoff in
  training does not earn its place. Its unit-size book is not better either (+1.05 / +1.25 % against W2's
  +1.32 / +1.26 %).
- **W2b fails round 6's rule on both new seeds.** As pre-registered, W2's pass on seeds 0 / 1 is written as partly
  seed luck, and the base recipe is judged again on four seeds:
  - **avg4** (the four seed books side by side, a quarter of the capital each): **+0.78 % a day [+0.004, +1.54]**, 5 / 7
    folds, above the top-risk placebo (+0.29 %) and the random book (-0.50 %). It holds the rule, by the narrowest
    margin. The base recipe stays W2, with much weaker evidence than round 6 suggested.
  - **ens4** (one book from the mean margin of the four seeds): +0.81 % [+0.000, +1.61], 5 / 7. Its lower bound is 0
    to three decimals, so it does not clearly hold, and it is no better than avg4. **Not adopted.**
- **The streak rule (round 9's secondary) does not repeat as written:**
  - streak >= 1 has a higher relative P&L per trade than new entries on 7 of the 8 arm-seeds of rounds 7-9 (J1, J2,
    W3 seed 1, W2b seeds 2 / 3), but not on W3 seed 0 (+0.067 against +0.085 % a trade);
  - its pooled day CI reaches below 0 on both W2b seeds (+0.49 % [-0.15], +0.46 % [-0.21]).
  - On ens4, streak >= 1 makes +0.76 % a day [+0.11, +1.45] against +0.05 % for new entries. The direction is
    steady; the evidence is not enough for a rule.

## What the model learned
- **The seed models agree on the margin and disagree on the book.** The four seeds' margins correlate +0.96..+0.99 in
  folds 0-4 (+0.78..+0.98 in folds 5-6), yet their books differ by up to 2 % a day in one fold (fold 2: +0.86, -0.28,
  -0.91, -1.06). The top-5 % cut picks from near-equal margins, so small differences change which coins are traded, and
  with a few coins carrying each fold, that changes the result.
- Averaging the margins (ens4) does not remove this: the averaged margin is almost the same as each seed's, so its book
  is like a fifth seed.

## Where it is right and where it fails
- Per fold, avg4 (% a day): +0.50, +0.67, -0.35, +0.93, -0.54, +2.45, +1.78.
  - Folds 2 (2024-01 .. 2024-07) and 4 (2025-01 .. 2025-06) lose on average over the seeds.
  - Folds 5-6 (from 2025-06, the market falling or flat) carry the pooled result on every seed.
- Hit rate stays about 0.48-0.50 (winning days); the edge is a win / loss ratio above 1.

## The samples it failed on
- Fold 4 again: every arm since round 6 loses there, long-biased (W3 98 / 85 % long, ens4 87 %), in a falling
  market (-0.14 % a 5-bar move).
- Fold 2 for seeds 2 / 3 (-0.91 / -1.06 % a day, against +0.86 on seed 0): the 5 most traded coins are above 0 there on
  both seeds (INJ, ICP, SOL, ETH ...), so the loss is spread over the less traded ones.
- TRX swings from -101 % to +207 % of a fold's P&L in one coin (`conc_r6`), as in round 6.

## Bias
- Long-biased as W2: W3 62-98 % long by fold (per-fold shares of W2b in `logs_round9/read_r6_w2b.txt`). Side split (W2b seeds 2 / 3): long +0.95 / +0.36 % a day, short
  -0.21 / -0.16 %. The edge is on the long side; the shorts lose on both new seeds.

## Selective use
- **no5** (without the fold's 5 most traded coins) stays below 0: W3 -0.56 / -0.56 %, W2b -0.05 / -0.41 %, ens4 -0.18 %.
  The concentration found in round 6 holds on every seed; round 10 (a wider universe) is the test.
- Unit size remains about equal to 1 / s as a book (ens4 unit +1.16 % [+0.09, +2.21]), and as training (W3) it is worse.
- The absolute (unhedged) book holds on ens4 (+1.54 % [+0.15, +2.87], 6 / 7) and W2b seed 2, not on W2b seed 3: it
  is the market's beta plus the same selection.

## Why it failed
W2b (and with it the confidence in W2) and W3.

One named cause: **the book's profit depends on which few coins pass the top-5 % cut, and that choice is decided by
margin differences smaller than what separates two seeds.** Evidence:
- seed margins correlate +0.96..+0.99 while seed books differ by up to 2 % a day within a fold;
- without the 5 most traded coins every seed's book is at or below 0;
- averaging the seeds does not help (ens4 = avg4), because the noise is not in the margin's level but in the cut.
W3 changes the training's sizing, which does not touch this.

## Next hypotheses
- **Round 10 (running): the wider universe.** With about 120 coins the top 5 % is about 5 coins a timestamp instead of
  1-2, so the book depends less on the exact cut; this is also a test of the cause above. W2w runs on seeds 0 / 1; if
  it holds, it gets seeds 2 / 3 before any decision.
- A wider cut on the same frames (top 10 / 20 % with sizes split): a book choice, no training. Pre-register before
  reading it.
- Judge every future arm on four seeds (two seeds were not enough to see W2's spread).
