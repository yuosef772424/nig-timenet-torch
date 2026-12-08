# Round 17: five merges from the forest, read free on Y365 — none passes; a longer hold doubles the gross per trade

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, "Round 17" (written before it ran). Source of
the ideas: `docs/audit/2026-12-07-forest/FOREST_MAP.md`, section 3.
Status: FINAL. No training.

Runs:
- `readers/forest_merges.py` on Y365's four seeds (`modular-rolling-y365-001` seeds 0 / 1, `-y365b-001` seeds 2 / 3)
  and `panel-rolling-001` (seeds 0 / 1).
- Output: `MyDrive/crypto/nig_timenet_runs/logs_round17/forest_merges.txt`, CPU runtime, 2026-12-07 22:45-22:55 UTC.
- split reproduces round 16 exactly (+1.232 %).

## Pre-registered rules
avg4 pooled day P&L, mean [90 % CI], folds above 0; gross = mean side x move per trade:

| reading | day | folds > 0 | gross / trade | rule | verdict |
|---|---|---|---|---|---|
| split (reference) | +1.23 % [+0.46, +2.03] | 7/7 | +0.179 % | | |
| A agree with the panel | +0.30 % [-0.09, +0.70] | 5/7 | +0.091 % | agree > split + 0.03 | **fails** |
| A disagree | +0.78 % [+0.30, +1.31] | 6/7 | **+0.234 %** | below split | fails (it is above) |
| B timing minus always-long | +0.05 % [-0.05, +0.15] | 4/7 | | corr > 0 on 5/7, CI > 0 | **fails** (corr > 0 on 4/7) |
| C 10 bars, taker 0.16 % | +0.27 % [-0.33, +0.91] | 4/7 | +0.242 % | rule at taker | **fails** |
| C 20 bars, taker 0.16 % | +0.33 % [-0.14, +0.81] | 4/7 | **+0.318 %** | rule at taker | **fails** (closest) |
| C 5 bars, taker (reference) | -0.20 % [-0.97, +0.61] | 1/7 | +0.179 % | | |
| D calm half | +0.43 % [-0.15, +0.99] | 4/7 | +0.113 % | gross > split + 0.03 | **fails** |
| E short5, no exit | -0.04 % | 4/7 | +0.034 % | | |
| E short5, exit at 1 R | +0.15 % [-0.71, +0.96] | 3/7 | +0.076 % | rule | **fails** |

Printed:
- C at maker: 10 bars +0.99 % (6/7), 20 bars +0.69 % (5/7). Both hold round 6's rule, below the 5-bar +1.23 % at the
  same capital.
- A: the panel scores 86 % of Y365's rows (20 of 23 coins).
  - Its rank correlation with the margin is negative in most fold-seeds (-0.31 .. +0.03, typically -0.15).
  - Its own rank IC on the 23 coins' 5-bar relative move is +0.022 .. +0.078, above 0 in all 28 fold-seeds.
  - The margin's IC over the whole cross-section is about 0 (-0.034 .. +0.024): its edge is in the tails only.
- B: the breadth-basket correlation per fold is +0.03 +0.10 +0.06 +0.13 -0.02 -0.07 -0.08: positive in 2023-2024,
  negative in 2025-2026.

## What the model learned
- **A:**
  - The margin's tails and the panel's order are two different signals: they are negatively correlated, and each
    ranks the 23 coins by itself.
  - The margin's best trades are the ones the panel ranks against (gross +0.234 % against +0.091 %).
  - The panel learned reversal: it ranks recent risers low. A margin long that the panel ranks low is a strong
    recent mover, so "disagree" marks the strongest momentum, which is where the margin earns.
  - So the panel is not a filter for split. It may be a separate book (17b).
- **C:**
  - The gross per trade grows with the hold: +0.179 % (5 bars), +0.242 % (10), +0.318 % (20).
  - At 20 bars it is about twice a taker round trip. The tail signal keeps paying beyond the 5 bars the model was
    trained for.

## Where it is right and where it fails
- **C:**
  - At taker cost, 10 and 20 bars win folds 0 / 2 / 3 and lose folds 1 and 4 (2023-07 .. 2024-01, 2025-01 .. 2025-06).
  - The 5-bar book at taker wins only fold 3.
- **B:** the margin's breadth timed the basket in 2023-2024 and timed it backwards in 2025-2026. This is the forest's
  finding again: the timing edge weakens after 2024 (n8-account).

## The samples it failed on
- **D:** the calm half of each timestamp. The split edge is in the coins the model finds difficult: the calm-only book
  keeps a third of the trades and less gross per trade.
- **E:** the short tail in folds 3-6. Exiting early helps folds 0-2 and deepens the 2025-2026 losses.

## Bias
- split is balanced.
- The panel's score is centred within the timestamp, so A carries no level bet.
- B's timing book leans neither way (it is on 44-54 % of timestamps).

## Selective use
- **A:** the trades the panel disagrees with keep 49 % of the trades and 63 % of the day P&L (+0.78 of +1.23 %), but
  not on every fold (agree beats disagree on 3 / 7). Not adopted as a filter.

## Why it failed
- One named cause per reading:
  - **A:** the panel measures the opposite tendency (reversal), so agreement selects the weaker momentum trades.
  - **B:** the timing relation reversed after 2024.
  - **C:** the gross grows but stays fold-dependent at taker cost: two of seven folds lose at every hold.
  - **D:** the edge lives in the difficult coins.
  - **E:** the short tail has no edge to protect after 2024.
- The data are not exhausted: C's gross is measured on a model trained for 5 bars.

## Next hypotheses
1. **H10 / H20 (training arm, for the next period):** Y365 trained on path labels of 10 (or 20) bars, so the decision
   head learns the hold that pays. Judged on split at taker cost by round 6's rule. The data are prepared
   (`readers/prep_y365_23.sh`, then path labels K = 10 / 20).
2. **17b, run the same evening (pre-registered "Round 17b", `readers/panel_sleeve.py`, `logs_round17/panel_sleeve.txt`):
   the panel as a second book. It fails.**
   - P, the panel's own split book on the 23 coins: -1.14 % a day [-1.89, -0.42], 2 / 7 folds; at taker -2.71 %.
   - H, half split plus half P: +0.05 % [-0.44, +0.56], 3 / 7. Its day Sharpe (0.005) is far below split's (0.074).
   - The day correlation of P and split is -0.09: the two books do move apart, but P loses.
   - Reading: the panel's rank IC (+0.02 .. +0.08) comes from the body of the cross-section; at its extremes it bets on
     reversal and the extremes keep going (momentum, the margin's tails).
   - So the 23 coins hold two tendencies at once: reversal in the body, continuation in the tails. The margin earns
     only the second. The panel's body skill is a quintile spread of about 0.06-0.09 % gross (the forest), below
     cost at full turnover. Closed for the 23-coin book.
3. **B is closed** for the margin's breadth. Timing from another source stays in the forest's list (n8: weaker in
   2026).
4. **17c, run the same evening (pre-registered "Round 17c", `readers/split_fill.py`, `logs_round17/split_fill.txt`):
   split's maker fills are not adversely selected. The maker assumption holds.**
   - 96 % of split's trades fill (the next bar trades 5 bp through the entry).
   - The filled trades alone: +1.085 % a day [+0.36, +1.84], 7 / 7 folds, gross +0.159 % a trade (split's +0.179 %).
   - The misses (4 %) earn more a trade (+0.635 % gross; +0.29 % a day, 5 / 7): the trades that run away are the best
     ones, a mild selection against the fills that costs about 0.02 % a trade.
   - So round 13's failure (fills losing on unseen small coins) does not repeat on the 23. Split is tradable as judged,
     at maker cost, with this fill rule. Not verified: queue position and partial fills.
5. **17d, run the same night (pre-registered "Round 17d", `readers/ens_books.py`, `logs_round17/ens_books.txt`):
   the four seeds as one model, and the reversal body as its own book.**
   - **The seed ensemble passes:** the four margins averaged give split +1.324 % a day [+0.49, +2.17], 7 / 7 (the
     single seeds' avg4 +1.232 %); gross per trade +0.191 % (single +0.179 %).
     - At 10 / 20 bars, maker: +1.06 % (6/7) / +0.65 % (5/7).
     - At taker it still fails: +0.35 % at 10 bars, 4 / 7; -0.08 % at 5 bars.
   - **The reversal body fails:** the panel's top / bottom 20 % per timestamp lose at every hold (gross -0.015 /
     -0.060 / -0.081 % a trade at 5 / 10 / 20 bars).
     - Its rank IC is positive, so its skill sits in the middle ranks.
     - In the outer fifth of the 23 coins, continuation wins (the margin's tails).
     - E + R at half capital: +0.47 % (7/7), below E alone. The day correlation of E and R is about 0.
6. **17e, run the same night (pre-registered "Round 17e", `readers/ens_filters.py`, `logs_round17/ens_filters.txt`):
   a conviction filter is the first book to hold round 6's rule at taker cost.**
   - Taker 0.0016, ensemble split E, consensus C (>= 3 of 4 seeds agree), conviction K (|margin| above the trailing
     30-day median of the book's trades):

     | hold | E | C | K | K gross / trade |
     |---|---|---|---|---|
     | 5 | -0.08 % (1/7) | +0.10 % (3/7) | +0.38 % [-0.26, +1.02] (4/7) | +0.308 % |
     | 10 | +0.35 % (4/7) | +0.34 % (4/7) | **+0.57 % [+0.07, +1.05] (6/7)** | +0.473 % |
     | 20 | +0.30 % (4/7) | +0.25 % (3/7) | **+0.50 % [+0.11, +0.89] (6/7)** | +0.684 % |

   - K keeps half of E's trades (6 384 of 12 976), and its gross per trade grows with the hold faster than E's. At 20
     bars it is four times a taker round trip.
   - At maker cost K is lower than E per day (fewer trades) but has the best day Sharpe of every line (0.088-0.094).
   - Consensus (C) does not help: the seeds agree on most trades already, so agreement selects little.
   - **A candidate, not an adoption:** six lines were judged, and K10 / K20 share the filter. 17f tests it (placebo,
     no5, no hedge, per seed, sensitivity).
7. **17f (pre-registered "Round 17f", `readers/ens_robust.py`, `logs_round17/ens_robust.txt`): K passes its three
   conditions and becomes the candidate book.** Taker 0.0016, avg of the pooled days:

   | reading | 10 bars | 20 bars | condition |
   |---|---|---|---|
   | K | +0.568 % [+0.07, +1.05] 6/7 | +0.497 % [+0.11, +0.89] 6/7 | |
   | placebo (E thinned at random to K's count, 50 draws): mean / p95 / max | +0.37 / +0.51 / +0.64 % | +0.30 / +0.41 / +0.44 % | **beats chance at both** |
   | K abs (no hedge) | +0.960 % [+0.40, +1.54] 6/7 | +0.727 % [+0.27, +1.23] 6/7 | **no hedge needed** |
   | K per seed 0 / 1 / 2 / 3 | +0.48 / +0.66 / +0.29 / +0.38 | +0.38 / +0.51 / +0.31 / +0.49 | **4 / 4 above 0** |
   | K no5 | -0.088 % (4/7) | +0.040 % (4/7) | still a few coins |
   | K long / short | +0.63 / +0.10 % | +0.53 / +0.16 % | the long side carries it |
   | window 15 d / 60 d / q 0.67 | +0.49 / +0.49 / +0.54 % | +0.45 / +0.49 / +0.43 % | stable |

   - TRX is among the five most traded coins of every fold. XMR, BNB and INJ recur.
   - The folds K loses at 10 bars: fold 4 (2025-01 .. 06, the fold every book has found hardest).
   - K was found after five readings on these tables, so it is confirmed only on models that took no part in finding
     it: 17g (W2's four seeds, and round 18's arms when they finish).
8. **17g, W2 part (pre-registered "Round 17g", `ens_filters.py` on `modular-rolling-w2-001` / `-w2b-001`,
   `logs_round17/ens_filters_w2.txt`): K does not hold round 6's rule on W2 at taker cost.**
   - 10 bars: +0.238 % [-0.21, +0.70], 6 / 7. 20 bars: +0.152 %, 3 / 7.
   - The mechanism transfers: K raises W2's gross per trade as on Y365 (10 bars +0.225 -> +0.357 %; 20 bars +0.253 ->
     +0.426 %). The level above taker cost is not shown off Y365's tables.
   - Reading: W2's ensemble has a smaller gross than Y365's (E at 10 bars +0.225 % against +0.264 %; at 20 bars
     +0.253 % against +0.325 %), and K multiplies it by about the same factor (1.6-1.7 on W2, 1.8-2.1 on Y365), so on
     W2 it lands closer to the cost. The yearly scale (anchor 365) is what lifts the base; K amplifies whatever base
     it gets. 17h tests K on fresh Y365 seeds (Y365c, seeds 4 / 5), the model K was found on,
     but seeds that took no part in finding it.
9. **Round 18 is running on the owner's CPU runtime** (started 23:08 UTC, `DEVICE=cpu run_round18.sh`, about 45 min a
   fold): H10 / H20, seeds 0 / 1.

Round 18, as pre-registered (H10 / H20, `readers/run_round18.sh`, jobs `modular-rolling-y365h{10,20}-001`,
   artifacts `y365_23_path{10,20}` on Drive).
