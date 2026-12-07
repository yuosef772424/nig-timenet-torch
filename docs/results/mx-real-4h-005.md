# Round 6: W2 (absolute payoff) holds the pre-registered accept rule on both seeds, W1 (market-neutral payoff) does not; the edge sits in a few coins per fold (without them W2's book is below 0)

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, round 6, written before W1 / W2 ran.
Status: FINAL. 7 folds x seeds 0 / 1 per arm, finished 2026-12-07.

Runs and outages:
- Commit 9e69f1c, Colab T4, artifact `preprocessing_output_1` + path labels K = 5 (`data.path_labels`).
- Jobs `docs/jobs/modular-rolling-w{1,2}-001.json`; outputs `MyDrive/crypto/nig_timenet_runs/modular-rolling-w{1,2}-001/out`.
- Reader: `readers/read_r6.py`, full output `MyDrive/crypto/nig_timenet_runs/logs_round6/read_r6_full.txt`.
- Folds 0-2 ran on 2026-12-06. Two outages followed:
  - the tunnel went down at about 00:10 UTC;
  - after the first resume, both jobs exited 1 because of a bug: a resumed EMA kept the checkpoint's CPU copy beside the
    CUDA model (fixed in a29db80, with a test).
- Folds 3-6 ran at 9e69f1c with that fix alone in the working tree (`readers/resume_round6.sh`). The fix changes only
  where the EMA copy lives after a resume.

The 7 TEST windows run from 2023-01-12 to mid 2026, 180 days each. Mean 5-bar market move per fold: +0.15, +0.33, +0.09,
+0.39, -0.14, -0.06, -0.13 %. Folds 4-6 are the falling or flat ones.

## Pre-registered rules
The book: top 5 % per timestamp by |p_long - p_short|, risk-sized, 5-bar hold, maker 0.0004 x w. Accept: on both
seeds, the relative book above 0 in >= 5 / 7 folds, the pooled day-P&L 90 % CI above 0, and above the top-risk-long
and random placebos.

Pooled day P&L (the sum of the day's positions), mean [90 % bootstrap over 1218 days]; folds above 0:

| Book | W1 seed 0 | W1 seed 1 | W2 seed 0 | W2 seed 1 |
|---|---|---|---|---|
| relative (the judged book) | +0.86 % [-0.03, +1.72], 6/7 | -0.03 % [-0.91, +0.86], 5/7 | **+1.19 % [+0.30, +2.05], 6/7** | **+0.99 % [+0.16, +1.81], 6/7** |
| top-risk long placebo | +0.26 % | +0.18 % | +0.26 % | +0.18 % |
| random, same size and long share | -0.71 % | -0.69 % | -0.28 % | -0.83 % |
| absolute (unhedged) | +0.21 % | +0.12 % | **+1.72 % [+0.31, +3.04], 5/7** | **+2.29 % [+0.89, +3.65], 6/7** |
| random absolute, same long share (`randA`) | -0.27 % | -0.45 % | -0.13 % | -0.97 % |

- **W1 fails:** seed 0's interval reaches -0.03 %, and seed 1's pooled book is -0.03 % a day.
- **W2's relative book holds** on both seeds: 6 / 7 folds, CI above 0, above both placebos.
- **Market-neutral training does not help:** W2 > W1 on both seeds (+1.19 / +0.99 against +0.86 / -0.03 % a day).
- **W2's absolute book holds the same rule** and is far above `randA` (its market beta). By the pre-registration it is
  the simpler candidate. It is also the more exposed one: it loses in fold 4 (-0.21 / -0.14 % a trade, 84-90 % long in a
  falling market).

Per fold, relative book, % per trade (W2 seed 0 / seed 1): +0.09 / +0.06, +0.08 / +0.06, +0.07 / -0.02, +0.12 / +0.14,
-0.04 / +0.01, +0.27 / +0.20, +0.12 / +0.14.

## What the model learned
- **The margin leans on the last day's return.** Its within-timestamp Spearman with ret_1d is +0.44..+0.64 in every
  fold of both arms and seeds. A linear surrogate of the margin (ranks of ret_1d, the last 4 h return, sigma, s and
  ret_1d x sigma) explains 34-43 % of W1's margin and 10-18 % of W2's. The surrogate's book makes less: +0.22 / +0.20 %
  a day for W1 and +0.66 / +0.22 % for W2. So the model is more than that rule, but the rule is a large part of W1.
- **The trunk is the same in both arms:** the top-risk placebo is identical in W1 and W2. The decision loss does not
  reach the trunk (branch isolation, O-9).

## Where it is right and where it fails
- W2's relative book is right in 12 of 14 fold-seeds. It is about 0 in fold 4 (from 2025-01-01, the market -0.14 %) and
  fold 2 on seed 1.
- **W1 fails in fold 4 on both seeds** (-0.41 / -0.41 % a trade). It was only 20-22 % long there, so its shorts lost
  even in a falling market (relative short -0.37 / -0.41 %).
- Hit rate about 50 % (winning days 0.49-0.50). The edge is a win / loss ratio above 1, as the owner's guidance allows.

## The samples it failed on
- Fold 4 (2025-01 .. 2025-06): both arms lose or break even there. W1's shorts and W2's longs both lose, and both
  margins still lean on ret_1d (+0.44..+0.55). A rule "follow the last day relative to the market" is the loss here.
- Maker fills: a long fills only if the next bar trades 0.05 % below the entry (a short, above). 96 % of trades fill.
  The unfilled 4 % are winners (`miss` +0.44..+0.78 % a day on 430-457 days, 57-63 % winning days): the trades that run
  away are the best ones. A maker book that drops them makes W2 +1.01 / +0.83 % a day instead of +1.19 / +0.99 %. The
  edge survives the fill rule (CI above 0 on both seeds).

## Bias
- W2 is long-biased: 55-93 % long, and most in the falling folds 4-6 (78-93 % on seed 0). Its side split: long
  +1.11 / +1.26 % a day, short +0.42 / -0.11 %. The edge is in the longs.
- W1 is about balanced (20-78 % long by fold).

## Selective use
- **Concentration: without its fold's 5 most traded coins (`no5`), W2's book is -0.51 / -0.20 % a day** (W1
  +0.36 / +0.02 %). With about 23 coins a timestamp, the book's profit comes from a few coins per fold.
  - This is the largest obstacle to trusting it with money. It is not settled by more seeds; it needs a wider universe
    or a per-coin cap (next hypotheses).
- **A coin's edge does not repeat** (`readers/conc_r6.py`, a description):
  - the Spearman of the per-coin P&L in a fold against the previous fold is -0.27..+0.27 (about 0);
  - trading in fold k only the coins whose book was above 0 over folds < k does not beat the other coins (W2:
    +0.78 against +0.50 % a day on seed 0, +0.07 against +1.02 % on seed 1).
  - So the concentration is not a list of good coins to keep: which coins carry a fold changes from fold to fold.
  - TRX is among the 5 most traded coins in every fold, with its fold P&L swinging from -338 % to +342 %: a low-s coin
    sized up to 5x by w = mean(s) / s. Part of the concentration is the sizing (and unit size is not worse, above).
- **The edge is in signals that persist, not in new ones** (`readers/streak_r6.py`, causal: a trade's streak is how
  many consecutive previous 4 h bars the same coin was already in the book on the same side).
  - W2's relative P&L per trade rises with the streak, from +0.06 / +0.02 % for a new entry to
    +0.17..+0.25 % at 4-5 bars (seed 0 / 1). W1's does the same on seed 0 and only at 5+ bars on seed 1.
  - New entries alone make +0.24 / +0.09 % a day relative (CI includes 0). Streak >= 1 alone makes
    +0.97 / +0.90 % a day [CI above 0], with 70 % of the trades.
  - Reading: the margin follows the last day's return, and a coin that keeps its place in the book is one whose move
    continues; the model's value is in recognising a move that lasts, not in calling a new one.
  - A first version of this reading grouped the trades by how often their coin was picked that day. That uses the
    whole day, so it was hindsight; it pointed the same way but is not evidence. The same holds for a first "one trade
    per coin per day" book that kept the day's largest margin; it is replaced by the day's first trade.
- **Sizing:** a unit-size book (w = 1) is at least as good as the 1 / s sizing: W2 +1.32 / +1.26 % against
  +1.19 / +0.99 %, W1 +1.19 / +0.56 % against +0.86 / -0.03 %. Risk sizing does not earn its place on this book.
- **Take profit:** a TP at 0.5 or 1 x the predicted sigma on bar closes 1..5 cuts W2's absolute book from +1.72 / +2.29
  to +0.47..+0.78 % a day. It turns W1's into a loss (-0.45..-0.48 %). The owner's 1 h model gained from a TP; ours
  loses: our winners keep running over the 5 bars.

## Why it failed
W1 (W2 holds the rule; this section is about the arm that did not).

One named cause: **the market-neutral payoff teaches the head to bet on relative moves of single coins, and these do
not repeat across regimes.** Evidence:
- W1 loses in fold 4 on both seeds, with shorts that lose in a falling market;
- its pooled book is about 0 on seed 1;
- W2's absolute payoff, which lets the head take the market's side, is better even when read market-neutral (W2's
  relative book > W1's on both seeds).

## Next hypotheses
- **Round 7 (running):** J1 / J2 against W1 (O-9).
- **Round 8 (running, pre-registered after this note):**
  - H24 = W2 + the close heads on the 20 h label;
  - H25s = W2 on the last 16 bars, a cheap test of whether the window length matters, before any 96-bar artifact.
- **Concentration (the main obstacle):**
  - a book capped at k trades per coin per week, read on W2's frames (no training);
  - a wider universe: the artifact has about 23 coins per timestamp, against the 100 the split asks for (a data
    rebuild).
- **Sizing:** unit size in place of 1 / s in the decision payoff's training (it is better as a book on both arms).
- **Persistence as a rule:** a book that enters only on the second consecutive pick (streak >= 1), pre-registered and
  read on runs it was not found on (rounds 7 / 8).
