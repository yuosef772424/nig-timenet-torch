# The forest of past models: what each family found, why, and what can join the current model

Owner request 2026-12-07: "we have many models and reports, some gave strong results (a rank IC of 0.08 on an 8 h
target); explore them, even the failed ones, and name what is positive in each and why, even when it is biased."
Status: PART 1, from the 42 results notes in `docs/results/` (every note except `mx-real-4h-*`) plus the owner's pasted
battery report. Part 2 is the Drive scan of about 150 run folders (`forest_scan.py`, resumable). Its first attempt
stopped after 65 folders when the Colab runtime went down (tunnel 530).
Method: a reading subagent extracted the facts of every note. The judgements below are the lead's. No training.

The current model, for contrast (Y365, `mx-real-4h-014.md`):
- 23 coins, 4 h bars, decision margin, split book (top / bottom 2.5 % per timestamp), 5-bar hold.
- +1.23 % a day at maker cost, 7 / 7 folds, seed sd 0.06.
- Gross about 0.15 % a trade: below a taker round trip, and concentrated in a few coins (no5 +0.21 %).

## 1. The families

### F1. Panel rank models: the strongest ranking in the forest
- **Runs:** panel-001, panel-rolling-ref / std (the owner's panel-rolling-001), two-frames, snapshot base,
  more-data-flat; n8-account.
- **Setup:** GRU, relative inputs, a rank_ic term, 100 coins, 8 h label.
- **Positive:**
  - Close rank IC 0.086 to 0.107, on every fold and every seed (seed sd ≤ 0.003).
  - n8: the 90-day IC is positive on 100 % of days.
  - In the capital account, every panel run beats its random-coin placebo (CAGR +14.7 .. +23 %, Sharpe up to 1.39).
  - Coin choice adds +2.5 .. +3 points over random coins.
- **Why:** the objective (rank_ic) and the input (relative to the timestamp) both point at the order inside a
  timestamp. That order is what a market-neutral book trades. Single-coin models trained on their own move reach only
  0.02.
- **What it learned:** short-horizon reversal (momentum IC -0.048, reversal +0.048). Our margin's tails earn on
  momentum. The two are different signals.
- **Where it fails:**
  - The skill is spread over the whole cross-section. A long-short quintile spread earns 0.06 .. 0.09 % gross per
    4 h step, below cost at full turnover.
  - The leading account numbers carry market timing (the basket), not only coin choice.
  - The level bet moves with the arm and seed (predicted up 0.06 .. 0.61).

### F2. Market-residual target (M3, V1)
- **Runs:** m3-local, m3-improve-local, m3-full, v1rep-i2.
- **Positive:**
  - Residual IC 0.093 on every fold and on four seeds. It is above ridge and the trivial scores.
  - V1 (residual forecast plus beta times a market forecast) is the only long book that stays positive without its
    best 5 % of days, on all four seeds (+0.03 .. +0.09 %). It is positive every fold and every year.
- **Why:**
  - Removing the market from the label strips the largest, least predictable part of the move. What remains is
    ranked well.
  - V1's money is market timing; the small coin choice rides on top.
- **Where it fails:**
  - Extreme down-lean: share of mu > 0 as low as 0.001 to 0.27, a property of the label.
  - The top decile is mostly calm coins, so part of the IC is a volatility ranking.
  - Gross edge per trade about 0.05 %, under cost.

### F3. Single-coin GRU / TCN family (R, I, IR, DW, BR, BR1, LS1, LR1)
- **Positive:**
  - The breadth of the model's optimism times the market. Breadth = the share of coins with high mu.
  - independent-review and n8 (fixed-slot account, 0.08 %/side):
    - CAGR +13.6 / +14.3 %; with a breadth gate +17.8 / +19.4 %, Sharpe 1.19 / 1.26;
    - max drawdown -20 % against BTC's -52 %;
    - every year positive with the gate.
  - IR: the rank term triples the IC (0.019 → 0.056).
  - BR1: the BTC-relative label raises the IC by 80 %, and the skill is in avoiding the bottom decile.
- **Why:** one model per coin, trained on the coin's own move, learns the shared market direction. Summed over 100
  coins, that becomes a timing signal. It does not learn coin choice: gross over the market is about 0 in every group.
- **Where it fails:**
  - Every long book is a levered market bet (beta 1.3 to 1.4).
  - It is negative without its best 5 % of days.
  - The timing edge is weaker in 2026, and it does not beat BTC buy-and-hold in CAGR.
  - The short side pays in a skewed currency: the log part is positive, the exp() part negative on 14 / 14 runs, and
    the worst shorts are 8 h pumps of +40 to +88 %.

### F4. Volatility and uncertainty heads: the signal that is everywhere
- **Positive:**
  - The high / low heads reach IC 0.34 to 0.45 in every family. The predicted sd ranks |error| at 0.31 to 0.42.
  - The owner's pasted report: a sigma filter raises Sharpe 0.14 → 0.24 and PF 1.64 → 2.29, and accuracy rises with
    confidence (0.49 → 0.57).
  - n8, take-profit: long held to the close nets +0.29 .. +0.45 % a trade; short exits at 0.5 to 1 ATR net +0.03 ..
    +0.11 % at a 0.16 % round trip. This is the only short rule in the forest that is positive after cost.
- **Why:** volatility clusters and is predictable. Direction is not.
- **Where it fails:**
  - It only ties the model-free HAR / 6-bar range baselines and never clearly beats them. The best epoch is often the
    first (memorisation).
  - Squeezes from a quiet base are never announced.

### F5. Daily frame (dy1)
- **Positive:**
  - Panel rank IC +0.05 .. +0.09 on a 2-day label, and the cost wall of 4 h bars does not bind there.
  - Two arms pass their rule (CAGR > 0, above always-long and the placebo p95) on both seeds.
  - The rank term adds +0.03 (panel) to +0.07 (single) IC.
- **Why:** a longer label raises the gross move per trade faster than the cost.
- **Where it fails:**
  - The CIs of the mean period return contain 0 (10 % invested, 1 022 days).
  - The best earners are market timing.
  - The rank-alone arms have no level: mu is positive on 76 to 88 % of rows.

### F6. BTC timing and hedges (B1, btc-hedge-long, btc-hedged-book, dominance-look)
- **Positive:**
  - The selection is real and has the same sign on four seeds: BTC gross +0.15 % at the chosen times against +0.02 %
    elsewhere.
  - The bottom 20 % of the panel names the coins to avoid or short (about 0.08 % per 4 h against BTC).
  - Cross-sectional dispersion predicts its own next value (r 0.70) and the next relative-move size (0.61).
- **Why:** the market's direction at the chosen moments, and the persistence of volatility regimes.
- **Where it fails:** the gap is about one round trip of cost; the last year (folds 5 / 6) loses on every seed.

### F7. The owner's pasted battery report (a different model, 2026-07 .. 09)
- **Positive:**
  - Honest magnitude (mean |mu| / |y| 0.92).
  - A sigma filter that works (F4).
  - A market-neutral book positive at four-side cost (+0.26 .. +0.33 %), on n = 71.
- **Where it fails:**
  - Up-bias of 94 %; its profit is about always-up's (+2.61 against +2.74 %).
  - The VAL / TEST IC sign flips; the profit sits in the wildest fifth of moves and four days of September.

### Engineering and synthetic notes (no market result)
- **Notes:** e1-fixes, gates-fixes, nig-scale-default, chicks-port, rolling-cpu-smoke, staged-cpu-smoke, mx-gates,
  mx7-e5.
- **Their positive** is in causes found and fixed:
  - BN moving stats;
  - ordered-means coupling;
  - the NIG beta floor;
  - the modular model's dead towers;
  - in mx7-e5, the panel recipe reads a regime and the up-bias survives it.
- They are the reason the current model trains at all; they hold no signal to merge.

## 2. What the forest says as a whole
1. **The per-trade edge is thin everywhere at 4 to 8 h.**
   - Every family's gross edge per trade is 0.03 to 0.15 %, against a taker round trip of 0.16 %.
   - Where the label is longer, the gross grows:
     - M3a ridge top decile: +0.039 % (8 h), +0.063 % (24 h), +0.079 % (48 h);
     - dy1: the cost wall stops binding at a 2-day label.
   - The current model's split (0.15 % gross) is already at the top of the forest. The next gain is more likely from
     the horizon than from the architecture.
2. **Two independent sources of money exist, and no model uses both.**
   - Market timing (F3 breadth, F2 V1) is what held up in every capital account.
   - Coin choice inside a timestamp (F1 panel rank, our split tails) is real but small.
   - The split book is market-neutral by construction, so it throws timing away.
3. **The two strong coin-choice signals point opposite ways.** The panel learned reversal over the whole cross-section.
   Our margin earns on momentum in the extreme tails. If their errors are not correlated, they are complements, not
   rivals.
4. **Bias follows the label.**
   - Own-move labels lean (up or down, flipping with the seed).
   - Residual labels lean down.
   - Relative / rank objectives and balanced books remove the lean.
   - That is why split, which is balanced by construction, has the smallest seed spread in the forest (sd 0.06).
5. **Profit concentration is universal, but its form differs.** Long books depend on their best 5 % of days; the split
   book depends on a few coins. A merge should be judged on both (best-days trim and no5).
6. **Uncertainty is the one signal every family has.** Used as a filter or for sizing, it improved every report that
   tried it. The current model sizes by difficulty but does not filter by it.

## 3. Candidate merges with the current model (Y365 split), cheapest first
Each one changes one thing, and its answer changes the next step (owner guidance). A to E are free readings on
existing tables; F is one training arm.

- **A. Panel rank as a second opinion.**
  - On the timestamps and coins that Y365's test tables share with the panel-rolling tables (both have saved TEST
    frames): read the rank correlation of the two scores.
  - Then read split restricted to trades where the panel agrees, against where it disagrees.
  - Answer: whether F1 and our tails are complements (finding 3).
- **B. Breadth timing overlay.**
  - From our own model's margin: the share of the 23 coins with margin > 0, per timestamp.
  - Read whether it times the basket's next 5-bar move (abs return).
  - If it does, a timing book can sit beside split as a second, uncorrelated source (finding 2).
- **C. Longer hold.** split at 10 / 20 bars on Y365's tables (`fwd(j, k)`), at maker and taker cost. Answer: whether
  the gross per trade passes 0.16 % (finding 1). Already idea 2 in the handoff.
- **D. Uncertainty filter inside the tails.** split restricted to the lower half of predicted difficulty within each
  tail. Answer: whether F4's filter raises the per-trade edge here too.
- **E. Short exits by ATR.** split's short side with a take-profit at 0.5 / 1 ATR on the 5-bar path labels (the
  artifact has path5). Answer: whether the short side becomes a source, not only a hedge (n8's only positive short
  rule).
- **F. Training arm, after A to E:** a rank_ic term on the decision margin (F1's recipe on our head). It is run only if
  A shows that the panel's order adds to ours.

## 4. Part 2: the Drive folders with no results note (2026-12-07, `forest_scan.py`)
- **Scan:** 217 folders under `MyDrive/crypto/nig_timenet_runs/nig_timenet_runs{, (1), (2), (3)}`, the folders the owner
  moved there.
- **Digest:** `logs_forest/digest.md` and `runs.jsonl`.
- **Read here:** the 87 folders with reports that no results note covers. Three reading subagents extracted the facts;
  the judgements are the lead's.
- **Not read again:** the rest (dy1, panel-*, rolling-*, modular-*, baseline, batch_by, snapshot) are in the notes of
  part 1.
- **Their own reports:** the battery (`battery_report.txt`, `battery_profit.json`):
  - IC of mu on VAL and TEST;
  - the close class head's up share (P(p_dir > 0.5)) against the truth (P(y > 0));
  - honest magnitude (mean |mu| / mean |y|);
  - the best strategy, chosen on TEST (best-of-N, optimistic);
  - the verdict and the daily consistency.
- **Missing from the digest:**
  - the T-PROFIT rows against always-up and shuffled;
  - the market-neutral rows.

### F8. The close-head runs on 1 h-scale tables (close-v*, notebook-*, vnotebobok-*, fx1-real-*; 2026-06 .. 09 tests)
- **Coverage:** about 45 folders with reports, in three table sizes:
  - ~240 k test rows (TEST from 2026-06-20);
  - ~290 k and ~130 k (TEST from 2026-08-22 / 09-01);
  - ~570 k (more coins).
  - Each test is about 95 days. The `fx1-real-*` folders use the same 2026-06 split as `notebook-main`, so they are the
    same data.
- **Positive:**
  - A small close IC that holds on both VAL and TEST: +0.03 .. +0.05 on TEST with +0.04 .. +0.07 on VAL. Examples:
    - close-v95: +0.046 / +0.061;
    - close-v23 family: +0.034 .. +0.039 / +0.05;
    - notebook-main: +0.051 / +0.069;
    - vnotebobok-main_close: +0.052 / +0.043.
  - The healthiest result of the family: the two rolling folds in `notebook-main2` (TEST 2023):
    - IC +0.063 / +0.067 on TEST and +0.060 / +0.061 on VAL;
    - no direction bias (up share 0.46 against 0.49);
    - the only positive move quintiles of the family (q80 / q100).
  - On the small 7 620-row runs (notebook-mainh*gv), accuracy rises with the model's confidence on TEST:
    0.531 → 0.572 (h78gv), 0.515 → 0.552 (n8otebook-main3).
- **Why:** the same close ranking as every family of part 1. It is short-horizon and needs no special model.
- **Where it fails:**
  - **Every move quintile loses after cost** (0.16 % a round trip). At this horizon the gross move per trade is smaller
    than the cost, even at 55 % direction accuracy.
  - The confidence filter makes the loss smaller, never positive.
  - **Down-bias in the close class head:** the up share is 0.10 to 0.30 against 0.47 (vnotebobok-main 0.105,
    close-v23 0.130).
  - **Cowardly magnitude:** mean |mu| / |y| is 0.04 to 0.19.
  - **More coins dilute the IC:** 290 k rows give +0.035 .. +0.046, 570 k rows +0.011 .. +0.014. The added coins are
    smaller ones. This matches the concentration of the current split book (no5) and makes Y365w's question sharper.
  - **Raising honest magnitude lowered the IC:** close-vv25 → vv265 → vv5295, magnitude 0.106 → 0.115, TEST IC
    0.039 → 0.008.
- **An anomaly to check before anyone reuses the 2026-08-22 split:**
  - In every close-v23-family run, the first TEST day (2026-08-22) has direction accuracy 0.87 to 0.94 and +5.1 to
    +6.0 % a trade on about 400 trades.
  - The three "tradable / marginal" verdicts of the family (v23, v26, vlre5) rest on that one day.
  - The 72 k-row runs see the same day the other way (accuracy 0.13).
  - A one-day accuracy of 0.9 is a data or boundary artefact (the VAL / TEST gap, a stale feature) until shown
    otherwise.

### F9. The architecture sweep on the daily crypto split (single_*, grad_stack*, 2026-07-13 .. 09-17)
- **Coverage:**
  - Architectures: gru, transformer, itransformer, timesnet, conv1d, chart_cnn, no_dense; most at lr 1e-5.
  - Test: 28 296 rows, about two months.
  - The owner's pasted report is `single_no_dense_net`.
- **Positive:**
  - A higher TEST IC than any other family: conv1d +0.112, itransformer +0.083, gru +0.076, no_dense +0.067.
  - conv1d (default lr) is the only one with VAL IC of the same sign (+0.026) and a positive middle (q40-q80).
  - no_dense alone has honest magnitude (0.92).
- **Why these numbers do not hold:**
  1. **The TEST is one regime.** P(y > 0) is 0.526 on TEST against 0.466 on VAL. VAL IC is negative for itransformer,
     gru, transformer and no_dense: the sign flips between the two periods.
  2. **The lr 1e-5 runs collapsed to the base rate.**
     - Their up share is 0.000 to 0.07.
     - Five of them (gru, itransformer, timesnet, conv1d, no_dense) have the same quintile table to the fourth digit:
       q100 -14.8 %, q60 +0.30 %.
     - "Trade against the direction" is positive in all of them. That is always-long in a rally.
     - **At lr 1e-5 none of these architectures learned more than the class prior.**
  3. **The "tradable" verdicts carry the wildest quintile.**
     - no_dense: q100 +13.5 %, i.e. always long in the rally.
     - The others lose -7 to -15 % a trade in q100.
     - They rest on 2 to 14 weeks of data.
- **What it leaves:**
  - The architecture is not what limits the close IC in this project.
  - lr 1e-5 is too low for these encoders (it collapses them).
  - A two-month single-regime test cannot rank architectures.
  - The GRU of the rolling families (7 folds, 3.5 years) is the better evidence.

### F10. Smoke and health runs (trial-*, ar-stream-*, cross_asset*, empty folders)
- trial-*: 1-2 epoch health reports only. The high head's rank IC is 0.40-0.43, the volatility signal of F4 again.
  - Two settings are visible: 100 k rows with per-coin rho 0.22 or 0.46.
- cross_asset*, ar-stream-*, grad_stack_itransformer*, and 12 notebook / close folders hold checkpoints only. Nothing
  to read.

## 5. What part 2 adds to section 2
- **The cost wall is the forest's main finding.**
  - Every 1 h-scale and daily close model, whatever its architecture or loss, has a real but small IC (0.03-0.09). It
    loses after a 0.16 % round trip in every move quintile.
  - The only books in the whole forest that pass their rule:
    - the current split at maker cost: round 17c confirms that its fills are not adversely selected, 96 % of its
      trades fill and the filled trades alone give +1.09 % a day, 7 / 7;
    - account-level market timing (F3).
  - Both say the same: profit needs a hold long enough, or fills cheap enough, for the gross per trade to clear the
    cost.
  - That is round 18's question (H10 / H20).
- **The close class head leans down by default.** It leans up only when the test is a rally. The decision margin and
  the split book are the project's answer to that.
- **A wider universe dilutes the ranking** (F8, 290 k → 570 k rows). Y365w tests it on the current model.
- **Short tests mislead.**
  - F9's best ICs and F8's "tradable" verdicts each rest on one regime or one day.
  - The rolling 7-fold design of the current work is the right judge.
  - The battery's best-of-N on TEST should never be read as a verdict alone.
