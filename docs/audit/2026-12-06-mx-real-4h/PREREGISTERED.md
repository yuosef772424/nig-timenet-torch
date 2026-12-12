# Pre-registration: the modular model on the real 4 h walk-forward (N11, MX4 / MX7 real; owner 2026-12-06)

Written BEFORE any number of these jobs is read (`docs/PHILOSOPHY.md` section 2, step 1). Exploratory (rule C5).
Owner message 2026-12-06: "run the experiment" (the bridge to a Colab T4 was given). Smoke `modular-rolling-smoke-002`
passed (2 folds, finite outputs); gates `modular-gates-001` ran before the arms (their report is read with the arms).

## The question
Does the modular model with the panel recipe read the real 4 h panel at least as well as the reference panel model,
and does a stage the owner asked for (the trunk's difficulty objective, routed experts with the market router) add
to it? E5 says (`docs/results/mx7-e5-001.md`): the recipe reads a stable signal; the experts did not help on a
regime-flipped one (H9: experts are side arms).

## Arms (one commit, artifact `preprocessing_output_1` (4 h), input fingerprint b1b981d1...)
| arm | architecture | presets / overrides |
|---|---|---|
| R0 (reference) | nig_timenet_v2 | `encoder gru`, `cross_input relative` (= `panel-rolling-ref-003`) |
| R1 | modular | `relative`, `gru` (uncertainty and confidence towers detached: the default) |
| R2 | modular | `relative`, `gru`, `difficulty` |
| R3 | modular | `relative`, `gru`, `moe4`, `market` |

All: entry `rolling`, expanding, train 1095 D, test 180 D, step 180 D, embargo 2 D, 7 folds, seeds 0 and 1,
`split.cross_section` with the 100 longest-listed coins, at most 100000 rows per split (the T4 budget; the reference
ran 400000 on an L4: R0 is re-run here on the same budget), batch 512, lr 3e-4, 8 epochs, patience 3,
`cross_section_loss rank_ic`, selection `val_rank_ic_reg`, day metrics on.

## Metrics
1. Close rank IC by timestamp per fold and seed (`rolling_folds.csv`), and across folds.
2. T-profit: the pooled test days per seed (`pooled_days_seed_<s>/panel_report.md`), the absolute and the neutral
   books net of 0.0008 per side, next to every day-metric baseline, day-block CI.
3. Diagnostics: high / low rank IC, 80 % coverage, share predicted up, router load and entropy per fold (R3),
   the difficulty head's rank correlation with |error| (R2).

## Accept rules (fixed now)
- **Not worse than the reference (R1):** close rank IC not below R0's in more than 4 of 7 folds on both seeds and the
  pooled mean difference within twice the seed spread. Refuted otherwise (the modular model then reads less).
- **A stage helps (R2, R3 against R1):** close rank IC above R1 in >= 5 of 7 folds on both seeds, and the pooled mean
  difference larger than twice the seed spread. Kept as a switch either way (off by default, rule B1).
- **Profit:** an arm's book beats every day-metric baseline on the pooled days with a CI that excludes 0, on both
  seeds. A failed arm gets the C7 reading before the next arm.

## Amendment (owner 2026-12-06, before any arm started): one fold, two seeds
The owner asked for one fold with two seeds (time). Every arm runs fold 0 only (`max_folds 1`: train the first 1095
days, test the next 180), seeds 0 and 1; everything else as above. With one fold the fold-count rules cannot be
applied; they become, on this fold: **not worse** = R1's close rank IC not below R0's by more than twice R0's seed
spread; **a stage helps** = R2 / R3 above R1 on both seeds by more than twice R1's seed spread; **profit** as above on
the fold's test days. One fold is one market period: every outcome is a look (C5), not a result, and the 7-fold
walk-forward stays the test that decides.

## Round 2 (written after R0-R3 were read, before R4 started)
R1-R3 read the close mean with a NEGATIVE rank IC on VAL and TEST (both seeds), while R0 is positive and the modular
high / low rank IC are far above R0's (reading: `docs/results/mx-real-4h-001.md`). Named cause: with
`heads.ordered_means` (the default) mu_high = mu_close + softplus and mu_low = mu_close - softplus come from one Linear
on one mean tower, so the large, easy high / low rank-IC terms move mu_close, and the selection metric
(`val_rank_ic_reg`, the mean over the three targets) cannot see a negative close.
- **R4** (`modular-rolling-r4-001`): R1 with `heads.ordered_means false`; same fold, seeds, budget.
- **Confirmed** if the close rank IC on TEST is > 0 on both seeds and above R1's by more than twice R1's seed spread.
  **Refuted** if it stays <= 0 on both seeds (the cause is elsewhere: the tower, the trunk or the stem).
- A look (C5), like every arm here.

## Round 3 (written after R4 was read, before R5 / R6 started): branched training (owner 2026-12-06)
The owner asked for a trainer in which every loss owns its branch and the trunk is not moved by any branch loss
(plan `docs/plans/2026-12-06-modular-trainer.md`, D-056). Artifact: `preprocessing_output_1` with path labels K = 5
(`add_path_labels_artifact`, fingerprint 1c0b8137..., 304362 of 304514 rows kept); same fold, seeds 0 / 1, budget
and recipe as R4 except where named; selection `val_rank_ic_min_reg` for both (H11).
- **R6** (`modular-rolling-r6-001`, control): R4 (modular `relative`, `gru`, ordered means off, joint training) on
  the path artifact with the min selection.
- **R5** (`modular-rolling-r5-001`): modular `relative`, `gru`, `branched` (per-target towers, every tower detached,
  the trunk trained ONLY by the sample-difficulty objective, decision head); `train.objectives` "branched",
  `decision_loss` "payoff+path_direction", the rank term (weight 1) inside each mean objective.
- Readings, all on TEST, per seed:
  1. close / high / low rank IC (R5 vs R6). Expectation written now: R5 lower, because no target loss shapes the
     trunk; how much lower is the question.
  2. The decision head's book: per row argmax of (long, short, flat), day mean of the position's return net of 0.0016
     round trip, the share of flat rows, against always_long and last_bar_asymmetry on the same days.
  3. The timidity measures of plan 3.3: sd(mu) / sd(y), the share of rows with abs(mu) above the round-trip cost.
  4. The branch audit file (every objective inside its branch).
- **Accept (a look, C5):** R5 "keeps the reading" if its close rank IC is not below R6's by more than twice R6's seed
  spread; the decision head "trades" if its flat share is below 0.9 and its net day mean is above always_long's on
  both seeds. Either outcome is read with rule C7 before the next arm.

## Round 4 (written after round 3 was read, before R7-R9 ran): H13 + H14 (owner 2026-12-06: "start H13 and H14 together")
Same fold, seeds 0 / 1, artifact and budget as round 3; every arm is R5 plus the modular preset `tail4` (each tower
also reads the last 4 bars of the scaled input, beside the detached h: H14). Only the decision loss differs:
- **R7:** `payoff` at bar 5 (a 20 h hold, flat 0) + `path_direction` in return units (`scale` 0.0134 = the mean |r1|
  of the artifact, flat 0).
- **R8:** R7 with `payoff.relative` true (the bar-5 move minus its timestamp mean: market-neutral).
- **R9:** R7 without `path_direction`.
Readings (TEST, per seed):
1. H14: close / high / low rank IC of R7 against R5 (0.042, 0.10, 0.15) and R6 (0.070, 0.47, 0.52).
2. H13: the decision book per arm: trades per day, long share, net per trade over the 5-bar hold (round trip 0.0016),
   hit, win / loss ratio. Compared with always_long over the same hold and with the round-3 tail books (R6 top 1 %
   |mu|, which flipped sign between seeds).
- **Accept (a look):**
  - H14 holds if R7's high and low rank IC are at least 0.35 on both seeds, and its close is not below R5's.
  - H13 holds for an arm if it trades on 1-30 % of rows and its net per trade is above 0 on BOTH seeds.
  - The path term helps if R7 beats R9 on net per trade on both seeds.
  - Relative beats absolute if R8 beats R7 on both seeds.

## Round 5 (written after round 4 was read, before M1 / M2 ran): the coin's surprise, risk-sized, at maker cost
Owner 2026-12-06: "lower the weight of the targets the model predicts easily"; the costs are maker (0.0002 per side,
round trip 0.0004). Round 4 showed the decision head buys volatility after a rise, and a top-sigma placebo does
better (docs/results/mx-real-4h-003.md). Same fold, seeds 0 / 1, 100000 rows, 8 epochs; both arms on P4's trunk
recipe (transformer d128 x 4, lr 1e-4 cosine, EMA 0.999), branched + `tail4`. The trunk is the same in both arms of
a seed (only the trunk objective reaches it), so each branch is compared on its own:
- **M1:** stored labels; decision = R7's (payoff bar 5 + path_direction in return units), maker cost.
- **M2:** close mean / evidence / confidence trained on `(y - timestamp mean) x w`, w = mean(s) / s, s = exp(the
  trunk's predicted log difficulty) (`target_options` relative + risk_scaled); decision = payoff alone at bar 5,
  relative and risk-sized (`risk_scaled`), maker cost.
Readings (TEST, per seed; every book over the 5-bar hold, net of 0.0004):
1. Mean branch: rank IC of mu against the raw label and against the relative risk-scaled label, M2 against M1.
2. A market-neutral book from mu: long the top 10 %, short the bottom 10 % of each timestamp, each position sized
   w; against the same book from the placebos (predicted sigma, |asym|, the 1-day return, random).
3. The decision books: trades per day, long share, relative net per trade risk-sized, hit, win / loss; against
   the placebo books of the same size.
- **Accept (a look):**
  - The owner's label idea holds if M2's market-neutral mu book is above 0 net and above every placebo book, on both
    seeds, and M1's is not.
  - M2's decision holds if it trades on 1-50 % of rows and its relative risk-sized net per trade is above 0 and
    above every placebo of the same size, on both seeds.
  - Expected for M1's decision: again a long volatility bet that does not beat the top-sigma placebo.

## Round 6 (written after round 5 was read, before W1 / W2 ran): does M2's selective decision book hold across folds?
Round 5 (docs/results/mx-real-4h-004.md): M2's decision head, kept to its top 1-10 % per timestamp by |p_long -
p_short|, made +0.08 to +0.29 % per trade net of maker cost (relative, risk-sized, 5-bar hold) on TEST and VAL, both
seeds, and beat random books; on VAL (falling) it beat the top-risk placebo, on TEST (rising) it only matched it.
That selection was found by looking at TEST, so it is a hypothesis now, fixed here:
- **The book:** per timestamp, the rows in the top 5 % of |p_long - p_short|, side = sign; each position sized
  w = mean(s) / s over the fold's TEST rows (s = exp(predicted log difficulty)), clamped [0.2, 5]; 5-bar hold;
  round trip 0.0004 x w. Relative = the 5-bar move minus its timestamp mean (a hedge with the equal-weight market).
- **W1:** M2's recipe (`docs/jobs/modular-rolling-w1-001.json`), 7 folds of the expanding walk-forward, seeds 0 / 1.
- **W2:** W1 with the decision payoff absolute (risk-sized, not market-neutral): the only change. Read with the
  same book, relative and absolute.
- **Accept (a look):** W1 holds if, on both seeds, the relative book is above 0 net in at least 5 of 7 folds, its
  pooled per-day mean is above 0 with a 90 % bootstrap interval over days above 0, and the pooled book is above the
  top-risk-long and random placebos of the same size. Market-neutral training matters if W1's relative book beats
  W2's on both seeds; if W2's absolute book holds the W1 rule, the unhedged book is the simpler candidate.

## Round 7 (written while round 6 ran, before J1 / J2 ran): H23, what the trunk learns from
Rounds 4-5 (docs/results/mx-real-4h-003.md, -004.md): the branched trunk, trained by difficulty alone, gives the
transformer a close rank IC of 0.047-0.058 against 0.065-0.074 when every loss trains it (P4). The decision head reads
h; a trunk that also holds the direction signal may give it a better h. Code: `TrainSettings.trunk_joins`
(trainer.objectives._join_trunk): the named objectives merge into the trunk's, and the audit still checks that no
other branch reaches the trunk. The joined towers need `trunk_grad` > 0.
- **J1:** W1 + `trunk_joins` [mean.high, mean.low, mean.close], `towers.mean.trunk_grad` 1: the trunk learns from
  difficulty + every mean / rank loss; uncertainty, confidence and the decision stay isolated.
- **J2:** W1 + `trunk_joins` [decision], `towers.decision.trunk_grad` 1000: the trunk learns from difficulty + the
  payoff. Measured on the CI fixture (`readers/gradscale.py`) (model presets branched + tail4 at their default widths, after one epoch): the payoff's trunk gradient norm is
  4e-4 against the difficulty's 0.5 and each rank term's 0.4-1.1, so the scale 1000 puts it on the same footing
  (it scales only the gradient into the trunk; the decision head's own update is unchanged).
- Each arm differs from W1 in one thing: which loss besides difficulty trains the trunk. 7 folds x seeds 0 / 1, read
  with round 6's book and rules (`readers/read_r6.py`).
- **Accept (a look):** an arm is better than W1 if its pooled relative book (round 6's fixed book) is above W1's on
  both seeds and holds round 6's accept rule. J1 also reports the close rank IC (expected >= 0.06 if the trunk holds
  the direction signal again). If J1's IC rises but its book does not, the decision head does not use what the
  ranking puts in h (the head reads h; the cause is in the head or its loss, not the trunk).
- **Order:** read round 6 first. If W1 fails round 6 on both seeds in more than 2 folds per seed, the failure is read
  (C7) before J1 / J2 run; J1 / J2 may still run, since they ask a separate question (does the trunk help the head).

## Round 8 and the owner's delegated decisions (written 2026-12-07, before round 6 folds 3-6 and round 7 were read)
The owner delegated three decisions (2026-12-07). The priority is a profit after cost that is stable across folds and
seeds, not the hit rate. Each decision is fixed here before the evidence is read.

- **O-9 (trunk isolation), decided by round 7's rule as written.**
  - If J1 or J2 is better than W1 on both seeds, the rule is relaxed and the better of them becomes the base recipe:
    `trunk_joins` is allowed and the base job sets it.
  - The tie-break between J1 and J2 is the higher pooled relative book, the mean of the two seeds.
  - If neither is better, O-9 stays as it is and W1 is the base.
- **H24 (O-8, round 8): the close heads on the 20 h relative label.**
  - The arm is the base recipe + `target_options.close.path_bar` 5. The close mean, rank, evidence and confidence
    terms train on `path_close[:, 4] x 100` (the 5-bar move in the stored label's unit; `y_close_reg` is
    `path_close[:, 0] x 100` on this artifact, checked on 200000 rows), relative and risk-scaled as in the base.
  - It is the only change: the high / low heads keep their 4 h labels, and the selection stays `val_rank_ic_min_reg`
    (on the stored 4 h labels; a known mismatch, kept so the arm differs in one thing).
  - 7 folds x seeds 0 / 1, read with round 6's book and rules.
  - Accept: better than the base if its pooled relative book is above the base's on both seeds and holds round 6's
    accept rule.
  - Also reported (not judged): the close rank IC against the relative 5-bar move, against the base's.
- **H25 (a longer input window): built only if the evidence asks for it.** Today's input is 32 bars of 4 h (5.3 days,
  18 features). A new artifact is built if both hold:
  - (a) the base's relative book holds round 6's accept rule, or is above 0 in at least 5 of 7 folds on both seeds
    (there is an edge to extend);
  - (b) its margin leans on the longest context it has: within-timestamp Spearman of the margin with ret_1d >= 0.40
    in at least 5 of 7 folds on both seeds (`read_r6.py`, "margin~ret_1d").
  - Then the window is 96 bars (16 days: three times today's, enough for a 1-2 week move), with the same features,
    and the arm is the base recipe on it, the only change. Otherwise H25 is not built, and the reason is written in
    the round's results note.

## Round 8 as run (written 2026-12-07 after round 6 was read, before round 7 was read and before H24 / H25s ran)
Two changes to the section above, each with its reason. Neither makes a claim easier to pass: one moves the base to
the arm that passed, the other replaces a build with a cheaper test that can still order it.
- **The base recipe is W2, not W1.** The section above named W1 the base, written before round 6 was read. Round 6
  (`docs/results/mx-real-4h-005.md`): W1 fails round 6's accept rule (seed 0's interval reaches -0.03 %, seed 1's
  pooled book is -0.03 % a day); W2's relative book holds it on both seeds and is above W1's on both. The owner asked
  for H24 to differ from the BEST recipe in one thing: that is W2. O-9 is still decided by round 7 against W1, as
  written (J1 / J2 are W1 copies, so W1 is their control). If a J arm wins, W2 + its join is a later arm.
- **H24** = `docs/jobs/modular-rolling-h24-001.json`: W2 + `target_options.close.path_bar` 5, the only change. Read
  and judged as above, with W2 in place of the base.
- **H25: the 96-bar artifact is not built now; a 16-bar arm (H25s) asks the same question first.** Both conditions
  above hold (W1 above 0 in 6 / 5 of 7 folds; margin~ret_1d +0.44..+0.64 in all 7 folds of both arms and seeds), but
  on reading, (b) does not measure what it was written for: ret_1d is the last 6 of the 32 bars, so a margin that
  leans on it shows the model uses the last day, not that it lacks older context. The 96-bar build is also not a
  cut: `preprocessing_output_1` was converted from the TF project's data, so a longer window means rebuilding the
  18 features from raw candles. The cheap test of "does the window length matter":
  - **H25s** = `docs/jobs/modular-rolling-h25s-001.json`: W2 on the same artifact cut to its last 16 bars (close and
    volume re-scaled over the 16 bars, exactly as a 16-bar build would; `readers/crop_window.py`), the only change.
  - **Read:** the older bars carry signal if W2's pooled relative book is above H25s's on both seeds AND H25s fails
    round 6's accept rule. Then the 96-bar artifact is built (next round). Otherwise (H25s holds the rule or is at
    or above W2 on a seed) the longer window is not built, and the reason is written in the results note.
- H24 and H25s run in parallel on one runtime (two processes), 7 folds x seeds 0 / 1, read with `readers/read_r6.py`.

## Round 9 (written 2026-12-07 after round 6 and its concentration / streak readings, before W3 / W2b ran)
Runs on a third runtime (the owner's account, its own Drive). Its `preprocessing_output_1` has the same fingerprint
(`b1b981d1...`) as the one rounds 6-8 use, and `art1_path` is built from it the same way, so W3 / W2b are comparable
with W2.
- **W3** = `docs/jobs/modular-rolling-w3-001.json`: W2 with the decision payoff unit-sized (`risk_scaled` false), the
  only change. Why: the unit-size BOOK beat the risk-sized one on both arms and seeds (`mx-real-4h-005.md`), and the
  sizing w = mean(s) / s lets one low-s coin (TRX) carry or sink a fold.
  - Read with round 6's book as written (risk-sized, so the book is the same and only the training differs) and with
    the unit book.
  - Better than W2 if its pooled relative book is above W2's on both seeds and holds round 6's accept rule.
  - Also reported (not judged): no5 and the share of the fold P&L from the most traded coin, against W2's.
- **W2b** = `docs/jobs/modular-rolling-w2b-001.json`: W2 on seeds 2 / 3, the only change.
  - W2 holds on 4 seeds if seeds 2 and 3 each hold round 6's accept rule. If either fails, W2's pass on seeds 0 / 1
    is written as seed luck, and the base recipe is judged again on all four seeds pooled.
- Secondary reading for rounds 7-9 (pre-registered from round 6's streak reading, which found it): the relative book
  restricted to streak >= 1 (the coin was already picked on the same side at the previous 4 h bar), by
  `readers/streak_r6.py`. It repeats if, on the new runs, streak >= 1 has a higher relative P&L per trade than streak 0
  on every arm-seed and its pooled day CI is above 0 on W2b's seeds.

## Round 9 follow-up (written 2026-12-07 after W2b's reading, before `readers/seeds4.py` was run)
W2b failed round 6's accept rule on both its seeds (seed 2: +0.67 % a day [-0.10, +1.48], 5 / 7 folds; seed 3: +0.25 %
[-0.54, +1.06], 4 / 7). As written in round 9, W2's pass on seeds 0 / 1 is seed luck, and the base recipe is judged
again on all four seeds pooled. How, fixed here before any number of it is computed (`readers/seeds4.py`):
- **avg4 (the judged reading):** the four seed books side by side, a quarter of the capital each (the day P&L is the
  mean of the four seeds' day P&L, a seed with no trade that day counting 0). W2 holds on four seeds if avg4 holds round
  6's accept rule: >= 5 / 7 folds above 0, the pooled day CI above 0, above the top-risk placebo (avg4 risk) and the
  random book.
- **ens4 (a new candidate, no training):** one book from the mean decision margin of the four seed models on the same
  (coin, time) rows, and the mean s for the 1 / s size; round 6's book otherwise. Why: the seeds differ much more than
  the arms do (seed 3 +0.25 against seed 0 +1.19 % a day), so the variance across seeds is the obstacle now, and the
  mean of several seeds is the usual cure. ens4 is adopted as the book of the base recipe if it holds round 6's accept
  rule. It is read on the same seeds that showed the problem, so it is confirmed only on new seeds (the next W2 runs,
  e.g. round 10's W2w seeds 0 / 1 are not enough alone: two seeds make a weak ensemble).
- Printed, not judged: ens4's absolute, no5, unit and streak >= 1 / new books, and the correlation of the seed margins.
- The streak rule (round 9's secondary) is judged as written from `streak_r6.py` on W3 and W2b, not from ens4.

## Round 10 (written 2026-12-07 before the wide artifact was built or W2w ran): does the edge survive a wider universe?
The owner asked to apply the suggestions (2026-12-07). The main obstacle in round 6 is concentration: without its
fold's 5 most traded coins W2's book is below 0, with about 23 coins a timestamp.
- **Data:** `readers/wide_4h.json` = the build settings stored in `preprocessing_output_1` (`meta.pkl`
  `data_settings`), with only the coin list changed: the 23 + the earliest-listed non-sealed coins, 120 in all
  (`readers/wide_cfg.py`; listing date = the first candle in the owner's 4 h cache). Candles from data.binance.vision,
  1 h, resampled to 4 h as before. Sealed coins and the time seal are applied by the build as always. Path labels K = 5.
  - Part of the change, by construction: the cross-asset channels (breadth, MOM_ORTH_NATR) are computed over the wider
    universe; the coin set is chosen by listing date, not by later performance.
- **W2w** = `docs/jobs/modular-rolling-w2w-001.json`: W2 on that artifact, the only change (`top_coins` 100 keeps the
  100 coins with the most train rows of each fold). 7 folds x seeds 0 / 1, read with round 6's book and rules.
- **Accept (the concentration test):** the edge survives a wider universe if, on both seeds, the relative book holds
  round 6's accept rule AND `no5` (the book without the fold's 5 most traded coins) is above 0 pooled.
  - If the relative book holds but no5 does not, the edge is still a few coins' and the wide universe did not cure it.
  - If the relative book fails, the 23-coin edge does not carry to a wider universe (a selection effect of the 23).
- Also reported (not judged): the per-trade P&L against W2's (the book now holds about 5 coins a timestamp, W2's
  1-2), the most-traded coin's share of the fold P&L, and the streak reading (round 9's secondary rule).

## Round 11 (written 2026-12-07 after round 8 was read, before `readers/books_r11.py` was run): book choices, no training
Round 8's reading found, outside its arms:
- the decision margin's within-timestamp rank IC against the relative 5-bar move is about 0 (-0.003 .. -0.006 a fold
  on average);
- the close mean `mu` has +0.035 .. +0.047, above 0 in 27 of 28 fold-seeds of W2 / H24.

So the head that ranks the cross-section is not the one traded. Round 9 named the cause of W2's seed spread: the top-5 %
cut on near-equal margins. Two book choices are read on W2's four seeds (0 / 1 from `modular-rolling-w2-001`, 2 / 3 from
`modular-rolling-w2b-001`), the same outputs, no new training. Fixed here before any number of it is computed:
- **Common to every book:** round 6's book otherwise: 5-bar hold, relative 5-bar move, size w = clip(mean(s) / s, 0.2,
  5), maker 0.0004 x w a trade, the day P&L as in `seeds4.py`; judged on **avg4** (the four seed books side by side, a
  quarter of the capital each).
- **mu5:** the top 5 % per timestamp by |mu - mean_t(mu)| (the close mean, centred within the timestamp); the side is
  the sign of the centred mu. The only change from the base book is the score that ranks and signs.
- **m10 / m20:** the base margin book with the top 10 / 20 % instead of 5 %, each position sized w x 0.05 / Q (the same
  capital as the 5 % book). The only change is the cut.
- **mu10:** mu5 with the 10 % cut, sized as m10 (printed, judged only if mu5 and m10 both pass).
- **Accept:** a book replaces the base book if its avg4 holds round 6's accept rule (>= 5 / 7 folds above 0, the pooled
  day CI above 0, above its own top-risk placebo and a random book of the same cut and long share) AND its pooled avg4
  is at or above the base book's (+0.78 % a day, `logs_round9/seeds4.txt`) AND its seed spread is smaller. The seed
  spread is the standard deviation over the 4 seeds of the pooled day mean.
  - Two books passing: the higher pooled avg4.
  - The choice is confirmed on new seeds (round 10's W2w outputs are a different universe, so they are not a
    confirmation of this one; read them too, printed).
- Printed, not judged: per seed, per fold; no5 of each book; the long share; mu's rank IC per fold.

## Round 12 (written 2026-12-07 after rounds 8 and 11 were read, before either artifact was built): the 96-bar window
Round 8 (`docs/results/mx-real-4h-008.md`): W2 is above H25s (16 bars) on both seeds and H25s fails, so as written
the older bars carry signal and the 96-bar artifact is built.
- **Data:** `readers/run_round12.sh` builds two artifacts with `readers/w96_cfg.py`.
  - Both use the 23-coin artifact's own data_settings and round 10's raw 1 h candles; only the 4 h window differs.
  - **w96** is 96 bars (16 days). **w32** is 32 bars, the same build path, so it is the control.
  - Round 10's check showed this source rebuilds the 23-coin features to within 1e-3, the cross-asset channels
    included when the coin set is the same; `check_w32.txt` / `check_w96.txt` show it again.
  - The close / volume channels are scaled over the window, so w96's differ by construction.
- **Arms** (W2's job, only `artifact` changed; seeds 0-3, the fast path of the speed plan):
  - **W32r** on w32. The control: the same model on the rebuilt data. If its avg4 falls outside round 9's W2 avg4
    interval ([+0.004, +1.54]), the rebuild is not the same data and W96 is judged against W32r only (as below
    anyway).
  - **W96** on w96.
- **Accept:** the longer window is better if all three hold:
  - W96's avg4 holds round 6's accept rule (>= 5 / 7 folds above 0, the pooled day CI above 0, above the top-risk
    placebo and the random book);
  - W96's avg4 is above W32r's;
  - W96's per-seed pooled book is above W32r's on at least 3 of the 4 seeds.
  - Then W96 becomes the base recipe. Otherwise the base keeps 32 bars, and the 16-bar loss of round 8 is read as
    "32 is enough".
- Printed, not judged: no5, the margin's and mu's rank IC by fold, the long share.

## Round 13 (written 2026-12-07 before any unseen-coin prediction was made): W2's models on coins they never saw
The owner asked (2026-12-07) to test the trained W2 on coins it has not seen. Round 6-11 found the book concentrated in
a few coins (no5 < 0 on every seed). This round asks whether what W2 learned is a rule about market behaviour or a fit
to its 23 coins. No training: `readers/run_round13.sh` (`readers/unseen_coins.py`).
- **Models:** W2's 7 fold x 4 seed models (seeds 0 / 1 from `modular-rolling-w2-001`, 2 / 3 from `-w2b-001`).
  - Each is rebuilt on the 23-coin artifact: its scalers are fitted on the fold's train rows, as in training.
  - Its best-epoch weights are loaded, as W2's own test used them.
  - **Check (a stop, not a reading):** the restored model re-predicts W2's saved test table to within 1e-3 on every
    float column, or the round stops.
- **Data:** round 10's wide artifact (the same 1 h candles and build settings, 119 coins), the fold's own test
  timestamps.
  - **old:** the 23 seen coins. This is the control for the wide build, whose cross-asset channels (breadth,
    MOM_ORTH_NATR, MKT_CORR_60) see 119 coins.
  - **new:** the 96 coins W2 never saw, as their own cross-section (the relative inputs and the top-5 % book are
    taken within them).
- **Reading:** `seeds4.py` (avg4, the judged book; round 6's book unchanged), `read_r6.py` per seed, `conc_r6.py`.
- **Rules:**
  - **old is usable as a control** if its avg4 is inside round 9's W2 avg4 interval ([+0.004, +1.54] % a day).
    Otherwise the wide build itself moves the model, and "new" is reported but not read as a coin test.
  - **W2's edge transfers to unseen coins** if new's avg4 holds round 6's accept rule: >= 5 / 7 folds above 0, the
    pooled day CI above 0, above the top-risk placebo (avg4 risk) and the random book (ens4 rand).
  - If old holds and new fails, the edge is a property of the 23 coins (a selection or memorised effect); the next
    step is then training on the wide universe (round 10's W2w), not more arms on the 23.
- Printed, not judged: no5 and the long share on new, the per-trade P&L (new's book holds about 5 coins a timestamp,
  W2's 1-2), the margin's rank IC by fold.

## Round 10 as run (written 2026-12-07 before any W2w fold was read)
The first W2w run lost its outputs: its runtime died at about 17:40 UTC, and Drive kept only the writes it had synced
(3 of 14 fold-seeds). W2w runs again as `docs/jobs/modular-rolling-w2w-002.json`. It is the same data, recipe and
seeds; only the speed path changes: 2 worker processes, the compiled forward + loss, no battery tables (the readers use
the test table and the day panel). The round 10 rules are unchanged. The 3 kept folds of the first run are not used.

## Round 14 (written 2026-12-07 before the anchored artifact was built): close / volume scaled by the trailing year
The owner proposed (2026-12-07) that per-sample scaling may hide patterns: each window is scaled by its own
statistics, so two neighbouring samples with the same raw values can look different. The fix: scaling parameters from
a full year, passed on once a day.
- **What changes:** of the 18 channels, only close (price_level) and volume (log_volume) are scaled by the window
  itself (`data/scaling.py`); the other 16 are fixed per-bar maps and do not change.
  - New build option `ScalingSettings.anchor_days` = 365. Both channels take the coin's robust median / IQR over the
    365 UTC days before the row's own day (the volume on log1p).
  - The statistics are updated once a day: every row of a day shares them, and nothing of that day is used.
  - A row with less history than one window keeps its window's statistics.
  - The labels (and `base_params`) are unchanged.
- **Data:** `readers/run_round14.sh` rebuilds the 23-coin artifact from round 10's raw candles with this option only
  (`w96_cfg.py OUT 32 PATH 365`). Path labels K = 5.
  - Check, `logs_round14/check.txt`: every other channel equals the 23-coin artifact to 1e-3, as round 10's rebuild
    did. Otherwise stop.
- **Arm Y365:** W2's job on it, the only change in the data (the fast path: workers, compiled loss; round 10 as run
  showed it keeps the recipe). 7 folds x seeds 0 / 1, read with `read_r6.py`.
- **Accept:** Y365 is better than W2 if its pooled relative book is above W2's (round 6: +1.19 / +0.99 % a day) on
  both seeds AND it holds round 6's accept rule. Because W2's seeds 0 / 1 were its best (round 9), a pass is not
  adopted until seeds 2 / 3 run and its avg4 is above W2's (+0.78 %).
  - A fail on both seeds (below W2 on both) means the per-window scaling is not what holds the model back.
  - In between (above on one seed) is not a pass; it is written as such.
- Printed, not judged: no5, the streak split, the long share, the margin's rank IC by fold.

## Round 15 (written 2026-12-07 before any side book was computed): long-only, short-only and split books
The owner asked (2026-12-07) whether separate long and short models would be better. The free question first: does
each side of W2's decision margin earn on its own? No training: `readers/books_side.py` on W2's four seeds (the same
rows as round 11).
- **Books** (round 6's sizing, 5-bar hold, maker 0.0004 x size; the same capital as the base book):
  - base: top 5 % per timestamp by |margin|, side = its sign (round 6);
  - long5: the top 5 % by margin, long only (margin > 0);
  - short5: the bottom 5 % by margin, short only (margin < 0);
  - split: the top 2.5 % long + the bottom 2.5 % short, each side with its own cut.
- **Rules** (avg4 = the four seed books side by side):
  - **The short side has an edge of its own** if short5 holds round 6's rule: >= 5 / 7 folds above 0, the pooled day
    CI above 0, above its random book (random positions with the same long share). Only then is a short head or model
    worth an arm.
  - **long5 replaces base** if it holds round 6's rule and its avg4 is at least base's (+0.78 %).
  - **split replaces base** under the same condition.
  - If short5 fails and long5 holds, the recommendation is a long-only book, and no short model.
- Printed, not judged: the same books on round 13's old / new groups, and the per-seed spread.

## The judged book is split (owner 2026-12-07, written before any Y365 or W2w-002 result)
Round 15 found split (the top 2.5 % long + the bottom 2.5 % short of the decision margin, each side with its own
cut; `readers/books_side.py`) better than round 6's book on W2: avg4 +0.95 % [+0.26, +1.67], 6 / 7 folds, seed sd
0.09. The owner adopted it ("ثبت المقسم"). From here on:
- **Every arm is judged on split** with round 6's rule (>= 5 / 7 folds above 0, the pooled day CI above 0, above the
  random book), on the pooled avg of its seeds. The base book is still printed, so the record stays comparable.
- **Y365 (round 14):** better than W2 if its split book is above W2's split on both seeds 0 / 1 (+1.02 / +0.82 % a day)
  AND its avg2 split holds the rule. Seeds 2 / 3 before adoption, as written in round 14.
- **W2w-002 (round 10):** the edge survives the wide universe if its avg2 split holds the rule AND split no5 (the book
  without the fold's 5 most traded coins) is above 0 pooled. Round 10's other readings are unchanged.
- Both are read with `books_side.py OUT OUT` (a 2-seed study passes its folder twice).

## Round 15b (written 2026-12-07 before it ran): split under the battery's conditions
The owner asked why the battery was not used. It ran on W2's four seeds and says "not tradable" on 27 of 28
fold-seeds, but it reads `mu` (the mean head), ranked over the whole fold, on the coin's own move, at 0.16 % a round
trip. Our book reads the decision margin within a timestamp, on the move relative to the market, at 0.04 %. Two of
those differences are risks for split, read here with `books_side.py` (no training):
- **abs 0.0004:** the coin's own 5-bar move, no market hedge assumed (split holds both sides, so it is partly hedged
  by construction).
- **abs 0.0016:** the same at the battery's taker cost.
- **split is tradable as a book** if `abs 0.0004` holds round 6's rule on avg4. If it holds only on `rel`, the profit
  needs a market hedge whose cost is not counted, and that hedge must be costed before any money use.
- **The cost margin:** if `abs 0.0016` also holds, the edge survives taker fills; if not, split needs maker fills,
  and round 13's fill / miss reading (fills adversely selected on small coins) must be repeated on the 23.

## Round 16 (written 2026-12-07 after Y365 seeds 0 / 1 were read, before Y365b or Y365w ran)
Y365 passed round 14's rule on split (seeds 0 / 1 +1.29 / +1.16 % a day, above W2's +1.02 / +0.82; avg2 +1.23 %
[+0.38, +2.07], 7 / 7 folds). Round 14 adopts a pass only after seeds 2 / 3. And round 10's question (does the
edge survive a wider universe?) is now asked of Y365. W2w-002 was stopped in its first fold (nothing of it was read);
its job stays as the W2 control, not run now. `readers/run_round16.sh`:
- **Y365b:** `docs/jobs/modular-rolling-y365b-001.json` = Y365 with seeds 2 / 3.
  - **Adopt Y365** if the four-seed split book (Y365 seeds 0-3, `books_side.py` rel 0.0004) holds round 6's rule
    and its avg4 is above W2's split avg4 (+0.95 %).
- **Y365w:** `docs/jobs/modular-rolling-y365w-001.json` = W2w-002's job (119 coins, top_coins per fold) on the wide
  artifact rebuilt with `anchor_days` 365 (checked against the wide artifact: only close / volume may differ).
  - **The edge survives the wide universe** if its avg2 split holds round 6's rule AND split no5 is above 0 pooled
    (round 10's rule, on the judged book).
- Printed for both, not judged: split under the battery's conditions (abs 0.0004, abs 0.0016) and the battery itself
  (`battery_restore.py`).

## Round 17 (written 2026-12-07 before it ran): five merges from the forest, free readings on Y365's tables
Source: `docs/audit/2026-12-07-forest/FOREST_MAP.md`, section 3 (A-E). No training. Reader:
`readers/forest_merges.py` on Y365's four seeds (`modular-rolling-y365-001` seeds 0 / 1, `-y365b-001` seeds 2 / 3).
The split book, sizing, cost and pooled-day statistics are those of `books_side.py` (rel, maker 0.0004 unless named).
avg4 = the four seed books side by side; a "per-trade" number is the mean over trades of side x move (gross) or
size-weighted net, pooled over seeds and folds.
- **A. The panel as a second opinion.** The panel run is `panel-rolling-001` (the owner's; GRU, relative inputs,
  rank_ic, 8 h label); its test frames are concatenated over folds per seed (panel seed = Y365 seed mod 2) and joined
  to Y365's test rows on (time, coin). Panel score = its `mu` centred within the timestamp, ranked among the joined
  coins. A split trade *agrees* when the panel ranks the coin in the upper half (long) or lower half (short).
  - Printed: the share of Y365 rows joined; the mean per-timestamp rank correlation of the panel score and the margin;
    the panel's own rank IC on the 5-bar relative move of the 23.
  - **The panel adds** if, pooled over avg4, the agreeing trades' gross per trade is above split's by >= 0.03 %, the
    disagreeing trades' below split's, and agree > disagree on >= 5 / 7 folds.
- **B. Breadth timing from our own margin.** breadth_t = the mean decision margin of the 23 coins at timestamp t.
  Basket move = the equal-weight mean of the coins' 5-bar move (abs) from t.
  - Printed: the per-fold time-series rank correlation of breadth_t and the basket move, and a timing book: long the
    basket when breadth_t is above its trailing 30-day median (causal), flat otherwise, 0.0004 per round trip,
    against always-long on the same timestamps.
  - **Breadth times the market** if the correlation is > 0 on >= 5 / 7 folds avg4 AND the timing book's pooled day
    mean minus always-long's has a 90 % CI above 0.
- **C. A longer hold.** split held 10 and 20 bars (`fwd(j, k)`, relative), each trade's size scaled by 5 / k (the same
  capital as the 5-bar book), at 0.0004 and 0.0016.
  - **A longer hold pays** if split at 0.0016 holds round 6's rule (>= 5 / 7 folds, CI > 0) at k = 10 or k = 20.
  - Printed: the gross per trade at k = 5 / 10 / 20 (the forest says the gross grows with the horizon).
- **D. An uncertainty filter.** split, keeping a trade only when its `y_close_difficulty` is below the timestamp's
  median over the 23 coins.
  - **The filter helps** if its gross per trade is above split's by >= 0.03 % AND its pooled day mean holds round 6's
    rule.
- **E. Short exits by range.** split's short side, closed early when the coin's low over the 5-bar path reaches
  entry x (1 - x * R), x = 0.5 and 1, where R = the coin's trailing 14-bar mean of (fut_high - fut_low) (causal;
  `fut_low` chained bar by bar). The exit is at that level, else at the 5-bar close; the relative move subtracts the
  timestamp's mean 5-bar move.
  - **The short side becomes a source** if short5 with the exit (rel, 0.0004) holds round 6's rule pooled avg4
    (short5 alone was -0.04 % in round 16).
- Nothing here changes the adopted model; a pass names a training arm or a book change for the next period, and that
  arm is pre-registered on its own.

## Round 17b (written 2026-12-07 after round 17 was read, before this ran): the panel as a second book
Round 17 found the panel's score (`panel-rolling-001`) negatively correlated with Y365's margin and ranking the 23
coins by itself (IC > 0 on 28 / 28 fold-seeds), while agreement selected the weaker split trades. Here the panel is a
book of its own, beside split. Reader: `readers/panel_sleeve.py`, Y365 seeds 0-3 with panel seed = seed mod 2.
- **P:** the panel's own split book on the coins it scores: long the top 2.5 %, short the bottom 2.5 % of its centred
  mu per timestamp (`books_side.sides(..., "split")` on the panel score), sized, held and costed as split (rel,
  0.0004, 5 bars).
- **H:** half of split plus half of P (each at half its capital), the same total capital as split.
- **P is a book** if it holds round 6's rule on avg4.
- **H is better than split** if H holds round 6's rule AND its pooled day mean / day sd (the Sharpe of the day
  series) is above split's by >= 10 %. Printed: the correlation of P's and split's day P&L, per fold and pooled, and
  P at taker cost.

## Round 18 (written 2026-12-07, for the next GPU period; nothing of it has run): train for the hold that pays
Round 17: Y365's split book held longer earns more gross per trade (5 / 10 / 20 bars: +0.18 / +0.24 / +0.32 %), but
at taker cost it fails round 6's rule at every hold (4 / 7 folds at 10 and 20 bars). The model was trained for 5 bars.
Two arms, each one change from Y365 (seeds 0 / 1, the fast path, run side by side on one GPU,
`readers/run_round18.sh`):
- **H10:** `docs/jobs/modular-rolling-y365h10-001.json`: `payoff.bar` 10 on `y365_23_path10`.
- **H20:** `docs/jobs/modular-rolling-y365h20-001.json`: `payoff.bar` 20 on `y365_23_path20`.
- Both: embargo 4D (a 20-bar label ends 3.5 days after its timestamp; the test windows are unchanged).
- The artifacts: rebuilt 2026-12-07 by `readers/prep_y365_23.sh` (305 007 rows, the same check as round 14's).
Reading: `books_side.py OUT OUT rel COST HOLD` with HOLD = the arm's bar (each trade sized x 5 / HOLD).
- **An arm is tradable at taker cost** if its avg2 split at 0.0016 holds round 6's rule (>= 5 / 7 folds, CI > 0,
  above random).
- **An arm beats Y365 at its own hold** if its avg2 split at 0.0016 is above Y365's at the same hold, on both seeds.
  Y365's seeds 0 / 1 at 10 and 20 bars are read by the same reader, so the comparison is like for like.
- Printed:
  - maker 0.0004;
  - abs (no hedge) at 0.0016;
  - no5;
  - gross per trade;
  - the battery (`battery_restore.py`; it reads `mu` at 4 h, so it does not judge the hold).
- If an arm passes, seeds 2 / 3 run before adoption (round 16's practice).

## Round 17c (written 2026-12-07 before it ran): are split's maker fills adversely selected?
Round 15b's open question 1 (round 13: on unseen small coins the filled maker orders lost and the missed ones earned).
Reader: `readers/split_fill.py` on Y365's four seeds, the definition of `read_r6.py`:
- A split trade **fills** if the next 4 h bar trades 5 bp through the entry (long: fut_low <= -0.0005; short:
  fut_high >= +0.0005). Otherwise it is a **miss**.
- The move is the same 5-bar relative move from the entry close, at 0.0004.
- **The maker assumption holds for split** if the filled trades alone hold round 6's rule (avg4: >= 5 / 7 folds,
  CI > 0).
- If they do not, split is tradable only with taker entries, i.e. it is judged at 0.0016 (round 17: it fails there
  at 5 bars).
- Printed: fill share, the miss book, the filled trades' gross per trade against split's.

## Round 17d (written 2026-12-07 before it ran): more models together, and the opposing tendency as its own book
Owner 2026-12-07: "two opposing features may both be added: in the end we will have more than one model and more than
one way to filter and trade". Rounds 17 / 17b: the 23 coins hold continuation in the margin's tails and reversal in
the panel's body. Reader: `readers/ens_books.py` on Y365's four seeds (no training).
- **E (the seed ensemble):** the four seeds' decision margins averaged per row (the four models as one), then split.
  - Holds: 5 / 10 / 20 bars, each trade sized x 5 / hold.
  - Costs: 0.0004 and 0.0016.
  - **The ensemble is better** if E at 5 bars, 0.0004, is above the avg4 of the single seeds (+1.23 %) with round 6's
    rule.
  - **The ensemble is tradable at taker** if E at 0.0016 holds round 6's rule at any hold.
- **R (the reversal body):** the panel's centred mu (`panel-rolling-001`, seed 0, on the rows it scores), long the top
  20 % and short the bottom 20 % per timestamp.
  - Holds: 5 / 10 / 20 bars, sized x 5 / hold and x 0.025 / 0.20 (the capital of split), at 0.0004.
  - **The reversal body is a book** if R holds round 6's rule at any hold.
  - Printed: the day correlation of R with E, and E + R at half capital each.
- These readings use one fold-pooled CI per line. With six E lines and three R lines, a pass is read with that
  multiplicity in mind: a pass on one hold alone is a candidate, not an adoption.

## Round 17e (written 2026-12-07 after 17d was read, before this ran): filters from the four models, judged at taker
17d: the seed ensemble (E) passed its rule (+1.32 % a day against +1.23 %, gross +0.191 % a trade), but no hold holds
round 6's rule at taker cost. Two filters that keep fewer, stronger trades. Reader: `readers/ens_filters.py`, Y365
seeds 0-3, no training.
- **C (consensus):** an E split trade is kept only when >= 3 of the 4 seeds, each on its own margin, put the coin in
  the same split tail at that timestamp.
- **K (conviction):** an E split trade is kept only when its |ensemble margin| is above the median |ensemble margin|
  of E's own trades over the trailing 30 days (causal, the current timestamp excluded).
- Holds: 5 / 10 / 20 bars, sized x 5 / hold.
- **A filter makes the book tradable at taker** if it holds round 6's rule at 0.0016 (>= 5 / 7 folds, CI > 0) at any
  hold. Six lines are judged (two filters x three holds); a single pass is a candidate for seeds 4+ or a fresh period,
  not an adoption.
- Printed: the same at 0.0004, the trade count and the gross per trade against E's.

## Round 17f (written 2026-12-07 after 17e was read, before this ran): is the conviction filter real?
17e: K, the ensemble split book with the conviction filter (|margin| above the trailing 30-day median of the book's
trades), held round 6's rule at taker cost at 10 bars (+0.568 % [+0.07, +1.05], 6 / 7) and at 20 bars (+0.497 %
[+0.11, +0.89], 6 / 7), gross +0.47 / +0.68 % a trade. Six lines were judged, so it is a candidate. Reader
`readers/ens_robust.py` (Y365 seeds 0-3, no training), each at 10 and 20 bars, 0.0016 unless named:
- **placebo:** E's trades thinned at random to K's count per timestamp-day (50 draws). **K beats chance** if its
  pooled day mean is above the 95th percentile of the draws at both holds.
- **no5:** K without the fold's five most traded coins. **K is not a few coins** if no5 > 0 pooled at either hold.
- **abs:** K on the coin's own move (no hedge), taker. **K needs no hedge** if it holds round 6's rule at either hold.
- **per seed:** K built from each single seed's margin (its own split and its own trailing median). **K holds per
  model** if >= 3 of 4 seeds are above 0 pooled at 10 bars.
- Printed, not judged:
  - the window 15 / 60 days and the threshold quantile 0.67 (sensitivity);
  - K's long / short split.
- **K becomes the judged candidate book** (for round 18 and the next training) if it beats chance, needs no hedge, and
  holds per model. no5 decides whether the next step is the universe (Y365w) or the book.

## Round 17g (written 2026-12-07 after 17f was read, before this ran): K on models that did not find it
17f: K beat its placebo at both holds (10 bars: +0.568 % against a p95 of +0.506 %; 20 bars: +0.497 % against
+0.412 %). It held with no hedge (abs +0.96 / +0.73 %, 6 / 7) and per seed (4 / 4 above 0 at 10 bars). no5 is about 0
(-0.09 / +0.04 %): still a few coins, with TRX in every fold's five. By 17f's rule, **K is the candidate book**. It was
found on Y365's tables after five readings, so it is confirmed only on models that took no part in finding it.
`readers/ens_filters.py` unchanged, taker 0.0016:
- **W2 (round 6's model, the 23 coins without the yearly scale; four seeds, `modular-rolling-w2-001` /
  `-w2b-001`):** **K holds on W2** if K at 10 or 20 bars holds round 6's rule (>= 5 / 7 folds, CI > 0).
- **Round 18 (H10 / H20, two seeds each, when they finish):** **K holds on a model trained for the hold** if H10's K
  at 10 bars, or H20's K at 20 bars, holds round 6's rule. Read with `ens_filters.py OUT OUT` (a two-seed ensemble).
- Printed: E and C on the same tables, and every other hold.

## Round 17h (written 2026-12-07 after 17g's W2 part was read, before Y365c trained): K on fresh Y365 seeds
17g on W2: K at taker did not hold round 6's rule (10 bars +0.238 % [-0.21, +0.70] 6 / 7; 20 bars +0.152 % 3 / 7).
It did raise the gross per trade as on Y365 (10 bars +0.225 → +0.357 %; 20 bars +0.253 → +0.426 %). The filter's
mechanism transfers; its level above taker cost is not yet shown off the tables it was found on.
- **Y365c:** `docs/jobs/modular-rolling-y365c-001.json`, Y365 with seeds 4 / 5. It is trained on the CPU runtime
  (`readers/run_cpu_job.sh y365c-001`: device cpu, no compile) and read with `ens_filters.py OUT OUT` (a two-seed
  ensemble).
- **K holds out of sample** if its K at 10 or 20 bars, taker, holds round 6's rule.
- **K is adopted as the judged book** only if it holds on Y365c AND on at least one of round 18's arms (17g).
- Printed:
  - E at maker, against Y365's avg4 split (a reproduction check of the recipe on new seeds);
  - the six-seed ensemble (Y365 + Y365c), read once both exist.

## Round 17i (written 2026-12-07 23:35 UTC, before it ran): the cost of a book that nets overlapping trades
Every book so far charges a full round trip on every entry. A coin that stays in the tail for several bars is then
closed and reopened at every bar on paper, while a real account holds it. `readers/netted.py` rebuilds E and K
(17e's definitions, unchanged) as a portfolio: the position in a coin at bar t is (5 / k) x the sum of the sized
entries of the last k bars (k = the hold), the bar P&L is position x the bar's move (relative to the 23-coin mean, and
abs), and the cost is half a round trip x |change of the position|. Read on Y365 (four seeds) and W2 (four seeds).
- **Check first:** the netted book's gross P&L (no cost) is within 10 % of the per-trade book's gross; otherwise the
  reader is wrong and nothing below is read.
- **Printed:** turnover of the netted book / turnover of the per-trade book, per book and hold.
- **Netting changes the taker verdict** if a book that fails round 6's rule at taker per trade holds it netted (E at
  5 / 10 / 20 bars on Y365; K at 10 / 20 on W2). This is a cost-accounting change, not a new signal: it would make
  netted taker the judged cost for every book from here on (both kept in the tables).
- K on Y365 netted is printed but is not a test (K was found on those tables).
- **Amendment (2026-12-07 23:40 UTC, after the first run, before any verdict was read):** the check failed. The
  first `netted.py` held a constant notional per bar (rebalanced each bar) instead of units: its gross fell short of
  the per-trade gross by 3-10 % at 5 / 10 bars and 22 % at 20 bars (the winners' growth in a held position is lost).
  That run is discarded. `netted.py` v2 holds units: each trade enters at its notional and exits at its grown value
  k bars later, so the gross is the per-trade gross by construction; the netted cost is half a round trip x |net flow
  per coin and bar| (entries minus exits). The P&L is marked to market bar by bar (the hedge of the relative book
  marked the same way). Check: the marked gross summed over all days within 3 % of the per-trade gross. The rule
  above is unchanged, judged on the marked netted line.

## Round 17j (written 2026-12-07 23:45 UTC after 17i was read, before this ran): the account curve of the candidate
17i (v2): netting cuts the turnover to 0.65 / 0.77 / 0.86 of the per-trade book (5 / 10 / 20 bars) but changes no
taker verdict (Y365 E5 netted +0.55 % [-0.36, +1.48] 7 / 7; W2 K10 +0.27 % [-0.23, +0.83]). Marked to market, the
day series of the same P&L is noisier than the per-trade series (which puts a k-bar trade on its entry day): Y365 K20
rel at taker goes from [+0.11, +0.89] to [-0.07, +0.96] netted. The marked series is the account's real day P&L,
and its days are autocorrelated (positions held over days), so an iid day bootstrap is too narrow for it.
`readers/netted.py` saves its day series (third argument); `readers/account.py` reads them:
- For every line: a moving-block bootstrap 90 % CI (blocks of 10 days, within each fold's series, pooled), the max
  drawdown of the cumulative sum of day P&L (per fold and pooled), the worst calendar month, and days above 0.
- **K stays the candidate** only if Y365's K, marked and netted at taker, at 10 or 20 bars (rel or abs), keeps a
  block-bootstrap CI above 0 and >= 5 / 7 folds. Otherwise the candidate is withdrawn until a model raises the base
  (round 18, Y365c), and the next judged line is the marked netted one.
- Printed as reference: E5 maker marked (the adopted book), and W2's lines.

## Round 17k (written 2026-12-07 23:52 UTC after 17j was read, before this ran): drawdown control on capital
17j: K10 rel at taker, marked and netted, holds (+0.59 % [block +0.12, +1.21], 6 / 7), but at 1x coin-leg exposure its
max drawdown (40 %) is close to a year of its return (45 %); the adopted E5 maker book has 54 % against 28 %.
`readers/combo.py` reads 17j's day series (`days_y365.parquet`), divides each by its mean gross exposure (from
`netted_y365.txt`), and reads, on Y365:
- **M (mix):** half E5 rel maker + half K10 rel taker (both marked, netted).
- **V (volatility target), causal:** a book's day P&L times min(2, s* / s30), where s30 is the standard deviation of
  its own day P&L over the trailing 30 days (shifted one day) and s* the expanding median of s30 up to that day.
  Applied to E5 maker, K10 taker and M.
- **Calmar** = (mean day P&L x 365) / max drawdown of the pooled curve.
- **M holds** if its Calmar is above both parts' and its block CI is above 0 with >= 5 / 7 folds.
- **V holds** if it raises the Calmar of at least two of its three books and keeps their block CI above 0.
- Printed: the day correlation of E5 maker and K10 taker; the same lines on W2 (reference, not judged).

## Round 17l (written 2026-12-07 23:55 UTC after 17k was read, before this ran): hold while the model agrees
17i: the tails persist (netting removes 35 % of the 5-bar turnover), and 17e: the gross per trade grows with the
hold. Every book so far exits at a fixed time. `readers/dynamic.py` reads, on Y365's four-seed ensemble (17d's E):
- **D (dynamic exit):** a coin enters on E's split side; one position per coin; it is held while the coin's ensemble
  margin keeps the entry's sign (**D0**) or while the coin stays in its side's outer 20 % of the timestamp's margin
  ranks (**D20**), and at most 30 bars; a new signal on the held side keeps the position, on the other side it closes
  and reverses. **DK0 / DK20:** the same with entries from K (17e) only.
- The position is sized at entry (17d's difficulty size), held in units, marked bar by bar; the relative book hedges
  the position's current value against the 23-coin mean each bar; cost = half a round trip x (entry notional + exit
  value); per capital = divided by the mean gross exposure of the coin legs (as 17k).
- **A D book holds** if at taker cost its block CI is above 0 with >= 5 / 7 folds and its Calmar per capital is above
  K10 taker's (1.12, 17k). Four lines are judged; a hold of one is a candidate, confirmed only on Y365c / round 18.
- Printed: mean hold in bars, trades, gross per trade, maker lines, and V (17k's volatility target) on each.

## Round 17m (written 2026-12-08 00:06 UTC after 17l was read, before this ran): is DK20 robust on Y365?
17l: DK20 (K's entries, held while the coin stays in its side's outer 20 % of the margin ranks, at most 30 bars)
holds at taker: +0.163 % a day per capital [block +0.065, +0.276], 7 / 7, Calmar 2.05. Four exits were judged, so
DK20 is a candidate. `readers/dynamic_robust.py`, Y365's four seeds, relative book, taker 0.0016, per capital (each
line divided by its own mean exposure):
- **Per seed:** DK20 built from one seed's margin (its own K). Holds if >= 3 of 4 seeds have day > 0 with >= 5 / 7
  folds.
- **Placebo:** E's entries thinned at random to K's count per timestamp-fold (30 draws), the same exit. Holds if
  DK20's day is above the placebo's p95.
- **Band and cap:** the keep band at 15 % / 25 %, the cap at 20 / 40 bars. Holds if all four stay above 0 with
  >= 5 / 7 folds.
- **DK20 robust** if all three hold. Printed, not judged: no5 (the five most-entered coins of each fold removed from
  the entries), long only, short only.

## Round 17n (written 2026-12-08 00:09 UTC after 17m was read, before this ran): where DK20's profit sits
17m: DK20 is robust on Y365 (per seed 4 / 4, above its placebo's max, band and cap stable), but without each fold's
five most-entered coins it is about 0 (+0.019 %, 3 / 7), and those are mostly the low-volatility coins (TRX, BNB,
XMR, ETH, BTC) that the difficulty size weights up to 5x. `readers/dynamic_coins.py`, Y365's four-seed ensemble,
DK20, relative book, taker:
- **Equal size (w = 1)** against the difficulty size: day per capital, block CI, folds, Calmar, and no5.
- Per coin: entries, net P&L share of the book, mean difficulty rank (1 = calmest), for both sizes.
- **The size is the cause** if the equal-size no5 has day > 0 with >= 5 / 7 folds. Otherwise the skill sits in a few
  coins whatever the size, and only more coins (Y365w) can spread it.
- Printed: the equal-size DK20 against 17l's rule (block CI > 0, >= 5 / 7, Calmar > 1.12).

## Round 17o (written 2026-12-08 00:17 UTC after 17n was read, before Y365c and round 18 finished): confirming DK20
17l-17n: DK20 holds on Y365 at taker (+0.163 % a day per capital [block +0.065, +0.276], 7 / 7, Calmar 2.05), is
robust there (17m), and its profit is spread over about 15 of 23 coins (17n). It was found on Y365's four seeds.
`readers/read_night.sh` (`dynamic.py` on every seed found) reads:
- **Y365c (seeds 4 / 5, a two-seed ensemble):** **DK20 is confirmed** if DK20 rel at taker holds 17l's rule there
  (block CI > 0, >= 5 / 7 folds, Calmar per capital > 1.12).
- **Round 18 (H10 / H20, two seeds each):** each arm read the same way; **DK20 transfers to a model trained for a
  longer hold** if it holds the same rule on at least one arm.
- **DK20 becomes the judged taker book** if it is confirmed on Y365c and transfers to one arm. Then the six-seed
  ensemble (Y365 + Y365c) is printed as the book to carry.
- Disclosure: fold 0 of Y365c was read once, as a dry run of the reader on seeds 4 / 5 (DK20 rel taker +0.100 % a day
  in that fold). Nothing else of Y365c or round 18 has been read.
- Two seeds are a weaker ensemble than four (17m: single seeds have Calmar 1.02-1.63 against 2.05). If Y365c fails on
  the Calmar alone, its six-seed ensemble is printed but does not count as the confirmation.

## Round 17p (written 2026-12-08 00:19 UTC, before this ran): two models as one (Y365 + W2, eight seeds)
The owner (2026-12-07): several models and several ways to filter may be combined. W2 and Y365 differ in one thing (the
yearly scale of close / volume); W2's DK20 at taker is weaker (+0.099 %, Calmar 0.95) than Y365's (+0.163 %, 2.05).
`readers/dynamic.py` on the eight seeds together (their margins averaged on Y365's rows), unchanged:
- **The two-model ensemble helps** if its DK20 rel at taker has a block CI above 0, >= 5 / 7 folds and a Calmar
  per capital above Y365's DK20 (2.05). Otherwise the weaker model dilutes the stronger, and models are combined only
  when they are about as good.

## Round 17q (written 2026-12-08 14:14 UTC after 17h / 17o were read, before H10 / H20 were read): DK20 at maker
17o: DK20 fails at taker on Y365c. At maker its Calmar per capital is above E5 maker's on all three models read:
3.29 / 1.95 (Y365, found there), 2.01 / 0.90 (W2), 1.62 / 1.14 (Y365c). `read_night.sh` (`dynamic.py`,
`combo.py`), unchanged, on each of round 18's arms (H10, H20) and later Y365w:
- **DK20 is the judged maker book** if, on at least two of H10 / H20 / Y365w, its rel maker line has a block CI above 0,
  >= 5 / 7 folds, and a Calmar per capital above the same model's E5 maker (combo.py's E5 line).
- Until then, E5 maker stays the adopted book. No taker book is a candidate.

## Round TF-1 (written 2026-12-08 15:19 UTC, before any result was seen): judging the TF project's results
The owner will run the reference TF project (`crypto-signal-prediction`) and hand over its results. They are judged by
the yardstick our books meet, fixed now:
- **Out of sample:** only periods not used to pick anything (quantile, side, score, threshold, coin list). A setting
  chosen on val is read on test only; a single split counts as one fold.
- **Cost:** net at maker (0.04 % round trip) and taker (0.16 %), on the turnover actually traded. The TF default
  (`market_neutral_report`, 0.08 %) is printed but decides nothing.
- **All coins:** a universe fixed before the test (e.g. top-N by liquidity at its start), not a selection of winners.
- **Market vs model:** the long-short (market-neutral) line decides; a long-only line counts only with its beta.
- **Target:** the score is close-referenced (`p_up_close` or a close return). `high_reg` / `low_reg` scores are not
  counted (their same-type reference is a known spurious correlation in the TF pipeline).
- **The rule:** the TF recipe beats ours if, at the same cost, its net per day per capital has a bootstrap CI above 0,
  it wins >= 5 / 7 folds (or the same share of its periods), and its Calmar is above our E5 maker (1.14-1.95) and
  DK20 maker (1.62-3.29).
- If it passes at taker, the difference between the two recipes (data, target, model) becomes the next training arm
  here. If it passes only at maker or only long-only, it is compared but changes no adopted book.

## Round 19 (written 2026-12-08 17:29 UTC, before any of it ran): train on every 16th timestamp, judge on every row
The owner (2026-12-08): new trainings use a stride of 16 for the training data and 1 for the test.
`split.train_stride` keeps every 16th TRAIN timestamp (all coins of it together); val and test keep every row
(`max_rows` null). Because the train set shrinks about 16 times, epochs go from 8 to 40 and patience from 3 to 6. The
best epoch is still chosen on val rank IC. Two jobs, seeds 0 / 1, read by `read_night.sh` unchanged:
- **Y365s16** (`modular-rolling-y365s16-001`, 23 coins) against Y365 (the same seeds and recipe, `max_rows` 100000).
  **Train stride 16 is kept as the default sampling** if Y365s16's lines below each have a block CI above 0, win
  >= 5 / 7 folds, and a Calmar per capital at least that of Y365c (the fresh-seed reference, not the seeds the books
  were found on):
  - E5 maker: Calmar 1.14;
  - DK20 rel maker: Calmar 1.62.

  Printed beside them, counted for nothing: E's gross per trade at 5 bars (Y365c +0.182 %) and the per-fold rank IC.
- **Y365ws16** (`modular-rolling-y365ws16-001`, wide artifact, `top_coins` 100, B-098) is read the same way.
  **The wide universe adds edge** if its E5 maker and DK20 maker lines hold the same three conditions. It is the
  first wide model trained without the smoke cap, so its failure is read with C7 before any wide arm follows.
- If Y365s16 fails and Y365 holds, stride 16 is not kept. The reading names the cause: fewer gradient steps
  (best epoch = last) or less information (best epoch early, val IC lower).
- **Amendment (2026-12-08 17:35 UTC, before any of round 19 ran):** the owner asked for a stride of 8, not 16. The jobs are
  `modular-rolling-y365s8-001` (Y365s8) and `-y365ws8-001` (Y365ws8) with `split.train_stride` 8. Everything else
  above is unchanged: epochs 40, patience 6, the rules and the references. Read "16" as 8 and "s16" as s8.

## Round 17q amendment (written 2026-12-08 18:14 UTC after H10 / H20 were read, before any of Y365ws8 was read)
Y365w (round 16's wide model at the smoke cap) was never trained, so 17q's third model does not exist.
- **Y365ws8 stands in for Y365w in 17q.** It is the same recipe on the same wide artifact (`top_coins` 100), with no
  smoke cap and `train_stride` 8.
- The rule is unchanged: DK20 rel maker has a block CI > 0, >= 5 / 7 folds and a Calmar per capital above Y365ws8's own
  E5 maker line.
- H10 passes 17q and H20 fails (`docs/results/mx-real-4h-018.md`). **DK20 is the judged maker book only if Y365ws8
  passes.** Otherwise E5 maker stays the adopted book.

## Round 19b (written 2026-12-08 18:37 UTC after Y365s8 was read, before Y365s8b ran): E5 maker on fresh stride-8 seeds
Y365s8 (seeds 0 / 1) fails round 19 on DK20 alone. Its DK20 rel maker has a Calmar of 0.59 against 1.62. Its E5 maker
is the best E5 line read so far: +0.208 % a day [block +0.124, +0.307], 6/7, Calmar 2.08, against Y365's four seeds at
+0.149 % and Calmar 1.95 (`docs/results/mx-real-4h-019.md`). It was found on two seeds, so it is confirmed on two
others.
- **Y365s8b** (`docs/jobs/modular-rolling-y365s8b-001.json`) is Y365s8 with seeds 2 / 3 and nothing else changed. It is
  read by `read_night.sh s8b` and, together with Y365s8, as `s8x4` (four seeds).
- **Stride 8 becomes the training sampling of the E5 maker book** if both of these hold:
  - Y365s8b's E5 maker line has a block CI > 0, >= 5 / 7 folds and a Calmar >= 1.14 (Y365c, the fresh-seed
    reference of round 19);
  - the four-seed s8x4 E5 maker line has a Calmar >= 1.95 (Y365's four seeds, `mx-real-4h-016.md`).
- Printed beside them, counted for nothing:
  - E's gross per trade at 5 bars;
  - DK20 rel maker;
  - E5 at taker (`ens_filters.py`);
  - the per-fold rank IC.

## Round X1 (written 2026-12-08 20:16 UTC before any feature was computed): inputs not derived from the coin's candles
The owner (2026-12-08): add inputs that do not come from the coin's own candles. Data (`docs/audit/2026-12-08-external-
features/fetch_vision.py`, data.binance.vision, USD-M) on the 23 coins of the y365_23 artifact:
- funding (monthly files);
- the 5-minute metrics (daily files from about 2021-12).

`screen_x1.py` reads them on a 4 h grid. A value at time t uses only records stamped at or before t.

**Features:**
- **FUND:** the last funding rate known at t.
- **FUND_CHG:** FUND minus the funding rate three settlements earlier.
- **OI_CHG_4H, OI_CHG_24H:** the log change of open interest (contracts) over 4 h and 24 h.
- **TOP_LS:** the log of the top-trader position long / short ratio. **TOP_LS_CHG_24H** is its 24 h change.
- **ACC_LS:** the log of the global account long / short ratio. **ACC_LS_CHG_24H** is its 24 h change.
- **TAKER_4H:** the mean log taker buy / sell volume ratio over the last 4 h. **TAKER_24H** is the same over 24 h.

**The target:**
- the 5-bar (20 h) forward log return from t, minus the 23-coin mean at t;
- the price is the metrics' mark-price proxy (open-interest value / open interest).

**The statistic:**
- a Spearman IC per timestamp, across coins, on timestamps with at least 15 coins valued;
- averaged over each fold's TEST window (the seven windows of `modular-rolling-y365s8-001`, 2023-01-05 to
  2026-06-18);
- pooled as the mean of the seven fold means, with t taken over the seven fold means.

**S1, a feature passes if all three hold (either sign):**
- the same sign in >= 5 / 7 folds;
- |pooled IC| >= 0.015;
- |t| >= 2.

**S2 (after S1, on the four-seed test tables of Y365s8 / Y365s8b):**
- the feature's IC after removing the rank of the model's close margin (the partial IC) has the same sign as in S1 in
  >= 5 / 7 folds;
- only features passing S1 and S2 go into one training arm, Y365s8 plus those inputs, pre-registered on its own.

Printed, counted for nothing:
- the IC on 2022 (before the first test window);
- the IC of the market-wide means (mean FUND, total OI_CHG_24H, mean TAKER_24H) against the 23-coin basket's next
  5-bar return, for the market-timing model.

About 11 features are screened, so a single pass can be luck. That is why S1 asks fold consistency and t >= 2, and S2
must hold too.

## Round X1 arm (written 2026-12-08 21:45 UTC, commit 2e0235a, before the artifact was built or any arm trained)
S1 and S2 passed for FUND and TOP_LS, both contrarian (`docs/results/x1-external-features-001.md`). One training arm
tests whether the model uses them.
- **The artifact `y365_23_x1`** is y365_23_path5 plus three channels on every window bar
  (`python -m nig_timenet_torch.data.external_channels`):
  - `fund_8h`: the last settled funding rate at the bar's close, in bp per 8 h, clipped at +-30, / 10;
  - `top_ls`: log top-trader position long / short ratio, from a record stamped 5 min to 1 h before the bar's
    close, clipped at +-2; 0 where unknown (before 2021-11-01, gaps);
  - `ext_ok`: 1 where `top_ls` is known.
  - The scaling is fixed, not fitted on any split, so no fold leaks. This replaces the "train-scaled" of the
    round X1 section: a fixed scale needs no per-fold statistic.
- **The arm X1x4** = `modular-rolling-y365x1s8-001` (seeds 0 / 1) and `modular-rolling-y365x1s8b-001` (seeds 2 / 3):
  Y365s8 / Y365s8b with this artifact and nothing else changed. It is judged against s8x4 (Y365s8 + Y365s8b, the
  same four seeds at stride 8), read by `read_night.sh x1x4` like s8x4.
- **X1 passes** if the four-seed E5 maker line has all of:
  - a block CI > 0 and >= 5 / 7 folds positive;
  - a Calmar >= 1.14 and a mean per day >= +0.166 % (s8x4's own, `mx-real-4h-019.md`);
  - and the Calmar is at least 1.3 x s8x4's (>= 1.48), so seed noise alone does not pass it.
- **If X1 passes**, it is confirmed at stride 1 on four seeds against Y365's (Calmar 1.95) before adoption (owner,
  2026-12-08). If it fails, it is READ (rule C7) before anything else: the per-fold rank IC against s8x4 (the
  metrics exist only from 2021-11, so fold 0 trains on 14 months of them), and the partial IC of FUND / TOP_LS on
  X1x4's own margin (S2's script): if that stays as in S2, the model did not use the inputs.
- Printed beside them, counted for nothing: E's gross per trade at 5 bars, DK20 rel maker, E5 at taker, the
  per-fold rank IC.

## Round C1 (written 2026-12-08 21:58 UTC, commit 5b1e5a8, before it ran at 21:59): is the adopted book a public pattern? (owner question)
The owner asked whether the adopted book (E5 split at maker on Y365's four seeds) relies on plain patterns that
institutions or whales trade away. Earlier readings say it earns continuation in the cross-sectional tails of 23
large coins over 20 h, a published short-term momentum effect. `readers/c1_crowding.py Y365_OUT Y365B_OUT` tests
it with no training.
- **The rule books are built exactly like E5:**
  - split: the top 2.5 % of the timestamp long and the bottom 2.5 % short;
  - a 5-bar hold on the centred move, at maker 0.0004;
  - ranked by a rule instead of the margin and sized by the realized 30-bar sd.
- **The rules:**
  - past 1-bar, 6-bar and 30-bar return;
  - last-bar asymmetry;
  - realized 30-bar sd.
  - Each rule's sign, continuation or reversal, is picked per fold on that fold's VAL frame.
- **E5 is printed twice:**
  - with its own model sizing, which is the book as adopted;
  - with the same realized-sd sizing as the rules (E5_sd).
- **The book is called exposed to a public pattern if either holds:**
  - the best rule's mean day is >= 70 % of E5_sd's;
  - the alpha of E5 (model sizing) regressed on all five rule books has a 90 % block-bootstrap CI that holds 0.
- **Then it is not traded with money** until a model adds what the rules lack. The X1 arm, inputs not taken from
  the candles, is the first candidate.
- Printed, counted for nothing:
  - the fold trend of E5 and of the best rule;
  - E5's P&L by decision hour, with the share at the funding settlements (00 / 08 / 16 UTC);
  - the margin's rank correlation with each rule.
- Not covered: the adverse selection of maker fills by year (17c's split_fill.py pooled it), capacity and impact.
- The day P&L here is on ens_books' scale: the day sum of the trades. Only ratios and CIs are compared, not the
  account's +0.149 % a day.

## Round C1b (written 2026-12-08 22:28 UTC before it ran): how concentrated is E5's profit? (owner request)
The owner asked for four measurements of E5 (round 17d's four-seed split book at maker, the line C1 read), made by
`readers/c1b_concentration.py Y365_OUT Y365B_OUT`:
- each coin's share of the profit;
- E5 without the 5 coins with the largest profit. They are picked with hindsight over all folds, the worst case.
  - "cut" removes their trades.
  - "rerank" lets the book pick among the other 18 coins, as a book would that never had them.
- E5 without the best 5 % of its days, and without the worst 5 %;
- the share of the best 10 days in the total.

**E5 is called robust to concentration if all three hold:**
- the rerank line without the top 5 coins has a 90 % CI > 0 and >= 5 / 7 folds;
- without the best 5 % of days, the mean day stays > 0 with a 90 % CI > 0;
- the best 10 days hold < 50 % of the total.

**If one fails, it is named as the book's risk.** The book is then not traded with money before a sizing or a
universe rule that holds out of sample is pre-registered.

## Round C1c (written 2026-12-08 22:42 UTC before it ran): every signal, per coin (owner request; a description, no rule)
The owner asked for each coin's profit when every signal of the model is traded, not only E5's pick. The reader is
`readers/c1c_per_coin.py` on Y365's four seeds.
- The decision probabilities are averaged over the seeds. Every row is traded two ways:
  - argmax: long, short, or no trade when flat is the largest;
  - sign of the margin, every row.
- Each trade is held 5 bars, a new one every bar. It is costed at maker and at taker, on the coin's own move (abs)
  and on its move against the 23-coin mean (rel).
- It decides nothing. It shows where the model's signals earn and lose, coin by coin.

## Round X2 (written 2026-12-08 23:09 UTC before it ran): a TOP_LS overlay on E5, no training
X1's arm left TOP_LS's information outside the margin (partial IC -0.032, `docs/results/x1-arm-001.md`).
`readers/x2_overlay.py` asks whether that information is in E5's tails.
- **E5** is round 17d's book, on Y365's four seeds.
- **The overlay X2** keeps a trade only on the side of crowding:
  - a long only when the coin's TOP_LS ranks in the lower half of its timestamp;
  - a short only when it ranks in the upper half;
  - a row without TOP_LS keeps its trade.
- **The placebo** drops as many of E5's trades at random, 200 draws.
- **X2 passes** (maker, day P&L on ens scale, Calmar = mean x 365 / max drawdown of the pooled curve) if all hold:
  - a 90 % CI > 0 and >= 5 / 7 folds;
  - a Calmar >= E5's own;
  - a Calmar above 90 % of the placebo draws, so it is not a thinner book's luck.
- Printed, counted for nothing:
  - the same on s8x4;
  - X2 at taker.
- If X2 passes on Y365, it is the candidate filter for paper trading, and R1 is read with it too.

## Round R1 (written 2026-12-08 23:09 UTC before it ran): the decision head trained on the relative move
C1c and X1 name one cause: the decision head trains on the absolute 5-bar move, so it leans long and learns the
market's direction, while E5 earns the relative move of the extremes.
- **R1x4** = `modular-rolling-y365r1s8-001` (seeds 0 / 1) and `-y365r1s8b-001` (seeds 2 / 3): Y365s8 / Y365s8b
  with `decision_options.payoff.relative: true` and nothing else changed. It is read by `read_night.sh r1x4` and
  judged against s8x4 with X1's rule.
- **R1 passes** if the four-seed E5 maker line (combo, per capital) has all of:
  - a block CI > 0 and >= 5 / 7 folds;
  - a mean >= +0.166 % a day and a Calmar >= 1.48 (1.3 x s8x4's 1.14).
- **If R1 passes**, it is confirmed at stride 1 on four seeds against Y365's Calmar 1.95, and X1's inputs are tried
  on it.
- **If it fails**, it is read: the long share of the argmax signals (C1c's 57 %) and the margin's IC.
- Printed, counted for nothing:
  - E's gross per trade;
  - K10 at taker;
  - E5 at taker.

## Round C1d (written 2026-12-08 23:17 UTC before it ran): E5's long leg and short leg apart (information)
The owner asks how much E5's longs and shorts each earned, and whether a better relative target keeps some coins
from moving the others. `readers/c1d_sides.py` on Y365's four seeds (stride 1) prints:
- each leg (long, short, both) on rel and abs, at maker and taker: day P&L, CI, folds, Calmar, gross per trade, hit;
- the market's own move on each leg's trades;
- how far one coin moves the timestamp mean, and E5 graded on median-centred and leave-one-out-centred moves
  (evaluation only).
Nothing is adopted or dropped on it. If one leg holds the edge, or if mean centring is moved by single coins,
it names the target of the next decision-payoff arm after R1.

## Round X3 (written 2026-12-08 23:45 UTC before it ran): crowding as a book of its own
The owner: "crowding can be a book of its own". X1 found TOP_LS's cross-sectional IC with the next 5-bar relative
move at -0.026, 7/7 folds. X2 found that it pulls against E5's momentum tails, so it is tried beside E5, not inside it.
`readers/x3_crowd_book.py`, model-free, on the 23 coins of the vision panel (price = open-interest value / open
interest, as screen_x1).
- **X3**, the one judged book. Per 4 h bar of the fold test windows:
  - long the 3 coins with the lowest TOP_LS, short the 3 with the highest, 0.5 / 3 each (gross 1, net 0);
  - a held coin stays while it ranks within 6 of its end;
  - the signal is read one bar (4 h) before the trade;
  - P&L = weights x next bar's return - 0.0002 per side x turnover (maker);
  - flat on bars with fewer than 15 coins known.
- **X3 passes as a book** if, per capital, all hold:
  - a block CI > 0 and >= 5 / 7 folds;
  - a Calmar >= 1.0;
  - a Calmar above 90 % of 50 placebo draws (TOP_LS shuffled across coins within each bar).
- **X3 joins E5 as a second book** if it passes, and the 50 / 50 mix of E5 (Y365 four seeds, maker, netted and
  marked, per capital) has a Calmar above E5's own over the same days.
- Printed, counted for nothing:
  - X3 at taker;
  - its long and short legs;
  - no buffer, K 1, K 5, lag 0, lag 6;
  - FUND, and TOP_LS + FUND;
  - X3 in 2022, before the folds. TOP_LS was screened on the fold windows, so 2022 is its only unscreened year.
- **Amendment (2026-12-09 00:08 UTC, after X3 ran, so it is information, not a rule):** the within-bar shuffle
  placebo trades every bar (turnover ~ 8x X3's), so fees alone put every draw near Calmar -0.28. X3 beating it says
  little. `readers/x3_check.py` prints X3's exact Calmar (the printed 1.00 is rounded at the threshold) and a
  placebo that permutes TOP_LS's coin names once per draw over the whole sample, keeping persistence and turnover.

## Round R2 (written 2026-12-09 00:35 UTC before it trained): the relative decision payoff centred on the median
R1 failed (`docs/results/r1-relative-decision-001.md`). Its named cause: the mean-centred payoff teaches the head the
cross-section's skew. Graded on the median-centred move, R1's E5 loses 54 % of its P&L. The owner asked
(2026-12-08) for a relative target where some coins do not move the others.
- **R2x4** = `modular-rolling-y365r2s8-001` (seeds 0 / 1) and `-y365r2s8b-001` (seeds 2 / 3): R1's jobs with
  `decision_options.payoff.relative: "median"` and nothing else changed. Run by `readers/run_roundr2.sh` and read
  by `read_night.sh r2x4` and `c1d_sides.py`.
- **R2 passes** with R1's rule against s8x4 (four-seed E5 maker, combo, per capital):
  - a block CI > 0 and >= 5 / 7 folds;
  - a mean >= +0.166 % a day and a Calmar >= 1.48.
- **If R2 passes**, it is confirmed at stride 1 on four seeds against Y365's Calmar 1.95, and `clip_mad` is tried
  on it.
- **If it fails**, it is read with c1d_sides against R1 and s8x4: the legs, the argmax shares, the margin IC, and the
  gap between the mean- and median-graded P&L.
- Printed, counted for nothing:
  - the gap between the median-graded and mean-graded E5 (R2 removes the skew artefact if they agree within 20 %);
  - K10 at taker;
  - E5 at taker.

## Round R2r (written 2026-12-10 16:00 UTC, after R2 was read, before this book was computed): E5 without the sign rule
R2 failed (`docs/results/r2-median-decision-001.md`). Its margin ranks the coins the right way (IC +0.032, 7/7 folds),
but it is positive on 98.5 % of rows, so E5's split rule (short only when m < 0) finds almost no shorts.
`readers/e5_rank.py` computes **E5-rank** on R2's four seeds (no training): per timestamp, long the top 2.5 % and short
the bottom 2.5 % of the margin, whatever its sign. Ens scale (the day sum of the trades), the reader of C1d.
- **E5-rank on R2 passes** at maker if all hold:
  - a CI > 0 and >= 5 / 7 folds;
  - a mean >= s8x4's E5 on the same scale (+1.378 % a day);
  - a Calmar >= 1.3 x s8x4's (1.3 x 1.07 = 1.39).
- **If it passes**, it is the book of a stride-1, four-seed confirmation of R2. The rank rule must then also hold
  there against Y365's E5 (Calmar 1.77 on this scale).
- Printed, counted for nothing:
  - the legs;
  - taker;
  - the same rank book on s8x4, Y365 and R1 (where the margin's IC is negative, so it is expected to lose).

## Round R3 (written 2026-12-10 16:20 UTC before it trained): a zero-mean, bounded relative payoff
R2's named cause: the median-centred label is not zero-mean (crypto's right skew), so the head learned "always long"
(98.5 %) and E5 lost its shorts. Its margin still ranked the coins the right way (IC +0.032, 7/7). The owner's
question (2026-12-08): a relative target where some coins do not move the others.
- **R3x4** = `modular-rolling-y365r3s8-001` (seeds 0 / 1) and `-y365r3s8b-001` (seeds 2 / 3): R2's jobs with
  `decision_options.payoff.relative: "robust"` and nothing else changed. The payoff is:
  - the 5-bar move minus the timestamp median;
  - clipped at 3 x the timestamp's median |centred move|;
  - minus the mean of the clipped values.
  It is zero-mean in every timestamp, and no coin weighs more than 3 typical moves.
- Run by `readers/run_roundr3.sh` and read by `read_night.sh r3x4`, `c1d_sides.py` and `e5_rank.py`.
- **R3 passes** with R1's rule against s8x4 (four-seed E5 maker, combo, per capital):
  - a block CI > 0 and >= 5 / 7 folds;
  - a mean >= +0.166 % a day and a Calmar >= 1.48.
- **If R3 passes**, it is confirmed at stride 1 on four seeds against Y365's Calmar 1.95.
- **If it fails**, it is read with c1d_sides against R1, R2 and s8x4: the argmax shares, the margin IC, the legs.
- Printed, counted for nothing:
  - E5-rank on R3 (`e5_rank.py`);
  - K10 at taker;
  - E5 at taker.

## Round R3t (written 2026-12-10 17:15 UTC, after R3's combo was read, before this reading ran): where R3 loses
R3 failed (combo E5 +0.010 % a day, Calmar 0.06). Its margin ranks the coins better than any model so far (IC +0.054,
7 / 7), while E5's short leg wins 57 % of its trades and loses on average.
Hypothesis: the 3-MAD clip taught the head to ignore the tails, and E5 trades only the tails.
- `readers/r3_tails.py R3x4 -- s8x4` prints three things:
  - the centred 5-bar move and R3's own training label, per margin bucket (E5's two pools at the ends);
  - E5 graded on both;
  - per leg: win / loss, and the share of the loss from the moves the label clipped.
- **The hypothesis holds** when all three of these are true:
  - E5 graded on the robust label is > 0;
  - E5 graded on the centred move is < 0;
  - the short leg's loss share from clipped moves is > 0.5.
- **Otherwise** the cause is not the clip, and the note says so.
- Information only: no arm is adopted or dropped on it.

## Round XE (written 2026-12-10 16:50 UTC before it trained): our model with regime experts
The owner (2026-12-10): add the experts to our model. The competitive-experts session (branch `ccr-527b328f-uhycey`,
`competitive-experts-010.md`, `-011.md`) found that routing by the market's recent volatility keeps the model
calibrated where competitive routing did not. Its one-bar books did not survive cost there. Here they are placed in
our 5-bar model and judged with our book.
- **XEx4** = `modular-rolling-y365xes8-001` (seeds 0 / 1) and `-y365xes8b-001` (seeds 2 / 3): Y365s8 / Y365s8b
  (absolute payoff, as s8x4) plus presets `market` and `fixed3`:
  - three routed experts, each row assigned to the tercile of the market's recent volatility (`regime.channels [5]`
    = NATR_14, edges fitted on TRAIN), plus the shared expert;
  - every tower (mean, uncertainty, confidence, classification, decision) reads the experts' output `h.moe` and
    `x.tail`;
  - the experts belong to the trunk branch, trained by the trunk's own difficulty objective
    (`trunk_objective.reads_h: h.moe`). The isolation rule is kept: no tower pushes the trunk or the experts.
  - Nothing else changed.
- Run by `readers/run_roundxe.sh` after R3 finishes. Read by `read_night.sh xex4`, `c1d_sides.py` and `e5_rank.py`.
- **XE passes** with X1's rule against s8x4 (four-seed E5 maker, combo, per capital):
  - a block CI > 0 and >= 5 / 7 folds;
  - a mean >= +0.166 % a day and a Calmar >= 1.48.
- **If XE passes**, it is confirmed at stride 1 against Y365, and the experts are tried with the payoff that wins R3.
- **If it fails**, it is read with c1d_sides (legs, argmax shares, margin IC) and by volatility tercile.
  - Note (2026-12-10, written before XE trained): "by volatility tercile" is `readers/vol_tercile.py XEx4 -- s8x4`.
    It splits E5 maker per day by the market's trailing 14-day mean |1-bar return|, at the same edges for both
    models. It is information only.
- Printed, counted for nothing:
  - E5-rank;
  - K10 at taker;
  - E5 at taker.

## Round W128 (written 2026-12-10 19:40 UTC before it trained): window 128 at stride 1, logret_std against Y365
The owner (2026-12-10): two arms on a 128-bar window at stride 1, one scaled as "std" (the owner's answer:
`logret_std`), one as Y365. Both artifacts are built from the new raw feature store (`data.feature_store`, source kind
"store") by `readers/w128_cfg.py`: the 23 coins and 18 features of y365_23_path5, the 4 h window 32 -> 128, path
labels K = 5.
- **Y128** = `modular-rolling-y128-001` (seeds 0 / 1): Y365's job (stride 1, max_rows 100000, 8 epochs, patience 3)
  on `w128_y365_path5` (close / volume scaled by the coin's trailing 365 days, as Y365).
- **L128** = `modular-rolling-l128-001` (seeds 0 / 1): the same job on `w128_logret_path5`. Here price_norm_mode is
  "logret": the close is the log return against the previous close, with no window scale. The modular stem
  standardises every channel with TRAIN statistics (its default `input_scaler: train_std`), which is the TF
  `logret_std`. Volume keeps the per-window log standardisation. Nothing else changes.
- The reference is **Y365x2** = `modular-rolling-y365-001` (the same seeds 0 / 1, the same job, window 32). It is read
  by the same `read_night.sh` in the same run.
- A confound known before training: the store computes the cross-asset columns (MKT_BREADTH_24, MOM_ORTH_NATR) over
  its 119 coins, not over the 23. So Y128 against Y365x2 changes the window AND these two columns. L128 against Y128
  changes only the scaling.
- Run by `readers/run_roundw128.sh`. Read by `read_night.sh l128 / y128 / y365x2` and `c1d_sides.py`.
- **The scaling question (L128 against Y128)**, two-seed E5 maker, combo, per capital:
  - the arm with the higher Calmar wins if its block CI > 0 and it has >= 5 / 7 folds;
  - if neither holds both, neither scaling is better at 128 bars.
- **The window question (each arm against Y365x2)**, with X1's rule:
  - block CI > 0 and >= 5 / 7 folds;
  - a mean >= Y365x2's and a Calmar >= 1.3 x Y365x2's.
  - Passing means the 128-bar arm is confirmed on seeds 2 / 3 before it is adopted.
- **If both fail**, each is read with c1d_sides (legs, argmax shares, margin IC) per fold, and the store confound is
  measured: the share of X values that differ by more than 1e-3 between a window-32 Y365 rebuild from the store and
  y365_23_path5.
- Printed, counted for nothing: K10 at taker, E5 at taker, seconds per epoch.

## Round SE (written 2026-12-10 22:05 UTC, before Y365d trains and before any group below is read): how many seeds the standard model needs, at window 32
The owner (2026-12-10): the seed ensemble first, then back to window 32. The question: from how many seeds on does the
book's verdict stop depending on which seeds were drawn (rounds 9, 17h and 19b each reversed on fresh seeds)?
- The seeds: the Y365 recipe at window 32, stride 1, artifact y365_23_path5: Y365 (0 / 1), Y365b (2 / 3), Y365c
  (4 / 5), and **Y365d (6 / 7, `docs/jobs/modular-rolling-y365d-001.json`, trained in this round)**. Same job
  otherwise. The stride-8 and wide runs are not mixed in.
- A group of N seeds is read as one model: its decision margins averaged per row (the ensemble E of 17d), by
  `read_night.sh` on a folder of symlinks to the group's fold folders (`readers/run_roundse.sh`).
- Groups (disjoint at each N): N = 1: each seed; N = 2: {0,1} {2,3} {4,5} {6,7}; N = 4: {0-3} {4-7}; N = 8: all.
- Measured on each group: E5 maker, combo, per capital (as in X1 / W128): the day mean, its block 90 % CI, folds > 0,
  maxDD, Calmar.
- **Stable at N** if every disjoint group of size N has a block CI > 0 and >= 5 / 7 folds, and the largest Calmar
  among them is at most 1.5 x the smallest.
- **The standard model is the smallest stable N.** Its ensemble is the reference of the next arms (candle encoding,
  the rank loss on ranks, coin-routed experts), and every arm is trained and judged on that many seeds.
  - If N = 4 is not stable, the standard is the eight-seed ensemble, and before any new arm the folds where the two
    quads disagree are read (rule C7). No further seeds are trained without a new entry here.
- The eight-seed ensemble is also compared with the two-seed Y365x2 (E5 +0.134 %, Calmar 1.66). Printed, counted
  for nothing: the same lines for K10 taker and M.

## Round P0-1 (written 2026-12-11 00:46 UTC by the commit clock, before any of it was computed): does E5 maker survive the number of trials?
The priority plan (`docs/plans/2026-12-11-priorities.md`, P0-1; Manus's selection-bias point). The question: after
the many arms and books we tried, is E5 maker's Sharpe still above what the best of that many null trials would show?
- The measure: the Deflated Sharpe Ratio (Bailey and Lopez de Prado 2014) of the pooled per-capital day series of
  E5 maker (`E5_rel_mark_net_0.0004`, all seven folds), on the day files in `logs_night` (`readers/dsr.py`).
  - SR is per day, not annualised; skew and (non-excess) kurtosis of the same series; T = its day count.
  - The variance of SR across trials, V, is taken from every day file in `logs_night` and every book in it (E / K,
    5 / 10 / 20, rel / abs, mark / trade, gross / maker / taker): the broad set, so V is not understated.
  - SR0 = sqrt(V) x ((1 - g) PhiInv(1 - 1/N) + g PhiInv(1 - 1/(N e))), g = 0.5772.
- **N, the trial count, fixed now:** N = 100 (about 45 trained arms and rounds before SE, each reading a few books that
  are strongly correlated). Printed, counted for nothing: N = 10, 30, 300, 1000.
- **Survives selection** if DSR >= 0.95 at N = 100 for the reference group (the four-seed q0123, and Y365x2). If it
  fails, the next arms are judged against a higher bar: their own DSR at N = 100 + the arms tried since.
- Printed, counted for nothing: the same for each SE seed alone and for K10 taker.

## Round P0-3 (written 2026-12-11 at about 00:48 UTC, before it ran; committed with its results at 00:50, b95d98b): where seed 4 lost 56 % (a description, no rule)
The priority plan, P0-3. Seed 4's E5 maker drawdown (56.1 %) is about twice the other seeds' (28-34 %) at the same mean.
- Read: the drawdown window of s4 (peak day, trough day), each seed's and q0123's P&L over that window, per fold and
  month; the days in it where s4 loses most and what the other seeds did those days; the day correlation of s4 with
  the others inside and outside the window. Per capital, as combo.py.
- No rule: it tells whether the drawdown is one seed's bad bets (the others are flat there: an ensemble fixes it) or a
  market period every seed loses in, with s4 more exposed (an ensemble does not fix it).

## Round P0-3b (written 2026-12-11 00:52 UTC by the commit clock, before it ran): the shared tail days, by leg and market (a description)
P0-3's next hypothesis 1. On the four-seed ensemble (Y365 + Y365b, E5 = split, 5-bar hold, maker, the day sum of the
trades by entry day, as c1d_sides), `readers/tail_days.py`:
- the tail days: the worst 5 % of days of the two legs together; the share of their loss in each leg;
- the market that day (the mean of the coins' 4 h returns over the day's bars, summed) and its cross-section
  dispersion, on tail days against the rest; the day correlation of each leg with the market's move;
- predictability, causal at day level: the tail-day rate by quintile of the PREVIOUS day's market move, |move| and
  dispersion.
- No rule. It names a guard only if one leg carries >= 2 / 3 of the tail loss AND a previous-day quintile has a
  tail rate >= 2 x the base rate; such a guard is then pre-registered as its own round and judged at the P0-1 bar.

## Round P0-3c (written 2026-12-11 00:56 UTC by the commit clock, after P0-3b was read, before this ran): is E5 short the market's beta?
P0-3b: E5's tail days are market rallies (85 % up, mean +3.6 %), the long leg carries 71 % of their loss, and the day
P&L correlates -0.29 with the market's day move. Hypothesis: the dollar-neutral book is beta-negative (long low-beta,
short high-beta coins), and its tail is that beta, not its edge. `readers/beta_hedge.py` on E5 maker per capital
(the netted day files of `logs_night`) and the market's day move (the equal-weight mean of the coins' 4 h returns,
summed over the day, from the run's TEST panels):
- the full-sample regression P&L = a + b mkt: a, b and their t (printed, not used for the hedge: it sees the future);
- **the causal hedge**: each day's b from the previous 90 days only (OLS, >= 30 days, else 0), hedged P&L = P&L - b mkt
  - |b_t - b_{t-1}| x 0.0004 (the hedge basket's maker round trip on the change);
- per series (raw, hedged): day mean, block 90 % CI, folds > 0, SR / day, maxDD, Calmar, DSR at N = 100 with
  P0-1's V (0.0337 sd).
- **The hedge is adopted as a book option** if, on the four-seed q0123 AND on Y365x2, the hedged series has a higher
  SR / day, a block CI > 0, >= 5 / 7 folds, and a higher Calmar. Then every later arm is judged hedged, and the trial
  count is N = 101.
- Printed, counted for nothing: the same on each SE seed; the hedged day P&L on the market's top-5 % days.

## Round WTA (written 2026-12-11 01:13 UTC by the commit clock, before either arm trained; the smoke of wtan4 runs, counted for nothing): winner-takes-all decision experts
The owner's design (2026-12-10; `docs/plans/2026-12-10-noise-experts.md`, built as `model/modular/wta.py`, commit
4b66cb7). Differences from the plan, decided by the lead:
- The experts are the decision towers themselves, each with its own head. The plan had one shared tower over expert
  states; branched training lets only one objective own a group, so only the decision payoff trains them.
- The assignment adds the gate's log-probability (weight 0.5) to the standardised payoff (hard EM). Without it, the
  toy test shows the experts split the rows by their outcome, which no gate can route.
- The noise share is a fixed 10 % of each batch (the rows whose best standardised payoff is lowest), not a running
  quantile.

Arms (the Y365 recipe at window 32, `docs/jobs/modular-rolling-y365d-001.json`, plus one preset):
- **WTA:** + `wta4` (4 experts, band 10-40 %).
- **WTAN:** + `wtan4` (the same and a noise expert, 10 % of the rows, never in the book).
- Seeds: the standard N of Round SE (seeds 0 .. N-1). The reference is the plain Y365 ensemble on the same seeds.

Read (rule C7, before the book), from the TEST tables:
1. the gate's accuracy against the assignment rebuilt on TEST, against the largest share (chance);
2. the shares per expert and fold, and the noise share;
3. what each expert took: the coin, the row's volatility tercile, the sign of the move.

**The rule (E5 maker, combo per capital, hedged as P0-3c, N-seed ensemble), each arm against the plain ensemble:**
- block CI > 0 and >= 5 / 7 folds;
- SR / day >= the reference's + 0.010 (a step the DSR can see), and a Calmar >= the reference's.
- The DSR at the then trial count (N = 103 with both arms) is printed. Adoption also needs it to exceed the
  reference's DSR.
- If both arms pass, the one with the higher SR is adopted. If the gate is at chance (reading 1), the arm fails
  whatever its book does: its experts' differences cannot be used at inference.

## Round P0-3d (written 2026-12-11 before it ran; commit clock in the git log): the cheap hedge, BTC + ETH only
P0-3c's hedge trades the equal-weight basket of 23 coins. A live book would rather hedge with two liquid perpetuals.
`readers/beta_hedge.py --proxy btceth`: the same causal hedge (90-day b, 0.0004 per unit change), with the market
replaced by the mean of BTCUSDT's and ETHUSDT's 4 h returns, summed per day. On e8 and q0123 (E5 maker, per capital):
- **The proxy is the live hedge** if its hedged SR / day is at least the basket-hedged SR - 0.005 on both groups, and
  its Calmar at least 90 % of the basket's. Otherwise the basket stays the hedge, and the live cost of trading it is
  the next question.
- Printed: the day correlation of the proxy with the basket, and the hedged P&L on the basket's top-5 % days.

## Round P0-4 (written 2026-12-11 01:39 UTC by the commit clock, before it ran): funding and execution stress
No book read so far pays perpetual funding (`independent-review-001.md` item 6; the Manus report of 2026-12-11,
`docs/plans/2026-12-11-manus-review.md`). `readers/funding_book.py`: the E5_rel book held in units (netted.py's
positions, checked by its gross against `E5_rel_mark_gross`), charged each Binance settlement (fetch_vision's
`funding_<COIN>.parquet`) held over the bar that ends at it: long pays a positive rate, short receives it, the
relative basket leg included. The P0-3c hedge leg pays the basket's mean rate. On e8 and q0123, per capital:
- **Funding becomes part of every later book's judgement** (it is a real cash flow). The E5 maker book stays a
  candidate if "hedged + funding" keeps a block CI > 0 and >= 5 / 7 folds. If it does not, the book is not
  tradable as is, and the next arm is a funding-aware book (funding as a cost in the payoff), not a model change.
- **Execution stress** (Albers et al. 2025: maker fills on Binance perpetuals are adversely selected): the same at a
  round trip of 0.0008 (maker plus 2 bps a side) and 0.0016 (taker). The book is called robust to execution if
  "hedged + funding RT 0.0008" keeps a CI > 0 and >= 5 / 7 folds; otherwise the live test must measure fills first.
- Printed, counted for nothing: the funding of each leg, the funding per year, its share of the net P&L.
- This is a reading of the cost model, not a new trial: N is unchanged.

## Amendment (written 2026-12-11 01:52 UTC by the commit clock, before Round WTA or P0-4 was read): the owner's answers
- **Paper trading:** not started. The owner and the lead agree that no model is proven ready yet.
- **The DSR is printed, not a gate** (owner: "do not be strict on DSR"). Round WTA's adoption no longer needs a DSR
  above the reference's. The gates stay: block CI > 0, >= 5 / 7 folds, the SR step, Calmar, and the 8-seed
  ensemble. The lead's caveat, on record: many trials can make one book look consistent by chance, which is what the
  DSR measures. So a book that passes the gates with a weak DSR is confirmed on untouched data before money.
- **Hedged books, partly:** the hedged E5 is judged beside the raw one; both are printed, and a book that wins only
  hedged is named as such.
- **Funding is not added to the judgement** (owner: marginal, no effect; seed 7 reading: +0.0008 % a day against a
  net of 0.125 %). P0-4 still prints it. Its execution stress stays a gate for "robust to execution".

## Round FULL / WD (written 2026-12-11 by the commit clock, before either arm trained): two config arms beside Round WTA
The owner (2026-12-11): a second TPU VM; train more hypotheses before the first round ends. Two arms that need no
code and do not depend on Round WTA's answer (`docs/plans/2026-12-11-priorities.md` P1-2 and P2-5):
- **FULL** (`modular-rolling-y365full-001`): Y365 at window 32 with `max_rows` lifted (every TRAIN row). The cap keeps
  100k evenly strided rows, so the later folds see a thin sample; if the thin sample is a cause of the seed spread,
  FULL narrows it.
- **WD** (`modular-rolling-y365wd-001`): Y365 at window 32 with weight decay 1e-2 (the default 1e-4 barely shrinks
  the weights at lr 1e-4). The noise argument.
- Seeds 0-7, trained on the VM's CPU (one thread a worker; the reference e8 trained on T4 GPUs: a numerical, not a
  design, difference). Reference: **e8** (Round SE), raw and hedged.

**The rule (E5 maker, combo per capital), each arm against e8, raw and hedged both printed:**
- block CI > 0 and >= 5 / 7 folds;
- SR / day >= e8's + 0.010 and a Calmar >= e8's, hedged (the P0-3c hedge);
- the DSR is printed, not a gate (the 2026-12-11 amendment).
- Printed, counted for nothing: the seed spread of FULL against e8's (the per-seed E5 day means and maxDD), which is
  the question FULL asks; seconds a fold.
- A winner is not stacked with another winner until each is read alone (rule C7).

**Amendment (2026-12-11 15:05 UTC, before any fold of either arm finished):** the TPU VM died (the owner: its session
time ran out) after about an hour of CPU training, no fold finished. Both arms are trained again from scratch on a T4
with the stacked trainer (`trainer/ensemble.py`, `rolling.stack_seeds`: the 8 seeds of a fold in one vmapped step;
they share seed 0's batch order and differ in init and dropout), in new folders (`<job>/stack/`), on the GPU. The rule
is unchanged. Because the shared order can narrow the seed spread, the printed spread of FULL is read against e8's with
that caveat, and an arm that passes is confirmed with solo seeds (each its own order) before it is adopted.

## Round GRU0 (written 2026-12-11 by the commit clock, before the arm trained): a GRU trunk on fold 0
The owner (2026-12-11): "retrain fold 0 with a GRU to see the difference; I think the transformer is unstable now".
The lead's reading of the question: is the seed spread of e8 a property of the attention trunk, or of the data and
the loss? A GRU is a smaller, smoother function class over the 32-bar window; if the spread is the trunk's, GRU narrows
it; if not, the next lever is the data (FULL) or the noise (WD), not the trunk.
- **Arm GRU0** (`modular-rolling-y365gru0-001`): the e8 recipe (Y365, window 32, branched, payoff decision) with
  `trunk.kind` gru (4 layers, d_model 128, last + mean readout), fold 0 only, seeds 0-7, each seed trained SOLO with its
  own batch order (not stacked: the stacked trainer shares one order, which would bias a stability question), on a T4.
- **Reference:** e8's fold 0 (Round SE seeds 0-7, transformer, solo, T4).
- **Reader:** `readers/gru0.py` (per seed: the test rank IC of the margin against the centred 5-bar move and the E5
  maker split book's day mean; per group: their seed sd and the 8-seed ensemble E5 day mean, SR / day, 90 % CI).

**The rule (a screen, one fold, counted for nothing beyond the next step):**
- "more stable": the GRU seed sd is <= 0.7 x e8's for BOTH the rank IC and the E5 day mean;
- "not worse": the GRU 8-seed ensemble E5 SR / day >= e8's fold-0 SR / day - 0.010;
- both hold -> the full 7-fold GRU arm (8 seeds) is trained and judged by Round FULL / WD's rule against e8;
- more stable but worse -> GRU is read (C7) before anything else; neither -> the trunk is not the cause of the spread
  on this fold, and the answer goes to the owner with the numbers.
- One fold is a screen, not a verdict on the trunk: a stable fold 0 with a weak edge is not "GRU is better".

**Amendment (2026-12-11 15:50 UTC, owner, before any GRU fold was read):** "the transformer was trained on 2 seeds x 7
folds; a GRU on 2 seeds x 7 folds is the fair comparison". The lead agrees in part: the fold-0 screen already compares
like with like on seeds (8 GRU seeds against e8's 8 transformer seeds on the same fold), but one fold cannot say
whether the transformer is unstable ACROSS folds, which is the other reading of "unstable". So GRU0 runs on, and a
second arm is added:
- **GRU7** (`modular-rolling-y365gru-001`): Y365 (`modular-rolling-y365-001`) with `trunk.kind` gru, seeds 0 / 1, the
  7 folds, solo, one process on the T4. Reference: Y365 itself (transformer, the same seeds 0 / 1 and folds).
- **Reader:** `readers/gru7.py` (per fold: the 2-seed ensemble's E5 day mean and the seed gap |s0 - s1| of rank IC and
  E5 day mean; pooled: SR / day, 90 % CI, folds > 0, fold sd) and `read_night.sh gru7` (the usual books).
- **The rule:** seed-stable = the mean seed gaps <= 0.7 x Y365's (both); fold-stable = the fold sd of the ensemble E5
  day mean <= 0.7 x Y365's and folds > 0 >= Y365's; not worse = pooled SR / day >= Y365's - 0.010. GRU is called
  "more stable and not worse" only when all three hold; then it is trained at 8 seeds and judged by Round FULL / WD's
  rule against e8 (two seeds are a screen, not an adoption).

## Round ENC (written 2026-12-11 by the commit clock, before either arm trained): the input encoding, two seeds a fold
The owner (2026-12-11): "prepare the next round, the input encoding, then a small experiment, two seeds per fold"
(P2-3 of `docs/plans/2026-12-11-priorities.md`). Built: `stem.encode` (`model/modular/stems.py::BinEncoder`): after
the input scaler and the relative cross input, each of the 72 channels becomes 8 values over bins whose edges are
TRAIN quantiles (fitted by `fit_scalers` on whole timestamps, saved in the checkpoint); `x.tail` (the towers' raw
last bars) is not encoded. Two arms, each Y365 + one setting, seeds 0 / 1, 7 folds, solo, on a T4:
- **PLE** (`modular-rolling-y365ple-001`, `stem.encode` ple): the piecewise-linear encoding of Gorishniy et al. 2022
  ("On Embeddings for Numerical Features in Tabular Deep Learning"): 1 in the bins below the value, its position inside
  its bin, 0 above; continuous, so the stem's first Linear becomes a learned piecewise-linear function of each channel.
- **SLOT** (`modular-rolling-y365slot-001`, `stem.encode` slot): the owner's [0, value, 0]: the value in its bin's slot.
  It is not continuous at the edges and has no per-bin intercept; the lead expects PLE to be the better form and
  runs SLOT beside it because the owner proposed it and the difference is the round's second answer.
- **Reference:** Y365 (transformer, seeds 0 / 1, the same 7 folds; books `se_p01`: E5 +0.134 % a day, 7 / 7 folds,
  maxDD 29.4 %, Calmar 1.66; pooled SR / day 0.0677 in `gru7.py`).
- **Readers:** `gru7.py` (per-fold ensemble E5, seed gaps, pooled SR / day, folds > 0) and `read_night.sh` (books).

**The rule (a screen: 2 seeds; E5 maker, combo per capital):**
- **promising** = pooled SR / day >= Y365's + 0.010 AND folds > 0 >= 6 / 7 AND Calmar >= Y365's (1.66) AND the
  block CI of the day mean > 0;
- a promising arm is trained at 8 seeds and judged by Round FULL / WD's rule against e8 before it is adopted;
- printed, counted for nothing: the seed gaps and the fold sd (the stability the owner asked about), seconds a fold;
- an arm that is not promising is read (C7) in the results note; both arms failing ends P2-3 unless the reading names
  a cause that a different encoding answers.

## Round E5L (written 2026-12-11 by the commit clock, before any arm below was read): E5's long leg alone, basket-hedged
From `docs/results/c1d-sides-001.md` "Next hypotheses" 1 (C1d: the long leg had Calmar 2.10 against E5's 1.77, but in
hindsight). Judged only on models trained AFTER C1d and not read yet: Round ENC's PLE and SLOT and Round FULL / WD's
FULL and WD (each its own seed ensemble). No training.
- **E5L:** the long trades of E5's split book (top 2.5 % of the ensemble margin with margin > 0, 5-bar hold, model
  sizing) on the centred 5-bar move, which IS the coin long and the equal-weight basket short; cost = the coin's maker
  round trip plus the basket's (2 x 0.0004 a trade).
- **E5:** the full split book as judged today (cost 0.0004 a trade).
- Both per capital: the day P&L divided by the day's gross sized exposure; reader `readers/e5_long.py`.
**The rule:** E5L wins on an arm if its Calmar >= E5's AND its SR / day >= E5's - 0.005 AND its day-mean block CI90 >
0. E5L becomes a book candidate if it wins on >= 3 of the 4 arms; a candidate is confirmed on the 8-seed ensemble of
the next adopted model before it replaces E5. Printed, counted for nothing: the long share of the tail-day loss.

## Round C2 (written 2026-12-11 by the commit clock, before it ran): a gradient-boosted-tree baseline, no network
From `docs/results/c1-crowding-001.md` "Next hypotheses" 1. Per fold of the Y365 rolling split (the same 7 folds, the
same TRAIN / VAL / TEST rows the network sees, built by the workflow's own fold code from `y365_23_path5`):
- **C2:** a GBM regressor (LightGBM if installed, else scikit-learn's HistGradientBoostingRegressor), inputs = the 18
  channels of the window's last bar plus the same 18 centred on the timestamp's mean (the network's relative input at
  one bar), target = the network's own close label (`y_close_reg`, relative and risk-scaled), early stopping on VAL,
  fixed hyper-parameters written in the reader before the run (no search on TEST); one model per fold, seed 0.
- The score ranks TEST rows per timestamp; the book is E5's split book (top / bottom 2.5 %, 5-bar centred move, maker
  0.0004), sized EQUALLY (the tree has no risk estimate); E5 (e8 ensemble margin) is printed with equal sizing too.
**The rule:** C2 reaches the network if its pooled per-capital day mean >= 70 % of e8's E5 (equal sizing) AND its
block CI90 > 0. If it does: the network's edge is reachable by an ordinary desk model, capacity and crowding become the
first risk, and the next model work is judged against C2, not only against e8. If not: printed, and e8 stays the bar.
Printed: per-fold day means of both, the day correlation of C2 and E5, folds > 0.

## P0-2 freeze (2026-12-11): the post-seal bars are fetched and frozen, NOT read
The raw 1 h candles of the 23 coins from 2026-10-01 to the fetch date are fetched with the project's own fetch path,
stored on Drive under `crypto/sealed_final/` with a sha256 manifest, and fed through the feature store with the same
settings. Nothing computes a model output, a metric or a statistic of returns on them until a model is adopted and a
pre-registration names the single read.

## Round ENC0 (written 2026-12-11 by the commit clock, before any arm below trained): PLE under three normalisations
The owner (2026-12-11): "add three seeds on fold 0 with the inputs changed, e.g. per-window std and RMS normalisation,
so that ENC is tested reliably". The question: does the encoding's effect hold whatever the input normalisation, or is
it an artefact of one scale? Built: `stem.input_scaler` "window_std" ((x - mean) / sd over the window's own bars, per
channel) and "window_rms" (x / rms over the window, no centring), no fitted state, clipped at +-5 like train_std; the
PLE edges are fitted after them. Fold 0 only, seeds 0-2, solo, on a T4; a 3 x 2 grid:
| normalisation | no encoding | PLE (8 bins) |
|---|---|---|
| train_std (Y365) | Y365 seeds 0 / 1 + Y365b seed 2 (exist) | Round ENC's PLE seeds 0 / 1 + `y365e0ple2` (seed 2) |
| window_std | `y365e0wstd` | `y365e0wstdple` |
| window_rms | `y365e0wrms` | `y365e0wrmsple` |
Reader `readers/enc0.py` (per arm: per-seed rank IC and E5 day mean, the 3-seed ensemble's E5 SR / day and CI90; per
normalisation the ENC effect = SR / day (PLE) - SR / day (none)).

**The rule (a screen: one fold, three seeds; it informs, it adopts nothing):**
- "ENC robust to the normalisation" = the effect > 0 under all three normalisations;
- printed: the best normalisation, and whether a per-window normalisation beats train_std (Round 14 chose the
  year-anchored train_std scaling over per-window scaling; this re-reads that choice on fold 0 with the encoder);
- Round ENC's 7-fold rule stays the one that decides PLE; ENC0 cannot overrule it, it qualifies it: a PLE that passes
  Round ENC but is not robust here is confirmed on 8 seeds before it is adopted, a robust one too (as Round ENC says).

## Round WSTD7 (written 2026-12-11 19:25 UTC, after ENC0 was read at 19:18 and before any WSTD7 fold trained)
ENC0 read (`logs_roundenc0/enc0.txt`, fold 0, 3 seeds, ensemble E5 SR / day): train_std none 0.0921 / PLE 0.0981;
window_std none **0.1469** / PLE 0.1443; window_rms none 0.0662 / PLE 0.0826. ENC is NOT robust (its effect is
-0.0026 under window_std, 2 / 3). The surprise is the normalisation: window_std without encoding beats train_std on
every seed (E5 day 0.0124 / 0.0351 / 0.0234 against 0.0076 / 0.0174 / 0.0126), and its 3-seed ensemble CI90 is above 0
([+0.0049, +0.0417]); its seed sd is higher (0.0114 against 0.0049). One fold is a screen, so it is tested on 7:
- **WSTD7** (`modular-rolling-y365wstd-001`): Y365 with `stem.input_scaler` window_std, no encoding, seeds 0 / 1,
  7 folds, solo, on a T4 (`readers/run_roundwstd7.sh`); read with `gru7.py` against Y365 on the same seeds and folds,
  and `read_night.sh wstd7` (books).
**The rule** is Round ENC's, unchanged (a screen: 2 seeds; E5 maker, combo per capital): promising = pooled SR / day
>= Y365's + 0.010 (>= 0.0777) AND folds > 0 >= 6 / 7 AND Calmar >= 1.66 AND the block CI of the day mean > 0. A
promising WSTD7 is trained at 8 seeds and judged by Round FULL / WD's rule against e8. Printed, counted for nothing:
the seed gaps and the fold sd. A failing WSTD7 is read (C7): in which folds the per-window scale loses what the
year-anchored scale keeps (Round 14's reason for choosing train_std).

### Round ENC0, amendment ENC0-SLOT (written 2026-12-11 19:55 UTC, before the arm trained)
The owner (19:50): "train SLOT on window_std, three seeds, to see whether it improves". ENC0 tested only PLE under
the window normalisations, while Round ENC found SLOT the better encoding (Calmar 1.30 against 1.02), so this cell is
open. **ENC0-SLOT** (`modular-rolling-y365e0wstdslot-001`): fold 0, seeds 0-2, window_std + `stem.encode` slot
(8 bins), one process on T4c (`readers/run_enc0slot.sh`), read with `enc0.py` beside none_wstd (0.1469) and ple_wstd
(0.1443).
**The rule (a screen: one fold, three seeds):** SLOT improves window_std if its 3-seed ensemble E5 SR / day > 0.1469
AND its E5 day mean beats none_wstd's on at least 2 of the 3 seeds (0.0124 / 0.0351 / 0.0234). If it does, SLOT on
window_std becomes the second arm of WSTD7's 7-fold follow-up; if not, WSTD7 goes on without an encoding.

## Round ADD (written 2026-12-11 20:20 UTC, before either arm trained): add the window's shape, keep the state
The owner (20:10, after Round WSTD7): "three seeds adding std to the data and three adding std and rms". WSTD7 failed
because per-window normalisation REPLACED the year-anchored state (`docs/results/wstd7-001.md`); this round ADDS the
per-window copies beside it. Built: `stem.input_extra` (`model/modular/stems.py::_Stem.scale`): the train_std output,
then a window_std (and a window_rms) copy of the RAW window, concatenated on the channel axis before the relative cross
input (Y365's 18 channels become 36 / 54). Two arms, each Y365 + one setting, seeds 0-2, on **folds 0, 4 and 6**
(`rolling.fold_ids`: three regimes, the lesson of WSTD7), one process on T4d (`readers/run_roundadd.sh`):
- **ADDSTD** (`modular-rolling-y365addstd-001`): `stem.input_extra` [window_std];
- **ADDSTDRMS** (`modular-rolling-y365addstdrms-001`): `stem.input_extra` [window_std, window_rms].
- **Reference:** Y365 seeds 0 / 1 + Y365b seed 2 (the same settings, seeds 2 / 3) on folds 0, 4, 6 (a symlink folder).
- **Readers:** `gru7.py` (REF against each arm: per-fold ensemble E5, pooled SR / day, folds > 0) and `read_night.sh`
  on each arm and on the reference folder (`add_ref`), so the books are compared on the same folds and seeds.
**The rule (a screen: 3 folds x 3 seeds; E5 maker):** an arm is **promising** if its pooled ensemble SR / day >= the
reference's + 0.010 AND its fold 4 ensemble E5 day > 0 (the regime fold WSTD7 lost) AND its folds > 0 >= the
reference's. A promising arm runs 7 folds x 2 seeds under Round ENC's rule before any adoption; if both are
promising, ADDSTD (the smaller change) goes first unless ADDSTDRMS beats it by >= 0.010 SR / day. Printed, counted for
nothing: the seed sd per fold, the Calmar of the books on the 3 folds.

## Verdicts, from 2026-12-11 21:00 UTC (owner + lead; applies to every round read after it)
The owner (after Round ADD's first arm): a good result that misses a condition is not a failure but "failed the test,
promising", to be reviewed and improved; and no verdict rests on a difference smaller than the seeds' own spread.
Four verdicts replace pass / fail:
- **PASS:** every pre-registered condition holds.
- **PROMISING:** the main metric (pooled SR / day) clears its bar, and a failed condition is either undecided (below)
  or missed narrowly. The arm is read (C7), and the next round is a NEW pre-registration that targets the failed
  condition. It is never adopted without that round.
- **INCONCLUSIVE:** the outcome would change within the seeds' spread. A condition on a fold's ensemble E5 day is
  undecided when that value lies within +-(the arm's seed gap on that fold) of its bar. More seeds come before any
  verdict.
- **FAIL:** the main metric misses its bar, or a failed condition is decided (outside the seed spread, the seeds
  agreeing).
Applied to rounds read before this rule (named post hoc, measurements unchanged):
- WSTD7 stays FAIL: SR / day 0.020 against a bar of 0.078. Its seed gap equals the reference's (0.0073 against 0.0075),
  and both seeds lose folds 4 and 5.
- ADDSTD is PROMISING: SR / day 0.103 against a bar of 0.052. Fold 4's ensemble -0.0021 lies within that fold's seed gap
  (0.0202), so the fold-4 condition is undecided.

## Round CS (written 2026-12-11 21:34 UTC, before any of it was computed): confidence and sigma on Y365's E5 trades, no training
The owner (2026-12-11): read the confidence and sigma heads of Y365, which no round reader has judged. Outputs already
saved; CPU only (`readers/cs_heads.py`, run on the CPU runtime).
- **Model:** Y365's four seeds (`modular-rolling-y365-001` seeds 0 / 1, `-y365b-001` seeds 2 / 3), 7 folds, TEST.
- **Book:** E5 as judged since round 17 (`ens_filters.py` "E"): the four-seed mean decision margin, split book (top
  2.5 % long / 2.5 % short per timestamp), size clip(mean(s) / s, 0.2, 5) with s = exp(y_close_difficulty), hold 5 bars
  on the timestamp-centred move, maker 0.0004 per round trip. Also each seed's own E5 (its own margin).
- **Measures (N = 4, each read as one filter):** `y_close_confidence` (keep high), `sigma` of `panel_frame_test` (keep
  low), `y_close_epistemic` (keep low), `y_close_aleatoric` (keep low). On the ensemble book a measure is the four-seed
  mean.
- **Filter F_m:** keep an E5 trade when m is on its kept side of the median of m over the book's trades of the trailing
  30 days (causal, >= 20 earlier trades; the `conviction` rule of `ens_filters.py` with m in place of |margin|). Kept
  trades keep their size (no rescaling), so the judged numbers are the scale-free SR / day and Calmar.
- **Rule, per measure:** **PASS** if the ensemble F_m book's pooled SR / day >= E5's + 0.010 AND its folds > 0 >= E5's
  AND its Calmar >= E5's AND >= 3 of 4 seeds' own F_m beat their own E5 on SR / day. **PROMISING** if the SR bar holds
  and one other condition is missed narrowly or is undecided. **INCONCLUSIVE** if the seeds split 2 / 2 on the SR
  difference. **FAIL** if the SR bar is missed with >= 3 of 4 seeds agreeing. N = 4 measures were tried; a PASS here
  is a hypothesis for a fresh walk-forward (P0-2 bars), not an adoption.
- **Printed, counted for nothing (the C7 error map):** E5 trades by tercile of each measure within each fold (trades,
  days, hit rate, mean net per trade, win / loss ratio, block-90 CI); rank IC of mu by decile of confidence and of
  sigma; the share of a fold's E5 trades each filter keeps; the opposite-side filter (keep low confidence / high sigma)
  as the check that the measure orders the trades at all.

## Round HL (written 2026-12-11 21:34 UTC, before any of it was computed): are the high / low heads useful? No training
The owner (2026-12-11): check the highest and the lowest price, useful or not. Same model, folds, seeds and book as
Round CS (`readers/hl_heads.py`).
- **(a) Do they predict (printed, counted for nothing):** per fold, the mean per-timestamp rank IC of `pred_high` with
  `fut_high`, `pred_low` with `fut_low`, and of the predicted range (`pred_high - pred_low`) with the realised range
  (`fut_high - fut_low`); the trivial baseline on the same rows is `sigma` (the close head's sd) against the realised
  range. The heads carry information beyond volatility only if the predicted range beats sigma on >= 5 / 7 folds.
- **(b) Do they help E5 (judged, the fifth measure of Round CS, so N = 5):** F_asym keeps an E5 trade when the predicted
  extremes lean to its side: long when `pred_high + pred_low` (the `asym` column's sign convention, checked against the
  code before running) is above its trailing 30-day median over the book's long trades, short when below it over the
  short trades. Judged by Round CS's rule.
- **(c) The battery's limit-order sections** (limit orders at the predicted high / low) are printed by Round BAT.
- Not tested here: whether training WITH the high / low targets helps the close (that needs training; the owner holds
  training).

## Round BAT (written 2026-12-11 21:34 UTC): the battery on every recent model, printed for the owner, not judged
The owner (2026-12-11): the recent models all ran with `battery: false`; a model that is not adopted still carries
information. `readers/battery_restore.py` (no training: the fold's best weights restored, the restore checked to 1e-3,
then `workflow.run.battery_step`) on every study whose checkpoints are still on Drive, on the CPU runtime. Outputs go to
the runtime's local disk; only the text reports and `battery_profit.json` are copied to `logs_bat/` on Drive (Drive was
full once). No verdict: the battery reads `mu` at a 4 h hold and taker cost, not the E5 book (mx-real-4h-013), so its
lines are printed beside E5 for the owner's review. Order: Y365c, Y365s8 / s8b, H10, H20, XE, Y365ws8, PLE, SLOT, WSTD7,
GRU, ADDSTD, ADDSTDRMS, then the rest the inventory finds; FULL / WD once their training ends.
- **CS / HL on the other models (amendment, 21:40 UTC, before any of it was computed):** the owner asked that the other
  models be read too. `cs_heads.py` and `hl_heads.py` are run on every 7-fold study with saved test tables (its own
  seeds only), printed for the owner beside its E5, counted for nothing: only Y365's four seeds are judged.
- **BAT amendment (22:00 UTC, before any battery line was read):** the battery runs on a CPU runtime (no GPU free), so
  GPU-trained weights are restored on CPU. The restore check is 1e-3 on the training device; on CPU it is 1e-2 (GPU /
  CPU float arithmetic: y365s8 fold 2 seed 0 differed by 1.1e-3, the others by 3e-4 to 9e-4). Each fold-seed's diff is
  still printed in its `restore_log.txt`.

## Round SZ (written 2026-12-11 22:01 UTC, before any of it was computed): size E5's trades toward the payoff, not away from risk
From `docs/results/cs-hl-001.md`: E5's edge sits in the low-confidence / volatile trades, and today's size
w = clip(mean(s) / s, 0.2, 5) (s = exp(y_close_difficulty)) gives the calm rows more capital. Owner go 2026-12-11. Book
change only (`readers/sizing.py`), on saved outputs.
- **Trades:** E5's split book of each ensemble, unchanged (the four-seed or eight-seed mean margin, top 2.5 % long /
  2.5 % short per timestamp, hold 5, centred move). Only the size of a trade changes.
- **Sizes (N = 3 new):**
  - S0 (today): clip(mean(s) / s, 0.2, 5);
  - S1 unit: w = 1;
  - S2 sigma: w = 0.5 + the percentile rank of the ensemble's mean `sigma` among the timestamp's E5 trades (0.5-1.5);
  - S3 low confidence: w = 0.5 + the percentile rank of minus the ensemble's mean `y_close_confidence` among the
    timestamp's E5 trades (0.5-1.5).
  The ranks are taken within the timestamp, so the sizes are causal and need no threshold.
- **Per capital:** the day P&L divided by the day's sum of w (as `e5_long.py`), so every sizing uses the same capital.
  Maker 0.0004 a trade (judged); taker 0.0016 printed.
- **Judged on the two eight-seed draws of Y365:** e8 (Y365 / b / c / d `out`) and WD (`y365wd-001/stack/out`, a second
  draw: `fw-001.md`). Y365's four seeds are printed.
- **Rule, per size against S0 on the same draw:** **PASS** if on BOTH draws SR / day >= S0's + 0.010 AND Calmar >= S0's
  AND folds > 0 >= S0's. **PROMISING** if the SR bar holds on both draws and one other condition is missed narrowly.
  **INCONCLUSIVE** if the SR bar holds on one draw and not the other (the draws disagree). **FAIL** if the SR bar is
  missed on both. A PASS is a book candidate; it is confirmed on the P0-2 bars before adoption.

## Round LIVE (2026-12-12, written 11:00 UTC, before any of it is trained or read)

The owner asked (2026-12-12) to make the best version ready for real trading on Binance (10 USD test). The data seal
(`data_io.artifact.TIME_SEAL` = 2026-10-01, from the TF project's holdout lock) caps every artifact at 2026-09-30;
2026-10-01 onward stays sealed (reading it needs the owner's decision, O-6 / F4). The one unsealed period no study
has read: **2026-06-18 .. 2026-09-26** (every study's last test window ended 2026-06-18).

- **The candidate (frozen now):** the Y365 recipe at window 32 trained with 8 stacked seeds (job config of WD:
  `modular-rolling-y365wd-001`, weight decay inert), book E5 (split, top 2.5 % long / short per timestamp by the
  seed-mean margin p_long - p_short, size w = clip(mean s / s, 0.2, 5) with s = exp(seed-mean y_close_difficulty),
  hold 5 bars, timestamp-centred move, per capital as `e5_long.py`).
- **Second draw:** the FULL config (every train row), the same fold, 8 stacked seeds.
- **Fold 7:** train to 2026-06-16, test 2026-06-18 .. 2026-09-26 (100 days), `readers/run_live.sh`.
- **Costs:** maker 0.0004 a round trip (Binance USD-M VIP 0 maker 0.02 % a side), taker 0.0010 (0.05 % a side).
  Funding is not modelled (named as a gap).
- **Verdict (per draw, then together):**
  - PASS: on both draws the maker mean day P&L > 0, the taker mean > 0, and SR / day (maker) >= 0.05.
  - PROMISING: on both draws the maker mean > 0, but a taker mean or an SR misses.
  - INCONCLUSIVE: the draws disagree in the sign of the maker mean.
  - FAIL: the maker mean <= 0 on both draws.
  - 100 days are short: no CI bar (the 90 % CI of SR / day on 100 days is about +-0.16); the CI is printed.
- **Printed, counted for nothing:** the 16-model ensemble (both draws), per month P&L, the long and short legs,
  hit rate, win / loss, trades per day, the share of days with an open position on each leg.
- **What the verdict decides:**
  - PASS / PROMISING: the production fit (`modular-rolling-y365prodwd-001`, the same recipe, train window to
    2026-09-24) is exported for the trading bot.
  - INCONCLUSIVE / FAIL: the bot is built and shipped in paper mode only, and the lead recommends no money.
- **The bot's book is the E5 book** with 1 long + 1 short a bar on 23 coins (2.5 % of 23 rounds to the top coin),
  netted per coin across the 5 open cohorts, maker (post-only) orders.
- **Amendment (11:05, logistics only, nothing read):** three processes did not fit the L4 (data on the device; FULL
  OOM at its first step) and the 3-day production stub had 0 test windows. FULL runs after live7wd; the production
  fold is 2445D + a 10-day stub (train to 2026-09-14), job `modular-rolling-y365prod-001`. Readers fixed now:
  `readers/live_read.py` (the verdict above) and `readers/live_parity.py` (the bot's live chain against the saved
  test tables; printed, a check, not a verdict: the bot is not used if the live margins do not match the saved ones).

## Round BB (2026-12-12, written 11:19 UTC, before any of it is computed)

Live-001 (WD draw): E5's single top / bottom coin lost on fold 7 while the margin's rank IC stayed positive (+0.019).
Hypothesis: a broader book of the same margin is steadier. Book only, no training.
- **Books (same seed-mean margin, size, hold 5, per capital, maker 0.0004):**
  - E5: top / bottom 1 of 23.
  - B3: top / bottom 3 (percent rank > 1 - 3/23, with the margin's sign).
  - B5: top / bottom 5 (percent rank > 1 - 5/23, with the margin's sign).
- **Judged on folds 0-6** of both 8-seed draws: e8 (`modular-rolling-y365{,b,c,d}-001/out`) and WD
  (`-y365wd-001/stack/out`).
- **Rule, per book against E5:**
  - PASS if on BOTH draws SR / day >= E5's AND Calmar >= E5's AND folds > 0 >= E5's.
  - PROMISING if the SR bar holds on both draws and one other condition is missed.
  - INCONCLUSIVE if the draws disagree on the SR bar.
  - FAIL otherwise.
- **Printed, counted for nothing:** fold 7 (live7wd; seen, so not a test) and the taker cost line.
- **What it decides:** a PASS book becomes the second candidate for the sealed-period read (SEALREAD, owner decision),
  beside the frozen E5. It is not deployed on this round alone.

## Round TRIO (2026-12-12, written 12:02 UTC, before any of it is computed)

The owner approved (2026-12-12) three cheap ideas before money and then one read of the sealed period. Book only,
no training. Judged on folds 0-6 of both 8-seed draws: e8 (`modular-rolling-y365{,b,c,d}-001/out`) and WD
(`-y365wd-001/stack/out`). Fold 7 (`-y365live7wd-001/out`, seen) is printed only, as is the taker line. Base line:
E5 as `bb.py` (split book, size w = clip(mean s / s, 0.2, 5), hold 5, per capital, maker 0.0004).
- **A. SZR: size by the predicted range.**
  - Sides as E5. Size w = clip(mean r / r, 0.2, 5) with r = seed-mean (|pred_high| + |pred_low|) of the panel
    frames; the mean is over the fold, as E5's s.
  - PASS if on BOTH draws SR / day >= E5's AND Calmar >= E5's AND folds > 0 >= E5's.
  - PROMISING if the SR bar holds on both draws and one other condition is missed.
  - INCONCLUSIVE if the draws disagree on the SR bar.
  - FAIL otherwise.
- **B. BASE: model-free baselines** in E5's geometry (1 long + 1 short a bar, hold 5, per capital, equal size
  w = 1).
  - MOM1: long the highest trailing 24 h return (`ret_1d`), short the lowest.
  - REV1: the opposite.
  - The model at equal size, E5eq (E5's sides, w = 1), is the comparison, so only the sides differ.
  - MODEL ADDS if on both draws E5eq SR / day > max(MOM1, REV1) SR / day + 0.02.
  - BASELINE >= MODEL if on either draw max(MOM1, REV1) SR / day >= E5eq's.
  - UNCLEAR otherwise.
  - Printed: the correlation of E5's day P&L with MOM1's and REV1's.
- **C. FUND: E5 with the funding paid and received.**
  - Funding files: `MyDrive/crypto/ext_vision_23.tar`, `ext/funding_<COIN>.parquet`.
  - Each trade of row tau (decided at the close tau + 4 h, the parity-checked meaning of the row time) holds over
    (tau + 4 h, tau + 24 h]. It pays -side x w x the sum of the rates settled in that interval: a long pays a
    positive rate.
  - FUND-OK if on both draws the maker + funding mean > 0 and the funding drag is < half the maker mean.
  - FUND-HURTS if the mean stays > 0 on both draws but the drag is >= half.
  - FUND-KILLS if the maker + funding mean <= 0 on either draw.
- **What it decides:** for the sealed read below, SZR's size is used ONLY if A passes; the funding line is part of
  the sealed verdict whatever C says.

## Round SEAL (2026-12-12, written 12:02 UTC; owner decision 2026-12-12: "read the sealed period", O-6 / F4)

The one read of the sealed period, after Round TRIO and before any other look at data from 2026-10-01 onward.
- **Model:** the frozen production ensemble that the bot loads, `live_model/prod`. It has 8 WD seeds, train to
  2026-09-14, exported 11:19 UTC; nothing is retrained.
- **Period:** rows with tau >= 2026-10-01 00:00 UTC up to the last row with its full 5-bar future (about
  2026-12-11).
- **Data:** Binance USD-M 1 h candles from the futures klines API, the bot's own source (`trade.signals.CandleCache`).
  - Inputs come from `data.build.build_live`, exactly the bot's chain.
  - The realised move is the 5-bar close-to-close return after the decision close, centred per timestamp.
- **Checks, printed BEFORE any sealed number.** The reader stops without printing sealed numbers if either fails.
  1. The forward return as computed here equals `edge.fwd` of fold 7's panel frames on the overlap 2026-09-01 ..
     09-25 (max |diff| < 1e-6).
  2. The prod model's margins from the API candles equal its saved stub test table (2026-09-22 .. 25) within 1e-4.
     This checks that the API candles are the training candles.
- **Books on the sealed rows:**
  - E5, frozen: the judged book.
  - SZR, only if Round TRIO's A passed.
  - MOM1 and REV1: printed.
  - Every line at maker and taker, without and with funding (funding files fetched to date from
    data.binance.vision, or the funding-rate API when the files stop earlier).
- **Verdict on E5, maker + funding, per capital:**
  - PASS if the day mean > 0 and SR / day >= 0.05.
  - WEAK if the mean > 0 and SR / day < 0.05.
  - FAIL if the mean <= 0.
  - About 70 days: the SR standard error is about 0.12, so even PASS is weak evidence. The block CI90 is printed.
- **What it decides:**
  - PASS: a 10-USDT live execution test is justified (owner's choice), with paper mode running beside it, and the
    sealed period becomes ordinary test data.
  - WEAK / FAIL: no money. The E5 line is closed as deployed, and the next work is the literature scan's
    overfitting audit (DSR / PBO of the research history) and the ideas register.
  - SZR (if read): replaces the bot's size only if it PASSES on the sealed rows too.

## Round HLB (2026-12-12, written before any of it is computed; diagnostic, no money decision)

Owner question (2026-12-12): is the range head's ranking (IC 0.58-0.70, cs-hl-002) worth more than a plain trailing
range? Data: the panel frames of folds 0-7 (WD draw `-y365wd-001/stack/out` and e8 `-y365{,b,c,d}-001/out`, seed
mean; fold 7 `-y365live7wd-001/out`).
- **Definitions:**
  - Predicted range R_hat = |pred_high| + |pred_low|.
  - Realised range R = |fut_high| + |fut_low|.
  - B1 = R of the same coin's row 5 bars earlier, i.e. the realised range of the previous hold (causal).
  - B2 = the coin's mean R over the trailing 30 days of rows whose hold ended before t (causal).
- **Measures:**
  - The mean per-timestamp cross-sectional rank IC of R_hat, B1 and B2 with R.
  - The partial rank IC of R_hat given the better baseline.
  - Per coin over time, the rank IC of R_hat / B2 with R / B2: does it forecast changes in volatility?
- **Verdict on folds 0-6, both draws:**
  - MODEL ADDS if IC(R_hat) >= max(IC(B1), IC(B2)) + 0.03 AND the partial IC >= 0.03.
  - BASELINE BETTER if max(IC(B1), IC(B2)) >= IC(R_hat) + 0.03.
  - SAME otherwise.
- **Printed:**
  - Fold 7.
  - Calibration: mean R / mean R_hat per decile of R_hat, and the same for pred_high vs fut_high and pred_low vs
    fut_low.
  - If the test table's y_high / y_low map exactly to the panel's pred_high / pred_low, also the sealed rows
    (prod model, realised high / low from the futures candles).

## Round BAND (2026-12-12, written before any of it is computed; lead's idea, owner approved "try it on history")

Hypothesis: the range head's predicted extremes can be traded without a direction call by fading them with maker
limit orders; a touch of the predicted high or low reverts toward the entry price more often than it breaks out.
Book only, no training. Predictions: the panel frames, seed mean, of the WD draw (`-y365wd-001/stack/out`) and the
e8 draw (`-y365{,b,c,d}-001/out`). Prices: Binance USD-M 1 h candles (the futures klines API, or a raw copy on Drive
if one exists) over the test windows.
- **H:** the label horizon of the high / low heads (fut_high / fut_low). The reader establishes it and prints it,
  by comparing fut_high with the realised maximum of the next 1 and 5 bars from the 1 h candles.
- **The trade of each row** (coin, decision close t, price P0 = the close at t):
  - At t, post a limit SELL at hi = P0 (1 + |pred_high|) and a limit BUY at lo = P0 (1 - |pred_low|).
  - A side fills at the first 1 h candle whose high >= hi x 1.0005 (sell), or whose low <= lo x 0.9995 (buy). The
    0.05 % is a queue margin.
  - If both are crossed in the same candle, the trade is skipped and counted.
  - After a fill the other side is cancelled, and a take-profit limit at P0 is posted. It fills at the first LATER
    1 h candle that crosses P0 by the same 0.05 % margin.
  - Otherwise the position is closed at the close of t + H at market.
  - Costs: entry maker 0.02 %, take-profit maker 0.02 %, time exit taker 0.05 %.
  - Each row is an independent trade at equal notional.
  - Per-capital day P&L = the mean net return of the trades filled that day, as E5's per capital with w = 1.
- **Baseline BANDB:** the same rules with hi / lo from the coin's previous hold, i.e. the fut_high / fut_low of the
  row H earlier (causal). This tests whether the model's range adds anything over the trailing range.
- **Judged arm:** BAND at the full predicted extremes, folds 0-6, both draws.
  - PASS if on both draws the net mean per filled trade > 0, the day mean > 0 with SR / day >= 0.05, AND BAND's
    SR / day >= BANDB's.
  - PROMISING if the net mean per trade > 0 on both draws but the SR or the baseline condition is missed.
  - FAIL if the net mean per trade <= 0 on either draw.
- **Printed:**
  - Fold 7.
  - BAND at half the extremes (k = 0.5).
  - The fill rate, the take-profit rate, the both-crossed rate, the hit rate and win / loss.
  - Long and short fills separately.
  - Per year.
- **What it decides:** PASS makes BAND a candidate for a forward paper test (pre-registered then); nothing is
  deployed on history alone. No sealed read: there are no panel frames for the sealed rows.

## Round HLB2 (2026-12-12, written before any of it is computed; amends Round HLB's baselines)

Round BAND established that the high / low heads predict the next 4 h bar (H = 1 bar), not the 20 h hold. HLB's B1
(the range 5 bars earlier) is therefore stale, and B2 (the 30-day mean) misses recent volatility clustering. The
owner asked whether the forecast beats NATR. New causal baselines, from the 1 h futures candles of the Drive feature
store aggregated to the 4 h bars that end at the decision close t:
- **B3:** the range of the bar just closed, (high - low) / P0.
- **B4:** NATR_14: the mean true range of the last 14 bars / P0. This is the model's own NATR_14 input, recomputed.
- **B5:** the EWMA (half-life 6 bars) of past bar ranges / P0.

The measures and verdict are those of Round HLB, against max(IC of B2, B3, B4, B5), with the partial IC given the
best of them. Also printed: the per-coin time-series IC for each of the 23 coins (R_hat / B4 against R / B4), and
fold 7.

## Round PBO (2026-12-12, written before any of it is computed): was our selection informative at all?
IDEAS DSRPBO. P0-1 already gave the Deflated Sharpe (E5 maker DSR 0.33 at N = 100: it fails the trial count). This
round adds what P0-1 could not say: whether picking the best book in-sample tends to pick a book that is above the
median out-of-sample (the probability of backtest overfitting, Bailey, Borwein, Lopez de Prado and Zhu 2017, CSCV).
Fold 7 and the sealed period both failed; PBO says whether that was predictable from folds 0-6 alone.
- **The matrix:** every day file `$D/logs_night/*_days.parquet`, every net book in it (key holds `_net_`), as a
  per-capital day series indexed by (fold, day), folds 0-6 (`readers/pbo.py`, the day sum as `dsr.py`'s `pooled`).
  A column is kept only if it covers the modal (fold, day) set fully; the dropped files are printed with their
  coverage. Two universes:
  - **ALL:** every kept net book (arms x book designs x costs): selection of arm and book together.
  - **ARM:** one column per day file, its `E5_rel_mark_net_0.0004` book: selection of the arm (model) alone.
- **CSCV:** the rows in S = 16 contiguous blocks in time order; all C(16, 8) = 12870 splits into in-sample (8 blocks)
  and out-of-sample (the other 8). Per split: n* = the column with the best in-sample SR / day; w = its relative rank
  of OOS SR among all columns, in (0, 1); lambda = log(w / (1 - w)). PBO = the share of splits with lambda <= 0.
- **Verdict per universe:** INFORMATIVE if PBO < 0.25; WEAK if 0.25 <= PBO < 0.5; NOISE if PBO >= 0.5 (choosing
  the in-sample best is no better than choosing at random).
- **Printed, counted for nothing:** S = 10 and S = 20 (ARM only, if fast); the mean OOS SR of n* and the share of
  splits where it is < 0 (probability of loss); the slope of OOS SR on IS SR of n* across splits (degradation); the
  median OOS rank of E5 of the q0123 file itself; the DSR of P0-1's reference groups recomputed with V from the current
  set of day files at N = 100 and at N = 150 (trials since P0-1 added), and the effective N by eigen-entropy.
- **What it decides:** NOISE on ARM means the arm-to-arm differences we read for 80 rounds were mostly noise: the next
  step changes the field (horizon, universe or target), not the arm. INFORMATIVE on ARM keeps model work on this
  field, with selection discounted by the DSR bar.

## Rounds FACTATTR and EDGEDECAY (2026-12-12, written before either is computed): what the shared edge is, and how it left
Round PBO: no arm loses out-of-sample inside folds 0-6, yet every arm lost on fold 7 and the sealed rows. Two book-only
readings name the shared edge. One reader, `readers/factattr.py`, one series of rows:
- **Rows:** folds 0-6 of the WD draw (`-y365wd-001/stack/out`, seed-mean margin and difficulty, as `trio.py`), fold 7
  of `-y365live7wd-001/out`, and the sealed rows (`sealed_rows.parquet` of Round SEAL, the prod model). Where two
  sources share a day, the later source wins (fold 7 over folds 0-6, sealed over fold 7); the overlaps are printed.
- **Books** (per capital, `day_capital`, the 5-bar hold, the timestamp-centred move `rk`, as `trio.py` / `seal.py`):
  - **E5:** split on the margin, size exp(difficulty), maker 0.0004. The dependent series.
  - **MOM:** split on the timestamp-centred `ret_1d`, size 1, cost 0 (the factor's own return).
  - **ACT:** split on the timestamp-centred |ret_1d| (long the coin that moved most in 24 h, short the least), size
    1, cost 0.
  - REV = -MOM is not a separate regressor.

**FACTATTR.** OLS of E5's day P&L on MOM and ACT day P&L (with a constant), on folds 0-6 pooled, each fold, fold 7 and
the sealed rows. Printed: the betas, Newey-West t (5 lags), R2, the alpha's day mean and its share of E5's day mean,
and the decomposition E5 mean = alpha + sum(beta x factor mean) per period.
- **Verdict on folds 0-6 pooled:** OWN EDGE if the alpha is >= 50 % of E5's day mean AND its Newey-West t >= 2;
  FACTOR if the alpha is < 50 % of E5's day mean, or its t < 1; MIXED otherwise.
- **On the fresh periods (printed, the reading that matters):** with the folds 0-6 betas held fixed, the share of E5's
  fresh-period loss that beta x the factors' fresh return explains.
- What it decides: FACTOR means the model mostly rode a known, model-free factor; the next work measures that factor's
  regimes, not new arms. OWN EDGE means the model holds something beyond the factors, and its fresh loss is its own.

**EDGEDECAY.** The E5 maker day series over all rows, in time order.
- The trend: OLS of the E5 day P&L on time (years) over folds 0-6, with Newey-West t (5 lags).
- The fresh mean: the mean over fold 7 + sealed days, against the distribution of every rolling window of the same
  length inside folds 0-6 (the share of windows at or below it).
- **Verdict:** FADE if the folds 0-6 trend has t <= -2; BREAK if t > -2 AND the fresh mean is at or below the 5th
  percentile of the windows; NEITHER otherwise (a bad stretch the history has seen before, like fold 4).
- Printed: the rolling 90-day SR / day of E5, MOM and REV, sampled monthly, and the same verdict for MOM.
- What it decides: FADE points to a decaying anomaly (more data on the same field will not bring it back); BREAK to a
  regime switch (REGIME's forward test, or a field whose edge does not depend on that regime); NEITHER keeps the
  family alive, waiting for fresh days (paper journal).

## Round AGEDECAY (2026-12-12, written before it is computed): does the model know the market only for a while after its newest training day?
The owner's idea (2026-12-12): the market changes, but a model may know it for a limited time; so validate and test on a
month or less, then retrain with the previous validation month and open a new test month. A fact that bears on it:
in the rolling runs the validation is the last 15 % of the 1095-day train window (`val_share` 0.15, about 164 days),
which the model never trains on. So on a fold's first test day the newest TRAINED day is about 5.5 months old, and on
its last test day about 11.5 months.
- **The reading** (book only; the WD draw, folds 0-6, rows and books as Round FACTATTR, `readers/agedecay.py`): every
  test day gets its month of the test window, m = 1..6 (30-day steps from the fold's first test day).
  - Per m, pooled over the 7 folds: E5 maker day mean and SR / day, the folds with a positive mean, and the mean rank
    IC of the margin against `rk` per timestamp.
  - The slope of the per-fold-month rank IC on m (42 points, fold fixed effects), with a fold-cluster bootstrap CI90
    (2000 resamples of whole folds).
- **Verdict:** AGES if the slope's CI90 is below 0 AND m = 1 has a higher mean rank IC than m = 4..6 in >= 5 of 7
  folds; FLAT otherwise.
- **Printed, counted for nothing:** fold 7 and the sealed rows by month after their own train end; and, from the run
  folders, the newest TRAINED day (the validation cut `cut_v`) of fold 7 and of the prod model, so the age of the
  model on the fresh periods is known.
- **What it decides:** AGES makes Round FRESH (below) the next training arm. FLAT means staleness between about 5 and
  12 months does not matter; FRESH is then still the only test of a model under 1 month old, but its priority drops
  below the field change.

## Round FRESH (2026-12-12, pre-registered now, trained only if the owner gives a GPU runtime)
One change to the WD recipe: `rolling.val_share` 0.15 -> 0.03 (about 33 days of validation, so the model trains up
to about one month before each test window). Same folds (7 x 180 days), 4 seeds (0-3), same artifact.
- **Judged:** E5 maker per capital, four-seed ensemble, folds 0-6, against WD's seeds 0-3 on the same days.
  - PASS if the day mean is above WD's with the fold-paired difference above 0 in >= 5 / 7 folds, AND the month-1
    mean rank IC (as AGEDECAY) is above WD's in >= 5 / 7 folds.
  - FAIL otherwise.
- **Printed:** fold 7 retrained the same way, if the runtime allows (the fresh data the idea must survive); the best
  epoch per fold (a 33-day validation may select worse epochs).
- **What it decides:** PASS opens the monthly cadence (test_span 30D, step 30D): its cost (about 40 folds) is
  pre-registered then. FAIL closes the recency question on this field.

### Amendment to Rounds AGEDECAY / FRESH (2026-12-12, after AGEDECAY ran, before FRESH trains)
AGEDECAY's premise was wrong: `val_share` applies to the expanding train window, so validation spans 156-318 days in
WD folds 0-6 (346 in fold 7, 359 in the prod model), not about 164 days. AGEDECAY's rule and verdict are unchanged
(FLAT). FRESH: `val_share` 0.03 gives about 31-64 days of validation in folds 0-6 (about 69 in fold 7), not 33; the
arm, its rule and what it decides are otherwise unchanged. Its priority is lowered per AGEDECAY's rule.

## Round SLOT1K (2026-12-12, written before it trained): the owner's slot encoding at 1000 bins
The owner (2026-12-12): train SLOT with the inputs cut into 1000 parts, so the step between slots is about 0.1 %. Read
as 1000 TRAIN-quantile bins per channel (each holds 0.1 % of the TRAIN values), the only change to Round ENC's SLOT arm
(`modular-rolling-y365slot1k-001`: Y365 + `stem.encode` slot, `stem.encode_bins` 1000), seeds 0 / 1 / 2, 7 folds, on
an L4. The slot encoder now scatters instead of building a one-hot (identical output, tested), so 1000 bins fit.
- **The lead's expectation, written before:** worse than SLOT-8. With 1000 bins each channel becomes a 1000-entry lookup
  table whose entries see about 0.1 % of the rows each, on a target whose signal is small (Round FACTATTR); SLOT-8
  already doubled the fold spread. The arm runs because the owner proposed it and its answer bounds how fine an input
  encoding can be.
- **The rule (Round ENC's, seeds 0 / 1, E5 maker, combo per capital, against Y365 seeds 0 / 1):** promising = pooled
  SR / day >= 0.0777 AND folds > 0 >= 6 / 7 AND Calmar >= 1.66 AND the block CI of the day mean > 0.
- **Printed, counted for nothing:** the same against SLOT-8 (SR / day 0.0880, Calmar 1.30); the three-seed ensemble;
  the seed gaps and fold sd; `flat_bins` from the encoder fit; the best epoch per fold; seconds a fold.
- **Readers:** `gru7.py` (against Y365 and against SLOT-8) and `read_night.sh slot1k`.

## Round BREAKDESC (2026-12-12, written before it is computed): what changed in the market in August 2026 (a description)
Round FACTATTR / EDGEDECAY: E5's alpha broke in August-September 2026, momentum in October. Per day, causal (the
trailing 30 days ending the day before), from the 23 coins' `ret_1d` sampled every 6 bars (non-overlapping daily
returns), over the WD folds 0-6 rows, fold 7 and the sealed rows (`readers/breakdesc.py`):
- **DISP:** the cross-sectional sd of the daily returns, averaged over the 30 days.
- **CORR:** the mean pairwise correlation of the coins' daily returns over the 30 days.
- **BTCVOL / BTCRET:** BTC's daily return sd and its summed return over the 30 days.
- **MKT:** the equal-weight market's summed return over the 30 days.
- **FUND:** the mean funding rate over the coins and the 30 days (funding files to 2026-11-30, API after).
- **Periods:** GOOD (folds 0-6 without 2025-03-01 .. 2025-05-31), DIP (2025-03-01 .. 2025-05-31, fold 4's loss), BREAK
  (2026-08-01 .. 2026-12-11).
- **A variable separates** if BREAK's mean is outside the 5-95 % range of GOOD's daily values AND DIP's mean is on the
  same side of GOOD's median. Printed per variable: the three means and GOOD's 5 / 50 / 95 %.
- **Printed, counted for nothing:** E5 maker's day mean by tercile of each variable (terciles fitted on folds 0-6), in
  folds 0-6 and in BREAK.
- **What it decides:** a separating variable becomes a pre-registered gate ("trade only inside GOOD's range"), judged
  forward only (paper journal). None separating means the break is not visible in these simple states.

### Amendment to Round SLOT1K (2026-12-12 ~18:05 UTC, after fold 0 seeds 0 / 1 trained, before any TEST number was read)
Both finished fold-seeds of the 1000-bin arm at lr 1e-4 picked epoch 1 (VAL rank IC 0.071 / 0.069) and stopped at
epoch 4: the tables learn the TRAIN rows within one pass. The owner (2026-12-12): lower the learning rate tenfold. The
lr 1e-4 run was stopped; its two fold-seeds stay in `modular-rolling-y365slot1k-001/out`, unread.
- **The judged arm is now SLOT1K-LR** (`modular-rolling-y365slot1klr-001`): the 1000-bin arm with lr 1e-5 and
  `epochs` 12 (a tenfold smaller step needs more passes; early stop patience 3 unchanged), seeds 0-2, 7 folds.
- The rule, the reference (Y365 seeds 0 / 1), the printed lines and the readers are those of Round SLOT1K. The best
  epoch per fold is printed; if most folds pick epoch 11 or 12, the budget was too short and the note says so.
- It differs from SLOT-8 in three things (bins, lr, epochs), so the comparison with SLOT-8 stays printed only.

## Round ALPHAATTR (2026-12-12, written before it is computed): which coins and which trades carried E5's alpha, and which broke
Round BREAKDESC: the break is in the learned cross-sectional relation, not the market's state. Book only, WD folds 0-6,
fold 7 and the sealed rows (loaders as `factattr.py`), `readers/alphaattr.py`.
- **A trade:** an E5 leg (split on the seed-mean margin), its unsized P&L = side x the timestamp-centred 5-bar move
  `rk` - 0.0004 (as `diag_regime.py`). Periods: GOOD (folds 0-6), FOLD7, SEALED.
- **Per coin and leg:** trades, mean P&L, sum of P&L, per period. The top 5 coins by GOOD sum.
- **Verdict:** CONCENTRATED if the top 5 coins hold >= 60 % of GOOD's summed P&L AND >= 60 % of the summed loss of
  FOLD7 + SEALED; DIFFUSE otherwise.
- **Printed, counted for nothing:**
  - Trades by the traded coin's momentum decile inside the timestamp (`ret_1d` centred): count and mean P&L per decile
    and leg, per period. The share of trades on the momentum side.
  - By the size tercile (exp(difficulty), terciles fitted on GOOD): mean P&L per period.
  - By hour of the decision close (00 .. 20 UTC): mean P&L per period.
  - Long and short legs: mean P&L per period, and the share of GOOD's summed P&L each leg holds.
- **What it decides:** CONCENTRATED names a group whose behaviour changed (the next reading is that group's market);
  DIFFUSE means the relation broke across the board.
- Amendment 2 (18:22 UTC, implementation only): the slot stem now runs as a weighted embedding bag (the same function
  of the same parameters, tested against the dense path; e7c447d). On the L4: about 25 s an epoch and 5.9 GB, against
  80 s and 20 GB, so the three seeds train in parallel (WORKERS=3). The run restarts from fold 0; the rule is unchanged.

## Round LABF7 (2026-12-12, written before fold 7 is read): the lab's first candidates on the held-out fold 7
The lab's first sweep (`lab/README.md`, 21 trials counted in `lab/trials.csv`) put two lines above the E5 level on
folds 0-6, and their profile (`run.py --profile`) is not the momentum bet E5 was: longs in the top momentum decile
0.13-0.16 of the time (MOM 1.00), both legs positive, top-5 coins 0.49-0.76 of the sum (MOM 2.95).
- **Candidates, fixed now:** C1 = `--model mlp --target sign` (h 5, all features; folds 0-6 SR / day 0.140, 7 / 7);
  C2 = `--model lgbm --target rank` (h 5; SR / day 0.087, 5 / 7, rank IC 0.080). No other line is opened on fold 7.
- **Seed check, before fold 7 counts (C1 only, the MLP is seed-dependent):** C1 at seeds 1, 2, 3 on folds 0-6; C1
  passes if all three have SR / day >= 0.07 (the E5 level) and folds > 0 >= 5 / 7.
- **The fold-7 rule (a refutation check: 94 days give an SR / day standard error near 0.10, so fold 7 can break a
  candidate, not confirm one):** a candidate is REFUTED if its fold-7 book day mean <= 0 (E5 lost there); it SURVIVES
  if the day mean > 0, and is called promising only if fold-7 SR / day >= 0.05 as well.
- **Printed, counted for nothing:** the deflated Sharpe of the folds-0-6 SR with N = the trials in `trials.csv` at the
  time; the fold-7 profile. The sealed period (2026-10-01 on) is not in the lab panel (its candles end 2026-10-01);
  a survivor needs the feature store refreshed and that period read next.
- **The lead's expectation:** C2 survives fold 7 with a small mean, C1's seed spread is wide (an MLP at one seed won 7 / 7
  of 21 tries, the classic selection winner).
