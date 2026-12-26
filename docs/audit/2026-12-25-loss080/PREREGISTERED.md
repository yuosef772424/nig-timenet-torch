# LOSS080: MASTER and MANY trained on until the training loss is 0.80, every epoch kept; and one side with the market taken out

Written 2026-12-25, before any profit, rank IC or test score of this round was seen. Seen before: `baddays-001.md`, and the TRAINING loss alone of one fold (2023Q4): MANY 0.950 after 20 epochs, 0.891 after 100, 0.868 after 153;
MASTER about 9 s an epoch. Owner 2026-12-25: improve the model, do not only say why it fails; one side alone should not lose day after day even in a trend; train MASTER on, stop at 0.8 and keep every epoch; MANY too.

## A. Training on
- Code `lab/xs/xs_more.py`. MASTER: seeds 2 and 3, the recorded training, stop at a training loss of 0.80 in the place of 0.95. MANY: seeds 20 and 21, the recorded training with a constant rate (the recorded one is 0 at epoch 24).
- 16 quarters 2022Q3 .. 2026Q2, walk-forward, open coins only; nothing from 2026-07-01 on. Every epoch leaves its weights and its scores of the test and validation days. A limit of epochs is set from the loss probe alone and written here
  as an amendment before the first score is read; a fold that meets the limit above 0.80 counts with its last epoch and is named.
- **Decides:** the epoch at which the loss first reaches 0.80, mean of the two seeds' daily ranks, net in % a day of capital in the book of XS1 (`xs_book.py`: 10 % a side, 0.08 % a side, funding). Control: MASTER at 0.95 on the same path;
  MANY's recorded training. BETTER: above the control on both halves and the CI95 of the daily difference (5-day blocks) above 0. WORSE: the interval below 0. Else NO DIFFERENCE SHOWN.
- **Information, chooses nothing:** the first epochs at 0.95, 0.90 and 0.85; the correlation with volatility; the jump part.
- **The owner's measure:** one side alone, 10 % of the coins, as in BADDAYS: days lost, share of the lost days in runs of five or more, longest run, for buys and sells at each stop.
- **Futility look** after the first seed of a model on all 16 quarters: if 0.80 is more than 0.02 a day under the control, its second seed is not trained and the verdict is WORSE ON ONE SEED. A good look ends nothing.
- **Expected:** the training label has each day's mean taken out, so a longer training cannot teach the direction of the market: the runs of one side stay. The ranking may gain (LONGTRAIN: 24 epochs beat 8) or start to learn the training days by
  heart. The lead's guess: a little gain to 0.90, a loss at 0.80.

## B. One side without the market
Saved scores, no training. The desk's trades of one side (10 %, MASTER and MANY), each day together with the opposite trade in the market, sized by the beta of the chosen coins (60 days, known at 00:00 UTC):
- HEDGE-BTC: the opposite side in BTCUSDT for the same five days, 0.16 % cost and funding; HEDGE-ALL: the opposite side in all open coins (the desk's own trades of that side).
- Read: result a trade, days lost, share of lost days in runs of five or more, longest run, worst run (sum), against the bare side. **SOLVES if, for both sides of both models, the worst run loses less than half of the bare side's and the net a trade
  stays above 0 on both halves.** These years have been read many times: a pass is a design for the paper desk and not a proof of profit.

## Amendment 1 (2026-12-25, after part B and the loss probe, before any score of A or C exists)
- **Part B is read** (`hedge.txt`): HEDGE-ALL meets the rule, HEDGE-BTC does not.
- **Part A, limits:** MANY 600 epochs (0.835 after 300 on 2023Q4). Its scores are written every fifth epoch, at the first epoch at 0.95, 0.90, 0.85 and 0.80 and at the last one; its weights every epoch.
- **Part C, the owner's point (2026-12-25): the models say 50 % up and 50 % down every day.** That is so by construction: each day's mean is taken out of the label. Arm `manyabs`: MANY as recorded (24 epochs, cosine rate, seeds 20
  and 21) with ONE change, the label is the coin's own five-day move in units of 10 % (`xs_loss.abs_mse`, no weight), so the day's mean stays in it. The mean forecast of a day is then its view of the market.
  - Centre, known beforehand: the mean forecast of the 180 validation days before the quarter. f = the share of the day's coins whose forecast is above it.
  - TILT: a fifth of the coins a day, f of them bought (the highest forecasts) and 1 - f sold (the lowest); desk trades, the riskiest fifth of the sells dropped. FIXED: the same forecasts, half and half. MANY: the recorded one, half and half.
  - **PASSES if** TILT earns more a trade than FIXED and than MANY on both halves, and its worst run of lost days loses no more than theirs. Beside it: the rank correlation of the day's mean forecast with the market's next five days,
    10-day blocks, CI95, by half.
  - **Expected: it fails.** MARKETTIME (a net for the market's direction) was undecided, 15 known conditions said nothing in BADDAYS, and four years hold about 290 separate five-day moves of the market. It costs minutes, and it is the direct test.
- **Part A, limit of MASTER:** 150 epochs (its probe on 2023Q4: 0.998 after 4, 0.970 after 12, 0.953 after 19). Written before any score was read. Two Kaggle sessions, four T4.

## Amendment 2 (2026-12-25, after part C was read: `tilt.txt`, `tilt_check.txt`)
Part C FAILED its rule by the worst run (-114 against -52 and -34), while the forecast of the market held on both halves (rank correlation +0.17, both intervals above 0), against the lead's expectation. These days have been read many times.
- **EARLIER, a test on days this arm never saw:** the same arm, seeds 20 and 21, trained walk-forward for 2021Q3 .. 2022Q2 (`lab/xs/xs_more.py` with folds from 2021-07-01; nothing else changed). HOLDS if over the four quarters together the rank
  correlation of the day's forecast with the market's next five days is above 0 AND the tilted fifth earns more a trade than half and half (price to price, 0.16 %). It is weak: about 73 separate five-day moves, few coins and little training
  data. Failing it lowers the trust in part C; passing it does not prove it.
- **HALFTILT, chosen after the fact, information only:** the order of the recorded MANY, the share bought = 0.5 + k (f - 0.5) for k = 0, 0.25, 0.5, 1. If a k is kept for a paper book, new days alone judge it.

## Amendment 3 (2026-12-25, owner: the same idea on MASTER; written before any score of it exists)
- Arm `masterabs`: MASTER's training (Adam 1e-5, one day a step, its own rows) with ONE change of the label, the coin's own five-day move in units of 10 %, as in `manyabs`. The stop at 0.95 belongs to the old label's scale, so the length is fixed at
  24 epochs, as in `manyabs`; every epoch is kept. Seed 2 on the 16 quarters first, seed 3 only if seed 2 confirms.
- Same reading as part C (`tilt_read.py`, epoch 24): the centre, a fifth of the coins, TILT against FIXED and against the recorded MASTER.
- **CONFIRMS part C if** the rank correlation of its daily mean with the market's next five days is above 0 on both halves with its four-year CI95 above 0, AND TILT earns more than FIXED on both halves. Part C's own rule (with the worst run) is
  printed beside it. Other epochs are information.
- The MANY folds of part A were to be paused to make room; the pause did not take effect, so they run beside this arm (slower, nothing else changed).
- Read before this arm has a score: EARLIER DOES NOT HOLD (`earlier.txt`): on 2021-07 .. 2022-06 the forecast of the market is worth -0.001 [-0.183, +0.188], the tilt -0.34 % a trade against +0.01.

## Amendment 4 (2026-12-25, after seed 2 of `masterabs` was read: `tilt_master.txt`; before its seed 3 and before any score of the earlier days)
- `masterabs` seed 2 **CONFIRMS** by amendment 3 (market +0.104 [+0.017, +0.190], halves +0.050 and +0.154; TILT +0.43 / +0.88 against FIXED +0.25 / +0.20) and **FAILS part C's own rule** (worst run -121 against -38 and -33). So seed 3 is trained; the
  two seeds together are read the same way and are the verdict of the arm.
- **EARLIER for MASTER:** `masterabs`, seeds 2 and 3, on 2021Q3 .. 2022Q2, the test and the rule of amendment 2 (`earlier.py`). The arm never saw these days, but MANY's reading of them is known. If it DOES NOT HOLD, the direction part is closed for money whatever
  seed 3 says, and stays a paper book at most.
- Part A, MASTER seed 2 on 16 quarters (`more_master_s2.txt`): 0.80 less 0.95 is -0.001 a day, NO DIFFERENCE SHOWN; the futility look says go on, so seed 3 is trained.
- **Read (`earlier_master.txt`): EARLIER DOES NOT HOLD for MASTER either:** market +0.000 [-0.192, +0.229], TILT +0.42 % a trade (worst run -304) against half and half +0.51 (worst run -55). The direction part is closed for money, whatever seed 3 of
  `masterabs` says.

## Amendment 5 (2026-12-25, the owner's question: does `masterabs` hold another information than `manyabs`? Written before the reading; no training)
Seen before: each arm's own correlation with the market, its TILT and its quarters, and both EARLIER results. Not seen: anything that puts the two arms together. `readers/view_read.py`, epoch 24, all the seeds there are (named in the output).
- **1. Another information?** The partial rank correlation of MASTER's daily level with the market's next five days, MANY's level taken out (ranks, 10-day blocks, CI95). **YES if** the four-year interval is above 0 and both halves are above 0.
  Beside it the same with nine plain conditions taken out (the market's return over 1, 5, 20 and 60 days, its spread over 20 and 60, BTC's return over 5 and 20, the breadth of the day) and the correlation of each level with each condition: what the view is made of.
- **2. Of use?** Book AGREE, MASTER's order: where both arms are on the same side of one half the share bought is the mean of theirs, else half and half. **YES if** on both halves it earns more a trade than the recorded MASTER, its worst run loses no more than twice
  the recorded one's, AND on 2021-07 .. 2022-06 it earns more than half and half. BOTH (the mean share every day) is printed beside it.
- **3. Where** (information, chooses nothing): the correlation by calm and wild market, by rising and falling market, by the strength of the view, and with the market's move over 1 to 20 days.
- These are about 40 numbers on days read many times: one good cell of part 3 is not a finding. Only 1 and 2 are answers. **Expected:** 1 no or undecided, 2 no (EARLIER failed for both arms).
- **Read (`view_main.txt`, `view_early.txt`; `masterabs` seed 2 alone on 2022-26):** 1. NOT SHOWN: with MANY's view taken out MASTER keeps +0.044 [-0.041, +0.124]; the other way round MANY keeps +0.147 [+0.053, +0.242]. 2. NO: AGREE +0.81 a trade but worst run -128, and on
  2021-07 .. 2022-06 +0.27 against half and half +0.51. The two views are made differently (rank correlation 0.36; MASTER leans against the last five days, MANY leans with the last sixty). Read once more with seed 3, by the same rules.
- **Read with both seeds (`tilt_master_2seeds.txt`, `view_main_2seeds.txt`), the verdict of `masterabs`:** CONFIRMS by amendment 3 (market +0.112 [+0.026, +0.198], halves +0.046 and +0.174; TILT +0.82 a trade against FIXED +0.31) and FAILS part C's own rule (worst run -146
  against -36 and -33). Amendment 5 stays: 1. NOT SHOWN (+0.056 [-0.026, +0.136]); 2. NO (AGREE +0.97, worst run -80 against a limit of -65, and it lost to half and half on the earlier days). Closed for money by amendment 4.

## Part D (2026-12-26, owner: panel-001 with the same settings and our direction mechanism; written before any number of it)
- **What is already there:** the arm `relative_rank_loss` (rank IC 0.107 / 0.108 on panel-001's one split, 0.086 walk-forward) learns the coin's own 8-hour return with the market in it (NIG loss on the raw return, the rank term beside it) and sees the market's mean among its
  inputs. So the label half of the mechanism needs no new training. What it never had is the other half: the centre from the validation forecasts and the share of buys.
- **Data:** the saved forecasts of `panel-rolling-ref-002`, the same arm walk-forward (7 folds of 180 days, seeds 0 and 1, about 100 coins, every 4 hours, trained on at most 400,000 rows and 8 epochs where panel-001 had all rows and 25). Panel-001's own test days run past 2026-07-01 and are not opened.
- **Mechanism as in part C:** centre = the mean forecast of the fold's validation moments; f = the share of the moment's coins above it (mean of the seeds); a fifth of the coins, f of them bought from the top, 1 - f sold from the bottom, held 8 hours, 0.16 %. FIXED: half and half.
- **Decides:** KNOWS if the rank correlation of the moment's mean forecast with the market's next 8 hours is above 0 on both halves of the days (blocks of 10 days, CI95 of the whole above 0). WORKS if also TILT earns after cost on both halves, more than FIXED on both.
- **Information:** the same forecasts averaged over a day and held five days (as MANY and MASTER are), and by fold. If KNOWS fails, no new training of this arm for direction is proposed; if it holds and cost eats it, the next arm is the same net with a five-day label.
- **Expected:** KNOWS undecided, WORKS no: FIXED earns 0.06 to 0.08 % a day before cost.
- **Part D read (`panel_tilt.txt`): KNOWS, DOES NOT WORK.** Forecast against the market's next 8 hours +0.067 [+0.041, +0.092], halves +0.069 / +0.066, all seven folds and both seeds above 0. Before cost TILT +0.107 % a trade against FIXED +0.057; after 0.16 % it is
  -0.053 against -0.103. Over five days the same forecasts know nothing (-0.014).
- **After the fact (`panel_tilt_check.txt`, chooses nothing):** four hours later +0.025 is left and eight hours later nothing, so it needs an entry at the close of the bar. The market's own last moves explain about a third of it (+0.066 to +0.046). The gain sits in the strongest views:
  in the strongest 5 % of the moments (ranked among the 1000 before) TILT earns +0.33 % after cost, above 0 in 7 of 7 folds; in the strongest tenth +0.20 [+0.02, +0.51] by days, and +0.005 without its best 5 % of days. Five bands were looked at on days already read: a hypothesis (STRONGVIEW), not a result.

## Part E, STRONGVIEW (2026-12-26, written before the days are opened; the owner allowed ONE reading of 2026-06-20 .. 2026-09-26)
- **Rule, fixed:** panel-001's own arm `relative_rank_loss`, seeds 0 and 1, its saved forecasts of its test days. Centre = the mean forecast of its validation moments (2026-02-24 .. 2026-06-15); view = the mean over the seeds of the moment's mean forecast less its centre. A moment is traded only if
  the size of its view ranks above 0.95 among the 1000 moments up to and with it (at least 300; the validation moments come before the test ones). Then TILT as in part D: a fifth of the coins, held 8 hours, entry at the close, 0.16 %.
- **HOLDS if** the traded moments together earn above 0 after cost a trade AND more than half and half on the same moments AND the rank correlation of the view with the market's next 8 hours over all test moments is above 0. **DOES NOT HOLD** otherwise. Fewer than 15 traded moments: UNDECIDED.
- **Weak by its size:** 588 moments, so about 30 traded ones in clusters of a few days: passing is a reason for a paper book and no proof; failing takes the rule out of the plan. The strongest tenth and all moments are printed as information. Nothing is tuned and nothing is read again.
- These days were read once before for the arm itself (`docs/results/panel-001.md`: rank IC, the whole book, always below 0 after cost), never by the view of the market. No coin or day beyond these saved forecasts is opened.
- The code is run first on fold 6 of `panel-rolling-ref-002` (days already open).
- **Dry run on fold 6 (open days), before the reading:** the code gives part D's numbers for all moments (-0.091 against -0.096, view +0.040), but the strongest 5 % earn -0.030 there on 34 moments, where part D's check had this fold above 0: there the 1000 moments before came from the fold before, here
  from the fold's own validation days. So the rule already leans on how "strong" is measured. It is read as registered.
- **Part E read once (`strongview.txt`): STRONGVIEW DOES NOT HOLD.** 588 moments, 33 traded: -0.362 % a trade after cost (half and half on the same moments -0.409); view against the market -0.031 [-0.160, +0.074]. The order of the coins held (rank IC 0.108). The rule leaves the plan; these days are used up for it.

## Part F, PANEL5D (2026-12-26, owner: train the panel on a five-day target; written before any score of it)
- **One change:** the label's length, 30 bars of 4 h in the place of 2 (high, low and close alike). All else is `panel-rolling-ref-002` (relative inputs, rank term, GRU, lr 3e-4, 400,000 rows, 8 epochs, patience 3, `val_rank_ic_reg`, 7 folds of 180 days, embargo 2 days on top of the purge by label end,
  now five days), seeds 0 and 1. It runs on the CPU of this machine: no GPU session answers.
- **Data:** the November artifact was overwritten; `lab/xs/panel_long.py` builds it from the raw candles for the 101 coins the recorded run traded. Check: with the old label all 654,487 recorded test rows are found and their labels agree within 6e-8. Difference named: the recorded run chose each fold's
  100 coins among 535, here among those 101. Nothing from 2026-07-01 on is read.
- **Book:** at every 4-hour moment a fifth of the coins, held five days, 0.16 % a trade, no funding, no stop, seeds' mean ranks; centre, share and TILT as in part D. Control: the recorded 8-hour forecasts on the same moments, held five days. Intervals: blocks of 20 days.
- **ORDER:** EARNS if half and half is above 0 after cost on both halves with the CI95 above 0; BETTER if its difference to the control has a CI95 above 0.
- **SIDE:** KNOWS if the view's rank correlation with the market's next five days is above 0 on both halves, its CI95 above 0. WORKS if also TILT is above 0 and above half and half on both halves and its worst run is no more than twice as deep. WORKS is no money: MANY and MASTER passed KNOWS and failed on other days.
- **Futility look** after seed 0 on all 7 folds: seed 1 is not trained if half and half is at or below 0 after cost AND the view's correlation is at or below 0.
- **Expected:** a rank IC of 0.06 to 0.10, ORDER undecided, SIDE no.
- **Amendment 1 (2026-12-26, before any score was read):** the owner opened an L4 and asked for speed. All 14 runs (7 folds, seeds 0 and 1) train there side by side from the start; the unfinished CPU runs are dropped. The futility look saved time only and is therefore not used; the rules above are read once, on both seeds.
- **Reading of part F (2026-12-26, once, both seeds, 14 of 14 runs; `panel5d.txt`):** ORDER: **NOT SHOWN TO EARN, NOT SHOWN BETTER.** Half and half +0.090 % a trade after cost [-0.189, +0.410], 0.000 in the first half and +0.179 in the second; the 8-hour forecasts held five days -0.006, difference +0.095 [-0.040, +0.260].
  The rank IC over five days is 0.102 (0.086 for the 8-hour forecasts). SIDE: **DOES NOT KNOW** the market: +0.044 [-0.030, +0.116]. TILT +0.206 % a trade [-0.13, +0.56], above half and half on both halves, but the difference is +0.117 [-0.12, +0.33], and its worst run is -93 against -70.
  In words: the longer label moves the book from nothing to a small gain, all in the right direction and none of it proven. The table was read before part G's arms ended.

## Part G, PANELOWN (2026-12-26, owner: "add a fold 0 trained on the target with the direction added; if it gives a result, complete the rest"; written while part F still trains, before any score of either)
- **Why:** part F's label holds the market, but its rank term compares coins inside one moment only and the likelihood reaches the trunk with weight 0.3, so little teaches the net the market's side.
- **One change against part F:** MANY's own-move term of part C (squared error against the coin's own move in units of 10 %) is ADDED to the rank term with weight 1 (`lab/xs/panel_own.py`, kind `rank_ic_own`). Data, seeds 0 and 1, epochs, and the epoch choice (`val_rank_ic_reg`, blind to the side: a named limit) stay.
- **Gate on fold 0 only** (test 2023-01 .. 2023-06, about 36 separate five-day windows, so it can only stop or go on, it proves nothing). GO ON to folds 1 to 6 if: the view's rank correlation with the market's next five days is above 0 on both seeds and, seeds averaged, above part F's on the same fold; AND TILT after cost
  is above 0 and above the half-and-half books of both arms on this fold. Otherwise STOP.
- **If it goes on:** part F's rules for SIDE and ORDER decide on folds 1 to 6 alone, since fold 0 chose the arm; the difference to part F on the same moments is given with its CI95.
- **Amendment 1 (2026-12-26, before any score, owner: "by the same way as MANY's direction"):** in MANY the own-move term took the PLACE of the relative loss. So two arms run on fold 0, seeds 0 and 1: **OWN** (kind `own`, the term in the place of the rank term, as in MANY; the panel's likelihood stays in both) and
  **RANKOWN** (kind `rank_ic_own`, both terms). Each meets the gate above by itself; if both pass, OWN goes on. The gate reads two arms, so a pass is weaker still; folds 1 to 6 decide.
- **Reading of the gate (2026-12-26, once; `panel_gate.txt`): both arms STOP; folds 1 to 6 are not trained.** The view's rank correlation with the market on fold 0: OWN -0.015 (seeds -0.025, +0.001), RANKOWN -0.029 (-0.029, -0.027), part F +0.016. TILT after cost: OWN -0.070 %, RANKOWN +0.129 %, part F +0.147 %;
  half and half -0.079, +0.071, +0.052. The rank IC is 0.083 and 0.095 against 0.100. With about 36 separate windows these differences are not shown; the gate only says that nothing asks for the other folds.
  - **What the net did (read after the gate):** the moments' mean forecast hardly moves in any arm: its spread over time is 0.2 to 0.8 % while the market's five-day move has 8 %. On the validation months the new target gives no view either (-0.009, -0.016, +0.018, -0.014), so it is not a loss between validation and test: the side was not learned.
  - **Named cause, not tested further:** 32 bars of 4 h (five days) of high, low and close hold little about the market's next five days; MANY sees more history and more inputs, and its view did not hold on 2021-07 .. 2022-06 either. Second, the epoch is chosen by the rank IC, which does not see the side.
  - **Next hypothesis:** keep part F's order (rank IC 0.102) and lower its noise, not its side: more seeds, or its ranks averaged with MASTER's and MANY's in the balanced book.
