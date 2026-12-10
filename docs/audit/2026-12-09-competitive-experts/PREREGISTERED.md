# Competitive experts on E5 — pre-registration (owner message 2026-12-09; written before any number is read)

Question: does training the experts by competition (every expert runs; the row trains only the lowest-loss expert; the
router is trained to name the winner; a handicap on the expert that wins most rows spreads the rows) make the experts
read BOTH regimes of E5 out of sample, where the soft-routed experts (A2r..A4m of `docs/results/mx7-e5-001.md`) read only
regime 0 (regime 1 ratio -0.33 .. +0.29, mostly negative)?

Set (exploratory, rule C5; a look): E5 `nig-envs e5` defaults seed 1 (50 coins, 1200 bars, 4 h, horizon 2); the round-3
recipe: presets `small` + `relative` + `market` + the arm's preset, `split.cross_section` true, `train.cross_section_loss
rank_ic`, `train.selection_metric val_rank_ic_reg`, `train.epochs 8`, early stop patience 3; seeds 0 and 1; one commit.

Arms (each differs from its parent in ONE thing):
- A0 `none`: no experts (parent of the rest).
- A1 `moe2`: two soft-routed experts with a shared expert and the learned top-1 router (the existing mechanism).
- C1 `comp2`: two competitive experts (no shared expert), winner = argmin NIG NLL of the close head + handicap, router CE
  on the winner, handicap step 0.01 (parent: A1; differs in the training rule, and in the absence of the shared expert
  which competition needs).
- C2 `comp2_nobal`: C1 with handicap step 0 (parent: C1; tests the owner's balancing claim).
- C3 `comp4`: C1 with four experts (parent: C1; two regimes, four experts).

Measured (TEST rows, per true regime, ratio to the oracle's rank IC of the same rows): close rank IC inside the timestamp
(`panel_report.group_reading`), pooled and per regime; the router's win share per expert (TRAIN, last epoch) and its
agreement with the winners; the mutual information (nats, max ln 2 = 0.69) between the TEST row's chosen expert and the true
regime; share of rows predicted up; the train-val gap. Trivial baselines (rule C1): A0 on the same rows, the shuffled score
(0), the model-free latent-regime reader of round 2 (pooled 0.062; regime 0 / 1 0.111 / 0.046).

Accept rule (written now):
- "Competition reads the regimes": a competitive arm's regime-1 ratio is above A0's AND above A1's on BOTH seeds, and its
  regime-0 ratio stays >= 0.6.
- "Balancing is needed": C2's largest win share exceeds 0.8 on a seed where C1's does not.
- "The router follows the winners": winner agreement > 0.7 and MI >= 0.15 for C1.
- Refuted for this set: no competitive arm passes the first rule. A refuted arm gets the C7 failure reading (what the
  experts learned per regime, win shares over epochs, the rows where the router and the winner disagree) before any next arm.

Known limits written in advance: E5 regime 1 failed out of sample in rounds 2-3 because the rule was memorised per
episode (about 20 regime-1 episodes in TRAIN); competition adds no episodes, so it may fail for the same cause. The winner
is picked by the NLL, which also rewards a wide sd; a specialisation by volatility instead of by sign would show as
MI with the regime high but regime-1 ratio unchanged.

## Amendment "Round 2" (2026-12-09, before any round-2 number): H11, the winner criterion

H11 (from `docs/results/competitive-experts-001.md`): the NLL criterion lets an expert win a row by memorising it or by a
lucky sd, so the partition carries no regime. Arm C4 = C1 (`comp2`, handicap 0.01) with ONE change: the winner is the
expert with the smallest |y - mu| of the close head divided by the batch's mean |y| (sd-free, order 1 so the handicap
keeps its scale); router kind `competitive_abs`, preset `comp2_abs`. Same artifact, recipe, seeds 0 and 1, same commit
for the new arm; A0 / A1 / C1 numbers are those of round 1 (runs reproduce).

Measured as in round 1, plus the winner-regime MI on VAL and TEST at the best epoch and at the LAST epoch (script
option `last`: 8 epochs, no best restore) and the train-val gap of the NLL at the last epoch.

Accept rule: H11 is supported if the winner-regime MI is >= 0.15 nats on VAL and TEST on both seeds at the last epoch
(the partition follows the regime) OR the train-val gap is < 2 nats on both seeds (less memorisation). It is refuted if
the MI stays < 0.05 on both seeds AND the gap stays > 2 nats; anything between is read as "moved, not enough". The
"competition reads the regimes" rule of round 1 (regime-1 ratio above A0 and A1 on both seeds and regime-0 ratio >= 0.6)
stays the rule for the ratio. A refuted H11 gets its C7 reading before H10 / H12.

## Amendment "Round 3: real data" (owner 2026-12-09: competitive, 4 experts, no balancing, on the real data, lr 5e-5)

Written before any real-data number of this study. Set: the real 4 h panel, artifact `preprocessing_output_1` (local copy
`/content/art1`), fold 0 of the expanding walk-forward (train to 2022-07-24, val to 2023-01-04, TEST 2023-01-06 ..
2023-07-05), 100000 rows per split cap, seeds 0 and 1, 8 epochs, `rank_ic` cross-section loss, selection
`val_rank_ic_reg`, batch 512, **lr 5e-5** (owner; the R4 reference of `docs/results/mx-real-4h-001.md` used 3e-4), one
commit. Configs: `real/a0.json`, `real/c4nb.json` (entry `jobs.rolling`).

Arms (one difference): A0 = R4's recipe (presets `relative`, `gru`, `heads.ordered_means false`) at lr 5e-5, no experts;
C4NB = A0 + presets `market`, `comp4_nobal` (four competitive experts, winner = lowest NIG NLL of the close head, no
handicap, router CE on the winner). The no-balance setting is the owner's; round 1 found no effect of balancing on E5.

Measured: TEST close rank IC per seed (cross-sectional, `rolling_summary`), VAL close rank IC, high / low rank IC, share
predicted up (realised 0.507), the metric-1 net book per day against the baselines of the report, the router's TEST row
share per expert and winner agreement, the train-val NLL gap per epoch. Trivial baselines: always_long, last_bar_asymmetry
(rank IC +0.058), shuffled score 0 (rule C1). R4 at 3e-4 (0.0677 / 0.0690) is context, not the baseline (lr differs).

Accept rule: C4NB "holds on real data" if its TEST close rank IC is >= A0's minus twice A0's seed spread on BOTH seeds AND
its net book is not below A0's on both seeds. It "helps" only if its close rank IC is above A0's by more than twice A0's
seed spread on both seeds. Failing the first gets a C7 reading before any further arm. Exploratory (rule C5): one fold,
two seeds; E5 round 1 predicts no regime specialisation (winner-regime MI 0), so on real data the expert specialisation is
read through the winners' share per coin group and per market-volatility tercile when the first rule fails.

## Amendment "Round 4: real data at the earlier model size" (owner 2026-12-09: a real training in parallel, model size as in the earlier rounds)

Written before any round-4 number. Size of the rounds 10-17 (`docs/jobs/modular-rolling-w2w-002.json`): `stem.d_model` 128,
`trunk.n_layers` 4, `n_heads` 8, `ffn_mult` 4, tower widths 64 (experts width 64 in the competitive arm), transformer trunk.
Set: artifact `preprocessing_output_1` (4 h), the expanding walk-forward capped at 7 folds (train span 1095 D, test 180 D,
step 180 D, embargo 2 D; a smaller number of folds is what the data allow), seeds 0 / 1, 100000 rows per split, 8 epochs,
batch 512, `rank_ic` term, selection `val_rank_ic_reg`, lr 5e-5, `heads.ordered_means false`, no EMA, no cosine, eager.
Arms (run in parallel as two processes, one difference): `big_a0` = preset `relative`; `big_c4nb` = `relative` + `market` +
`comp4_nobal`. Configs `real/big_a0.json`, `real/big_c4nb.json`. Not used from the W2W recipe: `branched`, `tail4`, the
decision head, the trunk objective, EMA, cosine (the competitive experts need towers that read `h.moe` only).
Accept rules as in round 3 (per fold and pooled: the close rank IC of `big_c4nb` is >= `big_a0`'s minus twice `big_a0`'s seed
spread on both seeds and its net book is not below; "helps" only above by more than twice the spread in >= 5 of the folds).

## Amendment "Round 4b: 30 epochs" (owner 2026-12-10: continue the four-expert no-balance model to 30 epochs)

Written before any round-4 number. Round 4's recipe with `train.epochs 30` and `early_stop.patience 30` (patience that
cannot stop the run before epoch 30; the weights of the best epoch by `val_rank_ic_reg` are still restored), for both
arms (`real/big_a0_e30.json`, `real/big_c4nb_e30.json`), so the baseline sees the same budget. Run dirs on the shared
Drive folder `crypto/nig_timenet_runs/ce1-big_*-e30`. The first runtime died before the 8-epoch round-3 outputs reached
Drive; their numbers are kept in `real/results_real.md`. Accept rules as in round 4; the best epoch of each run is
reported (a best epoch far below 30 = the extra epochs only memorise).
Scope of round 4b (decided from a timing run: one epoch of the large model is about 30 s alone, so 7 folds x 2 seeds x 30
epochs is hours): fold 0 only, seeds 0 / 1, the two arms as parallel processes; the other six folds only if fold 0 is
read first.

## Amendment "Round 4c: all folds" (owner 2026-12-10: start from fold 0, after fold 0 was read in `competitive-experts-003.md`)
Same configs as round 4b with `max_folds 7` and the same `run_dir` / `out`, so fold 0 resumes from its saved result and
folds 1-6 train (seeds 0 / 1, 30 epochs each; the data allow what they allow). Accept rules of round 4: pooled over the
folds and per fold, "holds" = close rank IC >= `big_a0`'s minus twice its seed spread on both seeds and net book not
below; "helps" = above by more than twice the spread in >= 5 folds. Written before any fold 1-6 number.

## Amendment "Round 5: GRU trunk, fold 0" (owner 2026-12-10: fold 0 only; if the earlier model used a transformer, build the new experiment with a GRU)
Round 4c is withdrawn: the two 7-fold jobs were stopped (by pid) during fold 1, no fold 1-6 number was read, fold 0 of
rounds 4b stands. The earlier rounds used the transformer trunk (`trunk.kind` default, 4 layers, 8 heads, d_model 128), so
round 5 changes that one thing: the preset `gru` (`trunk.kind gru`, 4 GRU layers over the tokens, d_model 128; `n_heads`
and `ffn_mult` are not read by it) is appended to each arm of round 4b. Arms: `gru_a0` = `relative` + `gru`; `gru_c4nb` =
`relative` + `market` + `comp4_nobal` + `gru`; configs `real/gru_a0_e30.json`, `real/gru_c4nb_e30.json`. Everything else
as round 4b (fold 0 only, seeds 0 / 1, 30 epochs, patience 30, lr 5e-5, rank_ic term, selection `val_rank_ic_reg`).
Questions: (1) does `gru_c4nb` hold against `gru_a0` by the round-4 rule (the transformer's failure may be the trunk's);
(2) does the GRU alone change `a0` against the transformer `a0` (close rank IC 0.0629 / 0.0645). Written before any number.

## Amendment "Round 6: the GRU arms to 50 epochs, continued from the 30-epoch checkpoints" (owner 2026-12-10: train the GRU for 50 epochs; build on the earlier model's weights so that only 20 epochs are trained)
Round 5's two arms (`gru_a0`, `gru_c4nb`, fold 0, seeds 0 / 1) are continued, not retrained: the run folders of round 5
are copied to `ce1-gru_{a0,c4nb}-e50/train` and the same configs with `train.epochs 50` (`real/gru_*_e50.json`) resume
from `checkpoint.pt` (weights, optimizer state and epoch counter; `epochs` is the one field a resume may change), so epochs
31-50 are the only ones trained. `early_stop.patience` stays 30 (it is part of the run identity and cannot change on
resume; the best epoch was 29-30, so the run cannot stop before 50). Same code commit as round 5 (worktree
`/content/sha-c7a9834`), output to `ce1-gru_*_e50/out`; the 30-epoch results stay in the round-5 folders. Questions:
(1) does GRU A0 keep rising: yes if its best epoch is > 40 and its close rank IC at 50 is above the 30-epoch one by more
than the seed spread (0.005); (2) does C4NB close the gap or only drift (holds rule of round 4 against GRU A0 at 50).
Written before any epoch 31-50 number.

## Amendment "Round 7: the real-data models on E5" (owner 2026-12-10: while the 50-epoch runs finish, run E5 on the models trained before)
A real-data checkpoint cannot be scored on E5 (other features, other window), so the same recipes are trained on E5:
`comp_e5.py` arms `TA0` (transformer, no experts), `TC4NB` (`comp4_nobal`), `GA0` (`gru`), `GC4NB` (`comp4_nobal` + `gru`)
at the large size of rounds 4b / 5 (d_model 128, 4 layers, 8 heads, towers / experts 64), lr 5e-5, batch 512, 30 epochs,
patience 30 (best-epoch weights restored), seeds 0 / 1, the E5 panel (seed 1) of round 1, base presets `small relative
market` as in rounds 1-2 (the real A0 had no `market`; E5 arms are compared among themselves). Read as in round 1:
ratio of the model's rank IC to the oracle's per regime (regime 0 and 1), `mi_test_regime` / `diag_*.mi_winner_regime`,
`agree`, train-val gap. Question: do the large size and the lr change the round-1 finding (winner-regime MI 0.000,
regime 0 lost) and is it the same with a GRU. A trunk is "specialising by regime" only if MI > 0.05 on both seeds.
Written before any number.

## Amendment "Round 8: the E5 tests on the real-data models" (owner 2026-12-10: apply the tests that E5 models go through to our earlier models)
`real_e5_tests.py` re-opens the fold-0 checkpoints of the finished 30-epoch runs (transformer `big_a0`, `big_c4nb`, round
4b; GRU `gru_a0`, `gru_c4nb`, round 5; seeds 0 / 1; no training, best-epoch weights) and applies what `comp_e5.py` reads on
E5: the close NLL (own, per expert, oracle winner, val and test), the train / validation loss gap, the share predicted up,
and for the experts the router pick against the winner (`agree`), expert shares, and the mutual information between pick
(or winner) and a regime. The real panel has no planted regime, so the E5 oracle ratio cannot be formed; two ex-post proxy
regimes replace it (known after the fact like the oracle id, never a model input): market direction (sign of the
cross-sectional mean realised close return at the timestamp) and cross-sectional dispersion (tercile of its std), with the
model's rank IC inside every group. Reading rule (from E5 round 1): the experts "specialise by regime" if the pick-regime
MI > 0.05 nats on both seeds and the model rank IC does not fall in a group where A0's holds; `agree` near the share of
the commonest expert means the router learned nothing about the winner. Written before any number.

## Amendment "Round 9: the entry / exit book test (crowding check) on the real-data models" (owner 2026-12-10, from another study's text: apply the test with the rules of THIS model)
The test pasted by the owner builds the model's book, builds books from simple public rules the same way, and asks whether the
profit is something a simple rule already gives (daily mean with a block-bootstrap CI, share of winning periods, what remains
of the model's daily profit after the rules). Our model's rules: it predicts ONE candle (4 h, horizon 1), so a trade holds one
bar (entry = the signal bar's close, exit = the next close; `y_ret`); the entry and the side come from the CLASS output
(`p_dir`, the close class head): long if `p_dir > 0.5`, short otherwise, strength `|p_dir - 0.5|`; per timestamp the strongest
20 % of the coins enter (also 100 % and 5 % in the file). Simple-rule books use the same shape: side = direction x sign of a
trailing feature (last bar return, last day return `ret_1d`, last 5 days return, last-bar asymmetry `asym`), strength = the
feature's magnitude, the direction (momentum or reversal) chosen on VAL and applied to TEST. Costs: gross, the project's 0.08 %
a side, and a maker-like 0.02 % a side. Per day = the sum of the day's trades; CI = 5-day block bootstrap, 90 %.
`real_book_tests.py` on the fold-0 tables of rounds 4b / 5 / 6 (`panel_frame_*`, `battery_table_*`), seeds 0 / 1.
Rule: the model "has a book" only if its net per trade at 0.08 % a side is above 0 with the CI excluding 0 on both seeds;
"not crowded" additionally needs the gross model book above every rule's by more than the rule's CI and the residual
after the rules >= 70 % of the model's daily gross (the threshold of the pasted study). Written before any number.

## Amendment "Round 10: H12 on our model (the real panel): experts assigned by an observable market regime" (owner 2026-12-10: try H12 on our model, not on E5)
The real panel has no planted regime, so the assignment is an observable one, known at prediction time: the existing presets
`market` + `fixed3` (router `fixed_regime`): three experts, each row goes to the expert of the tercile of the market's recent
volatility, with the edges fitted on the TRAIN rows only; no competition, no router loss, no balancing; the experts only see
their regime's rows (plus the shared expert of the preset). The regime statistic is the recent rms (8 bars) of the group-mean
(market) window of one channel, column 0 of `market_stats`: set to `regime.channels [5]` = `NATR_14` (the default first channel
is `close`, which is not a volatility measure after scaling); this choice is mine, made before any number. Everything else as
rounds 4b / 5 (fold 0, seeds 0 / 1, d_model 128, 4 layers, towers and experts 64, lr 5e-5, 30 epochs, patience 30, `relative`,
`rank_ic` term, `val_rank_ic_reg`). Arms: `fx3_t` (transformer trunk) and `fx3_g` (preset `gru` added), configs
`real/fx3_{t,g}_e30.json`; baselines: `big_a0_e30` / `gru_a0_e30` (same recipe, no experts), already run.
Rule (round 4): "holds" = close rank IC >= the same-trunk A0's mean minus twice its seed sd on both seeds and the close net book
not below A0's; "helps" = above by more than twice the sd on both seeds (one fold: a look). Diagnostics: close rank IC per
regime bin (expert), share of TEST rows per bin, coverage, std of mu, train / val loss gap. H12's claim is that the
failures of the competitive arms come from the assignment (a winner is not a market state): supported only if fx3 holds
where C4NB did not AND its per-regime IC is above A0's pooled in at least 2 of 3 bins on both seeds. Written before any number.

Amendment to round 10 (owner 2026-12-10, after the Colab runtime was replaced mid-run: "resume the training and make the GRU 60 epochs"):
both jobs resume from their Drive checkpoints (`ce1-fx3_{t,g}-e30/train`); `fx3_t` keeps 30 epochs; `fx3_g` is continued to 60
epochs (`real/fx3_g_e60.json`, `train.epochs 60`, patience 30 as the identity cannot change; same out folder, so its row is
the 60-epoch one). The GRU A0 baselines exist at 30 and 50 epochs (`competitive-experts-004.md`, `-005.md`), not 60: the
comparison of `fx3_g` is made against the 50-epoch A0 (0.0580 / 0.0654) and the 30-epoch one, and no 60-epoch A0 exists.
Written before any round-10 number.

## Amendment "Round 11: the GRU baseline at 60 epochs" (owner 2026-12-10: train the GRU without experts for 60 epochs, for the comparison)
The missing comparator of round 10: `gru_a0` (preset `relative` + `gru`, no experts) continued from its 50-epoch checkpoints
(copied to `ce1-gru_a0-e60/train`) to 60 epochs (`real/gru_a0_e60.json`, patience 30 as before; a resume restores weights,
optimizer state and the epoch counter, so epochs 51-60 are the only ones trained). Out `ce1-gru_a0_e60/out`. The comparison to read:
`fx3_g` (60 epochs) against this run on the close rank IC, the book and the same-bin IC (`real_bin_ic.py`) with the rule of round 10
("holds" / "helps" relative to this A0's mean and seed spread). Written before any number.

## Round 12: is the fold-0 long book skill? (owner 2026-12-10)
Written before any number of this round. Question: is the fold-0 "LONG top5% |mu|" book of the trading grid real skill, or the market's
drift plus a selection of high-volatility rows? Train folds 1-6 ONLY if the rule below holds; no training before the decision.

**The run the grid came from** (found in `battery_report.txt`, section TRADING GRID (TEST) - market exit): the H12 GRU arm `fx3_g`
(`relative` + `market` + `fixed3` + `gru`, regime channel NATR_14, 60 epochs), config `docs/audit/2026-12-09-competitive-experts/real/
fx3_g_e60.json` (the run folder `ce1-fx3_g-e30/train`, resumed to 60 epochs), out folder `MyDrive/crypto/nig_timenet_runs/ce1-fx3_g_e30/out`
(`fold_000_seed_0`, `fold_000_seed_1`), code commit c7a9834. The grid lines: seed 0 LONG top5% n 573, +0.5007 % a trade, Sharpe 0.183, PF 1.78;
SHORT top5% -0.3762 %; ALL rows -0.1358 %. Seed 1 LONG top5% n 600, +0.4089 %, Sharpe 0.167, PF 1.64.
**What the grid's book is** (`eval/battery.py::trade_grid`, `battery_lib.top_abs`): rows of the TEST table with `p_dir > 0.5` (the close class head
gives the side) and a non-flat realised outcome (`dir_true != 0`: a selection made with the realised outcome, which flatters), then the
strongest 5 % of THOSE rows by |mu| over the whole TEST window (k = int(0.05 x n)), not per timestamp; the return is `y_ret` (the next 4 h
bar, entry at the signal bar's close), net of 0.08 % a side. **"Market exit" = exit at the close of the next bar: a hold of ONE bar (4 h)**, the
model's horizon. The brief says "per timestamp"; the grid is global over the window, so the rows are taken as the grid takes them, and "same
count of trades per timestamp" for placebos and rules means the count the selected book has at each timestamp. Check 0 (before anything else):
the script must reproduce n 573 / 600 and +0.5007 % / +0.4089 % at 0.08 % a side from the tables; if not, the round stops and says so.

Definitions used below. Relative return of a row = `y_ret` minus the equal-weight mean of `y_ret` over ALL rows (coins) of the same timestamp,
same one-bar hold. Costs: 0.02 % a side (maker) and 0.08 % a side, a trade pays two sides. Day P&L = the sum of the day's (UTC date) net trade
returns divided by P, where P = the largest number of trades entered at one bar in the TEST window (the concurrent positions; one fixed divisor
for every book, because placebos and rules have the same counts per timestamp); days with no trade count 0. CI = moving-block bootstrap, 5-day
blocks, 1000 resamples, 90 %. Per seed everywhere.
1. The same book (rows chosen as the grid), relative return, at 0.02 % and 0.08 % a side, per seed.
2. Placebos (same timestamps, same count per timestamp, relative return, maker, 200 draws each): (a) random coins, long (drawn among the non-flat
   rows of the timestamp, as the grid's rows are); (b) the selected rows with a random side; (c) always long on the selected rows, absolute return
   (the market's share). The statistic compared is the mean net return per trade.
3. Rule baselines, long, same count per timestamp, relative return, maker, drawn among the non-flat rows of the timestamp: last-bar return reversal
   (lowest last-bar return), last-bar asymmetry momentum (highest `asym`), highest trailing volatility (highest `atr`, the 14-bar mean true range of
   the battery table, the NATR's twin). Regression of the model book's daily relative P&L on the three rule books' daily P&L (OLS, intercept): alpha
   with its 5-day block-bootstrap 90 % CI, and R^2.
4. Day level, relative long book at maker: day P&L, block-bootstrap 90 % CI of its mean, share of days > 0 (all days of the window), share of the
   total from the best 10 days, the P&L without the best 5 % of days (mean day P&L of the rest, days dropped = ceil(0.05 x days)).
5. Information, counted for nothing: the book split by trailing market volatility tercile (market volatility = the mean of `atr` over the coins of
   the bar; edges from VAL), and the SHORT top5% (rows with `p_dir < 0.5`, non-flat, top 5 % by |mu|) on the relative return (return = minus the
   relative return of the coin).

**DECISION RULE (verbatim; it must hold on BOTH seeds):**
- the relative LONG top5% net at maker is > 0 with the day-block 90 % CI > 0;
- it is above 90 % of placebo (a) and of placebo (b);
- the rule regression's alpha is > 0 with its CI > 0, and the R^2 is < 0.5 (not mostly a public rule);
- the best 10 days hold < 50 % of the total, and the P&L without the best 5 % of days stays > 0.

If all hold: train folds 1-6 with the same config and seeds, unchanged, and judge with the same rule pooled over 7 folds (>= 5 / 7 folds > 0).
If any fails: no training. Write a results note with the seven C7 headings and report.
Operational reading of two phrases: "net at maker is > 0 with the day-block 90 % CI > 0" is applied to the mean day P&L (and the mean per trade
is reported beside it); "above 90 % of placebo" = the model's mean net per trade is above the 90th percentile of the 200 placebo draws.
Note for readers: "E5" in this file is the synthetic environment; the other session's "E5" is a trading book and is not used here.

## Round 12b: the same check on the model without experts (owner 2026-12-10)
Written before any number of this run. The Round 12 procedure and decision rule apply unchanged, verbatim, to the same-budget no-expert GRU: `gru_a0`
(preset `relative` + `gru`, 60 epochs), config `real/gru_a0_e60.json`, out folder `MyDrive/crypto/nig_timenet_runs/ce1-gru_a0_e60/out`
(`fold_000_seed_0`, `fold_000_seed_1`), code commit c7a9834, the baseline of round 11. Same script (`real_long_book_test.py`), same definitions (the grid's
book: `p_dir > 0.5`, non-flat rows, the strongest 5 % by |mu| over the TEST window, a hold of one bar; relative return = the coin minus the equal-weight
mean of the bar; maker 0.02 % and 0.08 % a side; P = the largest number of trades at one bar; 5-day block bootstrap 90 %; 200 placebo draws).
Check 0 for this run: the script reports n and the absolute net at 0.08 % a side, to be matched against this run's own `battery_report.txt` grid
line "LONG top5% |mu| (market exit)" (the grid numbers of this run are read only for that match). The decision rule is the four conditions of Round 12 on
both seeds; this round trains nothing whatever the outcome (the training clause of Round 12 belonged to the `fx3_g` book): the result is read next to
`competitive-experts-011.md` to say whether the long book's behaviour belongs to the experts or to the model. Not changed: nothing in the rule.

## Round 12c: the same check on the transformer models (owner 2026-12-10)
Written before any number of these runs. The Round 12 procedure and decision rule apply unchanged, verbatim, to the transformer trunk, both arms: the model without
experts `big_a0` (preset `relative`, 30 epochs, config `real/big_a0_e30.json`, out `MyDrive/crypto/nig_timenet_runs/ce1-big_a0_e30/out`, code commit 9a8bb05)
and the volatility-assigned experts `fx3_t` (`relative` + `market` + `fixed3`, regime channel NATR_14, 30 epochs, config `real/fx3_t_e30.json`, out `ce1-fx3_t_e30/out`,
code commit c7a9834), seeds 0 / 1, fold 0. Same script (`real_long_book_test.py`), same definitions (the grid's book; relative return; maker 0.02 % and 0.08 % a side; P =
the largest number of trades at one bar; 5-day block bootstrap 90 %; 200 placebo draws). Check 0 per run: n and the absolute net at 0.08 % a side must equal that run's own
`battery_report.txt` grid line "LONG top5% |mu| (market exit)". The decision rule is the four conditions of Round 12 on both seeds, read for each arm; no training follows
from this round whatever the outcome. The difference between the two arms' daily relative P&L at maker (same days, common divisor, 5-day block bootstrap 90 % CI of the mean
difference) is computed by `real_long_book_diff.py` and reported next to the rule: it is information, not part of the decision. Nothing in the rule is changed.

## Round 13: a cap on the trades per bar, on the transformer without experts (owner 2026-12-10, "yes" to the proposal of note 013)
Written before any number of this round. Question: is the relative edge of the long book spread over bars, or is it a few market-wide bars where up to 15-20 coins
trade at once? Primary arm: `big_a0` (`relative`, transformer, 30 epochs, out `ce1-big_a0_e30/out`, seeds 0 / 1, fold 0). Information arms (counted for nothing in the
decision): `fx3_t`, `gru_a0` (60 epochs), `fx3_g` (60 epochs), same folders as rounds 12 / 12b / 12c.
Procedure: the Round 12 script with one new option. Book = the Round 12 book (`p_dir > 0.5`, non-flat rows, the strongest 5 % by |mu| over the window, hold one bar); then, at
each bar, keep only the `k` rows with the largest |mu| among the book's rows of that bar. `k` in {1, 2, 3}, all reported, nothing else tried. Everything else as in Round 12:
relative return, maker 0.02 % and 0.08 % a side, 5-day block bootstrap 90 %, 200 placebo draws (random coins among non-flat rows of the same bars, same counts), the three rule
books (same counts per bar), the regression, the four conditions. The divisor of a day's P&L is P = k for the decision (it changes no sign and no concentration ratio); the
mean day P&L at the common divisor 20 is also printed so the capped and uncapped books compare.
Honest variant (information only): the same with no `dir_true != 0` filter (the outcome-based row selection of the grid), i.e. rows with `p_dir > 0.5`, the strongest 5 % by
|mu|, then the cap; its placebo candidates are all rows of the bar. It says how much of the book rests on the outcome filter.
**DECISION RULE (on `big_a0` only):** a value of `k` "passes" when the four conditions of Round 12 hold on BOTH seeds for that `k`. The arm "survives" when at least two of
the three values of `k` pass. If it survives: train folds 1-6 of `big_a0` unchanged (same config, seeds, 30 epochs) and judge pooled over the 7 folds with the cap at the passing
`k` (>= 5 / 7 folds with the relative day P&L at maker > 0). If it does not: no training, results note with the seven C7 headings. The same four conditions are read for the
information arms and trigger nothing. Not changed: nothing in the four conditions.
