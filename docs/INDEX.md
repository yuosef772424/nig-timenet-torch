# INDEX of docs/ (generated: `python -m tools.build_index`; never edit by hand)

Where to look. Reading order: `CLAUDE.md`. Freshness: `python -m tools.build_index --check`.

## Standalone docs

Also `CLAUDE.md` (the reading order), `NOTES.md`, `docs/MAP.md` (code map, generated), the registers `docs/bottlenecks.csv`, `docs/friction_log.csv`, `docs/suggestions.csv`, and `docs/cards/`, `docs/hardening/`.

- `docs/BACKTEST.md`: Backtest: a separate historical test for any model and any strategy (owner, 2026-11-17)
- `docs/BUILD_PLAN.md`: BUILD_PLAN — PyTorch re-implementation of NIG-TimeNet v2
- `docs/COLAB_OPS.md`: Colab ops: the steps of every session (2026-11-15)
- `docs/DATA_ARTIFACT_CONTRACT.md`: Data-artifact contract (BUILD_PLAN.md P01)
- `docs/INFLUENCE.md`: INFLUENCE — the effect of each training batch and of each input feature (owner task 2026-11-17)
- `docs/LIVE.md`: Live prediction and the latest-samples report (owner, 2026-11-23)
- `docs/MAP.md`: MAP — where do I edit X?
- `docs/MODEL_DEV_PROTOCOL.md`: MODEL DEVELOPMENT PROTOCOL — binding for every agent that touches the model (owner, 2026-11-07)
- `docs/PHILOSOPHY.md`: How model work is done here: the working method (owner, 2026-11-16)
- `docs/PLANNER_HANDOFF.md`: Planner handoff (rewritten 2026-11-07 by H6, after the hardening campaign; for a fresh planner)
- `docs/ROADMAP.md`: ROADMAP — from a verified port to a finished, honestly evaluated model (owner 2026-11-02; rewritten H0c 2026-11-07)
- `docs/RULES.md`: RULES — how this project is worked on (owner, 2026-11-02)
- `docs/STATUS.md`: STATUS
- `docs/model_plugin_howto.md`: How to add a model
- `docs/reviews.md`: R-REVIEW log (rule F3)
- `docs/roadmap_archive.md`: ROADMAP archive: step specs that are merged / done (moved verbatim from docs/ROADMAP.md, 2026-11-22; append-only, newest at the bottom)
- `docs/status_archive.md`: STATUS archive: rows and paragraphs moved out of docs/STATUS.md (2026-11-22; append-only, newest at the bottom)

## Results notes

91 notes (rule C7: the failure reading is inside each).

- `docs/results/add-001.md`: Round ADD: adding the window's std (ADDSTD) or std + rms (ADDSTDRMS) beside the year-anchored input lifts SR / day on 3 folds (0.103 / 0.088 against 0.042), but fold 4 is lost on the ensemble -> both PROMISING; ADDSTDRMS's three seeds agree closely, and all three lose fold 4
- `docs/results/arm-i-001.md`: arm-i-001: arm I of rolling-ind-001 (7 indicator channels, lr 1e-5) read against R (exploratory, rule C5)
- `docs/results/b1-btc-timing-001.md`: b1-btc-timing-001: buy BTC at the times the model is bullish across coins (owner 2026-11-19; exploratory, rule C5)
- `docs/results/baseline-001.md`: T5r — reading the baseline (`baseline-002-s0`, seed 0)
- `docs/results/batch-by-wf-001.md`: batch_by walk-forward on a 20-coin real sample (owner 2026-11-17) — a look, not a result
- `docs/results/batch-by-wf-002.md`: H1 / H2 of the batch_by study on 60 coins (owner 2026-11-18): H1 refuted, H2 supported — a look, not a result
- `docs/results/bb-001.md`: Round BB: a broader book of the same margin does NOT beat E5. B3 and B5 fail on both 8-seed draws: they halve the drawdown but lose more than half the SR, and they die at taker cost
- `docs/results/br1-001.md`: br1-001: BTC-relative inputs AND a BTC-relative close label, GRU, 2 seeds (owner 2026-11-19/20; exploratory, C5)
- `docs/results/btc-hedge-long-001.md`: btc-hedge-long-001: the long book minus BTC (owner 2026-11-19, the free test; exploratory, rule C5)
- `docs/results/btc-hedged-book-001.md`: btc-hedged-book-001: long the top coins against BTC, versus the market-neutral book (owner 2026-11-19)
- `docs/results/btc-relative-001.md`: btc-relative-001: BTC-relative inputs, GRU, 2 seeds (owner 2026-11-19; exploratory, rule C5)
- `docs/results/c1-crowding-001.md`: C1: the adopted E5 book is not a plain public rule; five simple rules built the same way lose at maker
- `docs/results/c1b-concentration-001.md`: C1b / C1c: E5's profit sits in a few coins and a few days, the coins change from fold to fold, and the model's other signals do not pay
- `docs/results/c1d-sides-001.md`: C1d: E5's profit is its long leg; the short leg adds risk and loses at taker
- `docs/results/c2-gbm-001.md`: Round C2: a gradient-boosted tree on the last bar does NOT reach the network (C2 +0.064 % a day, CI90 [-0.004, +0.171], 41 % of e8's equal-sized E5); e8 stays the bar, and its difficulty head is part of its edge
- `docs/results/chicks-port-001.md`: chicks-port-001: the TF project's chicks report in this project (W1; owner 2026-11-23; a parity port, no model result)
- `docs/results/cs-hl-001.md`: Rounds CS / HL on Y365: keeping the confident / low-sigma half of E5's trades FAILS on all four measures (the seeds agree); the edge sits in the LOW-confidence trades, which win less often but win bigger. The high / low heads rank the coming range (IC about 0.7) but do not help E5 (F_asym FAILS)
- `docs/results/cs-hl-002.md`: Rounds CS / HL printed on 27 other models, and Round BAT (partial): the Y365 pattern holds. Keeping the "sure" half of E5 loses on 23-25 of 27 models; keeping the other half matches E5 on about half of them, with half the trades. The range head ranks the coming range on every model (IC 0.58-0.70). Under its own rules (mu, 4 h hold, taker cost) the battery calls almost every fold-seed of the four finished models "not tradable".
- `docs/results/deep-side-001.md`: Deep side — is "the side where price goes deeper" predicted? (`baseline-002-s0`, seed 0)
- `docs/results/dominance-look-001.md`: dominance-look-001: USDT.D / BTC.D, and BTC + ETH instead of the cross-section as the panel's reference
- `docs/results/dw1-001.md`: dw1-001: day-balanced, failure-weighted loss (owner 2026-11-20; exploratory, C5)
- `docs/results/dy1-daily-001.md`: dy1-daily-001: a daily model that predicts two days ahead, read as money after costs (DY1 = N3; exploratory, C5)
- `docs/results/e1-fixes-001.md`: E1 fixes — where the mu scale and the close signal are lost, and the switches that fix it (FX1)
- `docs/results/e5l-001.md`: Round E5L: the long leg alone (basket-hedged) wins on 2 of 4 arms and misses the other two only on Calmar, by 0.01 and 0.02 -> PROMISING; it cuts the drawdown on every arm (by 25-42 %)
- `docs/results/enc-001.md`: Round ENC (+ ENC0): neither input encoding is promising. PLE and SLOT raise the E5 mean (+0.160 / +0.172 % a day against +0.134 %) but double the fold spread, lose fold 4 and fail Calmar (1.02 / 1.30 against 1.66). ENC0 shows the encoding's effect is not robust to the normalisation, and that per-window std normalisation is the stronger lever (Round WSTD7)
- `docs/results/fw-001.md`: Round FULL / WD: both arms PASS the letter of the rule against e8, but WD's weight decay changed nothing (WD is a second eight-seed draw of Y365), so the round measures the spread between two eight-seed ensembles (SR / day 0.069 against 0.093) and FULL does not beat its true control
- `docs/results/gates-fixes-001.md`: Gate fixes — why A5 / A6 / the beta floor fail on E1, the switches, and the new run default (FX2)
- `docs/results/gru0-fold0-001.md`: Round GRU0: on fold 0 the GRU trunk is not more stable across seeds than the transformer (E5 day sd 1.61 x e8's, rank IC sd 0.84 x); its 8-seed ensemble is not worse (SR / day 0.093 against 0.079, both CIs straddle 0)
- `docs/results/gru7-001.md`: Round GRU0 amendment (GRU7): on the same seeds and 7 folds the GRU trunk earns the same (E5 +0.139 % a day against +0.134 %) but is LESS stable than the transformer (fold sd 1.69 x, one fold lost, maxDD 52 % against 29 %, Calmar 0.97 against 1.66); the transformer stays
- `docs/results/har-range-h3-001.md`: H3: the HAR range terms as a readout input (owner 2026-11-18) — refuted, a partial gain on the low head
- `docs/results/i1-001.md`: i1-001: the indicator channels trained like R (hypothesis I1 of arm-i-001; owner 2026-11-20; exploratory, C5)
- `docs/results/independent-review-001.md`: independent-review-001: an outside audit of the "skill but no profit after cost" reading (owner 2026-11-21; exploratory, C5)
- `docs/results/ir-001.md`: ir-001: arm IR of rolling-ind-001 (indicators + rank term + time blocks, lr 1e-5), the pre-registered candidate (exploratory, C5)
- `docs/results/live-001.md`: Round LIVE: FAIL. On the one unread unsealed period (2026-06-24 .. 2026-09-25) the deploy candidate's E5 book loses on both 8-seed draws (maker day mean -0.20 % WD, -0.07 % FULL). The bot is built, its live chain reproduces the training predictions exactly, and it ships in paper mode only; the lead recommends no money
- `docs/results/lr1-cosine-001.md`: lr1-cosine-001: a cosine learning-rate decay in the walk-forward (exploratory, rule C5)
- `docs/results/ls1-side-heads-001.md`: ls1-side-heads-001: a loss per trade side (exploratory, rule C5)
- `docs/results/m3-full-001.md`: m3-full-001: method 3 (market residual) on the full artifact, GRU, 2 seeds (owner 2026-11-19/20; exploratory, C5)
- `docs/results/m3-improve-local-001.md`: m3-improve-local-001: verifying M3 and improving its information, local CPU (owner 2026-11-20; exploratory, C5)
- `docs/results/m3-local-001.md`: m3-local-001: market residual (method 3), a local CPU look (owner 2026-11-19; exploratory, rule C5)
- `docs/results/more-data-flat-001.md`: more-data-flat-001: does more training data help? All train rows against 400k on one flat split (owner 2026-11-19)
- `docs/results/mx-gates-001.md`: Gates of the modular model against the reference (N11, rule C6; Colab T4, 2026-12-06)
- `docs/results/mx-real-4h-001.md`: The modular model on the real 4 h panel, one fold, two seeds: ordered means turn the close mean upside down (a look, rule C5)
- `docs/results/mx-real-4h-002.md`: Branched training on the real 4 h panel, one fold, two seeds: the isolation holds, the decision head never trades, the trunk loses what the towers need (a look, rule C5)
- `docs/results/mx-real-4h-003.md`: Round 4 (H13 + H14) and the epoch probe on the real 4 h panel: the towers get the bars back, the decision head trades but buys volatility, and a slow transformer with EMA keeps its signal (a look, rule C5)
- `docs/results/mx-real-4h-004.md`: Round 5: the owner's label idea at maker cost (M1 / M2), one fold, two seeds: the ranking does not improve, but M2's decision head, kept to its strongest trades, makes money net of cost and beats random books on VAL and TEST (a look, rule C5)
- `docs/results/mx-real-4h-005.md`: Round 6: W2 (absolute payoff) holds the pre-registered accept rule on both seeds, W1 (market-neutral payoff) does not; the edge sits in a few coins per fold (without them W2's book is below 0)
- `docs/results/mx-real-4h-006.md`: Round 7: neither J1 (the means train the trunk too) nor J2 (the payoff trains the trunk too) beats W1; O-9 (the trunk learns only from its own objective) stays
- `docs/results/mx-real-4h-007.md`: Round 9: W2 fails on two new seeds; on four seeds pooled it holds round 6's rule only at the edge (+0.78 % a day, 90 % CI from +0.004); unit-sized training (W3) is not better
- `docs/results/mx-real-4h-008.md`: Round 8: H24 (close heads on the 20 h label) is not better than W2, because it barely changes the book's margin; H25s (16 bars) is worse than W2 and fails, so the 96-bar window is next
- `docs/results/mx-real-4h-009.md`: Round 11: no book choice beats the base book; W2's profit sits only in the top 5 % of the decision margin
- `docs/results/mx-real-4h-010.md`: Round 13: W2's edge does not transfer to coins it never saw; it is a property of its 23 coins
- `docs/results/mx-real-4h-011.md`: Round 15: no short model needed; a separate cut for each side (split) beats the base book and is far more stable
- `docs/results/mx-real-4h-012.md`: Round 15b: split needs no market hedge, but it does not survive taker cost and is still concentrated
- `docs/results/mx-real-4h-013.md`: Round 14: close / volume scaled by the coin's trailing year (Y365) beats W2 on both seeds, on every book
- `docs/results/mx-real-4h-014.md`: Round 16a: Y365 is adopted (four seeds: split +1.23 % a day, 7 / 7 folds, seed sd 0.06)
- `docs/results/mx-real-4h-015.md`: Round 17: five merges from the forest, read free on Y365 — none passes; a longer hold doubles the gross per trade
- `docs/results/mx-real-4h-016.md`: Rounds 17i / 17j: netting overlapping trades and the honest account curve — K survives, with a large drawdown
- `docs/results/mx-real-4h-017.md`: Rounds 17h / 17o: the taker books do not hold on fresh seeds; maker books do, and DK20 beats E5 at maker
- `docs/results/mx-real-4h-018.md`: Round 18: training for the longer hold does not pay; DK20 at maker passes on H10 only
- `docs/results/mx-real-4h-019.md`: Round 19 (Y365s8): training on every 8th timestamp gives the best E5 maker book so far, but DK20 loses its edge
- `docs/results/mx-real-4h-020.md`: Y365ws8 (100 coins, stride 8): the wide universe adds no edge; 17q closes with E5 maker kept
- `docs/results/mx7-e5-001.md`: MX7 on E5, round 1: the plain modular arm does not read the regime-flipped signal (a look, rule C5)
- `docs/results/n8-account-001.md`: n8-account-001: every saved run on Drive read as a capital account (N8, owner 2026-11-22; exploratory, C5)
- `docs/results/nig-scale-default-001.md`: NIG label-scale default (MG2, B-071)
- `docs/results/no-instance-norm-001.md`: The H3 test again without the normalisation layer (owner 2026-11-18) — refuted, the same partial gain as H
- `docs/results/p0-1-deflated-sharpe-001.md`: P0-1: E5 maker is real before selection (PSR 0.996) but does not survive the number of trials (DSR 0.33 at N = 100, 0.60-0.68 at the effective N of about 20)
- `docs/results/p0-3-seed4-drawdown-001.md`: P0-3: seed 4's 56 % drawdown is a market period every seed lost in (Feb-Sep 2025), plus seed 4's own losses in March and June; the four-seed ensemble lost 9 % there
- `docs/results/p0-3c-beta-hedge-001.md`: P0-3c: E5 is short the market's beta (b = -0.21, t = -13); a causal beta hedge lifts SR / day 0.073 -> 0.089 and Calmar 1.95 -> 2.51 (q0123): adopted as a book option
- `docs/results/panel-001.md`: panel-001: the panel study on the full artifact, flat split (exploratory, rule C5)
- `docs/results/panel-rolling-std-001.md`: panel-rolling-std-001: the panel model with std target normalisation, walk-forward (owner task 2026-11-18)
- `docs/results/r1-relative-decision-001.md`: R1: the decision head trained on the relative move drops its long lean but fails on drawdown; the mean centre teaches it to short against single-coin pumps
- `docs/results/r2-median-decision-001.md`: R2: the median-centred decision payoff ranks coins the right way for the first time (margin IC +0.032, 7/7 folds) but goes long on everything, and fails the book rule
- `docs/results/r3-robust-decision-001.md`: R3: the robust relative payoff gives the best coin ranking yet (margin IC +0.054, 7/7) and loses the book: the clip hid the tails, and E5 trades only the tails
- `docs/results/rolling-cpu-smoke-001.md`: Rolling walk-forward, CPU smoke check on E1 (ROADMAP F2, builder half)
- `docs/results/rolling-memorisation-001.md`: rolling-memorisation-001: does the walk-forward make the model memorise the first fold? + a per-coin cap proposal
- `docs/results/rolling-single-002.md`: rolling-single-002: the pre-registered tests on new seeds (exploratory, rule C5)
- `docs/results/se-seed-ensemble-001.md`: Round SE: no ensemble size below 8 is stable (the two quads differ, Calmar 1.95 against 1.08); the standard model is the eight-seed ensemble (E5 +0.143 %, Calmar 1.61; hedged SR 0.084, Calmar 2.21)
- `docs/results/short-side-001.md`: short-side-001: why the "top short" rows lose in every run (exploratory, rule C5)
- `docs/results/snapshot-panel-001.md`: Snapshot panel model ("100 x 3") against today's panel model: walk-forward on the full artifact (2026-11-18)
- `docs/results/staged-cpu-smoke-001.md`: Staged training (ROADMAP ST1), CPU smoke check on E1
- `docs/results/sz-001.md`: Round SZ: sizing E5's trades toward the payoff (unit, sigma rank, low-confidence rank) FAILS on both eight-seed draws; it raises the day mean a little but the drawdown more, so today's 1 / difficulty size stays
- `docs/results/tf1-reference-chicks-001.md`: TF-1: the reference TF project's chicks report — a rising curve, no proven skill
- `docs/results/train-val-gap-reading-001.md`: train-val-gap-reading-001: why does training improve while validation does not?
- `docs/results/two-frames-001.md`: two-frames-001: the panel model with a 1h window beside the 4h window, walk-forward (owner 2026-11-18)
- `docs/results/v1rep-i2-001.md`: v1rep-i2-001: V1 on two new seeds, and M3 without its residual indicator channels (owner 2026-11-20; exploratory, C5)
- `docs/results/wstd7-001.md`: Round WSTD7: per-window std normalisation FAILS on 7 folds (E5 SR / day 0.020 against Y365's 0.068, 3 / 7 folds, Calmar 0.27); its fold-0 lead in ENC0 did not carry. Y365's year-anchored scaling stays, as Round 14 chose
- `docs/results/x1-arm-001.md`: X1 arm: the model learns to lean against crowded longs, but the E5 book does not improve; funding / long-short stay unused
- `docs/results/x1-external-features-001.md`: X1: funding and the top traders' long / short ratio predict a coin's relative move, beyond the model's margin
- `docs/results/x2-overlay-001.md`: X2: the TOP_LS overlay weakens the adopted E5 book; crowding and E5's momentum tails pull against each other
- `docs/results/x3-crowd-book-001.md`: X3: a model-free crowding book passes at its threshold; the 50 / 50 mix with E5 cuts the drawdown by a third
- `docs/results/xe-regime-experts-001.md`: XE: regime experts in our model lower the drawdown (Calmar 1.41 against s8x4's 1.14) but miss the mean by 0.010 % a day: fails narrowly

## Audits

25 audit folders.

- `docs/audit/2026-11-14-model-first/`: Model-first audit — running notes (2026-11-14) (`NOTES.md`), 12 files
- `docs/audit/2026-11-16-panel/`: Report A: architecture of the panel model (panel audit 2026-11-16) (`A_architecture.md`), 6 files
- `docs/audit/2026-11-17-batch-by/`: PREREGISTERED — batch_by walk-forward on a small real sample (owner 2026-11-17) (`PREREGISTERED.md`), 11 files
- `docs/audit/2026-11-17-failure-charts/`: Audit: the samples the earlier models failed on, read on RAW charts (owner task 2026-11-17) (`REPORT.md`), 16 files
- `docs/audit/2026-11-18-alpha-beta-speed/`: Alpha / beta on their floors, and training speed (owner task 2026-11-18) (`NOTES.md`), 7 files
- `docs/audit/2026-11-18-panel-std/`: Pre-registration: the panel model with std normalisation, walk-forward (owner task 2026-11-18) (`PREREGISTERED.md`), 5 files
- `docs/audit/2026-11-18-snapshot-panel/`: Snapshot panel model: design (2026-11-18) (`DESIGN.md`), 5 files
- `docs/audit/2026-11-19-arch-indicators/`: Pre-registration: architecture and size, indicator channels, rank loss, lr 1e-5 (owner task 2026-11-19) (`PREREGISTERED.md`), 12 files
- `docs/audit/2026-11-19-lessons/`: Lessons from the experiments so far (owner request 2026-11-19) (`LESSONS.md`), 1 files
- `docs/audit/2026-11-19-loss-side-heads/`: LS1 pre-registration: a loss per trade side (written 2026-11-19, BEFORE any number of these arms) (`PREREGISTERED.md`), 12 files
- `docs/audit/2026-11-19-rolling-memorisation/`: , 8 files
- `docs/audit/2026-11-19-short-side/`: Pre-registration: rolling-single-002 (written 2026-11-19, before the job starts) (`PREREGISTERED.md`), 11 files
- `docs/audit/2026-11-20-dw1-day-weights/`: Pre-registration: DW1, day-balanced and failure-weighted loss (owner 2026-11-20) (`PREREGISTERED.md`), 7 files
- `docs/audit/2026-11-20-m3-improve/`: Pre-registration: improving the information of method 3 (M3), a LOCAL CPU study (owner 2026-11-20) (`PREREGISTERED.md`), 2 files
- `docs/audit/2026-11-20-readings/`: Pre-registration I1: the indicator channels trained like R (owner 2026-11-20) (`PREREGISTERED_I1.md`), 5 files
- `docs/audit/2026-11-20-v1rep-i2/`: Pre-registration: V1-rep and I2 (owner 2026-11-20: "run the proposals, in parallel, free RAM under 10 GB") (`PREREGISTERED.md`), 3 files
- `docs/audit/2026-11-21-independent-review/`: , 13 files
- `docs/audit/2026-11-22-dy1-daily/`: DY1 pre-registration: a daily model that predicts two days ahead, judged as money after costs (`PREREGISTERED.md`), 18 files
- `docs/audit/2026-11-22-n8-account/`: , 10 files
- `docs/audit/2026-11-23-settings-parity/`: Settings parity audit 2026-11-23: every tunable setting of the TF project against this one, and what the notebooks show (`README.md`), 1 files
- `docs/audit/2026-12-06-mx-real-4h/`: Pre-registration: the modular model on the real 4 h walk-forward (N11, MX4 / MX7 real; owner 2026-12-06) (`PREREGISTERED.md`), 113 files
- `docs/audit/2026-12-06-mx7-e5/`: Pre-registration: experts on the known-answer regime panel E5 (N11, step MX7, first look) (`PREREGISTERED.md`), 1 files
- `docs/audit/2026-12-07-forest/`: The forest of past models: what each family found, why, and what can join the current model (`FOREST_MAP.md`), 2 files
- `docs/audit/2026-12-07-speed/`: Training speed plan (owner 2026-12-07: an L4 runtime is coming; use what large-model training uses, split the work to run in parallel) (`PLAN.md`), 2 files
- `docs/audit/2026-12-08-external-features/`: External features and the input set (owner 2026-12-08) (`PLAN.md`), 4 files

## Handoffs

15 handoffs (each carries a `Status:` line: open or closed with a pointer).

- `docs/handoff/2026-11-16-panel-session.md`: Status: closed (PN1 / WF1 #61; `docs/results/panel-001.md`)
- `docs/handoff/2026-11-18-batch-by-60.md`: Status: closed (`docs/results/batch-by-wf-002.md`)
- `docs/handoff/2026-11-18-panel-std-rolling.md`: Status: closed (PS1 #67; `docs/results/panel-rolling-std-001.md`)
- `docs/handoff/2026-11-18-snapshot-panel.md`: Status: closed (`docs/results/snapshot-panel-001.md`)
- `docs/handoff/2026-11-19-arch-indicators.md`: Status: closed (AI1 #71; `docs/results/i1-001.md`, `docs/results/b1-btc-timing-001.md`)
- `docs/handoff/2026-11-19-loss-side-heads.md`: Status: closed (LS1 #70; `docs/results/ls1-side-heads-001.md`)
- `docs/handoff/2026-11-19-rolling-single-002.md`: Status: closed (SS1 #68; `docs/results/rolling-single-002.md`, `docs/results/short-side-001.md`)
- `docs/handoff/2026-11-20-br1-m3-running.md`: Status: closed (AI2 #72; `docs/results/br1-001.md`, `docs/results/m3-full-001.md`)
- `docs/handoff/2026-11-20-dw1-running.md`: Status: closed (DW1 #73; `docs/results/dw1-001.md`)
- `docs/handoff/2026-11-20-start-here.md`: Status: closed (AI1 #71 and AI2 #72 merged in MG4 #74; `docs/results/br1-001.md`, `docs/results/m3-full-001.md`)
- `docs/handoff/2026-11-21-hardening-2026-11b.md`: Status: closed (PR #75 merged 2026-11-22 as 2d0404c; the items under "Left" stay open in the plan and STATUS)
- `docs/handoff/2026-11-22-dy1-daily.md`: Status: closed (`docs/results/dy1-daily-001.md`)
- `docs/handoff/2026-11-23-reports-charts-pipeline.md`: Status: open (plan written 2026-11-23 before the work starts; the owner is asleep, the lead runs it alone)
- `docs/handoff/2026-11-30-modular-experiments-in-progress.md`: Status: open (the refactor layer is built and locally tested; docs, notebook and the full Colab suite remain)
- `docs/handoff/2026-12-06-n11-modular.md`: Status: open

## Decisions

56 decisions (format: `docs/decisions/README.md`).

- `docs/decisions/D-001-trainer-fit-defaults.md`: D-001 — trainer fit: schedule, early-stopping and fit defaults (ROADMAP T1)
- `docs/decisions/D-002-colab-runner-defaults.md`: D-002 — Colab runner and notebook support: new defaults (ROADMAP T3)
- `docs/decisions/D-003-t4-diagnostics-defaults.md`: D-003 — T4 diagnostics: new defaults (ROADMAP T4)
- `docs/decisions/D-004-baseline-job-defaults.md`: D-004 — T5r baseline job entry: new defaults (ROADMAP T5r)
- `docs/decisions/D-005-baseline-test-evaluation.md`: D-005: test-split evaluation in the baseline job
- `docs/decisions/D-007-loading-defaults.md`: D-007: dataset loading defaults (package I1)
- `docs/decisions/D-008-baseline-config.md`: D-008: baseline job config (package H2)
- `docs/decisions/D-009-battery-defaults.md`: D-009: battery and T-profit defaults (package I5)
- `docs/decisions/D-010-native-data-pipeline-defaults.md`: D-010: native data pipeline defaults (package I2)
- `docs/decisions/D-011-model-contract-module-move.md`: D-011: model contract moves from core/ to model/ (package H3)
- `docs/decisions/D-012-trainer-config-defaults.md`: D-012: trainer config validation, task option defaults and loss defaults move into registries (package H4)
- `docs/decisions/D-013-run-steps-defaults.md`: D-013: run steps (flat single split) and the profit battery in the run (package I3)
- `docs/decisions/D-014-pin-scope.md`: D-014: the defaults pin covers only what the module itself defines (package H5, finding HF-30)
- `docs/decisions/D-015-artifact-timeframes.md`: D-015: the artifact manifest declares its interval and timeframes; a job can refuse another interval (package H5)
- `docs/decisions/D-016-main-notebook-drive-env.md`: D-016: main notebook, Drive sync and the cached environment (ROADMAP T3b)
- `docs/decisions/D-017-t5r-reading-and-logret-codec.md`: D-017: T5r reading tools, the log-close target codec and the decode guard (ROADMAP T5r)
- `docs/decisions/D-018-test-environments.md`: D-018: test environments E1 / E2 / E3 and the E1 generator defaults (ROADMAP G1)
- `docs/decisions/D-019-gates.md`: D-019: gate tooling, gate job and the job-side gate check (ROADMAP G2)
- `docs/decisions/D-020-deep-side-check.md`: D-020: the deep-side check (new derived target, read-only) and two new metrics
- `docs/decisions/D-021-training-switches-taps-versions.md`: D-021: training switches, model taps, versioned Colab results
- `docs/decisions/D-022-e1-fix-switches.md`: D-022: E1 fix switches (FX1): BatchNorm warm-up, detached close mean, NIG head scale, readout dropout, beta-NLL
- `docs/decisions/D-023-gate-fixes-switches.md`: D-023: gate fixes (FX2): loss balancer, Kendall start value, NIG trunk-gradient scale, fitted NIG label scale
- `docs/decisions/D-024-restore-last-weights.md`: D-024: `workflow.run.restore(weights=...)`: read the last finished epoch instead of the best one
- `docs/decisions/D-025-exclude-coins.md`: D-025: `split.exclude_coins`: drop named coins from train, validation and test
- `docs/decisions/D-026-model-first-defaults.md`: D-026: the default model gets MODEL_FIRST_FIXES (model-first audit 2026-11-14)
- `docs/decisions/D-027-steps-per-execution.md`: D-027: `steps_per_execution` in the trainer (Keras option, speed only)
- `docs/decisions/D-028-cross-coin-option.md`: D-028: cross-coin option of the default architecture (`cross_coin_layers`, `SplitSettings.cross_section`)
- `docs/decisions/D-029-audit-new-options.md`: D-029: new options and helper defaults of the model-first audit (PRs #55 and #56), all at the old behaviour
- `docs/decisions/D-030-staged-training.md`: D-030: staged training (ROADMAP ST1, card F): new options, all off or at the old behaviour
- `docs/decisions/D-031-rolling-run.md`: D-031: rolling walk-forward on the run steps (ROADMAP F2, rolling half of I4): new options at the old behaviour
- `docs/decisions/D-032-panel-day-metrics-cross-section-loss.md`: D-032 — Panel (multi-coin) model: audit, day metrics, E4, cross-section loss, Colab jobs (owner 2026-11-16)
- `docs/decisions/D-033-ln1-target-norm-legacy-eval.md`: D-033 — Legacy TF evaluation ported, target normalisation, panel logret_std arm, failure-chart audit (owner 2026-11-17)
- `docs/decisions/D-034-if1-defaults.md`: D-034 — Batch influence during training + feature permutation importance (owner 2026-11-17)
- `docs/decisions/D-035-ab1-defaults.md`: D-035 — Alpha / beta floors of the Drive models, floor-report unit fix, speed arms + lite model, notebook (rolling both models, target_norm, plots, stop-and-keep-weights), time-block batches (owner 2026-11-18)
- `docs/decisions/D-036-ps1-two-timeframes.md`: D-036 — Panel walk-forwards: std target normalisation, LS selection, two timeframes 4h + 1h (owner 2026-11-18)
- `docs/decisions/D-037-ss1-scorecard.md`: D-037 — Short-side reading + day scorecard in the battery (owner 2026-11-19)
- `docs/decisions/D-038-ai1-defaults.md`: D-038 — Indicator channels (RSI, stochastic, volume) + architecture / size look + rank-loss walk-forward at lr 1e-5, long-only reading (owner 2026-11-19)
- `docs/decisions/D-039-dw1-day-weights.md`: D-039 — Day-balanced, failure-weighted loss + walk-forward on Colab (owner 2026-11-20)
- `docs/decisions/D-040-ls1-side-heads.md`: D-040 — Loss per trade side: side-payoff and upper-quantile heads on the close (owner 2026-11-19)
- `docs/decisions/D-041-hb1-correctness.md`: D-041 — Hardening 2026-11b, package HB1: correctness fixes found by the structure audit (owner 2026-11-21)
- `docs/decisions/D-042-hb2-run-identity.md`: D-042 — Hardening 2026-11b, package HB2: run identity and resume safety (owner 2026-11-21)
- `docs/decisions/D-043-hb3-evaluation.md`: D-043 — Hardening 2026-11b, package HB3: evaluation, one implementation per trading rule and helper (owner 2026-11-21)
- `docs/decisions/D-044-hb4-model-trainer.md`: D-044 — Hardening 2026-11b, package HB4a: model and trainer clean-ups (owner 2026-11-21)
- `docs/decisions/D-045-hb6-workflow.md`: D-045 — Hardening 2026-11b, package HB6a: workflow corrections and dead code (owner 2026-11-21)
- `docs/decisions/D-046-hb5-data.md`: D-046 — Hardening 2026-11b, package HB5: data structure (owner 2026-11-21)
- `docs/decisions/D-047-hb4b-builder-fit.md`: D-047 — Hardening 2026-11b, package HB4b: one builder option list, the builder and forward split, shared fit machinery (owner 2026-11-21)
- `docs/decisions/D-048-hb6b-workflow-structure.md`: D-048 — Hardening 2026-11b, package HB6b: workflow structure (owner 2026-11-21)
- `docs/decisions/D-049-at1-atr-take-profit.md`: D-049 — Take-profit at k x ATR in the battery, beside the take-profit at mu (owner 2026-11-22)
- `docs/decisions/D-050-n8-capital-account.md`: D-050 — Evaluation in a capital account (audit E1-E3, E5)
- `docs/decisions/D-051-dy1-defaults.md`: D-051 — A daily model, 2-day label, read as money after costs (N3 through the daily frame)
- `docs/decisions/D-052-lv1-defaults.md`: D-052 — Latest-samples table, trade selection, chart and live prediction (owner 2026-11-23)
- `docs/decisions/D-053-tg1-defaults.md`: D-053 — Full verification, target modes with decode, settings listing (owner 2026-11-23)
- `docs/decisions/D-054-chicks-modular-defaults.md`: D-054 — Defaults of the chicks port, the run-name guard and the modular-experiments layer (merged in MG5)
- `docs/decisions/D-055-n11-modular-model-defaults.md`: D-055 — n11 modular model defaults
- `docs/decisions/D-056-modular-trainer-defaults.md`: D-056 — Modular trainer: one loss per branch, the decision head, path labels, ordered means off
- `docs/decisions/D-057-mt-defaults.md`: D-057 — train stride: train on every k-th timestamp, judge on every row

## Job files

151 job files in `docs/jobs/` (a job file is queued by the planner, `docs/COLAB_OPS.md` "Queue route"), per entry:

- entry `baseline`: 5
- entry `gates`: 2
- entry `panel`: 5
- entry `rolling`: 137
- entry `staged`: 2

## One-off scripts under docs/

133 scripts kept under docs/ (one-off analyses next to the note or audit they belong to; not run by CI).

- `docs/audit/2026-11-14-model-first/colab_follow.py`: Follow, resume and read the multi-coin (panel) arms on a Colab runtime, without the bridge.
- `docs/audit/2026-11-14-model-first/quick_arms.py`: Small-sample arms on a contract artifact: encoder (gru / transformer) x learning rate, same rows and seed.
- `docs/audit/2026-11-16-panel/normalisation_look.py`: Report C, model-free: what each normalisation of the close label does on a contract artifact (no network, numpy).
- `docs/audit/2026-11-16-panel/single_coin_balance_look.py`: Report B, owner idea 2026-11-16: does a direction-balance penalty help the SINGLE-COIN model?
- `docs/audit/2026-11-17-batch-by/analyse.py`: The pre-registered reading of the batch_by walk-forward (PREREGISTERED.md, accept rule (a) + (b)), from the runner's
- `docs/audit/2026-11-17-batch-by/failure_reading.py`: The failure reading (PHILOSOPHY section 3) of the batch_by walk-forward, from the saved TEST tables of every fold x
- `docs/audit/2026-11-17-batch-by/h1_check.py`: H1 of PREREGISTERED_2.md: A2 (timestamp batches) vs A0 (rows 256) and vs C34 (rows 34) on the low head's rank IC by
- `docs/audit/2026-11-17-batch-by/h2_bound.py`: H2 of PREREGISTERED_2.md: the model-free bound on the SAME test rows of every walk-forward fold, against the model
- `docs/audit/2026-11-17-batch-by/h3_check.py`: H3 of PREREGISTERED_3.md: A0 vs H (har_range) on one split (train 2023 / test 2024), per quarter of the test year,
- `docs/audit/2026-11-17-batch-by/run_arms.py`: Runner of the batch_by walk-forward (docs/audit/2026-11-17-batch-by/PREREGISTERED.md): one arm per call, so the
- `docs/audit/2026-11-18-alpha-beta-speed/scripts/alpha_beta_read.py`: Run a trained best.pt (from Drive) on a contract artifact and read its NIG alpha / beta against their floors.
- `docs/audit/2026-11-18-alpha-beta-speed/scripts/alpha_trace.py`: Train the default model from scratch and trace alpha / raw-alpha / softplus slope per head every k steps.
- `docs/audit/2026-11-18-alpha-beta-speed/scripts/speed_arms.py`: Speed arms on CPU. Pre-registered (2026-11-18, before any number): a fast arm passes when its wall time per epoch is
- `docs/audit/2026-11-18-panel-std/read_std_rolling.py`: Reading of the panel std walk-forward (owner task 2026-11-18): candidate vs reference, paired by fold and seed,
- `docs/audit/2026-11-18-snapshot-panel/scripts/snapshot_look.py`: CPU look (known answer first, PREREGISTERED.md): base panel model vs the snapshot model (joint / hybrid) on an
- `docs/audit/2026-11-19-arch-indicators/b1_btc_timing.py`: B1 of docs/results/btc-hedge-long-001.md: buy BTC at the timestamps where the model is bullish across coins.
- `docs/audit/2026-11-19-arch-indicators/hold_exit.py`: Amendment 3 of PREREGISTERED_M3.md: enter in the top 10 % of mu, exit only below a lower VAL quantile (hysteresis).
- `docs/audit/2026-11-19-arch-indicators/m3_local.py`: M3 local look (PREREGISTERED_M3.md): the ridge bound and the reading of arms A (raw) and M (market residual).
- `docs/audit/2026-11-19-arch-indicators/m3_readd.py`: M3 amendment 2: the market put back on M's coin selection (V1, V2) against arm A's long book (V0), long only.
- `docs/audit/2026-11-19-arch-indicators/read_arms.py`: Read the arms of the 2026-11-19 architecture / indicator study (PREREGISTERED.md in this folder) and draw charts.
- `docs/audit/2026-11-19-loss-side-heads/e1_known_answer.py`: LS1 known-answer test on E1 (spec: PREREGISTERED.md section 1): arms base / R / S x seeds, 3 epochs, CPU.
- `docs/audit/2026-11-19-loss-side-heads/e1_readout.py`: LS1 E1 diagnostic: can a linear read-out of the trunk h rank the oracle payoff as well as the closed form of mu?
- `docs/audit/2026-11-19-loss-side-heads/read_ls1.py`: LS1 walk-forward reading (spec: PREREGISTERED.md section 2, amendments 1-2): books P1 / P1L / P3 / P4 per arm,
- `docs/audit/2026-11-19-rolling-memorisation/btc_book.py`: BTC-hedged book against the market-neutral book (pre-registered addendum 4, owner 2026-11-19), from the saved TEST
- `docs/audit/2026-11-19-rolling-memorisation/btcref.py`: Model-free look (owner 2026-11-19): BTC alone as the reference, dispersion over all coins except BTC and ETH.
- `docs/audit/2026-11-19-rolling-memorisation/coins.py`: Per-coin concentration of P&L and losses (owner question 2026-11-19: a cap per coin), on the pooled TEST frames.
- `docs/audit/2026-11-19-rolling-memorisation/curves.py`: 
- `docs/audit/2026-11-19-rolling-memorisation/dominance.py`: Model-free look (owner 2026-11-19): USDT.D / BTC.D proxies and a BTC + ETH reference instead of the cross-section
- `docs/audit/2026-11-19-rolling-memorisation/memo.py`: Memorisation in the walk-forward (owner 2026-11-19): per-fold learning curves from the checkpoints, the year
- `docs/audit/2026-11-19-rolling-memorisation/usdt_supply.py`: Model-free look (owner 2026-11-19): does the growth of USDT supply (DefiLlama, daily, free) predict the market's
- `docs/audit/2026-11-19-rolling-memorisation/usdt_supply_after.py`: Model-free look (owner 2026-11-19): does the growth of USDT supply (DefiLlama, daily, free) predict the market's
- `docs/audit/2026-11-19-short-side/crowded_days.py`: Short top 10% /mu/: day P&L by the number of shorts that day (usage: <tables folder>).
- `docs/audit/2026-11-19-short-side/h1_h3_rules.py`: Price-unit short rules R0 / H1a / H1b / H3 / H13 on saved battery tables (spec: PREREGISTERED_H1_H3.md).
- `docs/audit/2026-11-19-short-side/hedge_and_stop.py`: Top 10% /mu/: market-hedged trades and a stop at k x sigma on the realised high (usage: <tables folder>).
- `docs/audit/2026-11-19-short-side/read_short_side.py`: Read the short side of `rolling-single-001` (7 expanding folds x 2 seeds) from the saved battery tables.
- `docs/audit/2026-11-19-short-side/rules_and_buckets.py`: Mean-corrected side rule and sigma / confidence quintiles, pooled over the 7 folds (usage: <tables folder>).
- `docs/audit/2026-11-20-dw1-day-weights/dw1_detail.py`: DW1 failure-reading detail (rule C7): which TRAINING days DW weighted up, and the TEST error map by market day.
- `docs/audit/2026-11-20-dw1-day-weights/dw1_read.py`: Read the DW1 arms (PREREGISTERED.md in this folder): day-loss tail, day-IC tail, long book, paired per-day diffs.
- `docs/audit/2026-11-20-m3-improve/m3_improve.py`: M3 improve (PREREGISTERED.md, 2026-11-20): leakage check, model-free variants (H3 ridge, H4 beta) and the reading.
- `docs/audit/2026-11-20-readings/ir_days.py`: Why does IR's long book pay per DAY but not per TRADE? Day net against the number of trades of the day.
- `docs/audit/2026-11-20-readings/m3_v1_read.py`: Sceptic reading of V1 (amendment 1 of PREREGISTERED_M3_FULL.md): is the market-put-back book coin choice or timing?
- `docs/audit/2026-11-20-readings/read_detail.py`: The failure reading of rule C7 from the saved tables of rolling arms (2026-11-20; arm I, BR1, M3).
- `docs/audit/2026-11-20-v1rep-i2/drop_channels.py`: Write a contract artifact with a SUBSET of the input channels of another one (hypothesis I2 of i1-001: channel
- `docs/audit/2026-11-21-independent-review/a1_reproduce.py`: 
- `docs/audit/2026-11-21-independent-review/a2_trim_fairness.py`: Is 'mean day without the best 5 % of days' a fair test? Apply it to benchmarks and to a placebo (random books).
- `docs/audit/2026-11-21-independent-review/a3_portfolio.py`: Real money view: two 8 h sub-books (phases 0/8/16 and 4/12/20), each holds half the capital, equal weight on the
- `docs/audit/2026-11-21-independent-review/a4_sizing.py`: Fixed-slot sizing (each selected coin gets 1/S of the sub-book; the rest stays in cash), fee on turnover,
- `docs/audit/2026-11-21-independent-review/a5_placebo_fees.py`: 
- `docs/audit/2026-11-21-independent-review/a6_timing.py`: The model's breadth (share of coins with mu >= VAL q90) used as the EXPOSURE of one instrument: BTC, or the
- `docs/audit/2026-11-21-independent-review/load.py`: Shared loader: the 7 TEST folds of one seed of rolling-dw1-r-001 (arm R), each with its VAL 90th pct of mu.
- `docs/audit/2026-11-22-dy1-daily/build_daily.py`: DY1: build the daily contract artifact (1d bars, window 32, horizon 2 days) from the public Binance archive.
- `docs/audit/2026-11-22-dy1-daily/failure_read.py`: DY1 failure reading (rule C7, docs/PHILOSOPHY.md section 3) from the saved TEST / VAL tables of one arm and seed.
- `docs/audit/2026-11-22-dy1-daily/model_free.py`: DY1 model-free bound (ROADMAP N3 at the daily frame): ridge and trivial rules on the folds of the rolling entry.
- `docs/audit/2026-11-22-dy1-daily/own_returns.py`: DY1 amendment 1: copies of an M3 arm's fold tables with y_ret replaced by the coin's OWN 2-day return.
- `docs/audit/2026-11-22-dy1-daily/read_dy1.py`: DY1 reading: the pre-registered account of each arm and seed, plus the secondary rows of PREREGISTERED.md.
- `docs/audit/2026-11-22-dy1-daily/summary_table.py`: DY1: one markdown row per arm (both seeds) from read_dy1.txt lines.  python summary_table.py READ_DY1_TXT
- `docs/audit/2026-11-22-dy1-daily/timing_baselines.py`: DY1 look (NOT pre-registered; written after the dy1-vm long books were read as timing): does a trivial timing
- `docs/audit/2026-11-22-dy1-daily/vol_universe.py`: DY1 amendment 1 (owner 2026-11-22): a universe of coins with similar volatility, chosen on the TRAIN era only.
- `docs/audit/2026-11-22-n8-account/atr_and_charts.py`: Take-profit at k x ATR on the saved battery tables, and consistency charts of the model and its predictions.
- `docs/audit/2026-11-22-n8-account/scan.py`: N8 account scan: the ACCOUNT section (eval/account.py) of every run folder on Drive that holds battery tables.
- `docs/audit/2026-11-22-n8-account/timing.py`: Is the account's profit market TIMING skill, or a market move the book happened to sit in?
- `docs/audit/2026-12-06-mx-real-4h/readers/account.py`: Round 17j (PREREGISTERED.md, "Round 17j"): the account curve of each line saved by netted.py: moving-block
- `docs/audit/2026-12-06-mx-real-4h/readers/battery_restore.py`: The battery on a rolling study that ran without it (`battery: false`, the fast path), owner 2026-12-07 (Y365).
- `docs/audit/2026-12-06-mx-real-4h/readers/bb.py`: Round BB (PREREGISTERED.md "Round BB"): broader books of the same seed-mean margin. E5 (top / bottom 1 of 23), B3
- `docs/audit/2026-12-06-mx-real-4h/readers/beta_hedge.py`: Round P0-3c (PREREGISTERED.md, "Round P0-3c"): E5 maker's market beta and a causal beta hedge.
- `docs/audit/2026-12-06-mx-real-4h/readers/books_r11.py`: Round 11 (PREREGISTERED.md, "Round 11"): book choices on W2's four seeds, no training.
- `docs/audit/2026-12-06-mx-real-4h/readers/books_side.py`: Round 15 (PREREGISTERED.md, "Round 15"): does each side of W2's decision margin earn on its own? No training.
- `docs/audit/2026-12-06-mx-real-4h/readers/c1_crowding.py`: Round C1 (PREREGISTERED.md, "Round C1"): does the adopted book (E5 split, the four Y365 seeds averaged) earn
- `docs/audit/2026-12-06-mx-real-4h/readers/c1b_concentration.py`: Round C1b (PREREGISTERED.md, "Round C1b", owner 2026-12-08): how concentrated is E5's profit, by coin and by day?
- `docs/audit/2026-12-06-mx-real-4h/readers/c1c_per_coin.py`: Round C1c (owner 2026-12-08, a description, no rule): each coin's profit when EVERY signal of the model is
- `docs/audit/2026-12-06-mx-real-4h/readers/c1d_sides.py`: Round C1d (PREREGISTERED.md, "Round C1d", owner 2026-12-08): E5's long leg and short leg, apart.
- `docs/audit/2026-12-06-mx-real-4h/readers/c2_gbm.py`: Round C2 (PREREGISTERED.md "Round C2"): a gradient-boosted-tree baseline, no network. Per fold of the Y365
- `docs/audit/2026-12-06-mx-real-4h/readers/c_placebo.py`: Is R7's decision book a high-volatility (beta) bet in a bull market? Compare it with long books that pick the same
- `docs/audit/2026-12-06-mx-real-4h/readers/combo.py`: Round 17k (PREREGISTERED.md, "Round 17k"): drawdown control on capital: a mix of E5 maker and K10 taker, and a
- `docs/audit/2026-12-06-mx-real-4h/readers/conc_r6.py`: Round 6 concentration reading (a description, not pre-registered): where does the book's profit sit by coin, and
- `docs/audit/2026-12-06-mx-real-4h/readers/crop_window.py`: H25s (round 8): the same contract artifact with only the last K bars of its window, as if it had been built with a
- `docs/audit/2026-12-06-mx-real-4h/readers/cs_heads.py`: Round CS (PREREGISTERED.md, "Round CS"): confidence, sigma, epistemic and aleatoric of the close head as causal
- `docs/audit/2026-12-06-mx-real-4h/readers/dsr.py`: Round P0-1 (PREREGISTERED.md, "Round P0-1"): the Deflated Sharpe Ratio of E5 maker against the number of trials.
- `docs/audit/2026-12-06-mx-real-4h/readers/dynamic.py`: Round 17l (PREREGISTERED.md, "Round 17l"): hold while the model agrees (dynamic exit) on the four-seed ensemble.
- `docs/audit/2026-12-06-mx-real-4h/readers/dynamic_coins.py`: Round 17n (PREREGISTERED.md, "Round 17n"): where DK20's profit sits (equal size against the difficulty size, per
- `docs/audit/2026-12-06-mx-real-4h/readers/dynamic_robust.py`: Round 17m (PREREGISTERED.md, "Round 17m"): robustness of DK20 on Y365 (per seed, placebo, band / cap, no5, side).
- `docs/audit/2026-12-06-mx-real-4h/readers/e5_long.py`: Round E5L (PREREGISTERED.md "Round E5L"): E5's long leg alone, basket-hedged (the centred 5-bar move IS the coin long
- `docs/audit/2026-12-06-mx-real-4h/readers/e5_rank.py`: Round R2r (PREREGISTERED.md "Round R2r"): E5 with the sign rule dropped. Per timestamp, long the top 2.5 % and short
- `docs/audit/2026-12-06-mx-real-4h/readers/edge.py`: Where is an edge net of cost? R6 TEST frames: holding k bars, top-q selection, model-level TP / SL (no training).
- `docs/audit/2026-12-06-mx-real-4h/readers/enc0.py`: Round ENC0 (PREREGISTERED.md "Round ENC0"): the input encoding (PLE) under three input normalisations on fold 0,
- `docs/audit/2026-12-06-mx-real-4h/readers/enc_edges.py`: Round ENC, next hypothesis 2 (docs/results/enc-001.md): the edge-bin occupancy per fold.
- `docs/audit/2026-12-06-mx-real-4h/readers/ens_books.py`: Round 17d (PREREGISTERED.md, "Round 17d"): the four Y365 seeds as one model (margin averaged), and the panel's
- `docs/audit/2026-12-06-mx-real-4h/readers/ens_filters.py`: Round 17e (PREREGISTERED.md, "Round 17e"): consensus and conviction filters on the four-seed ensemble's split book,
- `docs/audit/2026-12-06-mx-real-4h/readers/ens_robust.py`: Round 17f (PREREGISTERED.md, "Round 17f"): robustness of the conviction filter K on the four-seed ensemble.
- `docs/audit/2026-12-06-mx-real-4h/readers/forest_merges.py`: Round 17 (PREREGISTERED.md, "Round 17"): five merges from the forest, read free on Y365's four seeds.
- `docs/audit/2026-12-06-mx-real-4h/readers/funding_book.py`: Round P0-4 (PREREGISTERED.md, "Round P0-4"): the perpetual funding paid and received by the E5 maker book.
- `docs/audit/2026-12-06-mx-real-4h/readers/gradscale.py`: How large is each joined term's gradient on the trunk, against the difficulty's? (fixture data, tiny model, CPU)
- `docs/audit/2026-12-06-mx-real-4h/readers/gru0.py`: Round GRU0 (PREREGISTERED.md "Round GRU0"): the GRU trunk against the transformer (e8) on fold 0.
- `docs/audit/2026-12-06-mx-real-4h/readers/gru7.py`: Round GRU0, owner amendment (PREREGISTERED.md "Round GRU0", amendment 15:50): the GRU trunk against the transformer
- `docs/audit/2026-12-06-mx-real-4h/readers/h22.py`: H22: is M2's selective edge the risk tilt? Select the top 5 % /margin/ inside each risk tercile of the timestamp
- `docs/audit/2026-12-06-mx-real-4h/readers/hl_heads.py`: Round HL (PREREGISTERED.md, "Round HL"): do the high / low heads predict (per fold rank IC of pred_high / pred_low /
- `docs/audit/2026-12-06-mx-real-4h/readers/live_parity.py`: Round LIVE parity check (2026-12-12): does the bot's live chain (raw 1 h candles -> data.build.build_live -> the
- `docs/audit/2026-12-06-mx-real-4h/readers/live_read.py`: Round LIVE reader (PREREGISTERED.md "Round LIVE"): E5 on fold 7 (2026-06-18 .. 2026-09-26) per 8-seed draw and for
- `docs/audit/2026-12-06-mx-real-4h/readers/netted.py`: Round 17i (PREREGISTERED.md, "Round 17i", v2 after its amendment): E and K (17e) held in units, netted per coin
- `docs/audit/2026-12-06-mx-real-4h/readers/panel_sleeve.py`: Round 17b (PREREGISTERED.md, "Round 17b"): the panel (`panel-rolling-001`) as a second book beside Y365's split.
- `docs/audit/2026-12-06-mx-real-4h/readers/r3_tails.py`: Round R3t (PREREGISTERED.md, "Round R3t"): does R3 rank the middle and lose the tails? Information only.
- `docs/audit/2026-12-06-mx-real-4h/readers/read_r5.py`: Round 5 reading (pre-registered, PREREGISTERED.md round 5): maker round trip 0.0004, 5-bar hold.
- `docs/audit/2026-12-06-mx-real-4h/readers/read_r6.py`: Round 6 reading (PREREGISTERED.md round 6): the fixed book (top 5 % per timestamp by /p_long - p_short/, risk-sized,
- `docs/audit/2026-12-06-mx-real-4h/readers/runs.py`: The (out folder, seed) runs and the folds a reader reads: every seed found in the given out folders (a folder given
- `docs/audit/2026-12-06-mx-real-4h/readers/seeds4.py`: Round 9 follow-up (PREREGISTERED.md, "Round 9 follow-up"): W2 judged on its four seeds (0 / 1 from round 6, 2 / 3
- `docs/audit/2026-12-06-mx-real-4h/readers/sel_r5.py`: Does the M2 decision head gain per trade when only its most confident trades are kept? (maker, 5-bar, relative,
- `docs/audit/2026-12-06-mx-real-4h/readers/sizing.py`: Round SZ (PREREGISTERED.md, "Round SZ"): E5's split-book trades of one ensemble, sized four ways, per capital (the
- `docs/audit/2026-12-06-mx-real-4h/readers/split_fill.py`: Round 17c (PREREGISTERED.md, "Round 17c"): split's maker fills against its misses, on Y365's four seeds.
- `docs/audit/2026-12-06-mx-real-4h/readers/stack_bench.py`: 2026-12-11 (owner: vmap on the TPU): one fold of a rolling job trained for one epoch three ways, on one device:
- `docs/audit/2026-12-06-mx-real-4h/readers/store_cfg.py`: The feature store's build config (owner 2026-12-10: the raw 1h / 4h / 1d features, unscaled, by coin category).
- `docs/audit/2026-12-06-mx-real-4h/readers/store_confound.py`: Round W128's store confound (PREREGISTERED.md "Round W128"): the share of X values that differ by more than 1e-3
- `docs/audit/2026-12-06-mx-real-4h/readers/streak_r6.py`: Round 6 streak reading (a description, not pre-registered): is the book's edge in new signals or in signals that
- `docs/audit/2026-12-06-mx-real-4h/readers/tail_days.py`: Round P0-3b (PREREGISTERED.md, "Round P0-3b"): E5's shared tail days, by leg and by the market's move.
- `docs/audit/2026-12-06-mx-real-4h/readers/unseen_coins.py`: Round 13 (PREREGISTERED.md "Round 13", owner 2026-12-07): W2's trained fold models on coins they never saw.
- `docs/audit/2026-12-06-mx-real-4h/readers/val_r5.py`: VAL check of the M2 decision head's selective book (VAL = Jul 2022 .. Jan 2023, a falling market; TEST was rising).
- `docs/audit/2026-12-06-mx-real-4h/readers/vmap_bench.py`: 2026-12-11 (owner: train several models at once with vmap on the TPU VM): what K models stacked with torch.func
- `docs/audit/2026-12-06-mx-real-4h/readers/vol_tercile.py`: Round XE's failure reading (PREREGISTERED.md, "Round XE"): E5 by the market's volatility tercile.
- `docs/audit/2026-12-06-mx-real-4h/readers/w128_cfg.py`: Round W128's build configs (owner 2026-12-10: window 128 at stride 1, "logret_std" and Y365). The 23-coin
- `docs/audit/2026-12-06-mx-real-4h/readers/w96_cfg.py`: Round 12: the 96-bar build config. The 23-coin artifact's own data_settings (as `wide_cfg.py`), with the same
- `docs/audit/2026-12-06-mx-real-4h/readers/what_m2.py`: What did M2's decision margin learn? Spearman with known signals, inside the timestamp; coin and hour concentration
- `docs/audit/2026-12-06-mx-real-4h/readers/wide_cfg.py`: Write the wide-universe build config: the 23-coin artifact's own data_settings, with only the coin list (and where
- `docs/audit/2026-12-06-mx-real-4h/readers/wide_check.py`: Round 10 data check: does the wide build reproduce the 23-coin artifact on the 23 coins? For each coin of the old
- `docs/audit/2026-12-06-mx-real-4h/readers/wta_read.py`: Round WTA (PREREGISTERED.md, "Round WTA"), readings 1-3 before the book: the assignment rebuilt on TEST rows as the
- `docs/audit/2026-12-06-mx-real-4h/readers/wta_reseed.py`: 2026-12-11, the TPU VM: the WTA / WTAN seeds whose worker refused to resume a T4 checkpoint (the code commit
- `docs/audit/2026-12-06-mx-real-4h/readers/x2_overlay.py`: Round X2 (PREREGISTERED.md, "Round X2"): a TOP_LS overlay on E5, no training. E5 = the four seeds' margins averaged,
- `docs/audit/2026-12-06-mx-real-4h/readers/x3_check.py`: Round X3, added after it ran (PREREGISTERED.md "Round X3", amendment): X3's exact Calmar, and a placebo that
- `docs/audit/2026-12-06-mx-real-4h/readers/x3_crowd_book.py`: Round X3 (PREREGISTERED.md, "Round X3", owner 2026-12-08: "crowding can be a book of its own"): a model-free
- `docs/audit/2026-12-07-forest/forest_scan.py`: Inventory and digest of the past runs on Drive (owner 2026-12-07: "explore the forest of models and their
- `docs/audit/2026-12-08-external-features/fetch_vision.py`: Fetch per-coin derivatives data that is not derived from the coin's own candles (owner 2026-12-08): funding rate
- `docs/audit/2026-12-08-external-features/screen_x1.py`: Round X1 (PREREGISTERED.md, 2026-12-08 20:16 UTC): screen of inputs not derived from the coin's candles.
- `docs/audit/2026-12-08-external-features/screen_x1_s2.py`: Round X1, S2 (PREREGISTERED.md, 2026-12-08 20:16 UTC): does a feature that passed S1 add to the model's margin?
- `docs/cells/backtest_single_coin.py`: ==== nig_backtest on the SINGLE-COIN model (4h bars, horizon 8h), traded on 15m candles ====
- `docs/results/cpu_smoke_st1_f2.py`: CPU smoke runner of ROADMAP ST1 (staged study) and F2 (rolling study) on the synthetic environment E1 (rule C5: a
