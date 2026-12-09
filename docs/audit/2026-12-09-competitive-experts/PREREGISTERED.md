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
