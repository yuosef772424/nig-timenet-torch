# Competitive (winner-take-all) experts on E5, round 1: the experts memorise rows, they do not specialise by regime (a look, rule C5)

Owner request 2026-12-09: all experts run in training; the row trains the lowest-loss expert only; the router is
trained to name that winner (it is penalised when it picks another one); an expert that wins most rows is handicapped so
the rows spread. Pre-registration: `docs/audit/2026-12-09-competitive-experts/PREREGISTERED.md` (written before any
number). Code: `model/modular/competition.py` (router `competitive`, presets `comp2`, `comp2_nobal`, `comp4`), the
trainer hands the batch's true values to the model before a training step (`Trainer.train_step`), tests
`tests/model/modular/test_competition.py`. Script and raw lines: `docs/audit/2026-12-09-competitive-experts/`
(`results.jsonl` = 10 runs, `results_diag.jsonl`, `results_last.jsonl`). E5 defaults seed 1, the round-3 recipe of
`mx7-e5-001.md` (`relative` + `market`, rank_ic term, 8 epochs, Colab T4), seeds 0 and 1, one commit. Runs reproduce
(the re-run of C1 / C2 gives the same ratios).

TEST rank IC as the ratio to the oracle's (regime 0 / regime 1 / pooled), share of rows predicted up (realised 0.51):

| arm | seed 0 | seed 1 | up (0 / 1) |
|---|---|---|---|
| A0 no experts | 0.95 / -0.24 / 0.10 | 0.83 / -0.23 / 0.07 | 0.86 / 0.85 |
| A1 `moe2` (soft, shared expert) | 0.85 / -0.27 / 0.05 | 0.86 / -0.05 / 0.21 | 0.85 / 0.94 |
| C1 `comp2` (balanced, rate 0.01) | 0.09 / 0.05 / 0.06 | 0.08 / 0.78 / 0.58 | 0.19 / 0.19 |
| C2 `comp2_nobal` (rate 0) | 0.06 / 0.20 / 0.16 | 0.06 / 1.09 / 0.79 | 0.17 / 0.25 |
| C3 `comp4` | 0.11 / 0.20 / 0.18 | -0.07 / -0.29 / -0.23 | 0.21 / 0.28 |

Accept rules (pre-registered): (1) "competition reads the regimes" = regime-1 ratio above A0 and A1 on both seeds AND
regime-0 ratio >= 0.6: regime 1 is above on C1 / C2, regime 0 is 0.06-0.09: **not passed**; (2) "balancing is needed"
(C2's largest win share > 0.8 where C1's is not): C2's shares are 0.52 and 0.77: **not met**; (3) "the router follows
the winners" (agreement > 0.7, MI >= 0.15): agreement 0.54 / 0.62, MI 0.07: **not met**. Refuted for this set.

## What the model learned
- Not the regime. The lowest-NLL expert of each TEST and VAL row (computed with the labels, a diagnostic) has mutual
  information with the true regime 0.000 nats in every competitive run at the best epoch and 0.000-0.035 at the last
  epoch (max 0.69); its share by regime is 0.42-0.48 / 0.52-0.58 in BOTH regimes.
- The router's argmax picks an expert that agrees with that winner on 0.50-0.60 of the rows (C1 / C2), 0.28-0.33 for
  four experts (chance 0.25): it cannot follow a partition that carries no information in its input.
- Train and validation NLL: C1 trains to -5.8 against A0's -4.6, and its VAL NLL is -2.0 / -1.1 against A0's -3.6 (C3:
  +1.0 .. +1.5). The train-val gap is 3.8 nats for C1 against 0.9 for A0.
- The up-bias flips: the competitive arms predict up on 0.17-0.28 of the rows (A0 0.85, realised 0.51); at the last
  epoch C1 seed 0 is back to 0.55.

## Where it is right and where it fails
Regime 0, which every no-expert arm reads at 0.83-0.95 of the oracle, is lost by C1 / C2 / C3 at the best epoch (0.06 ..
0.11). Regime 1 shows +0.05 .. +1.09 on single runs, but the same arm differs by 0.7 between its seeds (C1: 0.05 vs 0.78;
C3 at the last epoch: 1.00 vs -0.08) and the winners do not depend on the regime, so a regime-1 ratio above 0.5 is not
read from the regime: it is the seed spread of a model whose mean is nearly unrelated to the planted signal. The best
epoch is 1-2 in every competitive run (A0 / A1: 4-5), the val NLL then rises or jumps from epoch to epoch (C3: -1 ..
+1.8).

## The samples it failed on
Aggregates only were measured (no per-row table was saved): the winner and the router disagree on 40-50 % of the rows
in both regimes alike, so there is no group of rows (regime, coin, timestamp) on which the router is right more than
elsewhere. Not read: a per-coin and per-day table of the disagreement rows (next run).

## Bias
Predicted up on 0.17-0.28 of the rows against 0.51 realised (A0 / A1 0.85-0.94): the competitive arms lean DOWN. The
sign flip is not explained by this run (a VAL re-centring was not tried).

## Selective use
Not tried: with winner-regime MI 0 and a router at chance agreement, a rule "trade the rows the router sends clearly to
one expert" has no regime to select. The coverage-against-profit curve is not informative here.

## Why it failed
ONE cause: the winner is the expert that has memorised the row, not the expert of the regime. Evidence: winner-regime
MI 0.000; a 3.8-nat train-val gap (A0 0.9); the training loss is also optimistic by construction (the minimum over the
experts of a noisy NLL); the router, which can only see the market window, is at chance against such a partition. The
mechanism: experts that start alike and each train on a random half of the rows stay alike, so the winner differences
are noise, the handicap makes the partition balanced, and each expert then memorises its half; nothing ties a
partition to the regime. Not the cause: no balancing (C1 and C2 behave alike); not the router's input (round 3 gave it
the market rms, MI of the best model-free reader 0.20).

## Next hypotheses
- H10: the partition becomes regime-aligned if the competition is soft first (a softmin over the experts with a
  temperature annealed to 0, deterministic annealing) and the winner is picked on a score that cannot be memorised as
  easily: the error of the mean on VAL-like rows. Refuted if the winner-regime MI stays < 0.05 nats at the last epoch
  on both seeds. Cheapest test: the same script, a temperature setting on the router, C1 only, minutes.
- H11: the winner criterion is the problem, not the competition: assigning by |y - mu| (sd-free, no lgamma terms) or by
  the cross-section rank term instead of the NLL removes the "lucky sd" gain. Refuted if the winner-regime MI is still
  0 and the train-val gap is still > 2 nats. Cheapest test: a criterion switch on the router, C1, two seeds.
- H12 (diagnostic): winners given the regime. With the true regime as the winner (a hard fixed assignment, as
  `fixed_regime` with the true regime), do the two experts read both regimes out of sample? This separates "experts
  cannot learn it" from "competition cannot find it". Refuted (the experts can read both) if regime 1 stays <= 0.
- Kept (off by default): router `competitive`, the presets, the winner diagnostic of the script; the switch moved the
  diagnostics (win share, agreement) but not the P&L-relevant number.

## Not verified
One E5 artifact (seed 1), two training seeds, 8 epochs, best-epoch weights; no real-data run (the real 4 h split was
not touched); the soft-assignment idea (H10) is untested; no per-row error table; the NLL winner criterion is the only
one tried. The close head only decides the winner.
