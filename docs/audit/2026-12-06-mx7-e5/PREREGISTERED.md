# Pre-registration: experts on the known-answer regime panel E5 (N11, step MX7, first look)

Written BEFORE any number of the arms below is read (`docs/PHILOSOPHY.md` section 2, step 1). CPU, a known-answer
set: every number here is a look (rule C5); >= 2 seeds per arm on one commit (rule C4). Plan:
`docs/plans/2026-12-06-modular-model.md` (MX7 row). Real-data arms (4 h, O-8) wait for the Colab bridge.

## The question
E5 (`nig-envs e5`, defaults, seed 1) plants a coin-specific signal whose sign flips with a persistent market regime;
the regime is observable through market volatility (x1.0 / x2.5). Model-free bounds on this artifact (MX5): pooled
ridge IC 0.010, ridge with the true regime interaction 0.117, oracle 0.121. Does the modular model read the
regime-dependent signal, and do routed experts read it better than the same model without experts?

## Arms (model `modular`, one commit, the same run settings)
| arm | presets |
|---|---|
| A0 (baseline arm) | `small` (towers: uncertainty and confidence detached, no experts) |
| A1 | `small`, `fixed3` (fixed regime router on the TRAIN terciles of the window statistic, 3 experts) |
| A2 | `small`, `moe2` (learned router, 2 routed, top-1) |
| A3 | `small`, `moe4` (4 routed, top-2) |
| A4 | `small`, `moe4_dense` (4 routed, dense soft mixture) |

Run: `split.cross_section` true, cpu, the run defaults otherwise (epochs, early stop, selection), seeds 0 and 1.

## Metrics
1. Close rank IC inside the timestamp on TEST (`stats.metrics.rank_ic`), pooled and per true regime
   (`workflow.panel_report.group_reading` on `oracle_regime_id`), each next to the oracle on the same rows (ratio).
2. The model-free bounds above (pooled ridge, regime-interaction ridge) on the same TEST rows.
3. Router: expert load, gate entropy, and the mutual information between the top expert and the true regime (TEST).
4. Train-val gap per epoch (the trainer history).

## Accept rules (fixed now)
- **Reads the regime (any arm):** per-regime model / oracle ratio > 0.3 in BOTH regimes on both seeds (a regime-blind
  model has opposite signs in the two regimes).
- **Experts help:** an expert arm's pooled TEST rank IC is above A0's on both seeds by more than the seed spread of
  A0, AND its worse-regime ratio is above A0's on both seeds.
- **Refuted for this set:** no expert arm above A0 on both seeds. The failure reading (C7) follows before the next
  arm: per-regime IC, the router's MI with the regime, what the shared expert / trunk alone reads.

## Round 2 (amendment, written after the round-1 reading `docs/results/mx7-e5-001.md`, before any round-2 number)
Round 1 stopped after A0: it failed on both seeds (C7 reading first). Round 2 runs every arm with the panel recipe
(H1 of that reading): presets `small`, `relative` + the arm's own preset; `train.cross_section_loss rank_ic`,
`train.selection_metric val_rank_ic_reg`, `train.epochs 8`, `train.early_stop.patience 3`; otherwise as above. Arms
A0r (no experts), A1r (`fixed3`), A2r (`moe2`), A3r (`moe4`), A4r (`moe4_dense`), seeds 0 and 1, same artifact. The
metrics and the accept rules above are unchanged (A0r takes A0's place). Also reported: share of rows predicted up
(H3 refuted if A0r > 0.70).

## Round 3 (amendment, written after the round-2 reading in `docs/results/mx7-e5-001.md`, before any round-3 number)
H4 of that reading: the router reads the market's recent rms (`market_stats`, `vol_bars 8`, preset `market`). Arms,
all with the round-2 recipe and `relative`: A0r (reference, re-run on this commit), A1m (`fixed3`, `market`), A3m
(`moe4`, `market`), A4m (`moe4_dense`, `market`); seeds 0 and 1. Accept rules as above, plus H4's: an expert arm
"helps" if its regime-1 ratio is above A0r's on both seeds; the router's MI with the true regime is reported. The
latent-regime bound (0.111 / 0.046, pooled 0.062 on TEST) is the ceiling a reader of the past can reach; a ratio is
still taken against the true-regime oracle.
