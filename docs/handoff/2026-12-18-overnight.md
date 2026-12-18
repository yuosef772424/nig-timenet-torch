# Handoff 2026-12-18 ~01:30 UTC (owner asleep; the next session starts in a new chat)

Branch `claude/keen-galileo-pw1tkd` (all pushed). Read first: this file, then `docs/plans/IDEAS.md` (Open + the
newest Answered rows), then the results notes named below. The earlier state of 2026-12-17: the section "State at
19:45 UTC" of `docs/handoff/2026-12-17-balance-collapse.md`.

## What was answered since 2026-12-17 19:45 (each with its note; all exploratory, rule C5)
- `dir-003.md` VOLBARRIER: a volatility barrier skews the relative label; the head calls long everywhere. FAIL.
- `flip-003.md`, `flip-004.md` FLIPDECOMP / D80 / FLIPTWIN: training the odd + xs-even split costs ~0.005 IC whatever the
  parametrisation; mirror TRAINING gives no direction skill. The flip training family is closed (FLIPTRAIN answered).
- `balance-collapse-003.md` RANKTARGET: a skew-free label does not remove the lean; the leftover lean is an unanchored
  output level.
- `balance-collapse-004.md` XSCENTER: `heads.mean_center: group_median` (every mean minus its timestamp's median, train
  and inference): lean 0.000 on 15 of 15 pairs, IC -0.0009 (no loss). ADOPTED as preset `xs_center` for
  relative-target panel runs (not in `relative`: that preset is also used with the absolute target; not vmappable).
  This answers the owner's original task (a balanced relative model without a penalty or a forced distribution).
- `causal-last-001.md` CAUSALLAST (owner's model change: causal attention + the last token alone, preset
  `causal_last`): IC +0.0010 on 15 pairs (no worse), lower lean, quintile spread better on 14 of 15 (NOT
  pre-registered: confirmation on folds 3-6 running, rule in the pre-registration's amendment 2).
- `mirror-agree-001.md` MIRRORAGREE (owner's idea): rows where the model and its mirror agree are more accurate on
  VAL and TEST (P: +1.4 / +1.3 points, 9 of 9 seeds; IC 0.048 / 0.039 vs 0.019). Confirmation vs a top-|mu| filter
  (MIRRORFILTER) waits for row-level predictions (the helper agent is producing them).
- `sigma-check-001.md` SIGMACHECK: sigma is real volatility clustering, no leak; a plain NATR forecasts the next move's
  size better (0.39 vs 0.27); the calm-beats-wild tilt is the classic low-volatility anomaly (NATR as strong); no
  sizing or low-vol book pays after cost. LOWVOL answered; VOLHEAD open.
- `owner-tf-battery-001.md` (+ 3 addenda) the owner's TensorFlow model (old project, mirror samples): on REAL rows the
  report's profit disappears (it lived in the mirrored copies), no within-time direction skill, sigma a strong
  volatility forecast; the notebook battery's limit-at-mu section is the B-053 bug; the inverted high / low is most
  likely a decode-anchor bug (own-anchored high / low decoded from the close). Review: `docs/audit/2026-12-18-owner-battery/`.

## Code added (D-060, all off by default)
`heads.mean_center` (+ `cross_coin.group_median_center`, sort-based: CUDA-deterministic), `trunk.causal`,
`trunk.readout` ("last"), presets `causal_last`, `xs_center`. Audit scripts: `flip_decomp.py` (arms P / D / G / T;
resumes across audit-only commits), `mirror_consistency.py`, `docs/audit/2026-12-17-battery/battery_rerun.py` and
`battery_flip_real.py`, `docs/audit/2026-12-18-owner-battery/check_tables.py`, `docs/audit/2026-12-18-sigma/sigma_check.py`.
Jobs: `bc-wf-src-001` (XSCENTER, the reference relative job), `bc-wf-srl-001` (CAUSALLAST), `bc-wf-srlc-001` (both).

## Running at 01:30 UTC (Colab, two T4 runtimes; quick-tunnel URLs change: the owner sends new ones)
- Runtime A: XSCENTER C folds 3-6 x seeds 0-2 (`flipdecomp-001/C`), LC folds 0-2 x seeds 0-2 (`flipdecomp-001/LC`).
- Runtime B: L folds 3-6 x seeds 0-2 (`flipdecomp-001/L`); the helper agent's row-level mirror predictions for P
  (`mirror_rows-001/`).
- After a runtime loss: `colab_ops setup claude/keen-galileo-pw1tkd`, then `docs/audit/2026-12-17-flip/colab_restart.sh`
  (split its lines when two runtimes run; never the same job on both).

## Next steps, in order
1. CAUSALLAST confirmation (folds 3-6): quintile gross L > P on >= 8 of the pairs and mean > 0 (amendment 2);
   amend `causal-last-001.md`.
2. LC vs L and C (lean 0, IC within +-0.002 of L): if 1 holds, LC is the candidate relative trunk.
3. MIRRORFILTER from `mirror_rows-001`: consistent half vs top-|mu| half vs intersection, per-time quintile book after
   cost, VAL-chosen; write `mirror-agree-002.md`.
4. The real constraint everywhere: a 1-bar (4 h) horizon cannot pay 4 sides of cost (books lose 0.3 % a rebalance).
   Lead's proposal: a longer label horizon (6 or 24 bars) for the relative model (XSCENTER + causal_last), so the
   spread can exceed the cost.
5. VOLHEAD (sigma trained to rank the next move, judged against NATR), FLIPABS (mirror training for the absolute
   target, with high / low swapped correctly).
6. For the owner's TF notebook: score real rows only, fix the high / low decode anchor, port this project's battery.

## Before a PR (none asked)
`python -m tools.close_step --step BC1 --pr N --state "PR open"`, the B1 section, `## Friction` (tunnel / runtime
replacements x5, duplicate jobs across two runtimes, the resume identity check across audit commits, CUDA median
determinism), `## Suggestions`, `docs/bottlenecks.csv`.
