# Handoff 2026-12-18 ~01:30 UTC (owner asleep; the next session starts in a new chat)

Status: open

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

## Update ~02:15 UTC
- `mirror-agree-002.md` MIRRORFILTER: the mirror-consistent rows equal the top-|mu| rows of the same size (accuracy 4 / 7
  of 15, IC 7 / 6 of 15): the mirror adds no information of its own; consistent AND strong is slightly the best
  (12 of 15); every 1-bar book about -30 bp after cost. FAIL.
- `causal-last-001.md` amendment: the better quintile spread of folds 0-2 is NOT confirmed on folds 3-6 (5 of 11):
  CAUSALLAST is "no worse" only (an option).
- LONGHORIZON started (pre-registration `docs/audit/2026-12-18-longhorizon/PREREGISTERED.md`): artifacts
  `/content/art1_h6` and `/content/art1_h24` (runtime B; rebuild with `make_horizon.py /content/art1 DST K`, it
  re-encodes the labels so `check_decode` passes), jobs `bc-wf-src-h6-001` / `bc-wf-src-h24-001` (XSCENTER relative
  model), outputs `flipdecomp-001/H6`, `flipdecomp-001/H24`, folds 0-2 x seeds 0-2. Rule: the seed-mean quintile gross
  (`ls_gross` of decomp.jsonl, the K-bar spread) must exceed 32 bp (4 sides) on 2 of 3 folds with mean > 32 bp.
- Runtime A stopped answering (502) at ~02:12: its C folds 3-6 and LC jobs may be cut; both resume from Drive
  (relaunch the C / LC lines of `colab_restart.sh` on a new runtime; H6 / H24 lines: see the jobs above, they need the
  artifacts rebuilt on a new runtime first).
- Next in order: read H6 / H24; then LC and C folds 3-6 when a runtime is back; then VOLHEAD / FLIPABS.
- XSCENTER FLAG: on folds 3-5 (7 fold-seeds) C loses IC to P (-0.0058, 2 of 7, lean 0): finish C folds 5-6 and decide on folds 0-6 (balance-collapse-004 amendment). LC has no finished fold-seed (runtime A lost).

## Update ~03:20 UTC
- `longhorizon-001.md`: H6 and H24 (folds 0-2) FAIL the pre-registered spread rule, but the within-time IC rises with
  the horizon (1 bar ~0.03, 6 bars ~0.07, 24 bars ~0.08; fold 2 at 24 bars 0.14 and +138 bp a 4-day hold). The
  equal-weight quintile spread is negative on folds 0-1 despite a positive IC (tails dominate the mean).
- Launched just before runtime B was lost (~03:15): H6 / H24 folds 3-6 x seeds 0-2 (`flipdecomp-001/H6`, `/H24`) and
  `docs/audit/2026-12-18-longhorizon/quintile_profile.py` (post-hoc, outputs `/content/qprof_h6.json`, `qprof_h24.json`,
  local to the runtime: rerun it). Both Colab runtimes are now unreachable: everything waits for a new bridge URL.
- First steps tomorrow: (1) `colab_ops setup`, rebuild `/content/art1_h6` and `/content/art1_h24`
  (`make_horizon.py`), rerun `quintile_profile.py` for both; (2) relaunch H6 / H24 folds 3-6 and C folds 5-6
  (`colab_restart.sh` lines); (3) decide XSCENTER on folds 0-6; (4) if a tail-robust book (rank or 1/NATR weights)
  turns the 24-bar IC into a spread on folds 0-2, pre-register it and test on folds 3-6.
