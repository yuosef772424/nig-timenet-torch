# RELPOS / WIDE32 pre-registration (owner 2026-12-20; written before any number of these arms)

Status: PREPARED, not run. Jobs `docs/jobs/rw-{base,relpos,wide,scaled}-001.json`; run script `colab_run.sh`.

## Question
Does either change to the modular trunk's input or attention raise the relative model's within-time rank IC on real
data, on every coin and a 2-bar label?
- **A, RELPOS:** `trunk.attention relative_gqa` (RelativeGQAttention: learned relative-position bias, 4 heads,
  `max_rel_pos` 16, no K / V grouping). The stem is kept exactly: patches of 4 bars, stride 2, 15 tokens, each patch
  flattened and passed through Linear to width 32, learned positions added.
- **B, WIDE32:** one token per bar (`stem.patch_len 1`, `patch_stride 1`), `stem.d_model 128`: tokens of shape
  (n, 32, 128). Attention stays the torch layer.
- **C, SCALEDT (owner's later message, same day; first prepared as `scaled+relative`, changed by the owner before any
  fold finished):** `split.target_mode "scaled"`, NOT relative: the label is the move divided by the window's own robust
  scale (`data/targets.py` mode `scaled`: (future - last) / the IQR of the window's close), with its market level.
  `heads.mean_center` is `none` for this arm (group_median is for a relative label only, D-060: the output must carry
  the level the label has); so C differs from the control in the label's unit AND its level (two linked changes, one
  idea: the scaled absolute label). The rank-IC loss and the input side are the control's.
- **Control (base):** the XSCENTER relative model of `bc-wf-src-001` as it is (15 tokens, d_model 32, torch
  attention). The control is run here, on the same artifact, because no earlier number used these data (all coins,
  2-bar label); older results are NOT comparable.

Each arm differs from the control in one thing (A: the attention; B: the token grid and width; C: the label's unit).

## Setup (identical for the three arms)
- Artifact `/content/art1_h2` = `docs/audit/2026-12-18-longhorizon/make_horizon.py /content/art1 /content/art1_h2 2`
  (2-bar label, labels re-encoded so `check_decode` passes, purge by the 2-bar label end). The source artifact holds
  every coin; `split.top_coins` is `null`, so every coin trains (the earlier jobs kept the 100 with the most train rows).
- `split.cross_section true`, `target_mode relative`, `train_stride 8` (kept from `bc-wf-src-001`: the stride thins
  the TRAIN timestamps, it does not drop coins), `heads.mean_center group_median`, `cross_section_loss rank_ic`,
  lr 3e-4, batch 512, 40 epochs, patience 5, selection `val_rank_ic_reg`.
- Walk-forward: expanding, 7 folds (train span 1095D, test 180D, embargo 2D), **one seed (0) per fold** (owner's choice).
  Same seed => same init stream and batch order across arms (a paired comparison per fold).
- Runner `docs/audit/2026-12-17-flip/flip_decomp.py` arm P (`decomp.jsonl`: IC, lean, calibration slope, top-minus-
  bottom quintile gross per fold and seed).

## Measures (TEST of each fold)
IC = mean over test times of the Spearman correlation of `mu` with the 2-bar relative return; lean = share of
`mu > 0` minus the label's share up; `ls_gross` = the mean top-minus-bottom `mu` quintile 2-bar return (bp, gross).
Cost of a long-short hold = 4 sides x 8 bp = 32 bp.

## Accept rules (fixed now)
1. **A, B or C is a CANDIDATE** if the paired IC difference (arm - control) has a mean over the 7 folds >= +0.004 AND
   the arm's IC is above the control's on >= 5 of 7 folds. Otherwise: no gain.
2. **Money bar** (each arm and the control): seed-mean `ls_gross` > 32 bp on >= 5 of 7 folds and a mean above 32 bp.
3. **Sanity:** |lean| <= 0.05 on every fold for the control, A and B (XSCENTER makes it 0 by construction; a failure is a bug); C's lean is printed, not judged.
4. One seed per fold is a LOOK (rules C4 / C5). A candidate under rule 1 goes to a 3-seed confirmation on the same
   folds, never straight to adoption. The scale of the noise: the paired fold-seed difference of two relative models
   had sd 0.0059 (`balance-collapse-004.md`), so the standard error of a 7-fold mean is about 0.0022 and the +0.004
   bar is about 1.8 standard errors: a miss by less than that is "not shown", not "refuted".

## Failure reading (before any next arm; `docs/PHILOSOPHY.md` section 3)
For an arm that fails rule 1: what it learned (IC per fold against the control), where it fails (which folds and
which coins), the samples (extremes of the `mu` ranking), the bias (lean), one named cause, next hypotheses.

## Arm C reading note
C's label has another unit and a level, so its IC is read on its own label AND on the control's label (the 2-bar
relative return, the same rows) when the reader joins the artifact's realised return: only the second compares with
the control. Its lean is read against the scaled label's own up-share (the market's drift), not against 0. The
quintile gross is always the realised 2-bar return. The calibration slope is not comparable across units.

## Battery and panel report
The relative arms (control, A, B) skip the battery and `panel_report.md` BY DESIGN: a relative label has no market level, so
its decoded price is not a forecast (`workflow/battery_run.py`). Their analysis is `decomp.jsonl` (IC, lean, calibration,
quintile gross) and `docs/audit/2026-12-17-balance-collapse/read_wf.py` (long-short net after 4 x cost). Arm C is signed,
so its job runs `battery` and `day_metrics`: per-fold battery files and panel frames, pooled afterwards with
`panel_report.panel_from_folders` (CPU, no training).

## Not controlled / risks
- B has 10x the parameters of the control (about 329 k against 34 k); a gain or a loss mixes width and token grid.
  If B wins, the next arm splits them (d_model 128 with patch 4 / 2; patch 1 / 1 with d_model 32).
- Attention cost: `relative_gqa` has no fused eval path (slower); B has 32 tokens against 15.
- The four jobs run in parallel on one GPU runtime (independent arms). Never the same job on two runtimes.
- Secrets: the Colab bridge token and tunnel URL are never written to a file (`docs/COLAB_OPS.md`).

## Amendment 1 (2026-12-20, before any result of the new runs): the data of "every coin"
Measured on Colab: `/content/art1` holds **23 coins** (304,476 rows), not the 535 the first draft assumed; the first runs
(`rw-001-*`, 23 coins) answer the owner's question only for 23 coins and are kept as a side result (Drive folder
`rw-001-23coins-invalid`, the name says what it is not). The owner meant more than 500 coins. The new jobs
`docs/jobs/rw535-{base,relpos,wide,scaled}-001.json` run the SAME four arms on `preprocessing_output_1_plus_ind` (535
coins, 2,520,913 windows, horizon 2 already, 4h, 7 channels), copied to `/content/art535`, `split.top_coins null`,
`colab_run535.sh`. Its feature set differs from `art1`'s 18 columns, so the two families are never compared with each
other; each arm is read against the control of ITS family. Rules, measures and the reader are unchanged
(`fold_reports.py`, folds 0-6, one seed per fold). The 23-coin runs resume from Drive (finished fold-seeds are kept).
