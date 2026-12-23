# Battery and check reports of the lab's DeepSeek-style runs (owner task 2026-12-12)

The owner asked for battery reports of the latest DeepSeek runs in `lab_runs` and a check report for the good ones, and
for the code to be updated to fit the model's outputs. This folder holds the reports; the code is
`eval/token_lm_adapter.py`, `eval/token_lm_check.py`, `workflow/lab_battery.py` (tests: `tests/eval/test_token_lm_adapter.py`).
Exploratory (rule C5): nothing here is a confirmation, nothing was trained, no holdout (fold 7) was touched.

## What was read
- 13 run folders in `MyDrive/crypto/nig_timenet_runs/lab_runs` (7 folds each, seed 0): the DeepSeek-V3 token LM `toklm_v3*`
  (8 runs: base, no MTP, scaling width, per-coin / trailing normalisation, width 16, depth 12, width 64 x depth 12),
  PANEL-Z / PANEL-ALL (`tokpanel_*`), TOKH5 (`tokh5_*`), and the two RL policies (`tokrl_*`, GRPO and exact).
  Code and pre-registration of these runs: branch `claude/multi-expert-model-improvement-h9lfiy`, `lab/`.
- Each fold holds `preds.parquet` (`mu, sd, mu2, lp, time, coin`; the RL runs `p_short, p_flat, p_long`), `report.json`,
  `model.pt`. **preds.parquet has no label.** The realised return is rebuilt from the 23 coins' 1 h candles
  (`feature_store/raw_1h/Large_Caps`) cut to 4 h bars exactly as `lab/data.py` cuts them.
- Known-answer check: from these candles, `toklm_v3_seed0` fold 0 gives IC1 +0.0037174, IC5 +0.0174965, book5 SR/day
  +0.0581036, identical to its `report.json` (+0.0037174, +0.0174965, +0.0581036). So the label rebuild is right.

## How the outputs map to the battery table
| lab output | battery column | note |
|---|---|---|
| `mu`, `sd` (return runs) | `mu`, `sigma` | expected return and spread of the NEXT 4 h bar (the 1000-token distribution) |
| `mu`, `sd` (z / z5 runs) | `mu`, `sigma` x trailing cross-sectional dispersion | the token is a move against the other coins in dispersion units; causal scale (tested); `y_ret` centred by timestamp |
| `p_long`, `p_short` (RL runs) | `mu` = (p_long - p_short) x trailing 42-bar vol | a score, not a forecast; `p_dir` = p_long / (p_long + p_short) |
| (none saved) | `p_dir` = Phi(mu / sigma) | flagged in the report header |
| `lp` | check report only | cross entropy against uniform ln 1000 = 6.9078 |

VAL = folds 0-2, TEST = folds 3-6 pooled (180-day windows, disjoint). No model is refitted, so the VAL thresholds are applied
to other folds' models: this is a pooled read, not a per-fold walk-forward.

## Files
The raw report folders (`reports/`, `maker/`, `hold5/`: 585 files, 36 MB) left the tree on 2026-12-23: `docs/RESTORE.md`. The lines below say what they hold.
- `SUMMARY_hold1_taker.md`: the main table (hold 1 bar, cost 0.08 % per side, the battery's default).
- `SUMMARY_hold1_maker.md`: the same at the lab's own maker cost 0.04 % per side.
- `SUMMARY_hold5_taker.md`: the lab's 5-bar hold read from the 1-bar score (mu x 5, sd x sqrt 5: an iid reading, not a forecast).
- `reports/<run>/` (hold 1, taker, all 13 runs): the raw files a finished run folder holds, as the pipeline writes them:
  `battery_report.txt` (all 24 sections), `battery_profit.json`, `legacy_report.md` / `.json` / `legacy_samples.csv` and
  `figures/` (equity, drawdown, calibration, lag, best / worst coins), `latest_report.md`, `latest_selection.csv`,
  `latest_table.csv` and the latest-sample charts, plus `check_report.txt`. The two battery tables
  (`battery_table_val.parquet`, `battery_table_test.parquet`, 9 MB a run) are NOT committed; rebuild them with `--tables`.
- `run_on_colab.sh`: writes the same raw files into each `lab_runs/<run>/` folder on Drive (run it on Colab).
- `maker/<run>/battery_report.txt`, `hold5/<run>/battery_report.txt`: the six runs with the steadiest IC.

Rerun: `python -m nig_timenet_torch.workflow.lab_battery --runs <lab_runs> --raw <raw_1h/Large_Caps> --out <dir> --check
[--hold 5] [--cost 0.0004]` (no torch, no model; about 15 s a run).

## Reading (what the numbers say, and what they do not)
1. **No run passes the VAL-chosen verdict** (`SCORECARD VERDICT`: pass = False) at any of the three settings. The headline
   `VERDICT: tradeable` of the return runs (best Sharpe +0.41 for `toklm_v3_w16`) is chosen on TEST from a grid (best-of-N, optimistic)
   and contradicts the scorecard: for `toklm_v3_w16` every one of the 24 rows has a negative mean day.
2. **The long book is mostly market timing.** In the 8 return runs the long book (VAL q90 of mu, 23 slots, fee on turnover) earns
   between -39 % and +10 % a year at taker, and the "basket x the book's breadth" control (timing only, no coin choice) earns as much
   or more in 7 of the 8 (all but `toklm_v3_scale`; e.g. `toklm_v3_w16`: +4.3 % vs +11.8 %). It beats buy-and-hold, always-long and the random-coin placebo,
   not its own timing control. The z / z5 / policy runs have no long-only account (their label is a move against the others).
3. **Informative but small, and not above a rule with no model.** Pooled rank IC (day-block CI): `tokrl_grpo` +0.039, `tokpanel_z` +0.030,
   `tokrl_exact` +0.025, `toklm_v3_w16` +0.020, `scale` +0.020, `w16_L12` +0.020; base `toklm_v3` +0.000 (CI contains 0). The shuffled-mu
   control is within +-0.005 in every run (no leakage signature). **But `-last_return` (a one-bar reversal, no model) scores +0.034 on the same rows**:
   only `tokrl_grpo` is above it, by +0.005, untested. So the IC of the DeepSeek runs is of the size of what the last bar's reversal
   already gives; whether they learned more than that is not shown here (a partial IC net of the reversal would show it).
4. **Calibration.** The return runs' ECE of p_dir is small (< 0.006 pooled) only because p_dir hugs 0.5 (it carries no information:
   direction accuracy 0.50). Their stated sd is too wide: the 68 % band covers 79-87 % (86 % for the base; 79 % for the trailing norm is the closest).
   `tokpanel_z` / `tokpanel_all` are the only runs whose 68 % band is right (68 %); the RL policies are the worst calibrated
   (ECE 0.045 / 0.078, band 88 %). Cross entropy is below uniform in all runs that saved `lp` (6.75 against 6.908 for the width-16 and scaling runs).
5. **Per fold the IC is not stable in the return runs** (for `toklm_v3_w16`, `scale`, `w16_L12`: 3-4 of 7 fold CIs above 0; folds 3-5 near 0 or
   negative, fold 4 negative for all three; the base has 0 of 7), steady in the panel / RL runs (7 / 7 folds CI above 0 for `tokpanel_z`, both RL runs).
6. Cost matters little to the verdict: at the lab's maker cost 0.04 % the verdicts stay `fail`; the long-book CAGR rises by 4-10 points
   (`toklm_v3_w16_L12` +14.6 % vs timing +15.3 %). Holding 5 bars from a 1-bar score lowers the best-of-N Sharpe of 5 of the 8 return runs and
   raises it for `scale`, `w64_L12` and `scale_trail`.

Not shown: why the panel / RL runs rank better but trade worse (their IC is on a centred move, the battery's rules take a net position);
which fold-4 bars hurt; a paired test of IC against the reversal control; a second seed (C4: every row here is one seed, "a look").

## What was NOT verified
- p_dir is a Gaussian transform, not the model's own probability of a rise (the lab did not save the token distribution).
- The z-run scale (dispersion of the 23 coins at t) is not the dispersion of the 120 training coins at t+1 that the lab used.
- hold 5 is an iid scaling of a 1-bar score. The numbers beside the lab's own `book5` (top-1 / bottom-1, centred, h = 5) are NOT the same book.
- The battery was run on a CPU container without torch (`eval.battery` has no torch import); the repo's full test suite was not run here.
