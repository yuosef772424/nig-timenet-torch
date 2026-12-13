# Handoff — data pipeline v2 (DP0), owner task 2026-12-05

Status: open (P1-P6 and P8a/P8b built, tested, pushed; no PR yet)
Start a new session from THIS file, with little context: read it, then only the sections it points to.
Branch: `claude/data-processing-upgrade-plan-21ybf7` (all work pushed; worktrees and agent branches removed).
Owner rules of this task: reply in Arabic; test on the fixture and two real coins ("if it works that is enough", no
full download); agents (Sonnet) get a CHAIN of tasks in one conversation (send the next task to the same agent; no
tiny one-off agents), at most two at once, each in its own git worktree, no push; the lead merges, verifies on the
two real coins and pushes. No backward compatibility, no converter.

## Read first (in this order, only as needed)
1. `docs/plans/2026-12-05-data-pipeline-v2.md` sections 7 (stages) and 9 (owner decisions).
2. `docs/plans/2026-12-05-p2-store-spec.md` (store layout; "Verified on real data").
3. `docs/plans/2026-12-05-p3-p6-spec.md` (contracts: COLUMNS, Bars, FrameView, index, targets, NORMALIZERS, channel).
4. `docs/decisions/D-059-dp0-defaults.md` (every new default and each stage's verification numbers).
Code map: `docs/MAP.md`, package `src/nig_timenet_torch/data/store/`.

## What exists (stage -> code -> verified)
- Download: `data/fetch.py` (archive listing, per-coin report, resume), `nig-data coins --from-archive` (935 USDT
  perps, dated contracts out; sealed coins dropped by `fetch`). The full download was NOT run (owner: two coins only).
- P1 contracts: `core/data_channel.py` (DataChannel: spec, index, fit, batch; SampleIndex shards), `core/components.py`
  (self-registering components, catalog.py per folder, rule G9), `tools/new_component.py`.
- P2 raw store: `data/store/` build.py, reader.py, frames.py (`full_buckets`, `resample`), frame_view.py, sources/
  (`csv_files`, `synthetic`), qc/ (`stale` = dead tails of delisted coins, ported from TF stale_bars, 168 h; `bad_ohlc`,
  `bad_volume`, `off_grid`, `after_gap`). CLI `nig-data store`, `store-info [--frame F]`.
- P3 columns: `data/store/column_engine.py` (fingerprinted cache `cols/<frame>/<name>/<fp16>/`, per-coin and panel
  scope), `columns/` (log_moves, log_volume, indicator, 23 custom families, 8 panel columns, 4 targets),
  `column_kernels.py` (native numpy), `column_math.py` (wrappers of the old family code). CLI `store-columns`.
  `python -m tools.time_columns --store DIR --frame F` times every column.
- P4 index/targets: `data/store/index.py` (IndexSettings, build_index: roles by date, stride/offset per role, epoch
  grid, embargo, time seal, qc skip, gap_free), `sample_set.py` (build_samples: filters, warm-up, NaN target / NaN
  input-window drop), `target_report.py`. CLI `store-index`.
- P5 normalisers (torch): `data/store/normalizers/` (window_scale, pct_change, logret_std, none; per-kind rules;
  kinds incl. `unit`), `normalize.py`.
- P6 channel: `data/store/channel.py` (ChannelSettings, StoreChannel, save_batches / SavedChannel, explain).
  CLI `store-batches`.
- P8a/P8b trainer and run: `trainer/channel_batches.py` (ChannelX: lazy x; channel_rows; fit_inputs),
  `workflow/channel_fit.py`, `workflow/channel_run.py` (prepare_from_channel, store_label_map, evaluate_stage);
  `Run.inputs_of` / `times_of`. Tensor path vs channel path: bit-equal history and weights on one seed (CPU).

Real-data check (two coins, both done and recorded in D-059, renumbered from D-055 at the merge): BTCUSDT 242,880 and delisted LINAUSDT 199,844 15m
rows; store parity with the old loader/resampler (15m/4h/1D); LINA's 59,291 dead-tail bars marked; 4h window 32
stats 64 horizon 2: train 4,736 / val 504 / test 1,062 (LINA absent from test); batches in 2 s, no NaN; all columns
~1.6 s per 100k rows. To redo it: download the two coins with `fetch_all` after pointing `fetch.VISION_MONTHLY` /
`VISION_DAILY` at `fetch.VISION_LIST` + `/data/futures/um/{monthly,daily}/klines` (data.binance.vision is blocked
from the cloud sandbox, its S3 endpoint is not), then `nig-data store`, `store-index`, `store-batches` (example
JSONs: index = {"index": {...}, "inputs": [...], "targets": [...]}; channel = the same plus "normalizer").

## Open (next steps, in the order the lead would take them; none started)
1. P8c: an artifact-free evaluation layer for store runs (table meta from channel meta, anchors and close from the
   store, decode of the store labels); today health / test report / battery need an artifact, and a store run
   supports only `batch_by="rows"` (`timestamp`/`day` batching, day weights and `trace_representative` read the
   artifact).
2. Decide the store label semantics for the heads: `store_label_map` maps y_<t>_reg to the `excursions` outputs
   (log moves) and y_<t>_class to "> 0"; the artifact used target-mode codecs. Needs an owner/lead decision.
3. Volatility outputs (PARKINSON, GK, RS, YZ, AMIHUD ~0.006) are kind `ratio` (window_scale divides by 10): pick a
   better kind/rule (P5 question).
4. `orth_natr` builds time x coin float64 matrices (~1.4 GB each at 750 coins x 240k 15m rows): time-chunk it before
   a full 15m build; `breadth` / `momentum_rank` still use the old pandas builders (not timed at 750 coins).
5. P7: parity with the current 4h artifact and a Colab timing job (step time, peak RAM / VRAM) on GPU.
6. P9: default switch to the store path and deletion of the window-artifact path (decision file, rule B1);
   the wrapped old modules (custom_basic, custom_advanced, context) stay until their families are native.
7. Owner suggestions not yet decided: stop downloading a coin after two months without a real trade; float32 prices
   in the store (half the size).
Readers still on the tensor path (raise on a ChannelX): `reading.coin_info`, `gate_run.gate_stage`; untested on a
channel: doctor/trainer_checks, doctor/influence, feature_importance, gate_run, e1_arms, the backtest bridge.

## Known environment notes
- `tests/test_docs_claims.py::test_review_counter_is_derived_from_the_merge_history` fails in a shallow clone only.
- The map tool is `python -m tests.build_map`; bookkeeping: `python -m tools.close_step --step DP0`, then fill the
  decision text and `python -m tools.close_step --check`.
- Colab: the bridge tunnel is blocked by the sandbox proxy (owner declined an environment change); use owner-run cells.
