# Plan — Data pipeline v2: a bar store, a sample index and batches made on the device (owner task 2026-12-05)

Status: plan (no code yet). Branch `claude/data-processing-upgrade-plan-21ybf7`. Step id `DP0`.
Owner decisions needed before stage P2: section "Open owner decisions" at the end.

## 1. What the owner asked (2026-12-05, paraphrased from Arabic)

1. Port from the TF project (`crypto-signal-prediction`, `data/`): memory management, per-coin progress printing
   (which coins are done), the normalisation methods and the supported feature kinds.
2. Change the data layout: keep each coin's base data ONCE (no duplication; reports need it later), keep the last
   normalised candle so data can be tested before and after normalisation, find a smaller layout: instead of building
   every window and batch up front, build only what batches need and let it be updated later; keep the raw data as it
   is, so a new feature is added without recomputing the old ones; prepare batches at training time (less RAM),
   ideally on the GPU (the operations are simple and the same for every row).
3. Make the pipeline a semi-separate section that talks to the rest through ONE channel. Long term the project is
   five semi-separate sections: pipeline, model, trainer, evaluation and the assembler that runs them as one; each
   section has a flexible structure where an addition is a few lines pointing at it.
4. The trainer and the model will grow (e.g. several models trained at once on different data, their weights merged):
   the pipeline must not be the bottleneck.
5. No backward compatibility and no converter from the old format, provided the old project's ideas (memory
   management, flexible settings, free choice of options) are carried over.

## 2. What the read of the code showed (facts, with places)

| # | Finding | Where |
|---|---|---|
| F1 | The current training artifact stores every window in full. The full 4h artifact (`c572b1b36960`): 2,520,913 rows, 535 coins, `X_4h` (N, 32, 3) float32, stride 1 => every bar is stored 32 times: ~0.97 GB of X for ~31 MB of distinct per-bar values. | `docs/handoff/2026-11-16-panel-session.md:69` |
| F2 | Adding a feature rewrites the whole artifact: five derived-artifact tools (`btc_relative`, `market_residual`, `indicator_channels`, `lower_timeframe`, `market_channel`) each write a new full copy; `preprocessing_output_1_plus_ind` is 2.4 GB for a few extra channels. | `data/derive.py`, `docs/handoff/2026-11-20-br1-m3-running.md:35` |
| F3 | The native build keeps EVERY coin's arrays in RAM until all coins are done, and only then spills them (`_run_coins` returns the full list, `_spill` runs after), so `runtime.spill_dir` does not lower the peak. `_merge` then allocates the full arrays with `np.empty` in RAM (no memmap). Workers = `min(4, cpu)`, no RAM cap. | `src/nig_timenet_torch/data/build.py:184-246` |
| F4 | The TF build streams: each worker spills its coin before the result reaches the queue (one coin per worker in RAM), merges into `open_memmap` in 32 MB chunks deleting each part (disk peak 1x), calls `gc` + `malloc_trim` after every coin, caps workers by system RAM (1 GB per thread), keeps arrays < 64 MB in RAM and larger as memmap, counts NaN / Inf in chunks, estimates the X size before building (`x_memory_gb`, `estimate_hourly_feasibility`), resumes per coin from fingerprinted checkpoints, and stores X as float16 on request. | TF `data/disk_backed.py`, `data/parallel.py:40-58`, `data/checkpoints.py`, `data/presets.py:89-186`, `data/defaults.py:50-72` |
| F5 | TF prints per coin `[i/total] ok NAME: n candles -> n windows` or the skip reason, then a summary (valid / requested, skip reasons, a ready-to-paste exclude list for coins that failed to load) and the merged shapes. The native build prints only a summary when `verbose`. | TF `data/pipeline.py:50-181`; `data/build.py` |
| F6 | Normalisation: the 14 feature kinds (176 prefixes) are already ported (`data/scaling.py` KIND_PREFIXES). Price modes: TF has `window_scale`, `pct_change`, `logret_std`, `logret_sigma` behind ONE `Normalizer` registry (fit on train -> state, transform, inverse); the native pipeline has only `window_scale` and `pct_change`, and the train-fitted `logret_std` lives in the MODEL as `InputScaler` buffers. Scaler types: robust (median / IQR with an absolute and a relative floor) and minmax in both. | TF `data/normalize.py:1-300`, `data/normalizers.py`; `data/settings.py:30-31`, `data/scaling.py`, `model/scalers.py` |
| F7 | The trainer receives the whole split as ONE CPU tensor and copies each batch to the device every step (`x[ix].to(dev)`); `flat_inputs` materialises `x` for all rows of a split. 30 places in 11 modules read `run.x` directly. | `trainer/trainer.py:370-410`, `workflow/flat_run.py:89-108` |
| F8 | A composition seam already exists: `experiment/contracts.py` (`DataProvider`, `DatasetBundle`, `SplitData`) — but `SplitData.x` is a materialised tensor, so the seam fixes the layout that this plan replaces. | `src/nig_timenet_torch/experiment/` |
| F9 | Layer rules are already enforced by ratchets (G7: core imports nothing, model / trainer never import workflow; G8: one file + one registration line). | `docs/RULES.md` G7, G8; `tests/test_rules_growth.py` |

## 3. The owner's ideas, assessed and ranked

Scores: value (what it buys), cost (work), risk. Verdict: do / do in a changed form / later / no.

| Rank | Idea | Verdict | Why (evidence) |
|---|---|---|---|
| 1 | Keep each coin's base data once; build only the details batches need (a sample index), make batches on demand | **do — the core of v2** | F1: the window layout costs 32x the distinct data at stride 1 (0.97 GB vs ~31 MB for the 4h artifact; ~8x at stride 4, 4x at stride 8). The index of samples is a few int arrays; window length, stride, horizon, filters and the split become index parameters, not a rebuild. |
| 2 | Keep the raw data as it is; add a feature without recomputing the old ones | **do** | F2: today one new channel = one new full artifact (2.4 GB). In v2 a feature is ONE column file in the store with its own fingerprint; adding it computes only that column. |
| 3 | Prepare batches at training time, on the GPU | **do, with a CPU fallback behind the same interface** | The store fits on the device: 4h full universe x 20 channels ~0.2 GB float32 (T4 15 GB, L4 22 GB); 1h ~0.85 GB (float16 ~0.4 GB). A batch is one gather `store[anchor - W + 1 + arange(W)]` plus element-wise normalisation: no host->device copy per step (F7), no worker processes. Only work that is per window and simple moves to the device (gather, per-window / train-fitted normalisation, label scaling, id channels). Indicators with warm-up and cross-sectional columns stay CPU, computed once into the store. |
| 4 | Port the memory management | **do, corrected** | F3 is a real bug: spilling after all coins are in RAM saves nothing. Port F4 as the build's runtime layer (streaming write per coin, RAM-capped workers, `malloc_trim`, RSS in the log, size estimate before the build, per-coin resume). With the store 4-32x smaller, most of it guards the BUILD peak, not the training. |
| 5 | Port the normalisation methods and kinds | **do** | F6: the kinds are ported; `logret_std` / `logret_sigma` and the single `Normalizer` registry are missing on the data side, and the train-fitted state sits in the model. v2 has ONE `NORMALIZERS` registry (rule B4) written once in torch (runs on CPU and GPU); the TF numpy code becomes the test oracle. |
| 6 | Per-coin progress printing | **do (cheap)** | F5. One `BuildReporter` interface (start, coin done / skipped with reason, merge, summary); the default prints the TF lines; a JSON build log is written next to the store. |
| 7 | One channel between the pipeline and the rest | **do** | It is what lets the store layout change without touching the trainer again. Section 5 defines it. It replaces `SplitData.x` in the existing seam (F8) instead of adding a second seam (rule G5). |
| 8 | Keep the last normalised candle | **do in a changed form** | Storing a normalised copy per window would reintroduce the duplication of idea 1, and with the raw store kept the "before" is always there and the "after" is a deterministic function of it. Kept instead: (a) a probe file — a fixed sample of ~2,000 anchors over coins and time with raw window, normalised window and normaliser state hash, written at build / fit time and checked by a test (CPU vs GPU, before vs after); (b) the latest normalised candle per coin (one row per coin: live and reports); (c) `explain(anchor)` returning raw window, normalised window and state for any row. |
| 9 | Five semi-separate sections + assembler | **do, gradually, without renaming packages** | Most of it exists (data / data_io, model, trainer, eval, workflow / experiment; F8, F9). Missing: one public door per section and contracts that live in `core` so sections never import each other. Renaming packages would touch ~1,460 tests for no behaviour gain. Track A below, after the channel exists. |
| 10 | Several models trained at once on different data, weights merged | **design for it now, build later (trainer)** | The pipeline side is cheap if planned: the store is read-only and shared (no Kx memory), the index is sharded (`by coin / time / random`), and `batch_many([ix_1..ix_K])` returns a stacked (K, B, W, C) batch for `torch.func` ensembles. Weight merging is the trainer's. |
| 11 | No backward compatibility, no converter | **agree, with one parity proof** | No converter for TF pickles or window artifacts: the store is built from raw candles. But every past result was read on the window artifact, so ONE test proves that v2 configured like the current artifact gives the same X / y for sampled rows (rule B2: a refactor proves equal outputs). After the switch the old path is deleted (owner decision, rule B1 decision file). |

Added ideas (not asked, same direction):

| Idea | Verdict | Why |
|---|---|---|
| Labels from the store at run time (future close / high max / low min over the horizon by a gather) | do (P4) | the horizon becomes a run setting; `last_candles` no longer needs its own copy: last_high / low / close and the timestamp are store rows |
| Split, purge, embargo, holdout seal and walk-forward folds as index operations | do (P4) | a fold is a new index, never a new tensor; rules D1 / D2 move into ONE index builder with the existing tests |
| Live prediction through the same channel (append new bars to the store, ask the newest anchors) | do (P8) | removes the second build path `build_live` |
| Multi-timeframe as separate store tables plus an alignment index (last CLOSED higher-frame bar per base anchor) | do (P4) | the "closed" mode becomes an index, the gather stays the same |
| GPU augmentation (window crop, noise) | later | cheap once batches are made on the device; needs its own experiment card |
| Prices in float64 in the raw table, model channels in float32 / float16 | do (P2) | float32 prices lose ~1e-7 relative, visible in small log moves; the raw table is small |

## 4. Target layout

```
<store>/                                   one folder per universe + base frame
  manifest.json                            coins, frames, columns, fingerprints, time seal, sealed coins dropped
  coins.json                               [{name, start, end, first_ts, last_ts}]  row ranges, contiguous per coin
  raw/  ts.npy open.npy high.npy low.npy close.npy volume.npy quote_volume.npy   float64 / int64, as fetched
  cols/ <column>.npy                       one file per derived column (log moves, indicators, cross-asset, ...)
  cols/<column>.json                       producer name, params, input columns + their fingerprints, dtype
  probe/                                   the normalisation probe (idea 8)
  build_log.json                           the reporter's record: per coin status, rows, seconds, RSS
```

- A column is stale when the fingerprint of any input changed; `add_columns(store, names)` computes only missing or
  stale columns (per coin, streaming, then cross-asset in one panel pass).
- The sample index is NOT stored by default: it is rebuilt in seconds from `coins.json` + settings (window, stride,
  grid, horizon, filters, seal, split). It can be cached as `index/<fingerprint>.npz`.

Memory, full 4h universe (2.52 M anchors, 535 coins): raw table 7 x 8 B x ~2.54 M ~ 0.14 GB on disk; model channels
3-20 x 4 B ~ 30-210 MB on the device; index ~10-20 MB. Today: 0.97 GB X + 0.14 GB `last_candles` + labels, and each
extra channel set rewrites everything.

## 5. The channel (the only thing the other sections see)

Contracts live in `core/data_channel.py` (tier 0: types and a Protocol, no implementation), so model, trainer, eval
and workflow depend on the contract, never on the pipeline package.

```python
class ChannelSpec:          # what a model needs to be built; frozen, hashed into the run identity
    channels: tuple[str, ...]; timeframes: tuple[str, ...]; window: dict[str, int]
    targets: tuple[str, ...]; label_keys: tuple[str, ...]; extra: tuple[str, ...]   # coin id, time id
    normalizer: str; normalizer_state_hash: str; store_fingerprint: str

class SampleIndex:          # int arrays only
    anchors: np.ndarray; coin: np.ndarray; time: np.ndarray
    def role(self, name) -> "SampleIndex"           # train / val / test / fold k (purged, sealed)
    def shard(self, k, n, by="coin" | "time" | "random") -> "SampleIndex"

class DataChannel(Protocol):
    spec: ChannelSpec
    def index(self) -> SampleIndex
    def fit(self, train: SampleIndex) -> dict        # normaliser state, stored with the model (rule B4)
    def batch(self, ix, device) -> Batch             # Batch(x, y, meta)  meta: coin, time, last prices
    def batch_many(self, ixs, device) -> Batch       # stacked (K, B, ...) for several models at once
    def meta(self, ix) -> dict                       # raw prices, timestamps: evaluation and reports
    def explain(self, anchor) -> dict                # raw vs normalised window + state (idea 8)
```

- Implementations: `StoreChannel` (v2: gather on the device or on pinned CPU memory) and, only during the migration,
  `TensorChannel` (wraps today's materialised x / y so the 30 `run.x` readers keep working until moved).
- The trainer receives a channel and a sampler (row order, `batch_by`, time blocks: these already exist and keep their
  logic, only their input becomes a `SampleIndex`).

## 6. Stages (one PR each, its tests green before the next; rule A1)

| Stage | What | Done when |
|---|---|---|
| DP0 | This plan | merged; owner answers the open decisions |
| P1 | `core/data_channel.py`: the contracts; a conformance check every channel must pass; `TensorChannel` over today's tensors | conformance test passes for `TensorChannel`; no behaviour change |
| P2 | Store format + build runtime: raw table from the existing sources (files / vision / synthetic), streaming per-coin write (one coin per worker in RAM), RAM-capped workers, `malloc_trim`, RSS in the log, size estimate before the build, per-coin resume by fingerprint, `BuildReporter` with the TF lines | build of the synthetic universe; a test shows peak RSS does not grow with the number of coins; resume test; reporter output test |
| P3 | Column producers registry (one file + one line each, rule G8): log moves, pandas_ta indicators, custom families, cross-asset (panel pass), the five derived tools re-expressed as producers; `add_columns` with staleness | adding a column leaves the other files byte-identical; staleness test; each producer's values equal the current code's on the fixture |
| P4 | Index builder: window / stride / grid / horizon / filters / multi-frame alignment / seal / split / purge / embargo / folds; labels gathered from the store | rules D1 / D2 tests ported and passing on the index; label equality vs `data/windows.py` on the fixture |
| P5 | `NORMALIZERS` in torch: kinds table, `window_scale` (robust / minmax with both floors), `pct_change`, `logret_std`, `logret_sigma`; fit on train only -> state; inverse for targets; TF numpy code as the oracle | parity with the TF functions on the fixture (float32 tolerance stated); CPU == GPU on the probe |
| P6 | `StoreChannel`: `batch`, `batch_many`, `meta`, `explain`, the probe file, latest normalised candle per coin; device or pinned-CPU placement | conformance test; probe test; timing on CPU in the fast suite budget (rule E3) |
| P7 | Parity + GPU timing: v2 configured like the full 4h artifact reproduces its X / y on sampled rows; Colab smoke then timing job (rule E5): step time, peak RAM / VRAM, old vs new | parity test green; timing job result note |
| P8 | Assembler: `experiment` data provider `store`; trainer `_train_epoch` / `evaluate` read batches from the channel; the 30 `run.x` readers moved; live through the channel | same batches given the same indices => same losses on one seed (bit-equal on CPU); full fast suite green |
| P9 | Switch the default and delete the window-artifact path and the five derived tools (owner decision file, rule B1) | decision D-nnn merged; `data_io` artifact loader kept only if the owner wants old runs re-evaluated |

Track A (after P8, small PRs): one public door per section (`api.py`), contracts in `core`, a ratchet that a section
imports only `core` and its own package (the assembler imports all), a "how to add X" recipe per section.

## 7. Risks and how each is checked

| Risk | Check |
|---|---|
| GPU `window_scale` differs from numpy percentiles (interpolation) | define the oracle (numpy `percentile`, linear), torch `quantile` same method; tolerance in the parity test |
| Leakage moves with the split into the index builder | D1 / D2 tests ported first (P4), the leakage canary of `data_io/environments.py` run on the new index |
| Several processes on one GPU each load the store | store size logged; ~0.2 GB per process at 4h is acceptable; shared memory only if measured as a problem |
| Resume / determinism | the sampler order is a function of (seed, epoch) as today (`core/seeds.py`); resume test in P8 |
| Hidden readers of materialised x | `TensorChannel` during the migration; the 30 readers listed and moved in P8; a ratchet on `run.x` reads |
| A feature that is not per bar (window-relative) | it is a normaliser kind (computed at batch time), not a stored column; the producer registry refuses it |

## 8. Open owner decisions

- **O-8** First target frame for v2: 4h (the current full artifact, parity possible) or 1h.
- **O-9** Raw candle source of the store: the TF Drive history files, or the Binance archive (reproducible download).
- **O-10** After P9: delete the window-artifact loader, or keep it read-only to re-evaluate old runs.
- **O-11** Track A: keep the package names and add doors (recommended), or rename into five top-level packages.
