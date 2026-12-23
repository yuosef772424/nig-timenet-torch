# Plan — Data pipeline v2: a bar store, a sample index and batches made on the device (owner task 2026-12-05)

Status: plan, revised after the owner's answers (rounds 2 and 3). No code yet. Branch `claude/data-processing-upgrade-plan-21ybf7`.
Step id `DP0`.

## 1. What the owner asked (2026-12-05, paraphrased from Arabic; three messages)

Why: data preparation runs died on RAM in Colab sessions, so the flexible settings the old project had could not be
used in practice. v2 must make every one of them usable without the session dying.

1. Port from the TF project (`crypto-signal-prediction`, `data/`): memory management, per-coin progress printing,
   every normalisation method and feature kind.
2. Flexible settings: the source file to load from, the frame (any frame: the base candles go through a frame
   converter before processing), the window, the stride, the number of target candles (horizon), adding and removing
   indicators, filtering the data, every normalisation type.
3. Layout: keep each coin's base candles (open, high, low, close, volume) ONCE, raw AND normalised, no per-window copy.
4. Two preparation modes: on the fly (at training time, ideally on the GPU) and prepared in advance. Every sample of
   both carries a KEY to its last moment, so the last raw candle is the entry price: a future normalisation that the
   system cannot invert is still tested in prices, without normalisation.
5. Add a feature without recomputing the old ones.
6. A stride per split (e.g. train stride 4, test stride 2 for more test rows, or the reverse).
7. Normalisation statistics over a span other than the window (input window 32, statistics from 64 bars, more or
   less).
8. Several data shards in one session: from stride-1 data, shard A = stride 2 from bar 0, shard B = stride 2 from
   bar 1, more than two allowed (several models trained at once on different data; weights merged later).
9. A choice of how the target is computed, e.g. compare the predicted up move (high) with the predicted down move
   (low) to pick a direction: a strong rise that closes negative with a short lower tail can still be a buy, because
   the trade does not have to wait for the close; what matters is which side moves harder.
10. Five semi-separate sections (pipeline, model, trainer, evaluation, assembler), one channel between them. Each
    addition registers itself in ITS OWN file: its settings and its registration for the project live there, so a
    change means reading and editing one file, and a component no longer needed is dropped by commenting out its one
    import line.
11. No backward compatibility, no converter from the old format.

## 2. What the read of the code showed (facts, with places)

| # | Finding | Where |
|---|---|---|
| F1 | The training artifact stores every window in full. Full 4h artifact `c572b1b36960`: 2,520,913 rows, 535 coins, `X_4h` (N, 32, 3) float32, stride 1 => each bar stored 32 times: ~0.97 GB of X for ~31 MB of distinct per-bar values. | `818363f:docs/handoff/2026-11-16-panel-session.md:69` |
| F2 | Adding a feature rewrites the whole artifact: five derived-artifact tools (`btc_relative`, `market_residual`, `indicator_channels`, `lower_timeframe`, `market_channel`) each write a full copy; `preprocessing_output_1_plus_ind` is 2.4 GB. | `data/derive.py`, `818363f:docs/handoff/2026-11-20-br1-m3-running.md:35` |
| F3 | The native build keeps EVERY coin in RAM until all coins are done and spills only then, so `runtime.spill_dir` does not lower the peak; `_merge` allocates the full arrays with `np.empty` in RAM. Workers `min(4, cpu)`, no RAM cap. | `src/nig_timenet_torch/data/build.py:184-246` |
| F4 | The TF build streams: each worker spills its coin before the result reaches the queue, merges into `open_memmap` in 32 MB chunks deleting each part, `gc` + `malloc_trim` after every coin, workers capped by RAM, arrays < 64 MB in RAM and larger as memmap, NaN / Inf counted in chunks, the X size estimated before the build, per-coin resume from fingerprinted checkpoints, float16 X on request. | TF `data/disk_backed.py`, `data/parallel.py:40-58`, `data/checkpoints.py`, `data/presets.py:89-186`, `data/defaults.py:50-72` |
| F5 | TF prints `[i/total] ok NAME: n candles -> n windows` or the skip reason per coin, then a summary with skip reasons and a ready-to-paste exclude list; the native build prints a summary only. | TF `data/pipeline.py:50-181` |
| F6 | Normalisation: the 14 kinds (176 prefixes) are ported (`data/scaling.py`). TF price modes `window_scale`, `pct_change`, `logret_std`, `logret_sigma` sit behind ONE `Normalizer` registry; the native pipeline has only the first two, and the train-fitted `logret_std` lives in the model (`model/scalers.py` `InputScaler`). Scalers: robust (median / IQR, absolute and relative floor) and minmax. The statistics always come from the window itself. | TF `data/normalize.py`, `data/normalizers.py`; `data/settings.py:30-31` |
| F7 | The trainer gets a whole split as one CPU tensor and copies each batch to the device every step; `flat_inputs` materialises x for all rows; 30 places in 11 modules read `run.x`. | `trainer/trainer.py:370-410`, `workflow/flat_run.py:89-108` |
| F8 | A composition seam exists (`experiment/contracts.py`: `DataProvider`, `DatasetBundle`, `SplitData`) but `SplitData.x` is a materialised tensor. | `src/nig_timenet_torch/experiment/` |
| F9 | Registration and layering already have rules and ratchets: `core/registry.py` (unknown name raises with did-you-mean), G7 layers, G8 "one file + one registration line", B5 strict settings, G4 no dead setting. | `docs/RULES.md` |
| F10 | The settings tree is central: every option is a field of a dataclass in `data/settings.py`, so a new indicator family or normaliser means editing that file AND the implementing file AND often a tuple of allowed names. | `data/settings.py:28-31`, `CustomFeatureSettings` |

## 3. Assessment of every request

| Request | Verdict | Why / what to watch |
|---|---|---|
| Base candles once, raw | **do — core of v2** | F1: 4-32x smaller than windows (W / stride). Prices kept in float64. |
| Base candles normalised, stored per bar | **do for per-bar normalisers only** | Possible when a bar's value depends only on that bar and the bars before it (log moves, pct change, train-fitted standardisation of those): stored once as columns. NOT possible for window-relative ones (`window_scale`: the same bar has a different value in each window): those are computed per batch (lazy) or written per window (prepared). |
| Two modes + anchor key | **do, as one code path (round 6)** | "Prepared" = the batches of the one channel saved and read back (`save`), never a second implementation. Both give every sample `anchor` = its row in the raw store (coin + last timestamp). Evaluation reads the entry price from the raw store, never from a normaliser inverse. Condition (rule below): targets are defined from raw prices relative to the entry price, separately from input normalisation; otherwise an uninvertible target normalisation would still block the decode of predictions. |
| Any frame via a converter | **do** | The base frame (15m, O-8) is stored exactly as downloaded, never converted, whatever frame the settings ask for. A larger settings frame is made by the converter FROM the stored base at run time; its table is only a cache (deletable, rebuilt from the base, owner 2026-12-05). Limit: no frame finer than the stored base. |
| Window, stride, horizon, filters, split as settings | **do — index parameters, no rebuild** | They change only the sample index (int arrays), built in seconds. This is what removes the RAM deaths: no setting change materialises windows. |
| Stride per split | **do** | A per-role setting of the index. Watch: overlapping test rows are correlated (stride 2 with window 32 shares 30 bars); more rows do not mean proportionally more evidence, so CIs stay day-block bootstrap (rule C4, `stats.metrics.block_bootstrap_ci`). All coins keep the same grid per role (stride 2 contains the stride-4 grid). |
| Normalisation statistics over another span (32 shown, 64 for the statistics) | **do** | A normaliser parameter `stats_bars`; the gather takes max(window, stats_bars) bars, all ending at the anchor (causal). Coins lose their first `stats_bars - 1` anchors; the index builder accounts for it. |
| Phase shards (stride 2 from bar 0 / from bar 1 / ...) | **do (cheap), with a warning** | `index.shard(n, by="phase")`. Warning: neighbouring anchors share almost the whole window and the same market moments, so two phase shards are nearly the same data; models trained on them will be very alike. If the goal is diverse models to merge, shards by coin or by time block give real diversity; all three are offered. |
| Target method choice (up move vs down move) | **do — a target registry** | Targets computed from the raw future bars relative to the entry price: today's `close_return`, `high_excursion`, `low_excursion`, and new `dominant_excursion` (up excursion minus down excursion, sign = side, size = strength) and `excursion_ratio`. Watch 1: within one candle of the target frame we cannot know whether the high or the low came first; a trade that needs the path (stop hit before target) needs `first_touch` / triple-barrier labels from the finer base frame — possible because the base store keeps the finest frame. Watch 2: rule C1: each new target gets its trivial baselines (last candle's dominant side, shuffled, always-up) before it counts as evidence. |
| Add / remove indicators without recomputing | **do** | One column file per feature with its fingerprint; adding computes only it, removing deletes its file / drops it from the settings. Exception: cross-coin columns (rank, breadth) depend on the whole coin list: adding a coin recomputes them. |
| Every normalisation type | **do** | One `NORMALIZERS` registry in torch (CPU and GPU), TF numpy code as the test oracle: kinds table, `window_scale` (robust / minmax), `pct_change`, `logret_std`, `logret_sigma`, plus `stats_bars`. |
| Memory management | **do, corrected, smaller** | Fix F3; port the streaming build of F4 for the BUILD and for `save`; training needs little of it. |
| Per-coin progress | **do** | `BuildReporter`: the TF lines, the summary, a JSON build log. |
| Prepare on the GPU | **do, CPU fallback behind the same interface** | The store fits: 4h, 535 coins, 20 channels ~0.2 GB; 1h ~0.85 GB (float16 ~0.4). 1h x 100 features ~4 GB: fine on L4, tight on T4 next to the model, so placement is a setting (`device` / `pinned_cpu`) and the size is printed before training. Indicators with warm-up and cross-coin columns stay CPU, computed once. |
| Five sections, self-registering files | **do — this is the plugin pattern below** | Matches F9; fixes F10. Package names stay (renaming would touch ~1,460 tests for no gain). |
| No backward compatibility | **agree, one parity test** | v2 configured like the current 4h artifact must give the same X / y on sampled rows: past results were read on that artifact, and without this check a later change cannot be told apart from a data change. Then the old path is deleted (decision file, rule B1). |

## 4. Self-registering components (the owner's "each addition registers itself in its own file")

The pipeline has only TWO kinds of component (round 6, section 13): COLUMNS (anything computed per bar from the
store: features, per-bar normalised channels, QC masks, filters as boolean columns, targets as future-looking columns)
and NORMALISERS (per window, at batch time). Sources, the frame converter, the index (stride, roles, shards) are plain
code with settings, not registries. Other sections use the same pattern (model: architectures, heads; trainer: losses,
schedules; eval: reports). A component is ONE file that holds:

```python
# pipeline/columns/rsi.py  — the whole component: its settings, its code, its registration
@dataclass(frozen=True)
class RsiParams:
    length: int = 14

@COLUMNS.register("rsi", params=RsiParams, kind="osc_0_100", warmup=lambda p: p.length, look="past")
def rsi(bars: Bars, p: RsiParams) -> np.ndarray:   # bars: this coin's raw base + already computed columns
    ...
```

and the section has ONE catalogue file with one import line per component:

```python
# pipeline/columns/catalog.py
from . import log_moves, rsi, stochastic, breadth   # comment a name out to drop it
```

- The settings name the component and give its params: `{"name": "rsi", "params": {"length": 21}}`. The params are
  validated by the component's own dataclass: unknown keys raise (rule B5 kept), the central settings file does not
  change when a component is added (fixes F10).
- A settings file that names a dropped component fails at load with "unknown 'rsi'; available: ..." (`core/registry`).
- G8 already checks "one file + one registration line"; a test checks every catalogue entry registers exactly one
  name and every registered component has a params class and a contract test.

Settings of the pipeline, as the owner will edit them:

```json
{"source":   {"name": "files", "params": {"path": ".../history_1h", "pattern": "{name}.csv"}},
 "base_frame": "1h", "frame": "4h",
 "coins":    {"categories": ["all_global"], "exclude": []},
 "inputs":   [{"name": "log_moves"}, {"name": "rsi", "params": {"length": 14}}],
 "filters":  [{"name": "expr", "params": {"expr": "quote_volume_24h > 1e6 and qc_ok"}}],
 "target":   {"name": "dominant_excursion", "params": {"horizon": 2}},
 "normalizer": {"name": "window_scale", "params": {"scaler": "robust", "stats_bars": 64, "clip": 5}},
 "index":    {"window": 32, "roles": {"train": {"stride": 4}, "val": {"stride": 4}, "test": {"stride": 2}},
              "shards": {"by": "phase", "n": 2}},
 "device":   "cuda"}
```

## 5. Target layout

```
<store>/
  manifest.json                     coins, base frame, columns, fingerprints, time seal, sealed coins dropped
  coins.json                        [{name, start, end, first_ts, last_ts}]   contiguous rows per coin
  raw/15m/      ts open high low close volume quote_volume .npy             the base as downloaded: float64 / int64,
                                    never converted, never normalised (the source of truth)
  cols/<frame>/<column>.npy + .json one file per column (feature, per-bar normalised channel, QC mask, filter,
                                    target): name, params, kind, warm-up, look (past / future), version, inputs,
                                    fingerprint, dtype
  saved/<fingerprint>/              only when asked (`channel.save(index)`): batches written by the SAME code, read
                                    back as a cache (the "prepared" mode); anchor.npy kept
  probe/                            fixed sample of ~2,000 anchors: raw window, normalised window, state hash
  build_log.json                    per coin: status, rows, seconds, RSS
```

- Larger frames are resampled from `raw/15m` when the store is opened (per coin, numpy `reduceat`: seconds); no
  frame cache until a measurement shows it is slow.
- The sample index is rebuilt from `coins.json` + the `index` settings in seconds; no index cache.
- A column is computed when it is missing or its fingerprint (code version, params, inputs) changed, and only it.

## 6. The channel (the only thing the other sections see)

Contracts in `core/data_channel.py` (tier 0: types and a Protocol), so model, trainer, eval and the assembler depend
on the contract, never on the pipeline package.

```python
class ChannelSpec:        # what the model is built from; hashed into the run identity
    channels; timeframes; window; targets; label_keys; extra; normalizer; normalizer_state_hash; store_fingerprint
class SampleIndex:        # int arrays: anchors, coin, time
    def role(self, name) -> "SampleIndex"                 # train / val / test / fold k, each with its own stride
    def shard(self, n, by="phase" | "coin" | "time") -> list["SampleIndex"]
class DataChannel(Protocol):                               # four members, nothing else
    spec: ChannelSpec
    def index(self) -> SampleIndex
    def fit(self, train: SampleIndex) -> dict              # normaliser state, stored with the model (rule B4)
    def batch(self, ix, device) -> Batch                   # x, y, meta (anchor, coin, time, entry price)
```

`explain(channel, anchor)`, `stack(batches)` (K models at once) and `save(channel, index)` are plain functions over
these four members, not part of the contract. Implementations: ONE `StoreChannel` (gather + normalise; `device` =
cuda or pinned CPU) and, during the migration only, `TensorChannel` (today's x / y).

## 7. Stages (one PR each, tests green before the next; rule A1)

| Stage | What | Done when |
|---|---|---|
| DP0 | This plan | merged |
| P1 | Contracts `core/data_channel.py`, the conformance check, `TensorChannel`; the component pattern (params class + register + catalogue) with its tests | conformance passes for `TensorChannel`; pattern test; no behaviour change |
| P2 | Raw store + frame converter + build runtime: sources as components, streaming per-coin write, RAM-capped workers, `malloc_trim`, RSS log, size estimate, per-coin resume, `BuildReporter` | peak RSS does not grow with the coin count (test); resume test; reporter test; resample equal to `data/sources.py` |
| P3 | Column components: log moves (per-bar normalised OHLC), indicators, custom families, cross-coin (panel pass), the five derived tools as columns; `add_columns` / remove | adding a column leaves other files byte-identical; staleness test; values equal the current code on the fixture |
| P4 | Index builder: window, per-role stride, grid, filters (boolean columns + `expr`), multi-frame alignment, seal, split, purge, embargo, folds, shards; targets as future-looking columns (`close_return`, excursions, `dominant_excursion`, `excursion_ratio`, horizon a param) from raw prices vs the entry price | D1 / D2 tests on the index; labels equal `data/windows.py` for the current targets; trivial baselines for the new ones (rule C1) |
| P5 | `NORMALIZERS` in torch with `stats_bars`; fit on train only; TF numpy oracle | parity with TF on the fixture (float32 tolerance stated); CPU == GPU on the probe |
| P6 | `StoreChannel`, `save` (batches streamed to memmap with `anchor`) and read-back, probe, `explain`, latest normalised candle per coin | conformance; saved == live batches on the same index; timing inside the fast-suite budget (E3) |
| P7 | Parity with the current 4h artifact + Colab smoke and timing job (E5): step time, peak RAM / VRAM, old vs new | parity test green; timing note |
| P8 | Assembler: trainer and evaluation read batches from the channel; the 30 `run.x` readers moved; live through the channel | same indices => same losses on one seed (CPU bit-equal); full fast suite green |
| P9 | Default switch, delete the window-artifact path and the five derived tools (decision file, rule B1) | decision merged |
| later | `first_touch` / triple-barrier targets from the finer base frame; GPU augmentation; trainer-side multi-model training and weight merging | own experiment cards |

Track A (after P8, small PRs): the component pattern applied to model, trainer and eval; one public door per section;
a ratchet that a section imports only `core` and itself (the assembler imports all).

## 8. Risks and checks

| Risk | Check |
|---|---|
| GPU percentiles differ from numpy (interpolation) | one stated oracle (numpy linear), same method in torch, tolerance in the parity test |
| Leakage moves into the index builder | D1 / D2 tests ported first (P4); the leakage canary of `data_io/environments.py` run on the new index |
| Phase shards mistaken for independent data | the shard report prints the share of overlapping bars between shards |
| Correlated test rows at a small stride read as stronger evidence | CIs stay day-block bootstrap; the report prints rows AND distinct days |
| Store larger than the GPU | size printed before training; placement setting with pinned-CPU fallback |
| A component dropped while a settings file still names it | registry error lists the available names; a test loads every shipped settings file |
| Hidden readers of materialised x | `TensorChannel` during migration; the 30 readers moved in P8; a ratchet on `run.x` reads |

## 9. Answered and open owner decisions

Answered (round 2): any frame, through a converter from the stored base; the source file is a setting; no backward
compatibility (old path deleted in P9); components register themselves in their own file and are dropped by
commenting out their catalogue line.

Answered (round 3, 2026-12-05):
- **O-8 -> 15m.** The raw store keeps 15m candles (Binance archive, `data/fetch.py` already reads 15m monthly zips).
  Size: the 4h universe is ~2.52 M bars, so ~40 M 15m bars; 7 raw columns (int64 time + float64 prices / volumes)
  ~2.3 GB on disk, read as memmap, never whole in RAM (the build streams one coin, ~4 MB, per worker). Only the
  training frame's channels go to the GPU (4h: ~0.2 GB); the 15m bars are read on the CPU to make path targets
  (`first_touch`, triple barrier) once, stored as label columns of the training frame. The first download of 535
  coins is a Colab job of a few hours (resumable per coin).
- **O-9 -> keep the package names; every file a PR touches follows the new structure.** New rule (added to
  `docs/RULES.md` in P1 together with its check, like B7): a module that a PR changes in a component folder must be a
  self-registering component (params class + registration + one catalogue line) or carry the section door; an
  allowlist of not-yet-converted modules only shrinks (same mechanism as `tests/cards_allowlist.txt`).

## 10. Expected amount of work

Estimates from the size of the code each stage replaces or adds (the current `data/` modules that move into
components hold ~2,800 lines; 17 test files read the window artifact or `flat_inputs`). One stage = one session = one
PR; the spread is the uncertainty.

| Stage | New / changed source lines | Test lines | Sessions | Risk |
|---|---|---|---|---|
| P1 contracts, component pattern, rule + ratchet | ~400 | ~300 | 1 | low |
| P2 raw 15m store, frame converter, streaming build, reporter, resume | ~900 | ~500 | 1-2 | medium (+ the Colab download job) |
| P3 column components (indicators, custom, cross-coin, 5 derived tools) | ~1,500 moved / adapted | ~600 | 2 | medium (equality vs the current values) |
| P4 index builder, per-role stride, shards, targets incl. path targets | ~800 | ~700 | 1-2 | high (leakage: D1 / D2) |
| P5 normalisers in torch, `stats_bars`, TF oracle | ~500 | ~400 | 1 | medium |
| P6 one channel + save, probe, explain | ~450 | ~300 | 1 | medium |
| P7 parity with the 4h artifact + GPU timing job | ~200 | ~200 | 1 (+ job wait) | low |
| P8 trainer / eval read the channel, 30 `run.x` readers moved | ~500 across ~15 modules | ~400 | 1-2 | high (touches the trainer) |
| P9 default switch, delete the old path | -3,000 to -4,000 deleted | tests rewired | 1 | medium |
| **Total** | **~5,400 new, ~3,500 deleted** | **~3,500** | **10-13** | |

Calendar time depends on the owner's merge rhythm (one PR a day => about 2-3 weeks), plus the 15m download.

Usable earlier (recommended order): P1 -> P2 -> P4 (current targets only) -> P5 (`window_scale`, `logret_std`) ->
P6 (without `save`) -> P8 gives training on the new pipeline after ~6-7 sessions; the remaining columns (P3), the
`save`, the new targets and P7 / P9 follow without blocking training.

## 11. Speed-ups (round 4: proposed to the owner, ranked by gain / cost)

Development speed:
1. Start the 15m download now (a Colab job, resumable per coin) so the data is ready when P2 needs it, not after.
2. Wrap, do not rewrite: the indicator and custom-family functions are already pure per-coin functions; P3 registers
   them through a thin component wrapper (params class + one line) instead of porting them => P3 ~1 session, not 2.
3. A small real 15m fixture (about 10 coins x 3 months from the Binance archive, a few MB, built by a tool like
   `data/vision_slice.py`) committed for the tests, so every stage is checked on the CPU without a Colab trip.
4. Mechanical parts to Sonnet subagents in their own worktrees (rule A4): the P3 wrappers, moving the 30 `run.x`
   readers in P8; the lead checks them before use.
5. Parity on the CPU first: P7 compares v2 with the current build code on the fixture (fast suite); the GPU job only
   measures time and memory, once.

Run speed:
6. Cache by fingerprint the sample index, the fitted normaliser state and the converted frames, so a run start does
   not recompute them.
7. Model channels in float16 / bfloat16 on the device (raw prices stay float64 in the store): half the memory and
   bandwidth of every gather.
8. The build of features with processes instead of threads where pandas holds the GIL; measure first on Colab (2 to
   8 cores) and keep it only if the build time falls.
9. Later, measured first: compute the simple per-bar columns (log moves, returns, ranges) in torch on the GPU over a
   (coins, bars) tensor at build time; mixed precision in the trainer is a model change (rule C6), not part of this
   plan.

## 12. Quality (round 5: proposed to the owner, ranked by value; each lands in the stage named)

1. **Leakage is tested by construction (P1 conformance, P4).** One generic check run on EVERY registered component and
   channel: change any bar after the anchor's time (and every row outside the train index for `fit`) and assert the
   batch, the columns and the normaliser state of that anchor do not change. One guard for the whole class (rule B3)
   instead of a test per feature.
2. **A column declares its kind and warm-up at registration (P3).** The normaliser kind comes from the column's own
   declaration (price level, return, oscillator 0-100, ...), not from its name prefix: in the TF code an unknown
   prefix fell back silently to a default kind (TF `data/normalize.py` PITFALLS); here an undeclared kind raises. The
   declared warm-up tells the index builder which anchors are not yet valid: no NaN is filled silently.
3. **Raw data quality control at ingestion (P2).** Per coin: gaps, duplicate times, off-grid times, OHLC consistency
   (low <= open, close <= high), price spikes that revert at once (bad ticks), zero-volume / unchanged-price tails of
   dead coins (TF `research/stale_bars`). Bad bars are kept as-is in the raw store and marked in a QC mask column; the
   index skips them by a filter component, so the decision is visible and reversible. A QC report per build.
4. **Point-in-time universe (P4).** A coin enters the index only from its listing and leaves at its last real bar;
   liquidity filters use only volume up to the anchor; cross-coin columns use only the coins that had data at that
   time. Removes survivorship bias.
5. **Honest labels (P4).** Path targets on 15m mark a 15m bar that touches both barriers as ambiguous (order unknown
   even there) instead of guessing; every target prints its base rates per split and its trivial baselines (rule C1).
   The embargo is max(window, stats_bars) + horizon, so the normalisation span cannot cross a split boundary.
6. **Reproducibility (P1, P6).** Every component has a version; a column's fingerprint holds its code version, params
   and inputs; the run identity records the store, index and normaliser fingerprints; live and saved batches give
   identical batches on the same index (test); CPU and GPU agree on the probe.
7. **Live = training (P8).** A test builds the live batch of the newest bar and the training batch of the same anchor
   and asserts they are equal.
8. **A data report per build (P2-P4):** coverage per coin, QC flags, rows and distinct days per split and stride,
   label balance, store and device sizes; written next to the store, so a session reads it instead of re-deriving.
9. **Later (model work, its own card):** sample weights by label uniqueness when strides overlap.

Cost: items 1-8 add about 1-2 sessions in total (mostly tests in P1, P2 and P4); they replace checks that today are
spread over several modules or are missing.

## 13. Simplification (round 6: the owner asked how to keep the structure simple and more flexible)

Where the plan had grown complex, and what replaces it:

| Was | Now | Why it is simpler AND more flexible |
|---|---|---|
| 8 registries (sources, converters, columns, normalisers, targets, filters, samplers, shards) | 2 kinds of component: COLUMN and NORMALISER; the rest is plain code + settings | a target, a filter, a QC mask and a feature are all "a column of the store": one mechanism to compute, store, fingerprint, test for leakage and add / drop. A target is a column with `look="future"` (it may only go to y; the leakage check enforces it); a filter is a boolean column, plus one built-in `expr` filter over existing columns (the TF expression filters). |
| Two preparation modes, two implementations | one `StoreChannel`; "prepared" = its batches saved and read back | one code path to test; the saved data can never differ from the live data |
| Channel with 7 methods | 4 members (`spec`, `index`, `fit`, `batch`); `explain`, `stack`, `save` are functions over them | a new channel (another source, a test channel) implements 4 things |
| Frame cache, index cache, with invalidation | computed on open (seconds), cached only after a measurement | no stale-cache bugs |
| A component declares only its code | it also declares kind, warm-up, look and version at registration | the index, the normaliser and the leakage check read the declaration; nothing is guessed from names |

What stays complex because the problem is: the index builder (time seal, purge, embargo, per-role strides, shards,
point-in-time universe). It stays ONE module with the D1 / D2 tests and the generic leakage check, and nothing else
touches those rules.

What the owner touches to change something:

| Change | Where |
|---|---|
| frame, window, stride per split, shards, coins, source path, device | the settings file only |
| add an indicator / feature / target / filter | one new column file + one catalogue line (+ its name in the settings) |
| add a normalisation | one new normaliser file + one catalogue line |
| drop any of them | comment out its catalogue line |

Effect on the work: about 1-2 sessions less than section 10 (no second channel, no caches, fewer registries); with
the quality items of section 12 the total stays about 9-11 sessions.

## 14. Long-term complexity (round 7: the owner means months and years of additions, not the build)

How a design like this usually decays as it grows, and what is built in from the start against each. The principle:
a small, stable core (contracts, store, index) and everything else as components that DECLARE what they are, so the
tools (validation, leakage checks, docs, dependency graph, usage report) are derived from the declarations and cannot
go stale.

| Long-term risk | Counter-measure (stage) |
|---|---|
| Hundreds of near-duplicate components (`rsi_14`, `rsi_21`, ...) | a variant is a param, never a new component; the registry refuses a second component with the same code and family (P1) |
| Dead components nobody uses | a usage report: every component vs the settings files and run records that name it; unused ones are listed at each R-REVIEW for deletion (rule F3) (P1 tool) |
| Long chains of columns built on columns; one change invalidates many | a column declares its inputs; the dependency graph is generated (MAP) and its depth is capped (raw -> column -> column, deeper needs a reason); cycles raise (P3) |
| New kinds of data that are not "one value per coin per bar" (funding, open interest, a market-wide daily series, news events) | the store is built on TABLES with a time axis and an optional coin axis from the start: per-coin bars, market-level series (one row per time, e.g. USDT supply), events; columns join them by time, causally (P2). Today's `market_channel` tool is the first market-level table. |
| The channel contract must grow for new models (cross-coin graphs, several frames, extra inputs) | the four members stay; new inputs travel in `Batch.extra` under keys DECLARED in `ChannelSpec`; the model declares what it needs and a mismatch raises when the model is built (P1) |
| Settings files multiply and drift (copied blocks) | a run's settings = a base file + a small patch (the old project's presets, done strictly); every run stores its resolved settings and prints its diff from the base (P1) |
| A component's params change and old settings break silently | the component's version is in its fingerprint; old settings fail loudly with the component's message (no compatibility layer, owner 2026-12-05) |
| The store grows with columns and fills the GPU | a run loads ONLY the columns its settings name, never the whole store (P6) |
| Section boundaries erode (a shortcut import from one section into another) | contracts live in `core`; the import-direction ratchet of Track A; the assembler is the only module that imports every section |
| The test suite slows down as components grow (rule E3, 5 minutes) | per-component checks are generated from the registry and run on one tiny fixture; anything slower is marked `slow` (P1) |
| Docs go stale | the list of components with their params, kinds, warm-up and inputs is generated from the registry into MAP; nothing is hand-written about them (P1) |
| A past run cannot be reproduced after components are deleted | the run record keeps the resolved settings, the store / column fingerprints and the commit; checking out that commit rebuilds the same data |

Cost: these are small when built in at the start (mostly declarations and generated listings in P1-P3, the table
axis in P2); about one more session in total. Added later they would each need a refactor of every component.

## 15. Cost of the rules per change (round 8: do they make an update harder or easier?)

Per-change cost of each rule, and what it saves; the two items marked "changed" lower the cost further.

| Rule | Cost when adding / changing something | What it saves |
|---|---|---|
| Component = one file + one catalogue line | none beyond writing the code (~15-30 lines for an indicator) | today: a settings field, the code module, often the kind prefix table and the exclude list, then a full artifact rebuild |
| Declarations (kind, warm-up, look) | ~1 line | the normaliser, the index and the leakage check read them; nothing to wire by hand |
| Version | **changed: no manual version.** The fingerprint holds a hash of the component's source, so an edited component is recomputed by itself (a cosmetic edit recomputes one column: seconds) | forgetting to bump a version can no longer serve stale data |
| Generated tests (leakage, shape, warm-up, CPU == GPU) | none; a failure message names the component and the fix | writing those tests per feature |
| Generated docs / dependency graph | none | hand-written lists that go stale |
| Strict settings (unknown keys raise) | rarely a fix of a typo | silent wrong runs (TF C2: 19 dead keys) |
| Base settings + patch | none | copied blocks drifting between experiments |
| Dependency depth cap | almost never triggers; a deeper chain needs one line of reason | hidden cascades |
| Usage report | none per change; read at R-REVIEW only | dead code piling up |
| Touched file follows the new structure | the ONE real cost: a small fix in a not-yet-converted module first converts that module (once per module) | the old and new structures living side by side for ever; P3 converts the data families in bulk so few old files remain |
| Scaffold | **changed: `python -m tools.new_component <kind> <name>`** writes the file with its params class, declarations and registration, and adds the catalogue line | the boilerplate is never typed by hand (P1) |

Net: the cost is paid once in P1-P3 (the pattern, the generators, the bulk conversion); afterwards an addition is one
file written from the scaffold, and a change to frame / window / stride / coins / split is a settings edit.
