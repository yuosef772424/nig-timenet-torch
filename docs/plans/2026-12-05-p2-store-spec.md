# P2 spec — the raw bar store, frame converter, QC, streaming build (data pipeline v2)

Parent plan: `docs/plans/2026-12-05-data-pipeline-v2.md` (sections 5, 7 row P2, 12 items 3 and 8). Package:
`src/nig_timenet_torch/data/store/`. This file fixes the interfaces so two builders can work in parallel.

## Owner facts this stage must hold (2026-12-05)
- The base frame (15m) is stored exactly as downloaded, never converted, never normalised. Larger frames come from
  the frame converter when the store is read.
- ALL coins of the Binance USD-M archive with their whole history are downloaded (`nig-data coins --from-archive`).
  The archive keeps publishing months for delisted coins, filled with flat zero-volume bars (checked 2026-12-05:
  `OMGUSDT-15m-2026-10.zip` = 2,976 bars, open = high = low = close = 0.2910, volume 0). Those bars stay in the store
  and are MARKED by the `stale` QC check; the index skips them (P4). The old project's definition is ported exactly
  (TF project file tools/stale_bars_audit.py in crypto-signal-prediction: real trade = volume > 0 AND a price change; stale = the tail after the last real
  trade if >= min_run bars, plus every run of >= min_run flat zero-volume bars; owner-approved threshold
  `min_run_hours = 168`, TF D-010).
- Sealed coins (holdout lock, rule D1) never enter the store; the time seal is recorded in the manifest and enforced
  by the index (P4).
- RAM must not grow with the coin count (the TF build died on RAM): per-coin streaming, bounded workers.

## Layout written by `build_store`
```
<out>/
  manifest.json      {"version", "base_frame", "base_ms", "columns", "coins": n, "rows": n, "source": spec,
                      "source_fingerprint", "qc": {name: params}, "time_seal", "sealed_dropped": [..],
                      "created_utc", "max_ts"}
  coins.json         [{"name", "start", "end", "first_ts", "last_ts", "rows", "last_real_ts"}]  start/end = row slice
  raw/<base_frame>/<column>.npy   one array per RAW_COLUMNS column, all coins contiguous in coins.json order;
                                  ts int64 (UTC ms, bar open time), every other column float64 (missing optional
                                  column of a coin = NaN)
  qc/<check>.npy     bool, same length as the raw arrays
  qc_report.json     per coin: rows, duplicates_dropped, off_grid, gaps, max_gap_bars, and the count of every check
  build_log.json     per coin: status (ok | empty | missing | error), rows, seconds, rss_mb, message
  parts/<coin>/      per-coin npy files written as soon as a coin is read (resume unit); kept after the build
                     (`keep_parts=False` deletes them after a successful concatenation)
```

## Modules (each with a card: PURPOSE / TAGS / PITFALLS)
| Module | Contents | Builder |
|---|---|---|
| `sources/__init__.py` | `SOURCES` registry, `REQUIRED_COLUMNS`, `RAW_COLUMNS` (done, lead) | lead |
| `sources/csv_files.py` | source `csv_files`: params root, raw_dir="candles", pattern="{name}.csv.gz"; reads the downloader's CSV (`fetch.CSV_HEADER`; numeric `timestamp` ms is ts); also accepts the older files with only datetime columns like `sources._clean` does; missing file -> FileNotFoundError (tries with/without .gz) | A |
| `sources/synthetic.py` | source `synthetic`: params days, seed, freq="15m"; the same random walk as `data.sources.synthetic_market` (call it, convert) | A |
| `qc/__init__.py` | `QC_CHECKS` registry (done, lead) | lead |
| `qc/stale.py` | check `stale`: params min_run_hours=168.0; the TF definition above, bars = ceil(hours / bar hours), >= 2 | A |
| `qc/ohlc.py` | check `bad_ohlc`: low > min(open, close) or high < max(open, close) or any price <= 0 or NaN; check `bad_volume`: volume < 0 or NaN (two components, one file is fine if each registers) | A |
| `qc/grid.py` | check `off_grid`: ts % base_ms != 0; check `after_gap`: the previous row is not ts - base_ms (first row False) | A |
| `qc/catalog.py`, `sources/catalog.py` | one `from . import x` line per module | A |
| `frames.py` | `resample(cols, base_ms, frame) -> dict` numpy `reduceat` over UTC-epoch buckets (`ts // step_ms`): open first, high max, low min, close last, volume / quote_volume / trades / taker_* sum; only FULL buckets (step/base on-grid bars) survive; off-grid bars are ignored; frame == base returns the input; a finer frame raises; frames must divide one day or be a whole number of days (else raise). `frame_ms(frame) -> int` | A |
| `settings.py` | `StoreSettings` frozen: source (dict spec {"name", "params"}), coins (tuple), coins_file (""), out, base_frame="15m", workers=4, ram_cap_mb=0 (0 = no cap), qc (tuple of specs; default every catalog check with default params), keep_parts=True, time_seal from the lock | B |
| `reporter.py` | `BuildReporter(total, out=print)`: `coin(name, status, rows, seconds, first_ts, last_ts, message)` prints `[i/total] ok SYM: N rows (a .. b UTC) X s, RSS Y MB` (`-- SYM: missing` / `!! SYM: error ...`), `summary()` (done / empty / missing / failed, peak RSS, total rows, size on disk), writes build_log.json; `rss_mb()` (/proc/self/statm, else resource), `malloc_trim()` (ctypes libc, no-op elsewhere) | B |
| `build.py` | `build_store(settings, reporter=None) -> manifest`: drop sealed coins (count, name them in the manifest); pass 1 per coin in a ThreadPool of `workers`: read via the source, sort, de-duplicate (keep last), compute QC masks, write `parts/<coin>/` (+ `done.json` with the source fingerprint of that coin: file size + mtime for csv, params for synthetic); skip a coin whose done.json matches (resume); if `ram_cap_mb` and RSS above it, wait for running coins before submitting more; `malloc_trim()` after each coin; a failing coin is logged and does not stop the rest. Before pass 2 print the estimated store size and check free disk. Pass 2: `np.lib.format.open_memmap` per column with the total rows, copy coin by coin, flush; write coins.json, qc_report.json, manifest.json | B |
| `reader.py` | `open_store(path) -> RawStore`: `coins`, `columns`, `base_frame`; `bars(name, columns=None, frame=None) -> dict` (memmap slice; with a frame: `frames.resample`); `qc(name, check) -> bool array`; `manifest` | B |
| `cli.py` (existing, `data/cli.py`) | command `store` with `--config FILE.json`, `--set key=value` over StoreSettings, `--coins-file` | B |

## Tests (fast suite, tiny synthetic data; `tests/data/store/`)
- A: resample equals `data.sources.resample_ohlcv` on synthetic 15m -> 1h, 4h, 1D (OHLCV values and times); a partial
  bucket and a gap bucket are dropped; stale mask equals a direct port of the TF reference on hand-made series (dead
  tail, short flat run kept, long flat run inside the history, volume>0 flat bar not stale); the other checks on
  hand-made rows; csv_files reads a file written by `fetch` (CSV_HEADER) and an old datetime-only file; G9: every
  module registers (`tests/test_components_rule.py` passes).
- B: build -> open round trip on 5 synthetic coins (values equal the source after sort/de-dup); resume: a second
  build re-reads no coin (count source calls) and a changed file re-reads only that coin; a failing coin is logged
  and the rest are written; sealed coins dropped; at most `workers` coins in flight (instrumented source); reporter
  lines and summary; CLI `store` end to end on synthetic.

## Not in P2
Column components (P3), the index / targets / time-seal enforcement (P4), normalisers (P5), the channel (P6).

## Verified on real data (2026-12-05, two coins, owner: "test on two coins; if it works that is enough")
Downloaded from the archive (its S3 endpoint; the same objects as data.binance.vision) with `fetch_all`: BTCUSDT
242,880 15m rows (2020-01-01 .. 2026-12-04, 84 s) and LINAUSDT (delisted) 199,844 rows (2021-03-19 .. 2026-12-04).
`nig-data store` (2 workers): peak RSS 178 MB, 75 MB on disk with the parts kept. `store-info`: LINAUSDT last real
trade 2025-03-27 09:00 UTC, 59,291 of its bars marked `stale` (the archive's padding), BTCUSDT 0; `after_gap` 2,
other checks 0. `RawStore.bars(frame=...)` equals `data.sources.resample_ohlcv` on the old loader's frames for 15m, 4h
and 1D (same index; max abs difference 0 for 15m, <= 2e-5 for 1D volume sums: float summation order).
