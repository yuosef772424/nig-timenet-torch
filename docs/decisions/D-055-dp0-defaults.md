# D-055 — Data pipeline v2 plan (bar store, sample index, batches on the device)

Date: 2026-12-05
Owner decision: the owner's messages of 2026-12-05 (the data pipeline v2 plan, `docs/plans/2026-12-05-data-pipeline-v2.md`, rounds 1-8; "start with the download, then stage P1").
Why: stage P1 adds the data-channel contract, the self-registering components and the TensorChannel; the 15m download needed a downloader that lists the archive and reports per coin (plan F3-F5: the old vision walk asked for every month since 1970 with a 30-request daily fallback per missing month, and one failing coin stopped the whole download). Nothing here changes a result of an existing run.

## What changes behaviour
- Every key below is NEW (`<new>`): a class or function that did not exist before. Code that never calls them behaves as before. `fetch_all(report=None)` prints one line per coin and a summary (the old call printed nothing; its return value is unchanged except that a failing coin now maps to -1 instead of raising).
- Other behaviour changes of the downloader (no default involved): the vision source requests only the monthly zips the archive lists, and daily zips only for the current UTC month and the one before it; a coin that raises no longer stops the others; a new file is written to `<file>.tmp` and replaced into place. Restore: none needed (no run depends on the old request pattern).
- `archive_symbols(quote="USDT")` (owner 2026-12-05: "all coins, their whole history"): the USDT perpetuals of the archive listing; dated contracts are always left out (they expire), `quote=""` keeps every quote. Sealed coins are still dropped by `fetch` (rule D1).

- Stage P2 (`data/store/`, spec `docs/plans/2026-12-05-p2-store-spec.md`): every `StoreSettings`, source and QC params default is new. `StaleParams(min_run_hours=168.0)` is the owner-approved threshold of the TF project (its D-010); `CsvFilesParams` defaults are the downloader's layout (`candles/{name}.csv.gz`); `StoreSettings(qc=())` means every catalog check; `keep_parts=True` keeps the per-coin parts so a rebuild resumes. The archive pads delisted coins with flat zero-volume months (OMGUSDT 2026-10: 2,976 bars): they are kept in the store and marked by `stale`.

- Stage P3 (C1, spec `docs/plans/2026-12-05-p3-p6-spec.md`): the column engine (`ensure(workers=1, report=print)`) and `IndicatorParams(name='rsi', value=14)` are new; a column file's fingerprint holds the store source and its coin layout, so adding a coin recomputes the columns (rows shift). Verified on the two-coin real store: 4 columns x 442,724 rows in 0.2 s, cached on the second call.
- Stage P4 (D1, D2a): `IndexSettings` defaults (frame 4h, epoch grid, embargo None = max(window, stats_bars) + horizon, qc_skip of the dead / bad bars, gap_free) and `build_samples` are new. Verified on the two-coin real store (4h, window 32, stats_bars 64, horizon 2): train 4,736 / val 504 / test 1,062 samples; the delisted LINAUSDT is absent from test (its bars after 2025-03-27 are stale); the last test anchor is 2026-09-30 16:00 (target ends at the seal); val and test start one embargo (11 days) after the previous role.
- `nig_timenet_torch.core.components.ComponentRegistry(required)`: `<new>` -> `()`
- `nig_timenet_torch.core.components.fingerprint(inputs)`: `<new>` -> `None`
- `nig_timenet_torch.core.data_channel.Batch(extra)`: `<new>` -> `{}`
- `nig_timenet_torch.core.data_channel.ChannelSpec(extra)`: `<new>` -> `()`
- `nig_timenet_torch.core.data_channel.ChannelSpec(normalizer)`: `<new>` -> `''`
- `nig_timenet_torch.core.data_channel.ChannelSpec(store_fingerprint)`: `<new>` -> `''`
- `nig_timenet_torch.core.data_channel.ChannelSpec(timeframes)`: `<new>` -> `()`
- `nig_timenet_torch.core.data_channel.SampleIndex(roles)`: `<new>` -> `{}`
- `nig_timenet_torch.core.data_channel.check_channel(n_rows)`: `<new>` -> `8`
- `nig_timenet_torch.core.data_channel.check_channel(seed)`: `<new>` -> `0`
- `nig_timenet_torch.data.fetch.archive_symbols(quote)`: `<new>` -> `'USDT'`
- `nig_timenet_torch.data.fetch.fetch_all(report)`: `<new>` -> `None`
- `nig_timenet_torch.data.store.build.build_store(reporter)`: `<new>` -> `None`
- `nig_timenet_torch.data.store.column_engine.ensure(report)`: `<new>` -> `<callable builtins.print>`
- `nig_timenet_torch.data.store.column_engine.ensure(workers)`: `<new>` -> `1`
- `nig_timenet_torch.data.store.columns.Bars(resolver)`: `<new>` -> `None`
- `nig_timenet_torch.data.store.columns.indicator.IndicatorParams(name)`: `<new>` -> `'rsi'`
- `nig_timenet_torch.data.store.columns.indicator.IndicatorParams(value)`: `<new>` -> `14`
- `nig_timenet_torch.data.store.frame_view.FrameView(frame)`: `<new>` -> `None`
- `nig_timenet_torch.data.store.index.IndexSettings(coins)`: `<new>` -> `()`
- `nig_timenet_torch.data.store.index.IndexSettings(embargo)`: `<new>` -> `None`
- `nig_timenet_torch.data.store.index.IndexSettings(filters)`: `<new>` -> `()`
- `nig_timenet_torch.data.store.index.IndexSettings(frame)`: `<new>` -> `'4h'`
- `nig_timenet_torch.data.store.index.IndexSettings(gap_free)`: `<new>` -> `True`
- `nig_timenet_torch.data.store.index.IndexSettings(grid_anchor)`: `<new>` -> `'1970-01-01'`
- `nig_timenet_torch.data.store.index.IndexSettings(qc_skip)`: `<new>` -> `('stale', 'bad_ohlc', 'bad_volume', 'off_grid')`
- `nig_timenet_torch.data.store.index.IndexSettings(stats_bars)`: `<new>` -> `0`
- `nig_timenet_torch.data.store.index.build_index(filters)`: `<new>` -> `None`
- `nig_timenet_torch.data.store.index.build_index(warmup)`: `<new>` -> `0`
- `nig_timenet_torch.data.store.qc.stale.StaleParams(min_run_hours)`: `<new>` -> `168.0`
- `nig_timenet_torch.data.store.sample_set.build_samples(inputs)`: `<new>` -> `()`
- `nig_timenet_torch.data.store.sample_set.build_samples(report)`: `<new>` -> `<callable builtins.print>`
- `nig_timenet_torch.data.store.sample_set.build_samples(targets)`: `<new>` -> `()`
- `nig_timenet_torch.data.store.sample_set.build_samples(workers)`: `<new>` -> `1`
- `nig_timenet_torch.data.store.settings.StoreSettings(base_frame)`: `<new>` -> `'15m'`
- `nig_timenet_torch.data.store.settings.StoreSettings(coins)`: `<new>` -> `()`
- `nig_timenet_torch.data.store.settings.StoreSettings(coins_file)`: `<new>` -> `''`
- `nig_timenet_torch.data.store.settings.StoreSettings(keep_parts)`: `<new>` -> `True`
- `nig_timenet_torch.data.store.settings.StoreSettings(qc)`: `<new>` -> `()`
- `nig_timenet_torch.data.store.settings.StoreSettings(ram_cap_mb)`: `<new>` -> `0`
- `nig_timenet_torch.data.store.settings.StoreSettings(source)`: `<new>` -> `{'name': 'csv_files'}`
- `nig_timenet_torch.data.store.settings.StoreSettings(time_seal)`: `<new>` -> `''`
- `nig_timenet_torch.data.store.settings.StoreSettings(workers)`: `<new>` -> `4`
- `nig_timenet_torch.data.store.sources.csv_files.CsvFilesParams(pattern)`: `<new>` -> `'{name}.csv.gz'`
- `nig_timenet_torch.data.store.sources.csv_files.CsvFilesParams(raw_dir)`: `<new>` -> `'candles'`
- `nig_timenet_torch.data.store.sources.synthetic.SyntheticParams(days)`: `<new>` -> `30`
- `nig_timenet_torch.data.store.sources.synthetic.SyntheticParams(freq)`: `<new>` -> `'15m'`
- `nig_timenet_torch.data.store.sources.synthetic.SyntheticParams(seed)`: `<new>` -> `0`
- `nig_timenet_torch.workflow.tensor_channel.TensorChannel(timeframes)`: `<new>` -> `()`
