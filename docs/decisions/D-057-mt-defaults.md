# D-057 — train stride: train on every k-th timestamp, judge on every row

Date: 2026-12-08
Owner decision: 2026-12-08, "for the new trainings use stride=16 for the training data and 1 for the test" (from Arabic).
Why: the owner's reference runs (TF project) trained on stride-16 windows. Here `max_rows` (a smoke cap) strided train,
val and test alike (B-098), so a strided train set could not be had without a strided test.

## What changes behaviour
- `SplitSettings.train_stride` (new, default 1 = every row, the old behaviour): keeps every k-th distinct TRAIN
  timestamp, all coins of it together, after the coin choice and before `max_rows`. Val and test are untouched. The
  stride-8 jobs (`modular-rolling-y365s8-001`, `-y365ws8-001`; the owner first asked for 16, then 8) set 8 with `max_rows` null; round 19 in
  `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md` decides whether 8 becomes the recipe's sampling.
- `nig_timenet_torch.trade` (new package, 2026-12-12; owner: "build the trading code, Binance, 10 USD test"):
  - The E5 bot for Binance USD-M futures (`docs/trading/RUNBOOK.md`). Nothing else imports it.
  - Paper mode is the default. Live mode needs `--mode live` AND `NIG_TRADE_LIVE=yes`; keys come only from the
    environment.
  - Cross margin. The leverage is the lowest that fits and is clamped to each coin's maximum.
  - Maker-first orders.
  - Kill switch at 50 % of the start equity.
  - The candles of a 4 h bar that has not closed are dropped before the features are built.
  - An opening that the step size rounds under the exchange minimum is rounded up, at most to `max_leg`.
  - Round LIVE (`docs/results/live-001.md`) failed, so the lead recommends paper mode only.
- `RunSettings(split)`: the same field inside the section default; nothing else moves.

- Winner-takes-all decision experts (2026-12-11, owner 2026-12-10; `docs/plans/2026-12-10-noise-experts.md`):
  `ModularSettings.wta` (new, default `n_experts` 0 = today's one decision tower and head) and the payoff's `wta_*`
  options (read only when the model has wta experts, so every existing run is unchanged). Presets `wta4` / `wtan4`.
  The decision spec gains `extra_output_keys` (expert, gate and noise logits), which only a wta model emits.

- `nig_timenet_torch.data.build.BuildContext(store)`: `<new>` -> `None`
- `nig_timenet_torch.data.external_channels.add_external_channels(overwrite)`: `<new>` -> `False`
- `nig_timenet_torch.data.feature_store.build_store(loader)`: `<new>` -> `None`
- `nig_timenet_torch.data.feature_store.build_store(lock)`: `<new>` -> `None`
- `nig_timenet_torch.data.feature_store.build_store(source_commit)`: `<new>` -> `''`
- `nig_timenet_torch.data.feature_store.build_store(tfs)`: `<new>` -> `('1h', '4h', '1d')`
- `nig_timenet_torch.data.feature_store.build_store(workers)`: `<new>` -> `0`
- `nig_timenet_torch.data.feature_store.read_frames(man)`: `<new>` -> `None`
- `nig_timenet_torch.data.feature_store.read_raw(man)`: `<new>` -> `None`
- `nig_timenet_torch.data.feature_store.store_coins(categories)`: `<new>` -> `()`
- `nig_timenet_torch.jobs.rolling.worker_shares(stack)`: `<new>` -> `False`
- `nig_timenet_torch.model.modular.settings.ModularSettings(stem)`: `StemSettings(kind='patch_linear', d_model=32, patch_len=4, patch_stride=2, input_scaler='train_std', dropout=0.1, cross_input='none', tail_bars=0)` -> `StemSettings(kind='patch_linear', d_model=32, patch_len=4, patch_stride=2, input_scaler='train_std', dropout=0.1, cross_input='none', tail_bars=0, encode='none', encode_bins=12, input_extra=())`
- `nig_timenet_torch.model.modular.settings.ModularSettings(wta)`: `<new>` -> `WTASettings(n_experts=0, n_noise=0)`
- `nig_timenet_torch.model.modular.settings.StemSettings(encode)`: `<new>` -> `'none'`
- `nig_timenet_torch.model.modular.settings.StemSettings(encode_bins)`: `<new>` -> `12`
- `nig_timenet_torch.model.modular.settings.StemSettings(input_extra)`: `<new>` -> `()`
- `nig_timenet_torch.model.modular.settings.WTASettings(n_experts)`: `<new>` -> `0`
- `nig_timenet_torch.model.modular.settings.WTASettings(n_noise)`: `<new>` -> `0`
- `nig_timenet_torch.model.modular.wta.assign_wta(noise_fit)`: `<new>` -> `None`
- `nig_timenet_torch.model.modular.wta.assign_wta(noise_share)`: `<new>` -> `0.0`
- `nig_timenet_torch.model.scalers.WindowScaler(clip)`: `<new>` -> `5.0`
- `nig_timenet_torch.model.scalers.WindowScaler(eps)`: `<new>` -> `1e-08`
- `nig_timenet_torch.trade.binance.Binance(base_url)`: `<new>` -> `'https://fapi.binance.com'`
- `nig_timenet_torch.trade.binance.Binance(key)`: `<new>` -> `None`
- `nig_timenet_torch.trade.binance.Binance(recv_window)`: `<new>` -> `5000`
- `nig_timenet_torch.trade.binance.Binance(secret)`: `<new>` -> `None`
- `nig_timenet_torch.trade.binance.Binance(session)`: `<new>` -> `None`
- `nig_timenet_torch.trade.binance.Binance(timeout)`: `<new>` -> `15.0`
- `nig_timenet_torch.trade.binance.round_step(up)`: `<new>` -> `False`
- `nig_timenet_torch.trade.book.model_weights(hi)`: `<new>` -> `5.0`
- `nig_timenet_torch.trade.book.model_weights(lo)`: `<new>` -> `0.2`
- `nig_timenet_torch.trade.book.split_sides(cut)`: `<new>` -> `0.975`
- `nig_timenet_torch.trade.bot.BotConfig(base_notional)`: `<new>` -> `6.0`
- `nig_timenet_torch.trade.bot.BotConfig(cache_dir)`: `<new>` -> `'candles'`
- `nig_timenet_torch.trade.bot.BotConfig(cut)`: `<new>` -> `0.975`
- `nig_timenet_torch.trade.bot.BotConfig(delay_s)`: `<new>` -> `90.0`
- `nig_timenet_torch.trade.bot.BotConfig(hold)`: `<new>` -> `5`
- `nig_timenet_torch.trade.bot.BotConfig(journal)`: `<new>` -> `'bot_journal.jsonl'`
- `nig_timenet_torch.trade.bot.BotConfig(kill_frac)`: `<new>` -> `0.5`
- `nig_timenet_torch.trade.bot.BotConfig(maker_deadline_s)`: `<new>` -> `900.0`
- `nig_timenet_torch.trade.bot.BotConfig(maker_wait_s)`: `<new>` -> `45.0`
- `nig_timenet_torch.trade.bot.BotConfig(margin_use)`: `<new>` -> `0.5`
- `nig_timenet_torch.trade.bot.BotConfig(max_leg)`: `<new>` -> `30.0`
- `nig_timenet_torch.trade.bot.BotConfig(max_leverage)`: `<new>` -> `20`
- `nig_timenet_torch.trade.bot.BotConfig(min_notional_pad)`: `<new>` -> `1.05`
- `nig_timenet_torch.trade.bot.BotConfig(mode)`: `<new>` -> `'paper'`
- `nig_timenet_torch.trade.bot.BotConfig(model_dir)`: `<new>` -> `'model'`
- `nig_timenet_torch.trade.bot.BotConfig(paper_cash)`: `<new>` -> `10.0`
- `nig_timenet_torch.trade.bot.BotConfig(s_window_bars)`: `<new>` -> `180`
- `nig_timenet_torch.trade.bot.BotConfig(state_file)`: `<new>` -> `'bot_state.json'`
- `nig_timenet_torch.trade.bot.BotConfig(taker_fallback)`: `<new>` -> `True`
- `nig_timenet_torch.trade.bot.BotConfig(use_model_size)`: `<new>` -> `True`
- `nig_timenet_torch.trade.execution.Fill(errors)`: `<new>` -> `[]`
- `nig_timenet_torch.trade.execution.Fill(maker_qty)`: `<new>` -> `0.0`
- `nig_timenet_torch.trade.execution.Fill(price)`: `<new>` -> `0.0`
- `nig_timenet_torch.trade.execution.Fill(qty)`: `<new>` -> `0.0`
- `nig_timenet_torch.trade.execution.LiveVenue(deadline_s)`: `<new>` -> `900.0`
- `nig_timenet_torch.trade.execution.LiveVenue(taker_fallback)`: `<new>` -> `True`
- `nig_timenet_torch.trade.execution.LiveVenue(wait_s)`: `<new>` -> `45.0`
- `nig_timenet_torch.trade.execution.PaperVenue(start_cash)`: `<new>` -> `10.0`
- `nig_timenet_torch.trade.execution.needed_leverage(cap)`: `<new>` -> `20`
- `nig_timenet_torch.trade.execution.needed_leverage(margin_use)`: `<new>` -> `0.5`
- `nig_timenet_torch.trade.execution.plan_orders(max_open)`: `<new>` -> `inf`
- `nig_timenet_torch.trade.export.export_fold(device)`: `<new>` -> `'cpu'`
- `nig_timenet_torch.trade.signals.CandleCache(history_bars)`: `<new>` -> `9600`
- `nig_timenet_torch.trade.signals.CandleCache(http)`: `<new>` -> `None`
- `nig_timenet_torch.trade.signals.CandleCache(url)`: `<new>` -> `'https://fapi.binance.com/fapi/v1/klines'`
- `nig_timenet_torch.trade.signals.ensemble_rows(device)`: `<new>` -> `'cpu'`
- `nig_timenet_torch.trade.signals.predict(device)`: `<new>` -> `'cpu'`
- `nig_timenet_torch.trade.signals.predict(last_n)`: `<new>` -> `180`
- `nig_timenet_torch.trade.signals.seed_rows(device)`: `<new>` -> `'cpu'`
- `nig_timenet_torch.trainer.ensemble.Member(best_weights)`: `<new>` -> `None`
- `nig_timenet_torch.trainer.ensemble.Member(ema)`: `<new>` -> `None`
- `nig_timenet_torch.trainer.ensemble.Member(history)`: `<new>` -> `[]`
- `nig_timenet_torch.trainer.ensemble.Member(identity)`: `<new>` -> `None`
- `nig_timenet_torch.trainer.ensemble.Member(run_dir)`: `<new>` -> `None`
- `nig_timenet_torch.trainer.ensemble.Member(trace_batches)`: `<new>` -> `None`
- `nig_timenet_torch.trainer.ensemble.Member(tracker)`: `<new>` -> `None`
- `nig_timenet_torch.trainer.ensemble.fit_stacked(deadline)`: `<new>` -> `None`
- `nig_timenet_torch.trainer.ensemble.fit_stacked(on_epoch)`: `<new>` -> `None`
- `nig_timenet_torch.trainer.ensemble.math_sdpa(attn_mask)`: `<new>` -> `None`
- `nig_timenet_torch.trainer.ensemble.math_sdpa(dropout_p)`: `<new>` -> `0.0`
- `nig_timenet_torch.trainer.ensemble.math_sdpa(enable_gqa)`: `<new>` -> `False`
- `nig_timenet_torch.trainer.ensemble.math_sdpa(is_causal)`: `<new>` -> `False`
- `nig_timenet_torch.trainer.ensemble.math_sdpa(scale)`: `<new>` -> `None`
- `nig_timenet_torch.trainer.objectives.TERM_DEFAULTS.payoff`: `{'bar': 1, 'clip': None, 'cost_per_side': 0.0008, 'flat_cost': 0.0004, 'logits_key': None, 'relative': False, 'risk_scaled': False, 'risk_target': 'close'}` -> `{'bar': 1, 'clip': None, 'clip_mad': None, 'cost_per_side': 0.0008, 'flat_cost': 0.0004, 'logits_key': None, 'relative': False, 'risk_scaled': False, 'risk_target': 'close', 'wta_cap_max': 0.4, 'wta_cap_min': 0.1, 'wta_gate_prior': 0.5, 'wta_gate_weight': 1.0, 'wta_noise_share': 0.1}`
- `nig_timenet_torch.trainer.objectives.WTA_DEFAULTS.wta_cap_max`: `<new>` -> `0.4`
- `nig_timenet_torch.trainer.objectives.WTA_DEFAULTS.wta_cap_min`: `<new>` -> `0.1`
- `nig_timenet_torch.trainer.objectives.WTA_DEFAULTS.wta_gate_prior`: `<new>` -> `0.5`
- `nig_timenet_torch.trainer.objectives.WTA_DEFAULTS.wta_gate_weight`: `<new>` -> `1.0`
- `nig_timenet_torch.trainer.objectives.WTA_DEFAULTS.wta_noise_share`: `<new>` -> `0.1`
- `nig_timenet_torch.workflow.flat_run.compile_losses(device_type)`: `<new>` -> `'cuda'`
- `nig_timenet_torch.workflow.run_train.train_stacked(deadline)`: `<new>` -> `None`
- `nig_timenet_torch.workflow.run_train.train_stacked(on_epoch)`: `<new>` -> `None`
- `nig_timenet_torch.workflow.settings.RollingSettings(stack_seeds)`: `<new>` -> `False`
- `nig_timenet_torch.workflow.settings.RunSettings(split)`: `SplitSettings(train_end='', val_end='', train_share=0.8, val_share=0.1, embargo_hours=0.0, max_rows=None, exclude_coins=(), cross_section=False, top_coins=None, coin_channel=False, target_mode=None, entry_close_reg='abs_return', target_clip=None)` -> `SplitSettings(train_end='', val_end='', train_share=0.8, val_share=0.1, embargo_hours=0.0, max_rows=None, exclude_coins=(), cross_section=False, top_coins=None, train_stride=1, coin_channel=False, target_mode=None, entry_close_reg='abs_return', target_clip=None)`
- `nig_timenet_torch.workflow.settings.SplitSettings(train_stride)`: `<new>` -> `1`
