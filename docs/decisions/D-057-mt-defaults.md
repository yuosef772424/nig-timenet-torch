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
- `nig_timenet_torch.trainer.objectives.TERM_DEFAULTS.payoff`: `{'bar': 1, 'clip': None, 'cost_per_side': 0.0008, 'flat_cost': 0.0004, 'logits_key': None, 'relative': False, 'risk_scaled': False, 'risk_target': 'close'}` -> `{'bar': 1, 'clip': None, 'clip_mad': None, 'cost_per_side': 0.0008, 'flat_cost': 0.0004, 'logits_key': None, 'relative': False, 'risk_scaled': False, 'risk_target': 'close'}`
- `nig_timenet_torch.workflow.flat_run.compile_losses(device_type)`: `<new>` -> `'cuda'`
- `nig_timenet_torch.workflow.settings.RunSettings(split)`: `SplitSettings(train_end='', val_end='', train_share=0.8, val_share=0.1, embargo_hours=0.0, max_rows=None, exclude_coins=(), cross_section=False, top_coins=None, coin_channel=False, target_mode=None, entry_close_reg='abs_return', target_clip=None)` -> `SplitSettings(train_end='', val_end='', train_share=0.8, val_share=0.1, embargo_hours=0.0, max_rows=None, exclude_coins=(), cross_section=False, top_coins=None, train_stride=1, coin_channel=False, target_mode=None, entry_close_reg='abs_return', target_clip=None)`
- `nig_timenet_torch.workflow.settings.SplitSettings(train_stride)`: `<new>` -> `1`
- `nig_timenet_torch.trainer.objectives.TERM_DEFAULTS.payoff`: `{'bar': 1, 'clip': None, 'clip_mad': None, 'cost_per_side': 0.0008, 'flat_cost': 0.0004, 'logits_key': None, 'relative': False, 'risk_scaled': False, 'risk_target': 'close'}` -> `{'bar': 1, 'clip': None, 'clip_mad': None, 'cost_per_side': 0.0008, 'flat_cost': 0.0004, 'logits_key': None, 'relative': False, 'risk_scaled': False, 'risk_target': 'close', 'wta_cap_max': 0.4, 'wta_cap_min': 0.1, 'wta_gate_prior': 0.5, 'wta_gate_weight': 1.0, 'wta_noise_share': 0.1}`
