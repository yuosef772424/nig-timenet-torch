# D-060 — Direction lean at the start and mean collapse: causes and two no-penalty fixes (owner task 2026-12-17)

Date: 2026-12-17
Owner decision: owner message 2026-12-17 ("fix the model's direction bias at the start of training and the collapse toward the mean, without penalising it or forcing it to output distributions"); both options are new and OFF by default, so today's model is unchanged; making either the default is left to the owner after the walk-forward (IDEAS BCWF).
Why: `docs/results/balance-collapse-001.md`: the seed's random last mean layer sets the side of every row at step 0 (up 0.95 / 0.00 / 1.00 on E5, 0.18 / 0.00 on real data); on E4 the mean is shrunk in the volatile rows (slope 1.05-1.23) because of the head's unit, and `own_sd` brings it to 0.99-1.07.

## What changes behaviour
- `mean_init` (new, default `torch` = the module's own init, as before): `zero` starts the mean at 0 on every row.
- `mean_scale` (new, default `label` = mu = s x layer, as before): `own_sd` makes mu = layer x the row's own detached predictive sd.
- `mean_center` (new, default `none` = as before): `group_median` makes every NIG mean mu minus its timestamp's median, in training and inference (balance-collapse-003: a relative-target model's output level drifts with the features; the label has no level); needs the timestamp channel (test `test_mean_center.py`).
- Preset `xs_center` (new, adds `heads.mean_center: group_median`): adopted for relative-target panel runs by `docs/results/balance-collapse-004.md` (lean 0, IC -0.0009 on 15 pairs); no default changes.
- `TrunkSettings(readout)` (new, default `last_mean` = Linear(concat(last, mean)) + GELU, as before) and `TrunkSettings(causal)` (new, default `False`): owner 2026-12-17, `last` = the last token alone reaches the towers (no readout layer), `causal` = the transformer's attention sees only earlier tokens; preset `causal_last` sets both (test `test_causal_last.py`).
- `ModularSettings(heads)`: the HeadSettings default gains the fields above with their old-behaviour values (tests `test_default_mean_init_is_todays_model`, `test_default_mean_scale_is_todays_model`).
- `split.target_center` (new, default `median` = the centre every '+relative' run subtracted before; owner 2026-12-17:
  add the relative label with the mean subtracted): `mean` subtracts the timestamp mean.
- `calibration_slope(groups)` and `mean_shape_logs(groups)`: new functions; the trainer now LOGS
  `val_mean_up_<t>`, `val_label_up_<t>`, `val_mean_slope_<t>` every epoch (log-only: no loss, selection or weight
  changes).
- `first_profit` / `first_passage` (new decision terms, owner 2026-12-17: the direction label from the first of 5 bars
  that passes the cost; no flat in the first round) and the selection metric `val_decision_loss`: new names, used only
  when a run names them; a branched config that does not name them is byte-equal (test).
- `allow_flat` (path_direction, new option, default true = the old three-way softmax): false reads (long, short) only
  (owner 2026-12-17: the loss grows with the bar, no "do not enter" yet).
- `deep_side` (new decision term), `first_passage` option `relative`, `data.path_labels --extremes` (new
  `path_high` / `path_low` arrays, joined to the labels only when an artifact has them): owner 2026-12-17 (the side
  the price travels further; the coin against the market). Nothing changes for artifacts and runs that do not use them.
- `first_passage` option `vol_k` and `data.path_labels --trail W` (`trail_vol`, joined to the labels only when an
  artifact has it): VOLBARRIER, a barrier of k x the coin's trailing sd (lead 2026-12-17, owner: invent targets).

- `nig_timenet_torch.data.path_labels.add_path_labels_artifact(extremes)`: `<new>` -> `False`
- `nig_timenet_torch.data.path_labels.add_path_labels_artifact(trail)`: `<new>` -> `0`
- `nig_timenet_torch.model.modular.settings.HeadSettings(mean_center)`: `<new>` -> `'none'`
- `nig_timenet_torch.model.modular.settings.HeadSettings(mean_init)`: `<new>` -> `'torch'`
- `nig_timenet_torch.model.modular.settings.HeadSettings(mean_scale)`: `<new>` -> `'label'`
- `nig_timenet_torch.model.modular.settings.ModularSettings(heads)`: `HeadSettings(targets=('high', 'low', 'close'), classification=True, ordered_means=False, decision=False, nu_min=0.1, alpha_min=2.0, beta_min=0.01, label_scale='train_std', unc_max=20.0, mean_layer='linear')` -> `HeadSettings(targets=('high', 'low', 'close'), classification=True, ordered_means=False, decision=False, nu_min=0.1, alpha_min=2.0, beta_min=0.01, label_scale='train_std', unc_max=20.0, mean_layer='linear', mean_init='torch', mean_scale='label', mean_center='none')`
- `nig_timenet_torch.model.modular.settings.ModularSettings(trunk)`: `TrunkSettings(kind='transformer', n_layers=2, n_heads=4, ffn_mult=2, dropout=0.1)` -> `TrunkSettings(kind='transformer', n_layers=2, n_heads=4, ffn_mult=2, dropout=0.1, readout='last_mean', causal=False)`
- `nig_timenet_torch.model.modular.settings.TrunkSettings(causal)`: `<new>` -> `False`
- `nig_timenet_torch.model.modular.settings.TrunkSettings(readout)`: `<new>` -> `'last_mean'`
- `nig_timenet_torch.model.modular.trunks.SequenceTrunk(readout)`: `<new>` -> `'last_mean'`
- `nig_timenet_torch.stats.metrics.calibration_slope(groups)`: `<new>` -> `None`
- `nig_timenet_torch.trainer.mean_shape.mean_shape_logs(groups)`: `<new>` -> `None`
- `nig_timenet_torch.trainer.objectives.PRESET_DEFAULTS.deep_side_options`: `<new>` -> `{}`
- `nig_timenet_torch.trainer.objectives.PRESET_DEFAULTS.first_passage_options`: `<new>` -> `{}`
- `nig_timenet_torch.trainer.objectives.PRESET_DEFAULTS.first_profit_options`: `<new>` -> `{}`
- `nig_timenet_torch.trainer.objectives.TERM_DEFAULTS.deep_side`: `<new>` -> `{'bars': 1, 'logits_key': None, 'relative': False}`
- `nig_timenet_torch.trainer.objectives.TERM_DEFAULTS.first_passage`: `{'cost_per_side': 0.0008, 'include_unresolved': False, 'logits_key': None, 'threshold': None}` -> `{'cost_per_side': 0.0008, 'include_unresolved': False, 'logits_key': None, 'relative': False, 'threshold': None, 'vol_k': None}`
- `nig_timenet_torch.trainer.objectives.TERM_DEFAULTS.first_profit`: `<new>` -> `{'allow_flat': False, 'clip': None, 'cost_per_side': 0.0008, 'flat_cost': 0.0, 'logits_key': None, 'threshold': None}`
- `nig_timenet_torch.trainer.objectives.TERM_DEFAULTS.path_direction`: `{'cost_per_side': 0.0008, 'flat_cost': 0.25, 'logits_key': None, 'reward': 0.0, 'scale': 1.0, 'threshold': None, 'weights': (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)}` -> `{'allow_flat': True, 'cost_per_side': 0.0008, 'flat_cost': 0.25, 'logits_key': None, 'reward': 0.0, 'scale': 1.0, 'threshold': None, 'weights': (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)}`
- `nig_timenet_torch.workflow.settings.RunSettings(split)`: `SplitSettings(train_end='', val_end='', train_share=0.8, val_share=0.1, embargo_hours=0.0, max_rows=None, exclude_coins=(), cross_section=False, top_coins=None, train_stride=1, coin_channel=False, target_mode=None, entry_close_reg='abs_return', target_clip=None)` -> `SplitSettings(train_end='', val_end='', train_share=0.8, val_share=0.1, embargo_hours=0.0, max_rows=None, exclude_coins=(), cross_section=False, top_coins=None, train_stride=1, coin_channel=False, target_mode=None, entry_close_reg='abs_return', target_clip=None, target_center='median')`
- `nig_timenet_torch.workflow.settings.SplitSettings(target_center)`: `<new>` -> `'median'`
