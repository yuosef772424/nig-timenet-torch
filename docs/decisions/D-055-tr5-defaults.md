# D-055 — Path labels (path_close) for a path-aware direction loss

Date: 2026-12-06
Owner decision: owner task 2026-12-06 (plan docs/plans/2026-12-06-modular-trainer.md, section 3.4 and step TR5; owner fixed K = 5 and recovery by close): path labels for a path-aware direction loss, built behind a switch that is off by default.
Why: the path-aware direction loss needs the closes of the K bars after the entry, which no artifact stores as labels; K > 0 builds them, 0 leaves every artifact, fingerprint and label end as it was.

## What changes behaviour
- `TargetSettings.path_bars` (default 0 = off): K > 0 adds `path_close` (n, K) and `path_bars` to the dataset and makes a
  window need max(horizon, K) gap-free future bars; with 0 nothing is added and the dataset is byte-equal (only the
  recorded `data_settings` and the repr of `DataSettings(targets)` carry the new key `path_bars: 0`).
- `add_path_labels` / `add_path_labels_artifact` / `path_returns` / `AssetWindows.path`: new functions and a new field, only
  used when path labels are asked for; `min_keep` 0.5 refuses an artifact that loses more than half its rows.
- A dataset with `path_bars` K > 0 has its label end (purge, time seal, max bar time) at ts + (max(horizon, K) + 1) bars.

- `nig_timenet_torch.data.path_labels.add_path_labels(min_keep)`: `<new>` -> `0.5`
- `nig_timenet_torch.data.path_labels.add_path_labels_artifact(min_keep)`: `<new>` -> `0.5`
- `nig_timenet_torch.data.path_labels.add_path_labels_artifact(overwrite)`: `<new>` -> `False`
- `nig_timenet_torch.data.settings.DataSettings(targets)`: `TargetSettings(targets=('high', 'low', 'close'), horizon=1, reg_target_mode='return', reg_target_scale=100.0, reg_target_clip=None, entry_close_reg='abs_return')` -> `TargetSettings(targets=('high', 'low', 'close'), horizon=1, reg_target_mode='return', reg_target_scale=100.0, reg_target_clip=None, entry_close_reg='abs_return', path_bars=0)`
- `nig_timenet_torch.data.settings.TargetSettings(path_bars)`: `<new>` -> `0`
- `nig_timenet_torch.data.windows.AssetWindows(path)`: `<new>` -> `None`
- `nig_timenet_torch.data.windows.path_returns(ok)`: `<new>` -> `None`
