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

- `nig_timenet_torch.workflow.settings.RunSettings(split)`: `SplitSettings(train_end='', val_end='', train_share=0.8, val_share=0.1, embargo_hours=0.0, max_rows=None, exclude_coins=(), cross_section=False, top_coins=None, coin_channel=False, target_mode=None, entry_close_reg='abs_return', target_clip=None)` -> `SplitSettings(train_end='', val_end='', train_share=0.8, val_share=0.1, embargo_hours=0.0, max_rows=None, exclude_coins=(), cross_section=False, top_coins=None, train_stride=1, coin_channel=False, target_mode=None, entry_close_reg='abs_return', target_clip=None)`
- `nig_timenet_torch.workflow.settings.SplitSettings(train_stride)`: `<new>` -> `1`
