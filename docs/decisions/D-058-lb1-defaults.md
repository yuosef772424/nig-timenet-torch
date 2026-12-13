# D-058 — Battery + check reports for the lab's DeepSeek token-LM runs (owner task 2026-12-12)

Date: 2026-12-12
Owner decision: owner message 2026-12-12: "create the battery reports for the latest DeepSeek models run in lab_runs, add a check report for some good ones, and build an updated version of the code to fit the model outputs"
Why: the lab's token-LM runs save `preds.parquet` (mu, sd, mu2, lp, time, coin; policy runs p_short / p_flat / p_long) and no label, so the battery could not read them; the adapter rebuilds the label from 1 h candles and was checked against the runs' own report.json (IC1, IC5, book5 SR/day equal to 7 digits)

## What changes behaviour
- All lines are NEW defaults of new functions (nothing existing changes behaviour):
  - `price_panel(coins=None)`: every candle file in the folder.
  - `run_battery_table(hold=1)`: the label is the next 4 h bar, the horizon of the lab's mu / sd.
  - `split_folds(n_val=3)`: VAL = folds 0-2, TEST = folds 3-6 (the lab has 7 disjoint test windows and no VAL predictions).
  - `run_one(check=False, tables=False)`: the check report and the large battery tables are opt-in.
  - `run_one(cost=0.0008, hold=1)`: the battery's own default cost per side and the 1-bar label.

- `nig_timenet_torch.eval.token_lm_adapter.price_panel(coins)`: `<new>` -> `None`
- `nig_timenet_torch.eval.token_lm_adapter.run_battery_table(hold)`: `<new>` -> `1`
- `nig_timenet_torch.eval.token_lm_adapter.split_folds(n_val)`: `<new>` -> `3`
- `nig_timenet_torch.workflow.lab_battery.run_one(check)`: `<new>` -> `False`
- `nig_timenet_torch.workflow.lab_battery.run_one(cost)`: `<new>` -> `0.0008`
- `nig_timenet_torch.workflow.lab_battery.run_one(hold)`: `<new>` -> `1`
- `nig_timenet_torch.workflow.lab_battery.run_one(tables)`: `<new>` -> `False`
