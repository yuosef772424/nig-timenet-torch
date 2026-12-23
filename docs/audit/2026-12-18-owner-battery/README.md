# The owner's TF battery (main.ipynb port of the battery): code review and re-read plan (2026-12-18)

Run: `MyDrive/crypto/nig_timenet_runs/crypto_mod9e9l_am_d-model-256_dropout-0-25_encoder--transformer-_num-heads-8_
num-kv-heads-8_num-layers-6_susp-none` (TensorFlow, old project; the folder holds weights, checkpoints and logs only:
no prediction or battery table, so the reports cannot be re-read until the notebook saves its tables).

## Code review of the notebook's battery cell (pasted by the owner)
1. `limit_execution` ("REALISTIC EXECUTION - limit at mu") is the OLD rule fixed here as B-053: it pays `+|mu|`
   whenever the close passes mu, even when mu points AGAINST the trade's side (the side comes from the class head,
   mu from the regression head). A short row with mu > 0 "fills" whenever the close ends below mu and is paid |mu|:
   the 86.7 % fill and +20.8 % a trade of report 2. Every number of that section is invalid. Our battery replaced it
   with `take_profit_at_mu` (target only on the trade's side, reached on the realised extreme).
2. `trade_grid` / `_top_abs` rank by |mu| inside the class head's side, so "LONG top5 % |mu|" also takes long-called
   rows whose mu is strongly NEGATIVE (the two heads disagree): the strategy is not "the model's strongest longs".
3. `weekly_stability` groups by calendar DAY (its docstring says so); with windows 16 bars apart, TEST holds about 35
   distinct end times: "21 of 35 weeks" = 21 of 35 sample times, and the whole TEST rests on about 35 market moments
   (about 1,000 rows each). The 35,664-row counts overstate the evidence; only the day-block CIs account for it, and
   `market_neutral` prints n<50 because there are fewer than 50 periods.
4. The mirrored copies sit in the tables: they are not tradable rows, and with pairs the pooled IC measures only the
   odd (direction) part (the even part cancels).
5. VAL IC is negative in all four reports and falls as TEST rises (-0.002/+0.020, -0.028/+0.049, -0.055/+0.092,
   -0.039/+0.079): the versions differ mostly in a direction pattern that flips between the two periods.

## To re-read (owner action in main.ipynb, where the model is loaded)
```python
x = run_battery(model, val, test, info.model_tfs, plan.price_targets)
d = "/content/drive/MyDrive/crypto/nig_timenet_runs/<the run folder>"
x["val"].to_parquet(f"{d}/battery_table_val.parquet"); x["test"].to_parquet(f"{d}/battery_table_test.parquet")
```
(plus a boolean column marking the mirrored copies, if the signals carry one). Then
`python docs/audit/2026-12-18-owner-battery/check_tables.py VAL TEST OUT [--mirror-col NAME]`: the battery of this
project (the fixed sections) on all rows and on the real rows only, the IC month by month over VAL and TEST, and the
mirror consistency of the pairs.
