# Raw numbers of round 10 (H12 on the real panel: `relative` + `market` + `fixed3`, regime channel NATR_14), fold 0, d_model 128, lr 5e-5
Sources: `fold_000_seed_*/test_report.json`, `best_meta.json`, `battery_profit.json`, `fold_row.json` (router_stats) of Drive
`ce1-fx3_{t,g}_e30/out`; per-bin IC from `real_e5_tests.py` (routed) and the same bins applied to A0 by `real_bin_ic.py`.

| run | seed | close rank IC | best epoch / epochs | coverage | std mu | book net a trade | train / val loss at best |
|---|---|---|---|---|---|---|---|
| fx3 transformer (30 ep) | 0 / 1 | 0.0585 / 0.0530 | 19 / 20 of 30 | 0.862 / 0.861 | 0.217 / 0.221 | -0.143 / -0.148 % | 8.81 / 7.66, 8.78 / 7.68 |
| fx3 GRU (60 ep) | 0 / 1 | 0.0621 / 0.0697 | 39 / 51 of 60 | 0.847 / 0.853 | 0.190 / 0.256 | -0.136 / -0.150 % | 8.79 / 7.54, 8.74 / 7.54 |

TEST rows per volatility bin (edges from TRAIN): 0.136 / 0.214 / 0.650 (VAL 0.103 / 0.322 / 0.574).
Rank IC inside the bins (low / mid / high volatility), TEST, same rows for every run:

| run | seed 0 | seed 1 |
|---|---|---|
| fx3 transformer | 0.0702 / 0.0697 / 0.0531 | 0.0798 / 0.0474 / 0.0496 |
| A0 transformer 30 ep, same bins | 0.0907 / 0.0670 / 0.0559 | 0.0827 / 0.0708 / 0.0597 |
| fx3 GRU 60 ep | 0.1040 / 0.0597 / 0.0556 | 0.1123 / 0.0728 / 0.0606 |
| A0 GRU 30 ep, same bins | 0.1075 / 0.0647 / 0.0487 | 0.0898 / 0.0623 / 0.0634 |
| A0 GRU 50 ep, same bins | 0.0979 / 0.0684 / 0.0476 | 0.0907 / 0.0600 / 0.0623 |

The pooled IC recomputed from `panel_frame_test` reproduces the reports (0.0629 / 0.0645, 0.0595 / 0.0667, 0.0580 / 0.0654).
