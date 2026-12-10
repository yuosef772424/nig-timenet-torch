# Raw numbers of round 5 (real 4 h, fold 0, GRU trunk 4 layers d_model 128, 30 epochs, lr 5e-5), Drive `crypto/nig_timenet_runs/ce1-gru_{a0,c4nb}_e30/out`

Read from `fold_000_seed_*/test_report.json`, `best_meta.json`, `test_table.parquet` (std of `y_close`, share `y_close > 0`) and `battery_profit.json`.

| arm | seed | close rank IC TEST | best epoch / 30 | close 80 % coverage | std of mu | share up (realised 0.507) | close model book net a trade (always up -0.133 %) |
|---|---|---|---|---|---|---|---|
| GRU A0 | 0 | 0.0595 | 30 | 0.862 | 0.159 | 0.365 | -0.141 % |
| GRU A0 | 1 | 0.0667 | 29 | 0.851 | 0.161 | 0.723 | -0.118 % |
| GRU C4NB | 0 | 0.0476 | 30 | 0.280 | 0.620 | 0.289 | -0.152 % |
| GRU C4NB | 1 | 0.0081 | 30 | 0.283 | 0.757 | 0.709 | -0.165 % |

Summary over seeds (mean, sd): A0 close IC 0.0631 (0.0051), C4NB 0.0278 (0.0279); high / low rank IC A0 0.494 / 0.546,
C4NB 0.485 / 0.528. Transformer rounds (4b) for reference: A0 0.0629 / 0.0645, C4NB 0.0384 / 0.0252.
The router load was not computed in this round.
