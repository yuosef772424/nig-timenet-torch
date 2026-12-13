hold 5 bar(s) of 4 h, cost 0.0800% per side; IC / cov68 / ECE / CE are the check's pooled numbers over all 7 folds; the battery columns are TEST = folds 3-6.

| run | kind | IC [95% CI] | folds IC>0 | cov68 | ECE | CE | best-of-N (TEST) Sharpe | VAL-chosen verdict | long book CAGR | breadth-timing CAGR | account beats |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tokh5_z_w32_seed0 | z5 | +0.0307 [+0.0206, +0.0413] | 6/7 | 0.928 | 0.0464 | - | -0.027 (SHORT top5%) | fail | - | - | none |
| toklm_v3_nomtp_seed0 | return | +0.0001 [-0.0097, +0.0094] | 3/7 | 0.862 | 0.0018 | 6.8078 | +0.048 (LONG top5%) | fail | +0.6% | +2.2% | always long |
| toklm_v3_scale_coin_seed0 | return | +0.0298 [+0.0176, +0.0426] | 7/7 | 0.813 | 0.0033 | 6.8280 | +0.164 (LONG top5%) | fail | +6.7% | +6.6% | buy and hold,placebo p95,always long |
| toklm_v3_scale_seed0 | return | +0.0366 [+0.0240, +0.0506] | 7/7 | 0.817 | 0.0020 | 6.7497 | +0.399 (LONG top5%) | fail | +3.1% | +4.9% | buy and hold,always long |
| toklm_v3_scale_trail_seed0 | return | +0.0345 [+0.0207, +0.0482] | 5/7 | 0.768 | 0.0041 | 6.8805 | +0.019 (SHORT top5%) | fail | -25.0% | -21.9% | placebo p95 |
| toklm_v3_seed0 | return | +0.0058 [-0.0043, +0.0146] | 4/7 | 0.848 | 0.0020 | 6.7938 | +0.031 (SHORT top5%) | fail | +5.8% | +6.8% | buy and hold,always long |
| toklm_v3_w16_L12_seed0 | return | +0.0389 [+0.0260, +0.0522] | 6/7 | 0.812 | 0.0016 | 6.7464 | +0.196 (LONG top5%) | fail | +4.4% | +7.2% | buy and hold,always long |
| toklm_v3_w16_seed0 | return | +0.0365 [+0.0231, +0.0492] | 6/7 | 0.816 | 0.0019 | 6.7475 | +0.322 (LONG top5%) | fail | +6.3% | +12.9% | buy and hold,always long |
| toklm_v3_w64_L12_seed0 | return | +0.0093 [-0.0023, +0.0206] | 5/7 | 0.855 | 0.0026 | 6.8119 | +0.198 (LONG top5%) | fail | +0.9% | +4.5% | always long |
| tokpanel_all_w32_seed0 | z | +0.0298 [+0.0206, +0.0392] | 6/7 | 0.666 | 0.0470 | 6.8400 | -0.024 (SHORT top5%) | fail | - | - | none |
| tokpanel_z_w32_seed0 | z | +0.0388 [+0.0306, +0.0483] | 7/7 | 0.669 | 0.0468 | 6.8338 | -0.022 (LONG top5%) | fail | - | - | none |
| tokrl_panelz_exact_seed0 | policy | +0.0277 [+0.0164, +0.0400] | 7/7 | 0.871 | 0.0907 | - | -0.005 (LONG top5%) | fail | - | - | none |
| tokrl_panelz_grpo_seed0 | policy | +0.0565 [+0.0458, +0.0692] | 7/7 | 0.850 | 0.0425 | - | -0.021 (SHORT top5%) | fail | - | - | none |
