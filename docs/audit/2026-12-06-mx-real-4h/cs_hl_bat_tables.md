# CS / HL / battery tables from logs_bat (mechanical extraction, no judgement)

Source: Drive folder `logs_bat` (id 138yZHN3OsSGB7DGvxkM9ohau-ppICA2g). Readers: `readers/cs_heads.py`, `readers/hl_heads.py`. `cs_y365.txt` and `hl_y365.txt` are not included (already read by the lead). SR/day = the `sharpe` value printed on each book line. Numbers are copied as printed; the HL "mean" columns are arithmetic means over the folds listed in the file, computed here (4 decimals). "-" = not present in the file.

## 1. inventory.txt (verbatim)

```
modular-rolling-h24-001 folds 7 seeds@fold0 2 ckpt 14
modular-rolling-h24-001_runtimeA_partial folds 1 seeds@fold0 2 ckpt 2
modular-rolling-h25s-001 folds 7 seeds@fold0 2 ckpt 14
modular-rolling-h25s-001_runtimeA_partial folds 1 seeds@fold0 2 ckpt 3
modular-rolling-j1-001 folds 7 seeds@fold0 2 ckpt 14
modular-rolling-j2-001 folds 7 seeds@fold0 2 ckpt 14
modular-rolling-l128-001 folds 7 seeds@fold0 2 ckpt 7
modular-rolling-m1-001 folds 1 seeds@fold0 2 ckpt 2
modular-rolling-m2-001 folds 1 seeds@fold0 2 ckpt 2
modular-rolling-r7-001 folds 1 seeds@fold0 1 ckpt 2
modular-rolling-r8-001 folds 1 seeds@fold0 1 ckpt 2
modular-rolling-r9-001 folds 1 seeds@fold0 1 ckpt 2
modular-rolling-w1-001 folds 7 seeds@fold0 2 ckpt 14
modular-rolling-w2-001 folds 7 seeds@fold0 2 ckpt 14
modular-rolling-w2b-001 folds 7 seeds@fold0 2 ckpt 14
modular-rolling-w2w-001 folds 2 seeds@fold0 2 ckpt 14
modular-rolling-w2w-002 folds 0 seeds@fold0 2 ckpt 2
modular-rolling-w3-001 folds 7 seeds@fold0 2 ckpt 14
modular-rolling-y128-001 folds 7 seeds@fold0 2 ckpt 14
modular-rolling-y365-001 folds 7 seeds@fold0 2 ckpt 14
modular-rolling-y365addstd-001 folds 3 seeds@fold0 3 ckpt 9
modular-rolling-y365addstdrms-001 folds 3 seeds@fold0 3 ckpt 9
modular-rolling-y365b-001 folds 7 seeds@fold0 2 ckpt 14
modular-rolling-y365c-001 folds 7 seeds@fold0 2 ckpt 14
modular-rolling-y365d-001 folds 7 seeds@fold0 2 ckpt 14
modular-rolling-y365e0ple2-001 folds 1 seeds@fold0 1 ckpt 1
modular-rolling-y365e0wrms-001 folds 1 seeds@fold0 3 ckpt 3
modular-rolling-y365e0wrmsple-001 folds 1 seeds@fold0 3 ckpt 3
modular-rolling-y365e0wstd-001 folds 1 seeds@fold0 3 ckpt 3
modular-rolling-y365e0wstdple-001 folds 1 seeds@fold0 3 ckpt 3
modular-rolling-y365e0wstdslot-001 folds 1 seeds@fold0 3 ckpt 3
modular-rolling-y365full-001 folds 7 seeds@fold0 8 ckpt 64
modular-rolling-y365gru0-001 folds 1 seeds@fold0 8 ckpt 8
modular-rolling-y365gru-001 folds 5 seeds@fold0 2 ckpt 14
modular-rolling-y365h10-001 folds 7 seeds@fold0 2 ckpt 14
modular-rolling-y365h20-001 folds 7 seeds@fold0 2 ckpt 14
modular-rolling-y365ple-001 folds 7 seeds@fold0 2 ckpt 14
modular-rolling-y365r1s8-001 folds 7 seeds@fold0 2 ckpt 14
modular-rolling-y365r1s8b-001 folds 7 seeds@fold0 2 ckpt 14
modular-rolling-y365r2s8-001 folds 7 seeds@fold0 2 ckpt 14
modular-rolling-y365r2s8b-001 folds 7 seeds@fold0 2 ckpt 14
modular-rolling-y365r3s8-001 folds 4 seeds@fold0 2 ckpt 14
modular-rolling-y365r3s8b-001 folds 3 seeds@fold0 2 ckpt 14
modular-rolling-y365s8-001 folds 7 seeds@fold0 2 ckpt 14
modular-rolling-y365s8b-001 folds 7 seeds@fold0 2 ckpt 14
modular-rolling-y365slot-001 folds 7 seeds@fold0 2 ckpt 14
modular-rolling-y365wd-001 folds 7 seeds@fold0 8 ckpt 64
modular-rolling-y365ws8-001 folds 7 seeds@fold0 2 ckpt 14
modular-rolling-y365wstd-001 folds 7 seeds@fold0 2 ckpt 14
modular-rolling-y365wta-001 folds 5 seeds@fold0 8 ckpt 44
modular-rolling-y365wtan-001 folds 5 seeds@fold0 8 ckpt 40
modular-rolling-y365x1s8-001 folds 7 seeds@fold0 2 ckpt 14
modular-rolling-y365x1s8b-001 folds 7 seeds@fold0 2 ckpt 14
modular-rolling-y365xes8-001 folds 6 seeds@fold0 2 ckpt 14
modular-rolling-y365xes8b-001 folds 6 seeds@fold0 2 ckpt 14
```

## 2. CS table, ensemble unit only ("== pooled ens")

| model | seeds | E5 SR/day | E5 Calmar | E5 folds>0 | F_conf SR | O_conf SR | F_sigma SR | O_sigma SR | F_epi SR | O_epi SR | F_alea SR | O_alea SR | O_conf Calmar |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| h24 | 2 | 0.081 | 1.29 | 6/7 | 0.056 | 0.076 | 0.069 | 0.071 | 0.072 | 0.070 | 0.069 | 0.071 | 1.51 |
| h25s | 2 | 0.047 | 0.58 | 5/7 | 0.020 | 0.059 | 0.017 | 0.060 | 0.026 | 0.054 | 0.033 | 0.049 | 0.93 |
| j1 | 2 | 0.055 | 0.45 | 6/7 | 0.066 | 0.029 | 0.044 | 0.045 | 0.045 | 0.045 | 0.058 | 0.034 | 0.31 |
| j2 | 2 | 0.030 | 0.31 | 6/7 | 0.017 | 0.032 | 0.016 | 0.033 | 0.019 | 0.031 | 0.005 | 0.040 | 0.52 |
| w1 | 2 | 0.052 | 0.41 | 5/7 | 0.060 | 0.027 | 0.073 | 0.019 | 0.072 | 0.021 | 0.082 | 0.007 | 0.20 |
| w2 | 2 | 0.061 | 0.69 | 6/7 | 0.038 | 0.061 | 0.067 | 0.047 | 0.069 | 0.046 | 0.058 | 0.050 | 0.98 |
| w2b | 2 | 0.051 | 0.65 | 6/7 | -0.005 | 0.074 | 0.007 | 0.066 | 0.008 | 0.067 | 0.007 | 0.068 | 1.71 |
| w3 | 2 | 0.081 | 0.76 | 6/7 | 0.054 | 0.074 | 0.078 | 0.061 | 0.083 | 0.059 | 0.079 | 0.057 | 1.07 |
| y128 | 2 | 0.085 | 1.31 | 6/7 | 0.043 | 0.074 | 0.014 | 0.092 | 0.019 | 0.089 | 0.024 | 0.089 | 1.14 |
| y365addstd | 3 | 0.103 | 1.60 | 2/3 | 0.057 | 0.105 | 0.071 | 0.098 | 0.074 | 0.096 | 0.061 | 0.105 | 1.63 |
| y365addstdrms | 3 | 0.088 | 1.43 | 2/3 | 0.043 | 0.096 | 0.031 | 0.103 | 0.031 | 0.103 | 0.029 | 0.105 | 1.56 |
| y365c | 2 | 0.063 | 0.95 | 6/7 | 0.021 | 0.064 | 0.033 | 0.061 | 0.041 | 0.057 | 0.034 | 0.059 | 1.41 |
| y365d | 2 | 0.086 | 2.02 | 7/7 | 0.010 | 0.098 | 0.028 | 0.091 | 0.028 | 0.091 | 0.058 | 0.074 | 2.59 |
| y365full | 8 | 0.087 | 2.09 | 7/7 | 0.061 | 0.075 | 0.063 | 0.077 | 0.056 | 0.081 | 0.068 | 0.072 | 1.89 |
| y365h10 | 2 | 0.041 | 0.61 | 7/7 | 0.037 | 0.038 | 0.036 | 0.036 | 0.033 | 0.038 | 0.038 | 0.038 | 0.44 |
| y365h20 | 2 | 0.047 | 0.90 | 5/7 | 0.042 | 0.044 | 0.037 | 0.047 | 0.035 | 0.048 | 0.034 | 0.047 | 0.67 |
| y365ple | 2 | 0.081 | 0.91 | 6/7 | 0.050 | 0.070 | 0.031 | 0.081 | 0.035 | 0.079 | 0.026 | 0.085 | 1.68 |
| y365r1s8 | 2 | 0.074 | 0.62 | 6/7 | 0.059 | 0.049 | 0.036 | 0.071 | 0.032 | 0.074 | 0.029 | 0.076 | 0.52 |
| y365r1s8b | 2 | 0.079 | 0.62 | 6/7 | 0.052 | 0.064 | 0.029 | 0.083 | 0.023 | 0.087 | 0.055 | 0.063 | 0.85 |
| y365r2s8 | 2 | 0.060 | 0.89 | 6/7 | 0.068 | 0.045 | 0.052 | 0.059 | 0.040 | 0.066 | 0.055 | 0.056 | 1.01 |
| y365r2s8b | 2 | 0.041 | 0.61 | 5/7 | 0.046 | 0.031 | 0.019 | 0.053 | 0.014 | 0.057 | 0.011 | 0.058 | 0.37 |
| y365s8 | 2 | 0.118 | 1.94 | 6/7 | 0.102 | 0.083 | 0.076 | 0.108 | 0.059 | 0.119 | 0.076 | 0.106 | 1.21 |
| y365s8b | 2 | 0.054 | 0.56 | 6/7 | 0.032 | 0.053 | 0.030 | 0.054 | 0.029 | 0.055 | 0.028 | 0.056 | 0.59 |
| y365slot | 2 | 0.088 | 1.12 | 6/7 | 0.072 | 0.060 | 0.044 | 0.082 | 0.041 | 0.084 | 0.056 | 0.073 | 1.13 |
| y365wd | 8 | 0.098 | 2.45 | 7/7 | 0.057 | 0.087 | 0.065 | 0.086 | 0.064 | 0.087 | 0.060 | 0.088 | 2.08 |
| y365ws8 | 2 | 0.022 | 0.24 | 3/7 | -0.044 | 0.059 | -0.002 | 0.030 | 0.001 | 0.028 | -0.006 | 0.034 | 0.79 |
| y365wstd | 2 | 0.020 | 0.22 | 3/7 | 0.007 | 0.032 | -0.005 | 0.044 | -0.022 | 0.067 | 0.013 | 0.027 | 0.29 |

Models in table: 27

## 3. CS per-seed counts: seeds whose F (resp. O) SR/day is greater than that seed's own E5 SR/day (k/n, n = seed units)

| model | F conf | F sigma | F epi | F alea | O conf | O sigma | O epi | O alea |
|---|---|---|---|---|---|---|---|---|
| h24 | 0/2 | 0/2 | 0/2 | 0/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| h25s | 0/2 | 0/2 | 0/2 | 0/2 | 1/2 | 2/2 | 2/2 | 2/2 |
| j1 | 2/2 | 0/2 | 0/2 | 1/2 | 0/2 | 0/2 | 0/2 | 0/2 |
| j2 | 1/2 | 1/2 | 1/2 | 0/2 | 0/2 | 1/2 | 1/2 | 2/2 |
| w1 | 0/2 | 2/2 | 2/2 | 2/2 | 0/2 | 0/2 | 0/2 | 0/2 |
| w2 | 0/2 | 0/2 | 1/2 | 0/2 | 1/2 | 0/2 | 0/2 | 1/2 |
| w2b | 0/2 | 0/2 | 0/2 | 0/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| w3 | 0/2 | 1/2 | 1/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 |
| y128 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 2/2 | 1/2 | 1/2 |
| y365addstd | 0/3 | 0/3 | 0/3 | 1/3 | 1/3 | 1/3 | 1/3 | 2/3 |
| y365addstdrms | 0/3 | 0/3 | 0/3 | 0/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| y365c | 0/2 | 0/2 | 0/2 | 0/2 | 1/2 | 1/2 | 1/2 | 1/2 |
| y365d | 0/2 | 0/2 | 0/2 | 0/2 | 2/2 | 1/2 | 1/2 | 1/2 |
| y365full | 0/8 | 0/8 | 0/8 | 0/8 | 4/8 | 3/8 | 1/8 | 3/8 |
| y365h10 | 0/2 | 0/2 | 0/2 | 0/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| y365h20 | 0/2 | 0/2 | 0/2 | 0/2 | 1/2 | 2/2 | 2/2 | 2/2 |
| y365ple | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 1/2 | 1/2 | 0/2 |
| y365r1s8 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 1/2 | 1/2 | 1/2 |
| y365r1s8b | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 |
| y365r2s8 | 1/2 | 0/2 | 0/2 | 0/2 | 1/2 | 2/2 | 2/2 | 2/2 |
| y365r2s8b | 1/2 | 0/2 | 1/2 | 0/2 | 1/2 | 2/2 | 2/2 | 2/2 |
| y365s8 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 1/2 | 2/2 | 1/2 |
| y365s8b | 0/2 | 0/2 | 0/2 | 0/2 | 1/2 | 1/2 | 1/2 | 2/2 |
| y365slot | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 1/2 | 1/2 | 1/2 |
| y365wd | 0/8 | 0/8 | 0/8 | 0/8 | 4/8 | 5/8 | 4/8 | 4/8 |
| y365ws8 | 0/2 | 1/2 | 1/2 | 1/2 | 1/2 | 0/2 | 0/2 | 0/2 |
| y365wstd | 1/2 | 0/2 | 0/2 | 0/2 | 1/2 | 2/2 | 2/2 | 2/2 |

Models in table: 27

## 4. HL table (ensemble rows; IC columns are means over the folds present in the file)

| model | folds | ens IC high | ens IC low | ens IC range | ens sigma-vs-range IC | range beats sigma (ens) | E5 SR/day | F_asym SR/day | O_asym SR/day |
|---|---|---|---|---|---|---|---|---|---|
| h24 | 7 | +0.3141 | +0.3754 | +0.6903 | -0.2395 | 7/7 | 0.081 | 0.073 | 0.080 |
| h25s | 7 | +0.3104 | +0.3771 | +0.6878 | -0.1575 | 7/7 | 0.047 | 0.055 | 0.045 |
| j1 | 7 | +0.3256 | +0.3883 | +0.6889 | -0.1633 | 7/7 | 0.055 | 0.057 | 0.044 |
| j2 | 7 | +0.3031 | +0.3644 | +0.6848 | -0.0795 | 7/7 | 0.030 | 0.035 | 0.024 |
| l128 | 0 | - | - | - | - | - | - | - | - |
| w1 | 7 | +0.3158 | +0.3768 | +0.6928 | -0.1682 | 7/7 | 0.052 | 0.057 | 0.040 |
| w2 | 7 | +0.3158 | +0.3768 | +0.6928 | -0.1682 | 7/7 | 0.061 | 0.064 | 0.055 |
| w2b | 7 | +0.3169 | +0.3825 | +0.6982 | -0.1549 | 7/7 | 0.051 | 0.061 | 0.039 |
| w3 | 7 | +0.3158 | +0.3768 | +0.6928 | -0.1682 | 7/7 | 0.081 | 0.072 | 0.081 |
| y128 | 7 | +0.3032 | +0.3688 | +0.6889 | -0.0854 | 7/7 | 0.085 | 0.081 | 0.060 |
| y365addstd | 3 | +0.3092 | +0.3752 | +0.6868 | -0.1361 | 3/3 | 0.103 | 0.095 | 0.101 |
| y365addstdrms | 3 | +0.3037 | +0.3655 | +0.6844 | -0.2092 | 3/3 | 0.088 | 0.107 | 0.066 |
| y365c | 7 | +0.3097 | +0.3754 | +0.6944 | -0.1588 | 7/7 | 0.063 | 0.067 | 0.047 |
| y365d | 7 | +0.3148 | +0.3799 | +0.6982 | -0.1827 | 7/7 | 0.086 | 0.084 | 0.073 |
| y365full | 7 | +0.3191 | +0.3873 | +0.7026 | -0.1940 | 7/7 | 0.087 | 0.089 | 0.072 |
| y365h10 | 7 | +0.3129 | +0.3752 | +0.6945 | -0.1959 | 7/7 | 0.041 | 0.036 | 0.043 |
| y365h20 | 7 | +0.3145 | +0.3762 | +0.6956 | -0.1835 | 7/7 | 0.047 | 0.052 | 0.041 |
| y365ple | 7 | +0.2934 | +0.3707 | +0.6845 | -0.1969 | 7/7 | 0.081 | 0.064 | 0.081 |
| y365r1s8 | 7 | +0.2449 | +0.3529 | +0.6517 | +0.0374 | 7/7 | 0.074 | 0.028 | 0.094 |
| y365r1s8b | 7 | +0.2725 | +0.3649 | +0.6801 | -0.0334 | 7/7 | 0.079 | 0.044 | 0.089 |
| y365r2s8 | 7 | +0.2449 | +0.3529 | +0.6517 | +0.0374 | 7/7 | 0.060 | 0.057 | 0.057 |
| y365r2s8b | 7 | +0.2725 | +0.3649 | +0.6801 | -0.0334 | 7/7 | 0.041 | 0.060 | 0.024 |
| y365s8 | 7 | +0.2449 | +0.3529 | +0.6517 | +0.0374 | 7/7 | 0.118 | 0.101 | 0.103 |
| y365s8b | 7 | +0.2725 | +0.3649 | +0.6801 | -0.0334 | 7/7 | 0.054 | 0.051 | 0.044 |
| y365slot | 7 | +0.2945 | +0.3675 | +0.6831 | -0.1858 | 7/7 | 0.088 | 0.087 | 0.073 |
| y365wd | 7 | +0.3105 | +0.3787 | +0.6966 | -0.1676 | 7/7 | 0.098 | 0.083 | 0.094 |
| y365ws8 | 7 | +0.2129 | +0.2835 | +0.5800 | +0.1746 | 7/7 | 0.022 | 0.025 | 0.012 |
| y365wstd | 2 | +0.3101 | +0.3481 | +0.6510 | +0.1241 | - | - | - | - |

Models in table: 28

## 5. Files that are empty, truncated or contain a Python traceback

- `cs_l128.txt`: 0 bytes (empty; the Drive download returned no content).

`cs_y365x1s8.txt` (3649 bytes; contains a Python traceback); last 5 lines:

```
        path_or_handle, mode, is_text=False, storage_options=storage_options
    )
  File "/content/nig_venv/lib/python3.13/site-packages/pandas/io/common.py", line 939, in get_handle
    handle = open(handle, ioargs.mode)
FileNotFoundError: [Errno 2] No such file or directory: '/content/drive/MyDrive/crypto/nig_timenet_runs/modular-rolling-y365x1s8-001/out/fold_001_seed_1/test_table.parquet'
```

`hl_l128.txt` (99 bytes; 99 bytes, no "== pooled ens" section); last 5 lines:

```
== (a) per-timestamp rank IC of the high / low heads, per fold
== (b) F_asym on E5 (hold 5, maker)
```

`hl_y365wstd.txt` (2815 bytes; contains a Python traceback); last 5 lines:

```
        path_or_handle, mode, is_text=False, storage_options=storage_options
    )
  File "/content/nig_venv/lib/python3.13/site-packages/pandas/io/common.py", line 939, in get_handle
    handle = open(handle, ioargs.mode)
FileNotFoundError: [Errno 2] No such file or directory: '/content/drive/MyDrive/crypto/nig_timenet_runs/modular-rolling-y365wstd-001/out/fold_002_seed_0/panel_frame_test.parquet'
```

Files of normal size but with fewer folds: `cs_y365addstd.txt`, `cs_y365addstdrms.txt`, `hl_y365addstd.txt`, `hl_y365addstdrms.txt` (inventory shows 3 folds for these studies).

## 6. Battery (Round BAT)

### done.txt (verbatim)

```
modular-rolling-y365s8-001 done rc=1 21:50
modular-rolling-y365c-001 done rc=0 21:59
modular-rolling-y365s8b-001 done rc=0 22:02
modular-rolling-y365h10-001 done rc=0 22:12
modular-rolling-y365xes8-001 done rc=1 22:12
modular-rolling-y365h20-001 done rc=0 22:15
modular-rolling-y365xes8b-001 done rc=1 22:16
```

### done_cshl_cpu.txt (verbatim)

```
cshl h24 done 22:02
cshl h25s done 22:02
cshl j2 done 22:03
cshl l128 done 22:03
cshl j1 done 22:03
cshl w2 done 22:05
cshl w1 done 22:05
cshl w2b done 22:07
cshl w3 done 22:07
cshl y365addstd done 22:08
cshl y128 done 22:09
cshl y365addstdrms done 22:09
cshl y365c done 22:09
cshl y365d done 22:10
cshl y365h10 done 22:11
cshl y365h20 done 22:12
cshl y365ple done 22:14
cshl y365full done 22:15
cshl y365r1s8 done 22:16
cshl y365r1s8b done 22:17
cshl y365r2s8 done 22:18
cshl y365r2s8b done 22:19
cshl y365s8 done 22:19
cshl y365s8b done 22:20
cshl y365slot done 22:21
cshl y365wd done 22:22
cshl y365ws8 done 22:24
```

### modular-rolling-y365c-001

Last 8 lines of `restore_log.txt` (verbatim):

```
fold_005_seed_4: check max |diff| of every float column 5.84e-04 on 23989 rows
fold_005_seed_4: BEST: SHORT top5%  Sharpe=-0.054  PF=0.85  n=391  avg=-0.1139% | الحكم: غير قابل للتداول
fold_005_seed_5: check max |diff| of every float column 6.49e-04 on 23989 rows
fold_005_seed_5: BEST: SHORT top5%  Sharpe=-0.047  PF=0.86  n=432  avg=-0.1135% | الحكم: غير قابل للتداول
fold_006_seed_4: check max |diff| of every float column 4.73e-04 on 23989 rows
fold_006_seed_4: BEST: SHORT top20%  Sharpe=-0.065  PF=0.83  n=1,277  avg=-0.1360% | الحكم: غير قابل للتداول
fold_006_seed_5: check max |diff| of every float column 3.03e-04 on 23989 rows
fold_006_seed_5: BEST: SHORT top20%  Sharpe=-0.081  PF=0.78  n=1,726  avg=-0.1826% | الحكم: غير قابل للتداول
```

| study | fold_seed | BEST line |
|---|---|---|
| y365c | fold_000_seed_4 | SHORT top5%  Sharpe=-0.039  PF=0.89  n=515  avg=-0.0980% \| الحكم: غير قابل للتداول |
| y365c | fold_000_seed_5 | SHORT top5%  Sharpe=-0.007  PF=0.98  n=482  avg=-0.0207% \| الحكم: غير قابل للتداول |
| y365c | fold_001_seed_4 | LONG top10%  Sharpe=-0.026  PF=0.92  n=1,253  avg=-0.0406% \| الحكم: غير قابل للتداول |
| y365c | fold_001_seed_5 | LONG top5%  Sharpe=+0.003  PF=1.01  n=565  avg=+0.0061% \| الحكم: غير قابل للتداول |
| y365c | fold_002_seed_4 | LONG top20%  Sharpe=-0.015  PF=0.95  n=1,788  avg=-0.0321% \| الحكم: غير قابل للتداول |
| y365c | fold_002_seed_5 | LONG top20%  Sharpe=-0.022  PF=0.93  n=2,061  avg=-0.0494% \| الحكم: غير قابل للتداول |
| y365c | fold_003_seed_4 | LONG top20%  Sharpe=+0.022  PF=1.07  n=2,201  avg=+0.0515% \| الحكم: غير قابل للتداول |
| y365c | fold_003_seed_5 | LONG top5%  Sharpe=+0.046  PF=1.16  n=491  avg=+0.1183% \| الحكم: غير قابل للتداول |
| y365c | fold_004_seed_4 | LONG top5%  Sharpe=-0.018  PF=0.95  n=788  avg=-0.0372% \| الحكم: غير قابل للتداول |
| y365c | fold_004_seed_5 | SHORT top5%  Sharpe=+0.022  PF=1.07  n=327  avg=+0.0483% \| الحكم: غير قابل للتداول |
| y365c | fold_005_seed_4 | SHORT top5%  Sharpe=-0.054  PF=0.85  n=391  avg=-0.1139% \| الحكم: غير قابل للتداول |
| y365c | fold_005_seed_5 | SHORT top5%  Sharpe=-0.047  PF=0.86  n=432  avg=-0.1135% \| الحكم: غير قابل للتداول |
| y365c | fold_006_seed_4 | SHORT top20%  Sharpe=-0.065  PF=0.83  n=1,277  avg=-0.1360% \| الحكم: غير قابل للتداول |
| y365c | fold_006_seed_5 | SHORT top20%  Sharpe=-0.081  PF=0.78  n=1,726  avg=-0.1826% \| الحكم: غير قابل للتداول |

### modular-rolling-y365s8-001

Last 8 lines of `restore_log.txt` (verbatim):

```
fold_000_seed_1: check max |diff| of every float column 7.02e-04 on 23989 rows
fold_000_seed_1: BEST: LONG top10%  Sharpe=+0.003  PF=1.01  n=1,908  avg=+0.0062% | الحكم: غير قابل للتداول
fold_001_seed_0: check max |diff| of every float column 6.65e-04 on 23989 rows
fold_001_seed_0: BEST: LONG top10%  Sharpe=-0.005  PF=0.98  n=1,317  avg=-0.0108% | الحكم: غير قابل للتداول
fold_001_seed_1: check max |diff| of every float column 2.97e-04 on 23989 rows
fold_001_seed_1: BEST: LONG top5%  Sharpe=+0.018  PF=1.06  n=738  avg=+0.0341% | الحكم: غير قابل للتداول
fold_002_seed_0: check max |diff| of every float column 1.14e-03 on 23989 rows
fold_002_seed_0: the restored model does not reproduce the saved test table (diff 0.0011444091796875)
```

| study | fold_seed | BEST line |
|---|---|---|
| y365s8 | fold_000_seed_0 | SHORT top5%  Sharpe=+0.008  PF=1.02  n=371  avg=+0.0181% \| الحكم: غير قابل للتداول |
| y365s8 | fold_000_seed_1 | LONG top10%  Sharpe=+0.003  PF=1.01  n=1,908  avg=+0.0062% \| الحكم: غير قابل للتداول |
| y365s8 | fold_001_seed_0 | LONG top10%  Sharpe=-0.005  PF=0.98  n=1,317  avg=-0.0108% \| الحكم: غير قابل للتداول |
| y365s8 | fold_001_seed_1 | LONG top5%  Sharpe=+0.018  PF=1.06  n=738  avg=+0.0341% \| الحكم: غير قابل للتداول |

### modular-rolling-y365s8b-001

Last 8 lines of `restore_log.txt` (verbatim):

```
fold_005_seed_2: check max |diff| of every float column 4.21e-04 on 23989 rows
fold_005_seed_2: BEST: SHORT top20%  Sharpe=-0.040  PF=0.89  n=2,630  avg=-0.0741% | الحكم: غير قابل للتداول
fold_005_seed_3: check max |diff| of every float column 8.01e-05 on 23989 rows
fold_005_seed_3: BEST: LONG top5%  Sharpe=-0.039  PF=0.89  n=533  avg=-0.1093% | الحكم: غير قابل للتداول
fold_006_seed_2: check max |diff| of every float column 4.15e-04 on 23989 rows
fold_006_seed_2: BEST: LONG top10%  Sharpe=-0.063  PF=0.83  n=1,089  avg=-0.1188% | الحكم: غير قابل للتداول
fold_006_seed_3: check max |diff| of every float column 1.67e-04 on 23989 rows
fold_006_seed_3: BEST: SHORT top5%  Sharpe=-0.075  PF=0.79  n=710  avg=-0.1559% | الحكم: غير قابل للتداول
```

| study | fold_seed | BEST line |
|---|---|---|
| y365s8b | fold_000_seed_2 | LONG top5%  Sharpe=+0.013  PF=1.04  n=877  avg=+0.0226% \| الحكم: غير قابل للتداول |
| y365s8b | fold_000_seed_3 | SHORT top5%  Sharpe=+0.063  PF=1.22  n=336  avg=+0.1216% \| الحكم: هامشي - يحتاج تحقق |
| y365s8b | fold_001_seed_2 | LONG top5%  Sharpe=+0.007  PF=1.02  n=636  avg=+0.0132% \| الحكم: غير قابل للتداول |
| y365s8b | fold_001_seed_3 | LONG top5%  Sharpe=-0.009  PF=0.97  n=646  avg=-0.0171% \| الحكم: غير قابل للتداول |
| y365s8b | fold_002_seed_2 | SHORT top10%  Sharpe=-0.033  PF=0.90  n=1,123  avg=-0.0745% \| الحكم: غير قابل للتداول |
| y365s8b | fold_002_seed_3 | LONG top10%  Sharpe=-0.042  PF=0.88  n=1,186  avg=-0.0927% \| الحكم: غير قابل للتداول |
| y365s8b | fold_003_seed_2 | LONG top5%  Sharpe=+0.016  PF=1.06  n=554  avg=+0.0521% \| الحكم: غير قابل للتداول |
| y365s8b | fold_003_seed_3 | LONG top5%  Sharpe=+0.061  PF=1.20  n=541  avg=+0.1713% \| الحكم: هامشي - يحتاج تحقق |
| y365s8b | fold_004_seed_2 | SHORT top5%  Sharpe=-0.021  PF=0.94  n=593  avg=-0.0435% \| الحكم: غير قابل للتداول |
| y365s8b | fold_004_seed_3 | LONG top5%  Sharpe=-0.030  PF=0.91  n=558  avg=-0.0646% \| الحكم: غير قابل للتداول |
| y365s8b | fold_005_seed_2 | SHORT top20%  Sharpe=-0.040  PF=0.89  n=2,630  avg=-0.0741% \| الحكم: غير قابل للتداول |
| y365s8b | fold_005_seed_3 | LONG top5%  Sharpe=-0.039  PF=0.89  n=533  avg=-0.1093% \| الحكم: غير قابل للتداول |
| y365s8b | fold_006_seed_2 | LONG top10%  Sharpe=-0.063  PF=0.83  n=1,089  avg=-0.1188% \| الحكم: غير قابل للتداول |
| y365s8b | fold_006_seed_3 | SHORT top5%  Sharpe=-0.075  PF=0.79  n=710  avg=-0.1559% \| الحكم: غير قابل للتداول |

### modular-rolling-y365h10-001

Last 8 lines of `restore_log.txt` (verbatim):

```
fold_005_seed_0: check max |diff| of every float column 4.14e-04 on 23874 rows
fold_005_seed_0: BEST: SHORT top5%  Sharpe=-0.044  PF=0.87  n=766  avg=-0.1308% | الحكم: غير قابل للتداول
fold_005_seed_1: check max |diff| of every float column 5.20e-04 on 23874 rows
fold_005_seed_1: BEST: SHORT top20%  Sharpe=-0.069  PF=0.80  n=2,308  avg=-0.1635% | الحكم: غير قابل للتداول
fold_006_seed_0: check max |diff| of every float column 4.70e-04 on 23874 rows
fold_006_seed_0: BEST: SHORT top5%  Sharpe=-0.003  PF=0.99  n=557  avg=-0.0069% | الحكم: غير قابل للتداول
fold_006_seed_1: check max |diff| of every float column 5.28e-04 on 23874 rows
fold_006_seed_1: BEST: SHORT top5%  Sharpe=-0.020  PF=0.94  n=708  avg=-0.0464% | الحكم: غير قابل للتداول
```

| study | fold_seed | BEST line |
|---|---|---|
| y365h10 | fold_000_seed_0 | SHORT top5%  Sharpe=+0.017  PF=1.05  n=641  avg=+0.0411% \| الحكم: غير قابل للتداول |
| y365h10 | fold_000_seed_1 | SHORT top5%  Sharpe=-0.004  PF=0.99  n=538  avg=-0.0096% \| الحكم: غير قابل للتداول |
| y365h10 | fold_001_seed_0 | LONG top5%  Sharpe=+0.108  PF=1.43  n=506  avg=+0.1931% \| الحكم: قابل للتداول نظرياً (Sharpe>0.10) |
| y365h10 | fold_001_seed_1 | LONG top5%  Sharpe=+0.007  PF=1.02  n=555  avg=+0.0128% \| الحكم: غير قابل للتداول |
| y365h10 | fold_002_seed_0 | SHORT top5%  Sharpe=-0.029  PF=0.92  n=696  avg=-0.0715% \| الحكم: غير قابل للتداول |
| y365h10 | fold_002_seed_1 | SHORT top5%  Sharpe=+0.001  PF=1.00  n=709  avg=+0.0026% \| الحكم: غير قابل للتداول |
| y365h10 | fold_003_seed_0 | LONG top10%  Sharpe=+0.002  PF=1.01  n=1,422  avg=+0.0059% \| الحكم: غير قابل للتداول |
| y365h10 | fold_003_seed_1 | LONG top10%  Sharpe=+0.036  PF=1.13  n=1,350  avg=+0.0928% \| الحكم: غير قابل للتداول |
| y365h10 | fold_004_seed_0 | SHORT top10%  Sharpe=-0.051  PF=0.86  n=775  avg=-0.1106% \| الحكم: غير قابل للتداول |
| y365h10 | fold_004_seed_1 | SHORT top5%  Sharpe=-0.040  PF=0.90  n=429  avg=-0.0778% \| الحكم: غير قابل للتداول |
| y365h10 | fold_005_seed_0 | SHORT top5%  Sharpe=-0.044  PF=0.87  n=766  avg=-0.1308% \| الحكم: غير قابل للتداول |
| y365h10 | fold_005_seed_1 | SHORT top20%  Sharpe=-0.069  PF=0.80  n=2,308  avg=-0.1635% \| الحكم: غير قابل للتداول |
| y365h10 | fold_006_seed_0 | SHORT top5%  Sharpe=-0.003  PF=0.99  n=557  avg=-0.0069% \| الحكم: غير قابل للتداول |
| y365h10 | fold_006_seed_1 | SHORT top5%  Sharpe=-0.020  PF=0.94  n=708  avg=-0.0464% \| الحكم: غير قابل للتداول |

### modular-rolling-y365h20-001

Last 8 lines of `restore_log.txt` (verbatim):

```
fold_005_seed_0: check max |diff| of every float column 5.55e-04 on 23644 rows
fold_005_seed_0: BEST: SHORT top20%  Sharpe=-0.102  PF=0.72  n=2,253  avg=-0.2360% | الحكم: غير قابل للتداول
fold_005_seed_1: check max |diff| of every float column 5.18e-04 on 23644 rows
fold_005_seed_1: BEST: SHORT top20%  Sharpe=-0.065  PF=0.81  n=2,199  avg=-0.1642% | الحكم: غير قابل للتداول
fold_006_seed_0: check max |diff| of every float column 5.06e-04 on 23644 rows
fold_006_seed_0: BEST: SHORT top20%  Sharpe=-0.035  PF=0.90  n=1,666  avg=-0.0757% | الحكم: غير قابل للتداول
fold_006_seed_1: check max |diff| of every float column 4.59e-04 on 23644 rows
fold_006_seed_1: BEST: SHORT top10%  Sharpe=-0.053  PF=0.86  n=937  avg=-0.1283% | الحكم: غير قابل للتداول
```

| study | fold_seed | BEST line |
|---|---|---|
| y365h20 | fold_000_seed_0 | SHORT top5%  Sharpe=-0.065  PF=0.83  n=697  avg=-0.1732% \| الحكم: غير قابل للتداول |
| y365h20 | fold_000_seed_1 | SHORT top5%  Sharpe=-0.008  PF=0.98  n=588  avg=-0.0200% \| الحكم: غير قابل للتداول |
| y365h20 | fold_001_seed_0 | LONG top5%  Sharpe=+0.063  PF=1.22  n=543  avg=+0.1159% \| الحكم: هامشي - يحتاج تحقق |
| y365h20 | fold_001_seed_1 | LONG top10%  Sharpe=-0.040  PF=0.88  n=1,153  avg=-0.0611% \| الحكم: غير قابل للتداول |
| y365h20 | fold_002_seed_0 | LONG top5%  Sharpe=-0.039  PF=0.88  n=495  avg=-0.1036% \| الحكم: غير قابل للتداول |
| y365h20 | fold_002_seed_1 | LONG top5%  Sharpe=+0.035  PF=1.13  n=566  avg=+0.0876% \| الحكم: غير قابل للتداول |
| y365h20 | fold_003_seed_0 | LONG top5%  Sharpe=+0.019  PF=1.06  n=566  avg=+0.0527% \| الحكم: غير قابل للتداول |
| y365h20 | fold_003_seed_1 | LONG top5%  Sharpe=+0.020  PF=1.07  n=567  avg=+0.0502% \| الحكم: غير قابل للتداول |
| y365h20 | fold_004_seed_0 | SHORT top20%  Sharpe=-0.054  PF=0.86  n=2,319  avg=-0.1100% \| الحكم: غير قابل للتداول |
| y365h20 | fold_004_seed_1 | SHORT top5%  Sharpe=-0.041  PF=0.89  n=627  avg=-0.0793% \| الحكم: غير قابل للتداول |
| y365h20 | fold_005_seed_0 | SHORT top20%  Sharpe=-0.102  PF=0.72  n=2,253  avg=-0.2360% \| الحكم: غير قابل للتداول |
| y365h20 | fold_005_seed_1 | SHORT top20%  Sharpe=-0.065  PF=0.81  n=2,199  avg=-0.1642% \| الحكم: غير قابل للتداول |
| y365h20 | fold_006_seed_0 | SHORT top20%  Sharpe=-0.035  PF=0.90  n=1,666  avg=-0.0757% \| الحكم: غير قابل للتداول |
| y365h20 | fold_006_seed_1 | SHORT top10%  Sharpe=-0.053  PF=0.86  n=937  avg=-0.1283% \| الحكم: غير قابل للتداول |

### modular-rolling-y365ple-001

Last 8 lines of `restore_log.txt` (verbatim):

```
fold_001_seed_0: BEST: LONG top5%  Sharpe=+0.035  PF=1.12  n=606  avg=+0.0539% | الحكم: غير قابل للتداول
fold_001_seed_1: check max |diff| of every float column 1.22e-04 on 23989 rows
fold_001_seed_1: BEST: LONG top5%  Sharpe=+0.018  PF=1.06  n=605  avg=+0.0241% | الحكم: غير قابل للتداول
fold_002_seed_0: check max |diff| of every float column 3.52e-04 on 23989 rows
fold_002_seed_0: BEST: LONG top10%  Sharpe=-0.014  PF=0.95  n=968  avg=-0.0321% | الحكم: غير قابل للتداول
fold_002_seed_1: check max |diff| of every float column 1.23e-04 on 23989 rows
fold_002_seed_1: BEST: LONG top5%  Sharpe=+0.016  PF=1.06  n=527  avg=+0.0461% | الحكم: غير قابل للتداول
fold_003_seed_0: check max |diff| of every float column 8.30e-05 on 23989 rows
```

| study | fold_seed | BEST line |
|---|---|---|
| y365ple | fold_000_seed_0 | SHORT top5%  Sharpe=+0.024  PF=1.07  n=549  avg=+0.0538% \| الحكم: غير قابل للتداول |
| y365ple | fold_000_seed_1 | SHORT top5%  Sharpe=-0.047  PF=0.87  n=577  avg=-0.1567% \| الحكم: غير قابل للتداول |
| y365ple | fold_001_seed_0 | LONG top5%  Sharpe=+0.035  PF=1.12  n=606  avg=+0.0539% \| الحكم: غير قابل للتداول |
| y365ple | fold_001_seed_1 | LONG top5%  Sharpe=+0.018  PF=1.06  n=605  avg=+0.0241% \| الحكم: غير قابل للتداول |
| y365ple | fold_002_seed_0 | LONG top10%  Sharpe=-0.014  PF=0.95  n=968  avg=-0.0321% \| الحكم: غير قابل للتداول |
| y365ple | fold_002_seed_1 | LONG top5%  Sharpe=+0.016  PF=1.06  n=527  avg=+0.0461% \| الحكم: غير قابل للتداول |

### modular-rolling-y365ws8-001

Last 8 lines of `restore_log.txt` (verbatim):

```
fold_000_seed_0: check max |diff| of every float column 2.35e-04 on 92725 rows
fold_000_seed_0: BEST: SHORT top5%  Sharpe=-0.013  PF=0.96  n=1,801  avg=-0.0472% | الحكم: غير قابل للتداول
fold_000_seed_1: check max |diff| of every float column 3.63e-04 on 92725 rows
fold_000_seed_1: BEST: SHORT top5%  Sharpe=+0.109  PF=1.39  n=338  avg=+0.4638% | الحكم: قابل للتداول نظرياً (Sharpe>0.10)
fold_001_seed_0: check max |diff| of every float column 7.55e-04 on 93601 rows
fold_001_seed_0: BEST: LONG top5%  Sharpe=+0.017  PF=1.05  n=2,309  avg=+0.0344% | الحكم: غير قابل للتداول
fold_001_seed_1: check max |diff| of every float column 1.30e-03 on 93601 rows
```

| study | fold_seed | BEST line |
|---|---|---|
| y365ws8 | fold_000_seed_0 | SHORT top5%  Sharpe=-0.013  PF=0.96  n=1,801  avg=-0.0472% \| الحكم: غير قابل للتداول |
| y365ws8 | fold_000_seed_1 | SHORT top5%  Sharpe=+0.109  PF=1.39  n=338  avg=+0.4638% \| الحكم: قابل للتداول نظرياً (Sharpe>0.10) |
| y365ws8 | fold_001_seed_0 | LONG top5%  Sharpe=+0.017  PF=1.05  n=2,309  avg=+0.0344% \| الحكم: غير قابل للتداول |

### modular-rolling-y365xes8-001

Last 8 lines of `restore_log.txt` (verbatim):

```
  File "/content/nig-timenet-torch/docs/audit/2026-12-06-mx-real-4h/readers/battery_restore.py", line 70, in main
    run = restored(s, rolling, art, fold, seed, root, dest)
  File "/content/nig-timenet-torch/docs/audit/2026-12-06-mx-real-4h/readers/battery_restore.py", line 46, in restored
    run.trainer.model.load_state_dict(checkpoint.load_best(ckpt))
                                      ~~~~~~~~~~~~~~~~~~~~^^^^^^
  File "/content/nig-timenet-torch/src/nig_timenet_torch/trainer/checkpoint.py", line 55, in load_best
    raise FileNotFoundError(f"{path}: the checkpoint records a best epoch but best weights are missing")
FileNotFoundError: /content/drive/MyDrive/crypto/nig_timenet_runs/modular-rolling-y365xes8-001/train/fold_001_seed_0/ckpt/best.pt: the checkpoint records a best epoch but best weights are missing
```

| study | fold_seed | BEST line |
|---|---|---|

### modular-rolling-y365xes8b-001

Last 8 lines of `restore_log.txt` (verbatim):

```
  File "/content/nig-timenet-torch/docs/audit/2026-12-06-mx-real-4h/readers/battery_restore.py", line 70, in main
    run = restored(s, rolling, art, fold, seed, root, dest)
  File "/content/nig-timenet-torch/docs/audit/2026-12-06-mx-real-4h/readers/battery_restore.py", line 46, in restored
    run.trainer.model.load_state_dict(checkpoint.load_best(ckpt))
                                      ~~~~~~~~~~~~~~~~~~~~^^^^^^
  File "/content/nig-timenet-torch/src/nig_timenet_torch/trainer/checkpoint.py", line 55, in load_best
    raise FileNotFoundError(f"{path}: the checkpoint records a best epoch but best weights are missing")
FileNotFoundError: /content/drive/MyDrive/crypto/nig_timenet_runs/modular-rolling-y365xes8b-001/train/fold_005_seed_2/ckpt/best.pt: the checkpoint records a best epoch but best weights are missing
```

| study | fold_seed | BEST line |
|---|---|---|
| y365xes8b | fold_002_seed_2 | LONG top5%  Sharpe=+0.081  PF=1.28  n=532  avg=+0.2152% \| الحكم: هامشي - يحتاج تحقق |
| y365xes8b | fold_002_seed_3 | LONG top5%  Sharpe=+0.062  PF=1.22  n=626  avg=+0.1594% \| الحكم: هامشي - يحتاج تحقق |
| y365xes8b | fold_003_seed_3 | LONG top5%  Sharpe=+0.039  PF=1.15  n=532  avg=+0.1220% \| الحكم: غير قابل للتداول |
| y365xes8b | fold_004_seed_2 | LONG top5%  Sharpe=-0.054  PF=0.85  n=534  avg=-0.1694% \| الحكم: غير قابل للتداول |
| y365xes8b | fold_004_seed_3 | SHORT top5%  Sharpe=-0.021  PF=0.94  n=613  avg=-0.0428% \| الحكم: غير قابل للتداول |

