# MORESEEDS: three new seeds of our 24-epoch model pass the nine rules on their own. LONGTRAIN HOLDS

Pre-registration: `docs/audit/2026-12-24-longtrain/MORESEEDS.md`. Full tables: `reading_moreseeds.txt` there. Read once on 2026-12-24 03:18 UTC, all 48 quarters there.

Status: HOLDS, by the registered rule. The mean of six seeds is now our model. The days are the ones read many times before, so this answers the luck of the seeds and not the
market; it is not evidence that the model earns on new days.

Failure reading: not applicable (the arm passed its rule).

## The numbers
Net in % a day of capital, 10 % a side, 0.08 % a side and funding charged, CI90.

| | seeds 0 to 2 | **seeds 3 to 5 (decide)** | all six | MASTER |
|---|---|---|---|---|
| net, four years | +0.053 | **+0.051** [0.022, 0.080] | +0.051 [0.023, 0.080] | +0.053 |
| net, 2022-24 | +0.055 | +0.053 [0.020, 0.086] | +0.052 [0.019, 0.084] | +0.041 |
| net, 2024-26 | +0.050 | +0.050 [-0.000, 0.095] | +0.051 [0.004, 0.095] | +0.064 |
| Sharpe | 1.54 | 1.51 | 1.51 | 1.51 |
| max DD | 12.3 % | 14.5 % | 12.8 % | |
| quarters above 0 | 13 of 16 | 13 of 16 | 12 of 16 | |

- Single seeds: +0.025, +0.061, +0.046, then +0.059, +0.035, +0.044. All six are above 0; one net alone can still be half as good as another, so the mean of six is the model.
- At 0.15 % a side the six keep +0.032. Beta +0.009, the top coin holds 6 % of the profit, the liquid half earns +0.048.
- Six seeds less MASTER: -0.002, CI95 [-0.039, 0.034]. Level with it, not better.
- Three seeds did as well as six, so more seeds are not the next gain.

## What stays unproven
- 2025Q4 cost 7.2 % (seeds 3 to 5: 8.2 %). MASTER lost in the same quarter, so holding both does not remove that risk.
- Only new days can judge it: OWNPAPER and HALFHALF in `docs/plans/IDEAS.md`.

## The weights
`crypto/nig_timenet_runs/longtrain-001/{early,judged}/direct158mse_s{0..5}` on the owner's Drive, 96 quarters. The last quarter, `judged/direct158mse_s*/2026Q2.pt`, sha256:
- seed 0: `af75ea55d7d94fcaae41530cfe4434578230f0f0e32102dcaf568835abc99e84`
- seed 1: `80588f489dd7f1f9d865fcf7f996012f31212bc1e0352c499ab7c0dc3b58489a`
- seed 2: `77cfa1a5bf7d2901c7379acec7a6fd092de739ecdf407ee353121d6b386df6bc`
- seed 3: `50b1d9f90cd3023fad9c93d382949e990ed7550335d6ff18c1222a5c61b5740b`
- seed 4: `9e7bd47af4a2b5fc1001f7b925a79d0e49525017249bef4b08529582120edf5a`
- seed 5: `cc2c2bf2648a8d44817603fb4df3960dd9fa8a9fffc8c6b5e689520fc43dc220`
