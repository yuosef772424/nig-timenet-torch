# NOCOINS: MASTER without the comparison of the coins earns about the same. A simpler base

Pre-registration: `docs/audit/2026-12-23-nocoins/PREREGISTERED.md`. Futility look: `look.txt` there (passed). Full tables: `reading.txt` there. Read once on 2026-12-24 01:08 UTC,
all 64 quarters there.

Status: SIMPLER BASE, by the registered rule: all nine rules pass and the paired net is above -0.015. A choice of convenience, not a proof, and no claim that it earns.

Failure reading: not applicable (no rule was failed).

## The numbers
Net in % a day of capital, 10 % a side, 0.08 % a side and funding charged. CI90 for a net, CI95 for the paired change.

| mean of four seeds | MASTER | **NOCOINS** | NOCOINS less MASTER |
|---|---|---|---|
| net, four years | +0.053 | **+0.050** [0.026, 0.076] | -0.002 [-0.019, 0.015] |
| net, 2022-24 | +0.041 | +0.044 [0.011, 0.075] | +0.002 [-0.017, 0.021] |
| net, 2024-26 | +0.064 | +0.057 [0.016, 0.099] | -0.007 [-0.034, 0.020] |
| jump part, four years | -0.006 | -0.006 | -0.000 [-0.007, 0.007] |

Sharpe 1.57, max DD 8.2 %, 14 of 16 quarters above 0, +0.033 at 0.15 % a side, +0.042 on the liquid half.

## What speaks against it
**Every single seed is weaker than its MASTER twin:** +0.048, +0.040, +0.044, +0.037 against +0.053, +0.052, +0.054, +0.046, about 0.009 less each. The mean of four hides it.
So the attention between coins may help a single net a little; the interval of the paired mean allows a loss of up to 0.019. The frozen MASTER stays the paper book.

## What it means
- The profit of MASTER on these years does not come from comparing the coins of a day. It comes from its features, its objective and its reading of each coin's last eight days.
- A coin can be scored alone. Adding or leaving out coins cannot change the score of the others, which matters for a universe on the way to 500 coins.
- With OWNMSE (`docs/results/ownmse-001.md`) it narrows the gap between MASTER and our own model: not the inputs, not the attention between coins, partly the objective. Left are the length
  of training (LONGTRAIN) and the way the net reads the days.

## Next hypotheses
- LONGTRAIN, running: `docs/audit/2026-12-24-longtrain/PREREGISTERED.md`.
- NOCOINS as a further paper book only if it is to replace MASTER; two books this alike would say little about each other.
