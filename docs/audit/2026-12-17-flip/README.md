# Flip the chart (owner 2026-12-17): first look on E4

Idea (owner): show the model the chart and its mirror (up becomes down). Tested first as test-time symmetrisation,
with no change to training: mu_sym(x) = (mu(x) - mu(mirror x)) / 2, which calls up on a window exactly when it calls
down on the window's mirror, so the model cannot carry a market level. On E4 the mirror is exact (inputs per bar
[log(H / prev C), log(L / prev C), log(C / prev C)] -> (-x1, -x0, -x2)). Script `flip_probe.py`, raw `e4_*.jsonl`
(8 epochs, seeds 0-2, TEST, oracle known). This look was not pre-registered (an exploratory first look); the real-data
test will be.

| arm | seed | plain: up / IC / corr with oracle | symmetrised: up / IC / corr | realised up |
|---|---|---|---|---|
| A0 | 0 | 0.82 / 0.113 / 0.889 | 0.48 / 0.119 / 0.923 | 0.51 |
| A0 | 1 | 0.77 / 0.112 / 0.893 | 0.49 / 0.115 / 0.916 | 0.51 |
| A0 | 2 | 0.88 / 0.106 / 0.882 | 0.49 / 0.119 / 0.926 | 0.51 |
| R | 0 | 0.48 / 0.107 / 0.895 | 0.49 / 0.117 / 0.922 | 0.50 |
| R | 1 | 0.47 / 0.107 / 0.881 | 0.50 / 0.115 / 0.924 | 0.50 |
| R | 2 | 0.51 / 0.106 / 0.898 | 0.50 / 0.111 / 0.921 | 0.50 |

Reading: on every seed of both arms the symmetrised mean removes the lean (A0: 0.77-0.88 -> 0.48-0.49) AND reads the
signal better (IC +0.003 .. +0.013, corr with the oracle 0.88-0.90 -> 0.92-0.93): averaging a model with its mirror is
an ensemble whose errors partly cancel, and the market level cancels exactly. E4 is symmetric by construction, so this
is the upper bound; on real data up and down moves are not mirror images (crashes are fast, rallies slow), and the
mirror of 18 engineered features is only approximate (swap DMP / DMN, reflect RSI / MFI / position / momentum around
their medians, keep the volatility and volume features). Next: the same probe on the real 4 h artifact, pre-registered.
