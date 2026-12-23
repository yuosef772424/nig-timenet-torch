# The owner's TF mirror-sample model (d_model 256, 6 layers): on REAL rows the "LONG top 5 %" profit disappears (it lived in the mirrored copies); no cross-sectional skill, a down bias that pays in a falling TEST market, inverted high / low heads (a look, rule C5)

Run `MyDrive/crypto/nig_timenet_runs/crypto_mod9e9l_am_d-model-256_..._num-layers-6_susp-none` (TensorFlow, old project).
The owner saved the battery tables of three checkpoints; two are byte-identical (`*0` = `*l`), so two versions: v1
(`battery_table_{val,test}.parquet`) and v2 (`*0`). Checker `docs/audit/2026-12-18-owner-battery/check_tables.py
--mirror-col order`; raw: `docs/audit/2026-12-18-owner-battery/out/`. Code review of the notebook's battery: the
README of that folder (its limit-at-mu section is the B-053 bug; days, not weeks; ~35 time points).

## Results
Table facts: every adjacent row pair is an exact log mirror (log1p(y_2k) = -log1p(y_2k+1) on 100 % of rows) and the
first row is the real one (BTC's first rows correlate +0.86 with BTC's real 4-bar return from `/content/art1`, the
second -0.86). TEST = 35 end times x 511 coins x 2; VAL = 36 end times, its `coin` column is a single value ("all").

TEST, real rows only (17,832), this project's battery (fixed sections):

| | v1 | v2 | owner's report (all rows) |
|---|---|---|---|
| IC(mu, y) pooled | -0.008 | +0.053 | +0.079 .. +0.092 |
| direction accuracy (always-down: 0.568) | 0.531 | 0.522 | 0.52 |
| share called up (true 0.432) | 0.29 | 0.46 | 0.37 .. 0.47 |
| LONG top 5 % abs(mu): win, avg | 38.8 %, -0.08 % | 41.1 %, -0.20 % | 53-55 %, +1.15 .. +1.64 % |
| SHORT top 5 %: win, avg | 56.6 %, +0.55 % | 55.1 %, +0.04 % | |
| all rows, model direction (after cost) | +0.012 % | -0.010 % | |
| always down | +0.049 % | +0.049 % | |
| scorecard verdict (VAL-chosen, by days) | pass False | pass False | tradeable (best of TEST) |
| positive days | 7 of 14 | 5 of 14 | 21 of 35 |

Same table on ALL rows reproduces the owner's numbers (v1: LONG top 5 % +1.73 %, PF 1.81).

Within-timestamp IC by month (real rows): VAL -0.004, -0.030, -0.013, +0.033 (v1) / -0.012, -0.019, -0.008, +0.024
(v2); TEST +0.042, -0.009, -0.010, -0.018 (v1) / +0.040, +0.010, -0.020, -0.017 (v2). Pooled IC by month swings
from -0.117 to +0.116.

Mirror consistency (sign(mu) = -sign(mu of its mirror)): v1 49 % (VAL) / 53 % (TEST), v2 64 % / 65 %; accuracy on
consistent vs inconsistent pairs: VAL 0.455 vs 0.505 (v1), 0.485 vs 0.500 (v2); TEST 0.536 vs 0.525, 0.530 vs 0.506.

The high / low heads: pred_high < pred_low on 83-92 % of rows (real and mirror alike).

## What the model learned
No coin-against-coin ranking (within-timestamp IC near 0 and mostly negative), a direction lean toward "down"
(29-46 % up calls), and a market-level timing in mu that flips from month to month (pooled IC -0.12 .. +0.12 on ~9
time points a month).

## Where it is right and where it fails
Right where the real market fell (TEST: 43 % up): its down lean scores. Its "long" calls on real coins lose (win
39-41 %). The profitable "LONG top 5 %" of the report are mostly MIRRORED rows: a long on a mirrored row is a short on
the real coin, and the TEST market fell.

## The samples it failed on
The real long calls (all three sizes lose) and VAL June-July (pooled IC -0.12 / -0.05).

## Bias
Strong and inconsistent with the mirror: the real and the mirrored copy should be called up in complementary shares;
v1 calls 29 % of real and 46 % of mirrored rows up (TEST), mu > 0 on 62 % and 80 %. Both heads carry a level that
does not change sign with the chart.

## Selective use
Mirror consistency as a filter: no reliable gain (VAL: the consistent pairs are LESS accurate for v1, equal for v2).

## Why it failed
Two named causes. (1) Evaluation: the mirrored copies were scored as trades; they are not tradable and their
"profit" is the real coin traded the other way, which in a falling TEST market made the long side look strong.
(2) Model: the high and low labels look unswapped under the mirror (a mirrored chart's high is the real low): the high
/ low heads came out inverted, and with them every limit-order and take-profit reading.

## Next hypotheses
- In the notebook: score real rows only (keep the mirrors for the consistency check), swap high and low in the
  mirrored labels, port this project's battery (take_profit_at_mu, scorecard verdict), keep the coin column in VAL.
- Then a walk-forward of >= 6 test periods before any money decision (OWNERBATT).

## Addendum: the signals that DO exist in these tables (owner: is there a signal to improve?)
Within-timestamp rank IC on real rows (`check` run 2026-12-18; v1 / v2):
- direction from mu or p_dir: -0.005 .. -0.019 in VAL and TEST: no direction signal in the direction heads.
- sigma (the NIG uncertainty) -> |y|: +0.29 .. +0.35; sigma -> realised range (fut_high - fut_low): +0.54 .. +0.65, in
  both periods: a strong, stable VOLATILITY forecast.
- -sigma -> y (calm coins do better: the low-volatility effect, the "even part" of flip-002): +0.042 / +0.047 (VAL),
  +0.098 / +0.092 (TEST); positive in 23-24 of 36 VAL periods and 29 of 35 TEST periods. The calm-quintile minus
  wild-quintile book does not pay after 4 sides of cost (net -0.13 .. -0.37 % a period): the effect is a ranking
  tilt, not a quintile spread.
- the predicted range |pred_high - pred_low| -> realised range: -0.32 .. -0.35 (inverted heads, see above).
So the model's usable signal is its uncertainty head: a volatility forecast and, through it, a weak but stable
calm-beats-wild tilt; the direction heads add nothing across coins.

## Addendum 2: best weights and checkpoint 8 (owner saved them 2026-12-18 00:53-00:55)
`battery_table_*_best` is byte-identical to v1 (v1 = the best weights). Checkpoint 8 (`*_ckpt8`), real rows:
direction IC mu -0.008 / -0.010, p_dir -0.018 / -0.009 (VAL / TEST); sigma -> |y| +0.34 / +0.30, sigma -> range +0.62 /
+0.56; -sigma -> y +0.042 (23 of 36 periods) / +0.095 (30 of 35); pred_high < pred_low on 85-89 %; LONG top 5 / 10 /
20 % lose (win 42-44 %); the model direction +0.008 % against always-down +0.049 %; scorecard pass False; mirror
consistency 62-63 %, consistent pairs not more accurate on VAL (0.479 vs 0.502). Same picture as v1 / v2: the three
checkpoints differ in their direction heads' level, not in what they know; what they know is volatility.

## Addendum 3: the same measures on this project's model, and a correction (2026-12-18)
This project's relative model (P and XSCENTER C of `flipdecomp-001`, folds 0-2 x seeds 0-4, 1-bar 4 h horizon,
~1,050 test times per run), within-timestamp rank IC, mean (min .. max) over runs:

| measure | P (15 runs) | C (13 runs) | owner's TF model (TEST) |
|---|---|---|---|
| direction: mu -> y | +0.033 (0.016 .. 0.048) | +0.031 (0.020 .. 0.046) | -0.005 .. -0.010 |
| sigma -> abs(y) | +0.243 (0.18 .. 0.30) | +0.249 (0.19 .. 0.32) | +0.29 .. +0.32 |
| sigma -> realised range | +0.454 (0.33 .. 0.56) | +0.464 (0.35 .. 0.60) | +0.54 .. +0.59 |
| -sigma -> y (calm beats wild) | +0.030, positive in 55 % of times | +0.029, 54 % | +0.09 .. +0.10, 83-86 % of 35 times |
| high / low heads vs their own labels | +0.43 .. +0.52 | +0.46 .. +0.52 | (inverted, see below) |

The same two volatility findings hold here (the uncertainty forecasts the size and range of the move; the calm coins
rank higher), weaker per time because the horizon is one bar. The difference: this model's direction head ranks
coins (+0.03, of which a part is the same volatility tilt, flip-002), the TF model's does not.

Correction on the TF model's inverted high / low: this project's high and low labels are returns from the bar's OWN
last high and last low (on average the next high is below a spiky last high: mean -0.4 %, and the next low above the
last low: +5.2 %). If the notebook decodes such own-anchored predictions with the last CLOSE as the anchor, the
"predicted high" falls below the "predicted low" on most rows, which is what its tables show on the REAL rows too
(83-89 %). That decode anchor is the more likely cause than unswapped mirror labels; both should be checked in
`signals_to_battery_table` / `collect_signals` (which anchor turns pred_high / pred_low into prices).
