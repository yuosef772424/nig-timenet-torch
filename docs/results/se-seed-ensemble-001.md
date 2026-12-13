# Round SE: no ensemble size below 8 is stable (the two quads differ, Calmar 1.95 against 1.08); the standard model is the eight-seed ensemble (E5 +0.143 %, Calmar 1.61; hedged SR 0.084, Calmar 2.21)

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, "Round SE" (2026-12-10 22:05 UTC, before Y365d
trained and before any group was read).
Status: FINAL.

Runs:
- Y365d (seeds 6 / 7, `docs/jobs/modular-rolling-y365d-001.json`) trained on a T4 from `/content/se7` (044c309),
  00:42-01:18 UTC, about 5 minutes a fold per worker.
- Groups were read by `readers/run_roundse.sh` (`logs_night/se_*`).
- Hedged lines: `readers/beta_hedge.py` (`logs_night/se_hedged.txt`; P0-3c's adopted hedge, printed, not part of
  this rule).
- The quad disagreement: a scratch script, output in `logs_night/se_quads.txt`.

## Pre-registered rules
E5 maker, combo, per capital (7 folds, 1246 days).

| N | groups: day mean / folds / Calmar | max / min Calmar | stable? |
|---|---|---|---|
| 1 | s0 +0.140 % 7/7 1.61; s1 +0.124 % 6/7 1.47; s2 +0.145 % 7/7 1.82; s3 +0.140 % 7/7 1.83; s4 +0.130 % 6/7 0.85; s5 +0.130 % 7/7 1.39; s6 +0.178 % 7/7 2.27; s7 +0.125 % 7/7 1.08 | 2.67 | no |
| 2 | p01 +0.134 % 7/7 1.66; p23 +0.151 % 7/7 1.88; p45 +0.129 % 6/7 1.14; p67 +0.176 % 7/7 2.21 | 1.94 | no |
| 4 | q0123 +0.149 % 7/7 1.95; q4567 +0.135 % 6/7 1.08 | 1.81 | no |
| 8 | e8 +0.143 % [+0.063, +0.242] 7/7, maxDD 32.4 %, Calmar 1.61 | - | the standard |

- Every group's block CI is above 0, and every group has >= 6 / 7 folds. Only the Calmar ratio fails.
- **The standard model is the eight-seed ensemble.** Every next arm trains 8 seeds and is judged as an 8-seed ensemble
  against e8.
- e8 against Y365x2 (+0.134 %, Calmar 1.66): a higher mean, the same Calmar.

Hedged (P0-3c's book, printed):

| group | SR / day | Calmar |
|---|---|---|
| e8 | 0.084 | 2.21 |
| q0123 | 0.089 | 2.51 |
| q4567 | 0.079 | 1.49 |
| p67 | 0.095 | 2.65 |

The hedged quads still differ by 1.68 x in Calmar.

## What the model learned
- The level of the edge is the same in every seed: day means of +0.124 to +0.178 % raw, and a hedged intercept of
  +0.150 to +0.197 %.
- The drawdown is not the same. Day P&L between the quads correlates 0.92, yet their drawdowns differ by 2x.

## Where it is right and where it fails
- The quads disagree in one place: 2025-02-06 -> 2025-09-13 (q4567 -44.7 % against q0123 -9.2 %).
  - In that window, three of the four seeds of the second quad lost heavily: s4 -55 %, s5 -32 %, s7 -40 %. s6 lost
    -9.5 %.
  - Fold 4 (2025-H1): q0123 +0.114 % a day, q4567 -0.036 %.
  - August and September 2025 are negative for every seed (P0-3: the shared tail).
- Outside that window, the quads agree.

## The samples it failed on
The months 2025-03, 2025-06 and 2025-08: there, seeds 4 / 5 / 7 lost 6-16 % a month more than seeds 0-3 and 6.

## Bias
- The window is s4's and q4567's own drawdown, chosen after the fact; the fold means are not.
- Eight seeds remain a small sample of the seed distribution.

## Selective use
None: this round fixes the reference, not a book.

## Why it failed
N < 8 fails the rule. The named cause is **seed variance that is not independent across seeds**: in 2025-H1, three of
four seeds made the same losing bets, so a four-seed average still carried them. Averaging works only when the
seeds' errors are uncorrelated; here they cluster in one regime.

## Next hypotheses
1. Arms are judged at 8 seeds, hedged (P0-3c). Round WTA runs next: WTA and WTAN, 8 seeds each.
2. The 2025-H1 regime is where seeds split. An arm that reduces the seed spread there (the noise expert, more rows
   per fold: FULL, P1-2) is worth more than one that lifts the mean.
3. Stable N may be reachable only with a lower-variance training (FULL rows, SWA, weight decay; priorities P1-2 / P2-5).
