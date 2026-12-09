# Competitive experts, round 2: H11 (the winner by |y - mu|) fails on E5; four competitive experts without balancing fail on the real 4 h panel (a look, rule C5)

Pre-registration: `docs/audit/2026-12-09-competitive-experts/PREREGISTERED.md`, "Round 2" and "Round 3: real data" (both
written before their numbers). Commit of the runs: 93f2ffb (real) / b80d061 (E5). Colab T4. Raw lines:
`results_c4.jsonl`, `real/results_real.md`. Follows `competitive-experts-001.md`.

## Round 2, E5: H11 (winner = smallest |y - mu| / mean |y|, router `competitive_abs`, arm C4)
| arm | seed | ratio regime 0 / 1 / pooled (best epoch) | winner-regime MI VAL / TEST (best epoch; last epoch) | train / val NLL, last epoch |
|---|---|---|---|---|
| C4 | 0 | 0.16 / -0.06 / 0.01 | 0.000 / 0.000; 0.000 / 0.000 | -5.9 / -1.5 |
| C4 | 1 | 0.04 / 1.02 / 0.74 | 0.000 / 0.000; 0.001 / 0.000 | -5.9 / -0.7 |

Rule: H11 refuted (MI < 0.05 on both seeds and the gap about 4 nats, both far from "supported"). The sd-free winner gives
the same partition as the NLL winner: its share is 0.46-0.54 in both regimes. The training NLL is as low as round 1's
(-5.8), so the memorisation does not come from the NLL criterion.

## Round 3, real 4 h panel (owner: four competitive experts, no balancing, lr 5e-5)
Fold 0, seeds 0 / 1, 8 epochs, rank_ic term, `relative` + `gru`, `heads.ordered_means false`; numbers in
`real/results_real.md`.

| | A0 (no experts) | C4NB (`comp4_nobal`) |
|---|---|---|
| TEST close rank IC, seed 0 / 1 | 0.0502 / 0.0510 | -0.0384 / +0.0005 |
| close interval coverage (nominal 0.8) | 0.92 | 0.53 |
| share predicted up (realised 0.507) | 0.505 / 0.741 | 0.672 / 0.316 |
| close book net a trade (always up -0.133 %) | -0.140 % / -0.137 % | -0.144 % / -0.178 % |
| router load at eval | - | 0.69 / 0.31 / 0.01 / 0 and 0.02 / 0.68 / 0.30 / 0.00 |

Pre-registered rule: C4NB "holds" if its close rank IC is >= A0's minus twice A0's seed spread (0.001) on both seeds and its
net book is not below A0's: **fails on both** (-0.089 and -0.051 against A0). It does not "help". The lr 5e-5 A0 itself
sits below R4 at 3e-4 (0.068), the runs were still improving at epoch 8 in both.

## What the model learned
The volatility ranking: high / low rank IC 0.34 / 0.41 against A0's 0.36 / 0.44, so the competitive model keeps most of it.
The close mean carries no rank signal (-0.038 / +0.001, shuffled 0) and is wildly dispersed: std of mu 0.79-0.85 against
A0's 0.13-0.15, six times larger. The close interval covers 0.53 (A0 0.92): the sd is not matched to that dispersion.

## Where it is right and where it fails
Not mapped by group (no table per coin group or regime was cut). What the aggregates show: without balancing two of the
four experts are dead at eval (shares 0.00-0.01), the other two take 0.70 / 0.30 of the rows, and the close IC is zero or
negative whichever the seed. The two seeds differ by 0.04, twenty times A0's spread (0.0005).

## The samples it failed on
Not read: the saved test tables do not hold the router's pick per row, so the rows the experts disagree on were not
separated. Next run must save the pick (and the per-expert close mean) in the table.

## Bias
Share predicted up 0.67 / 0.32 against 0.51 realised (A0 0.51 / 0.74): a seed-dependent lean, larger than A0's on seed
0, and the dispersion of mu is what makes the books lose (-0.144 % / -0.178 % a trade, below always up and, on seed 1,
equal to the shuffled score -0.177 %). A VAL re-centring was not tried.

## Selective use
Not tried. The BEST strategy of the battery (LONG top 5 % / 20 %, chosen on TEST) is a best-of-N and reads "not
tradable" or "marginal" with 2 days of trades; it is not evidence. A rule on the router's confidence has nothing to
select (round 1: the router is at chance against the winners).

## Why it failed
One cause, the same as on E5: the winner is the expert that fits the row best, not the expert of a market state, so each
expert learns its own rows and its mean at test time is an arbitrary one of them. Evidence: E5 winner-regime MI 0.000 under
two criteria; here a mean six times more dispersed than A0's with zero rank IC and 0.53 coverage; the router collapses to
two experts. Not verified here: the real-data train-val NLL gap per epoch and the winner's relation to the volatility
tercile (not cut); that a lower lr is not the cause (the A0 at 5e-5 also underperforms R4 at 3e-4, but by a different
size: 0.017 against 0.09).

## Next hypotheses
- H10 (soft competition first, a softmin with an annealed temperature), refuted if the E5 winner-regime MI stays < 0.05 at
  the last epoch: not yet run; the E5 evidence says the hard assignment never breaks the symmetry, this is the direct
  test of that.
- H12 (winners given): on E5 with the true regime as the hard assignment, do two experts read both regimes out of
  sample? If not, experts cannot learn the flip even when told the regime; if yes, only the assignment is the
  problem. Cheapest test: `fixed_regime` with the true regime as the router.
- H13 (real data): a regime the model can use is the volatility tercile (`fixed3`, `market`): run it on the real panel
  against A0 with the same lr (R3 at 3e-4 did not help, `mx-real-4h-001.md`); refuted if its close IC stays within A0's
  spread on both seeds.
- Kept off by default: `competitive`, `competitive_abs`, presets `comp2`, `comp2_nobal`, `comp2_abs`, `comp4`, `comp4_nobal`,
  the trainer hook (`begin_competition`), the script's winner diagnostics.

## Not verified
One real fold, two seeds, lr 5e-5 only, the A0 at a different lr from the R4 reference; the train-val gap and the
per-row router pick on real data; the interaction of the hard assignment with the rank_ic term (the term is computed on
the winners' outputs).
